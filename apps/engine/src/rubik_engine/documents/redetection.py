"""Resumable metadata-only upgrades using document task ownership and pools.

The detector is shared with imports. Legacy documents retain indexed text,
links and vectors; stored chunks supply source evidence when original upload
files are no longer available. Only a successful detection marks a document
current, including a legitimate unknown title or period.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from types import SimpleNamespace

from ..concurrency.pools import finish_pool_task, save_in_pool, submit_in_pool
from .model_metadata import METADATA_FORMAT_VERSION, OPENING_PAGES, read_file_metadata
from .ownership import infer_owner

log = logging.getLogger(__name__)
# Operational retry policy, not a model or thread-pool concurrency limit.
MAX_ATTEMPTS = 3
RETRY_DELAY_S = 60
MAX_RETRY_DELAY_S = 3600
SCAN_INTERVAL_S = 60
CONFIGURED_PARAMETER_ERROR = 'configured_model_parameter'
FAILURE_REASONS = (
    '未配置用于识别文档元数据的对话模型', '模型响应不是元数据对象',
    '模型响应不是有效的元数据 JSON', '文档元数据模型调用失败',
)


def current_sql(alias='d'):
    """Use the existing explicit format marker, never field non-emptiness."""
    return (f"json_extract({alias}.metadata,'$.metadata_method')='model_with_page_evidence' "
            f"AND json_extract({alias}.metadata,'$.metadata_format_version')>=? "
            f"AND json_extract({alias}.metadata,'$.metadata_detection_error') IS NULL "
            f"AND COALESCE(json_extract({alias}.metadata,'$.title_unknown_reason'),'') NOT IN (?,?,?,?)")


def current_parameters():
    return (METADATA_FORMAT_VERSION, *FAILURE_REASONS)


class MetadataRedetection:
    def __init__(self, service):
        self.service = service
        self.task = None
        self.stopping = asyncio.Event()
        self.next_scan = 0
        service.store.db.execute("""UPDATE metadata_detection_jobs SET status='pending',next_attempt=0,
            attempts=CASE WHEN status='running' THEN MAX(0,attempts-1) ELSE attempts END
            WHERE status IN ('pending','running','failed')""")
        service.store.db.commit()

    def start(self):
        if self.task is None:
            self.task = asyncio.create_task(self.run())
            # DocumentService.tasks is the finite import/admission contract.
            # This long-lived worker is owned separately by stop(), just like
            # the engine's other lifecycle workers.

    def prepare(self):
        svc = self.service
        with svc.lock, svc.store.db:
            db = svc.store.db
            if time.time() >= self.next_scan:
                # Discover imports and version upgrades once per scan, rather
                # than rescanning the library for every completed document.
                db.execute('DELETE FROM metadata_detection_jobs WHERE version!=?', (METADATA_FORMAT_VERSION,))
                db.execute(f'''INSERT OR IGNORE INTO metadata_detection_jobs(document_id,version)
                    SELECT d.id,? FROM documents d JOIN collections c ON c.id=d.collection_id
                    WHERE json_extract(c.metadata,'$.kind')='files'
                    AND COALESCE(json_extract(c.metadata,'$.use_model_metadata'),1) != 0
                    AND json_extract(d.metadata,'$._indexing') IS NULL
                    AND COALESCE(json_extract(d.metadata,'$.metadata_method'),'') != 'local_only'
                    AND NOT COALESCE(({current_sql()}),0)''',
                    (METADATA_FORMAT_VERSION, *current_parameters()))
                db.execute(f'''DELETE FROM metadata_detection_jobs WHERE document_id IN
                    (SELECT d.id FROM documents d WHERE {current_sql()})''', current_parameters())
                self.next_scan = time.time() + SCAN_INTERVAL_S
            importing = {row[0] for row in svc.jobs.execute(
                "SELECT collection_id FROM jobs WHERE status IN ('queued','running')")}
            for row in db.execute(f'''SELECT d.* FROM metadata_detection_jobs j
                JOIN documents d ON d.id=j.document_id
                JOIN collections c ON c.id=d.collection_id
                WHERE COALESCE(json_extract(c.metadata,'$.use_model_metadata'),1) != 0
                AND j.status='pending' AND j.next_attempt<=?
                AND json_extract(d.metadata,'$._indexing') IS NULL
                AND COALESCE(json_extract(d.metadata,'$.metadata_method'),'') != 'local_only'
                AND NOT COALESCE(({current_sql()}),0)
                ORDER BY j.next_attempt,d.rowid''', (time.time(), *current_parameters())):
                if row['collection_id'] in importing:
                    continue
                document = dict(row)
                document['chunks'] = [dict(chunk) for chunk in db.execute(
                    'SELECT * FROM chunks WHERE document_id=? ORDER BY char_start,rowid', (row['id'],))]
                db.execute("UPDATE metadata_detection_jobs SET status='running',attempts=attempts+1 WHERE document_id=?",
                           (row['id'],))
                return document
        return None

    @staticmethod
    def pages(document):
        # Do not read mutable filesystem paths that may refer to another upload.
        # Keep all indexed text on each physical page, with overlap retained as
        # stored evidence rather than claiming reconstructed original offsets.
        grouped = {}
        for chunk in document['chunks']:
            number = chunk['page_number']
            if number is not None:
                grouped.setdefault(number, []).append(chunk['text'])
        return [SimpleNamespace(page_number=number, text='\n\n'.join(grouped[number]))
                for number in sorted(grouped)[:OPENING_PAGES]]

    def owners(self, document):
        svc = self.service
        dictionary = svc.dictionary(document['source_id'])
        if dictionary is None:
            return []
        owners = infer_owner([{'text': c['text'], 'page': c['page_number']} for c in document['chunks']], dictionary)
        canonical = svc._canonicalizer(document['source_id'])
        for owner in owners:
            owner['row_key'] = (dict(zip(owner['key'], owner['value'])) if isinstance(owner['key'], list)
                                else {owner['key']: owner['value']})
            owner['table'] = canonical(owner['table'])
        return owners

    def complete(self, document, metadata=None, owners=None, error=None):
        svc = self.service
        with svc.lock, svc.store.db:
            db = svc.store.db
            if error is not None:
                claimed = db.execute('SELECT attempts FROM metadata_detection_jobs WHERE document_id=?',
                                     (document['id'],)).fetchone()
                if claimed is None:
                    return
                attempts = claimed[0]
                delay = min(MAX_RETRY_DELAY_S, RETRY_DELAY_S * 2 ** min(max(0, attempts - 1), 16))
                db.execute('''UPDATE metadata_detection_jobs SET
                    status='pending',
                    next_attempt=?,error=? WHERE document_id=?''',
                    (time.time() + delay, error, document['id']))
                return
            merged = {**json.loads(document['metadata']), **metadata}
            title = merged.pop('title', None)
            db.execute('''UPDATE documents SET title=?,metadata=?,owners=?
                WHERE id=? AND source_id=? AND imported_at IS ? AND metadata=?''',
                (title, json.dumps(merged, ensure_ascii=False), json.dumps(owners, ensure_ascii=False),
                 document['id'], document['source_id'], document['imported_at'], document['metadata']))
            # Import/replacement may have won the race. Reconcile its new
            # version next pass without publishing stale metadata or owners.
            db.execute('DELETE FROM metadata_detection_jobs WHERE document_id=?', (document['id'],))

    async def process_one(self):
        document = await save_in_pool(self.prepare)
        if document is None:
            return False
        try:
            metadata = await read_file_metadata(self.service.models, self.pages(document))
            if metadata.get('metadata_detection_error'):
                raise ValueError(metadata['metadata_detection_error'])
            metadata['inference_scope'] = {**metadata['inference_scope'], 'page_selection': 'stored_chunks',
                                           'offset_basis': 'stored_page_chunks'}
            for evidence in metadata.get('title_evidence', []):
                evidence['offset_basis'] = 'stored_page_chunks'
            for evidence in (metadata.get('document_subject') or {}).get('evidence', []):
                evidence['offset_basis'] = 'stored_page_chunks'
            for period in metadata.get('periods', []):
                for evidence in period.get('evidence', []):
                    evidence['offset_basis'] = 'stored_page_chunks'
            from .service import METADATA_VERSION
            metadata['schema_version'] = METADATA_VERSION
            owners = await finish_pool_task(submit_in_pool('builds', self.owners, document))
            await save_in_pool(self.complete, document, metadata, owners)
        except asyncio.CancelledError:
            # Claim remains persistent; construction after restart requeues it.
            raise
        except Exception as exc:
            from ..llm.public_errors import configured_parameter_error_message
            reason = configured_parameter_error_message(exc)
            # Only shared classified reasons are public. Ordinary source/model
            # errors may contain private connection details and stay generic.
            error = (json.dumps({'kind': CONFIGURED_PARAMETER_ERROR, 'message': reason}, ensure_ascii=False)
                     if reason is not None else '元数据识别失败，将自动退避重试')
            await save_in_pool(self.complete, document, error=error)
        return True

    async def run(self):
        while not self.stopping.is_set():
            try:
                processed = await self.process_one()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception('文档元数据补检调度失败')
                processed = False
            if not processed:
                try:
                    await asyncio.wait_for(self.stopping.wait(), SCAN_INTERVAL_S)
                except TimeoutError:
                    pass

    async def stop(self):
        self.stopping.set()
        if self.task is not None:
            # Finish the current owned model/storage operation before closing
            # service stores; no new document is admitted during shutdown.
            await self.task


def progress(store, collection_id, access=None):
    visibility, parameters = '', []
    if access is not None:
        source = store.db.execute('SELECT source_id FROM collections WHERE id=?', (collection_id,)).fetchone()
        tables = store._scope(access, 'tables', source[0]) if source else set()
        if '*' not in tables:
            marks = ','.join('?' for _ in tables) or 'NULL'
            visibility = f'''AND (json_array_length(d.row_links)=0 OR EXISTS
                (SELECT 1 FROM json_each(d.row_links) link WHERE
                COALESCE(json_extract(link.value,'$.table'),json_extract(link.value,'$.table_name')) IN ({marks})))'''
            parameters = list(tables)
    row = store.db.execute(f'''SELECT
        COALESCE(SUM(CASE WHEN {current_sql()} THEN 1 ELSE 0 END),0) AS done,
        COALESCE(SUM(CASE WHEN j.status='failed' AND NOT COALESCE(({current_sql()}),0)
            THEN 1 ELSE 0 END),0) AS failed, COUNT(*) AS total,
        MAX(CASE WHEN json_valid(j.error) THEN CASE
            WHEN json_extract(j.error,'$.kind')='{CONFIGURED_PARAMETER_ERROR}'
                AND j.status IN ('pending','failed')
                AND NOT COALESCE(({current_sql()}),0)
            THEN json_extract(j.error,'$.message') END END) AS parameter_error
        FROM documents d JOIN collections c ON c.id=d.collection_id
        LEFT JOIN metadata_detection_jobs j
            ON j.document_id=d.id AND j.version=?
        WHERE d.collection_id=? AND json_extract(d.metadata,'$._indexing') IS NULL
        AND COALESCE(json_extract(c.metadata,'$.use_model_metadata'),1) != 0
        AND COALESCE(json_extract(d.metadata,'$.metadata_method'),'') != 'local_only' {visibility}''',
        (*current_parameters(), *current_parameters(), *current_parameters(),
         METADATA_FORMAT_VERSION, collection_id, *parameters)).fetchone()
    result = {'done': row['done'], 'pending': row['total'] - row['done'] - row['failed'], 'failed': row['failed']}
    if isinstance(row['parameter_error'], str) and row['parameter_error']:
        result['error'] = row['parameter_error']
    return result
