"""Document jobs are independent of table knowledge versions.

Only the trusted gateway supplies access policies. Every read passes resolved
collection and table scopes to storage, including citation validation.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import statistics
import tempfile
import threading
import uuid
import zipfile
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import sqlalchemy as sa

from ..concurrency.pools import finish_pool_task, save_in_pool, submit_in_pool
from ..errors import Conflict, NotFound, ValidationError
from ..sources import introspect, open_database
from ..storage.db import now_iso
from .owner import document_owner
from .ownership import build_dictionary, infer_owner
from .parsing import INDEX_REVISION, Page, chunk_pages, parse_file
from .metadata import infer_document_metadata
from .model_metadata import METADATA_FORMAT_VERSION, read_file_metadata_sync
from .citations import quote_page_range
from .text_matching import source_match
from .store import (DocumentAccess, DocumentStore, same_embedding_profile, same_index_metadata,
                    valid_embedding_config_revision, valid_embedding_profile)

FORMATS = {'.pdf', '.docx', '.xlsx', '.csv', '.tsv', '.txt', '.md', '.html', '.htm', '.eml'}
METADATA_VERSION = 'p425-round2-v1'
_PROFILE_UNSET = object()


def policy_ids(raw, ids):
    if raw is None:
        return set(ids)
    if not isinstance(raw, dict) or raw.get('mode') not in ('all', 'listed'):
        raise ValidationError('访问策略 mode 必须是 all 或 listed')
    for field in ('allow', 'deny'):
        if not isinstance(raw.get(field, []), list) or any(not isinstance(x, str) for x in raw.get(field, [])):
            raise ValidationError(f'访问策略 {field} 必须是字符串列表')
    allowed = set(ids) if raw['mode'] == 'all' else set(raw.get('allow', [])) & set(ids)
    return allowed - set(raw.get('deny', []))


class ScopedDocuments:
    def __init__(self, service, sources, access, question=''):
        self.service, self.sources, self.access = service, list(sources), access
        self.question = question
        self.bindings = ()
        with service.lock:
            self.collections = [c for sid in self.sources for c in service.store.list_collections(sid, access)]
            self.has_documents = any(service.store.list_documents(sid, access) for sid in self.sources)

    def check_snapshot(self):
        """Do not serve text from stale grants, including saved tool pages."""
        with self.service.lock:
            for binding in self.bindings:
                cid = binding["container_id"]
                try:
                    live = self.service.store.get_container(cid)
                except KeyError as exc:
                    raise PermissionError("snapshot_changed") from exc
                if (live["state"] != "active" or live["revision"] != binding.get("revision", live["revision"])
                        or live["generation"] != binding.get("generation", live["generation"])):
                    raise PermissionError("snapshot_changed")

    def _entities(self, source_id, entities):
        if entities is None:
            return None
        selected = []
        for entity in entities or []:
            if entity.get('source_id', source_id) != source_id:
                continue
            table = entity.get('table', '')
            if table not in set(self.access.tables.get(source_id, ())):
                continue
            key = entity.get('row_key', entity.get('key'))
            if key is not None:
                selected.append({'table': table, 'row_key': key})
        return selected

    def search(self, query, entities=None, collection=None, top_k=10, period=None):
        if not isinstance(query, str) or not query.strip():
            raise ValidationError('检索内容不能为空')
        top_k = max(1, min(int(top_k), 100))
        output = []
        embeddings = {}
        self.check_snapshot()
        for sid in self.sources:
            permitted = [c for c in self.collections if c['source_id'] == sid]
            named = {c['id'] for c in permitted if c['name'] and c['name'] in self.question}
            # Preserve the actual user's collection choice even when the model
            # omits its name from the search query or supplies an old copy.
            if collection:
                # A tool-supplied name can only narrow the host allowlist.
                visible = [c for c in permitted if collection in (c['id'], c['name'])]
            elif named:
                visible = [c for c in permitted if c['id'] in named]
            else:
                visible = permitted
            if not visible:
                continue
            selected = self._entities(sid, entities)
            preferred = named or {c['id'] for c in visible if c['name'] and c['name'] in query}
            with self.service.lock:
                canonical_ids = self.service.store.canonical_document_ids(
                    sid, self.access, collection_ids={c['id'] for c in visible},
                    entities=selected, preferred_collection_ids=preferred)
                if not canonical_ids:
                    continue
                marks = ','.join('?' for _ in canonical_ids)
                canonical_collections = {row[0] for row in self.service.store.db.execute(
                    f'SELECT DISTINCT collection_id FROM documents WHERE id IN ({marks})', tuple(canonical_ids))}
            visible = [c for c in visible if c['id'] in canonical_collections]
            # Names and codes come only from the authorized dictionary row;
            # they expand recall without becoming a document-owner filter.
            expanded = self.service.expand_query(sid, query, selected, self.access)
            active = self.service.models.active_embedding() if any(not c['metadata'].get('embedding_model_id') for c in visible) else None
            profiles = {}
            for item in visible:
                metadata = item['metadata']
                model_id = metadata.get('embedding_model_id') or (active.id if active else None)
                if model_id is None:
                    raise ValidationError('请先配置检索模型')
                profile = (model_id, metadata.get('query_prefix', ''), metadata.get('document_prefix', ''))
                profiles.setdefault(profile, []).append(item['id'])
            for (model_id, query_prefix, _), collection_ids in profiles.items():
                key = (model_id, query_prefix + expanded)
                if key not in embeddings:
                    client = self.service.models.embedding_client(model_id)
                    embeddings[key] = client.embed_many([key[1]])[0]
                query_vector = embeddings[key]
                with self.service.lock:
                    self.check_snapshot()
                    output += self.service.store.search(sid, expanded, self.access, entities=selected,
                        collection_ids=collection_ids, limit=top_k, query_vector=query_vector, period=period,
                        canonical_document_ids=canonical_ids)
        output.sort(key=lambda c: (-c['score'], c['path'], c['char_start']))
        return {'chunks': output[:top_k]}

    def read(self, doc_id, chunk_id=None, around=0):
        self.check_snapshot()
        for sid in self.sources:
            try:
                with self.service.lock:
                    return self.service.store.read_document(sid, doc_id, self.access,
                        chunk_id=chunk_id, around=max(0, min(int(around), 20)))
            except (KeyError, PermissionError):
                continue
        raise NotFound('文档不存在或没有访问权限')

    def validate_citations(self, citations):
        result = []
        for citation in citations or []:
            item = dict(citation)
            try:
                doc = self.read(item.get('doc_id', ''), item.get('chunk_id'), 0)
            except (NotFound, KeyError):
                # A fabricated or newly inaccessible reference cannot expose a
                # path, quote or owner through the citation panel.
                result.append({'number': item.get('number'), 'accessible': False, 'verbatim': False,
                               'status': '无访问权限或文档不存在'})
                continue
            quote = str(item.get('quote') or '')
            matched = bool(quote) and any(source_match(c['text'], quote) is not None for c in doc['chunks'])
            item.update(accessible=True, verbatim=matched, status='逐字匹配' if matched else '未逐字匹配',
                        path=doc['path'], source_id=doc['source_id'], collection_id=doc['collection_id'],
                        collection_name=doc.get('collection_name'))
            # Citation display metadata comes from the same permission-filtered
            # stored document, never from model-supplied title or period hints.
            item.update(document_id=doc['id'], container_id=doc['source_id']
                        if document_owner(doc['source_id']).is_container else None)
            for field in ('title', 'display_title', 'reporting_period', 'display_name',
                          'logical_source_id', 'document_revision', 'metadata_method', 'use_model_metadata'):
                item[field] = doc.get(field)
            referenced = (doc['chunks'][0] if item.get('chunk_id') and doc['chunks'] else
                          next((chunk for chunk in doc['chunks'] if source_match(chunk['text'], quote) is not None), None))
            # Citation locations come from accessible stored chunks, including
            # unmatched quotes; model-supplied pages/sections are not evidence.
            for field in ('page', 'page_number', 'page_start', 'page_end', 'page_range_reason',
                          'section', 'char_start', 'char_end'):
                item.pop(field, None)
            if referenced:
                item.update(chunk_id=referenced['chunk_id'], page=referenced['page_number'],
                            page_number=referenced['page_number'], section=referenced['section'],
                            char_start=referenced['char_start'], char_end=referenced['char_end'])
                item.update(quote_page_range(referenced, quote))
            result.append(item)
        return result


class DocumentService:
    def __init__(self, settings, catalog, models):
        self.settings, self.catalog, self.models = settings, catalog, models
        self.root = settings.data_dir / 'documents'
        self.store = DocumentStore(self.root)
        self.lock = threading.RLock()
        self.store.attach_lock(self.lock)
        self.jobs = sqlite3.connect(str(self.root / 'jobs.sqlite3'), check_same_thread=False)
        self.jobs.row_factory = sqlite3.Row
        self.jobs.execute('CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, source_id TEXT, collection_id TEXT, status TEXT, created_at TEXT, finished_at TEXT, result TEXT, error TEXT)')
        if 'request' not in {row[1] for row in self.jobs.execute('PRAGMA table_info(jobs)')}:
            self.jobs.execute('ALTER TABLE jobs ADD COLUMN request TEXT')
        self.jobs.execute("UPDATE jobs SET status='queued',error=NULL WHERE status IN ('queued','running') AND request IS NOT NULL")
        self.jobs.execute("UPDATE jobs SET status='failed',error='旧导入任务未保存输入位置，无法自动恢复' WHERE status IN ('queued','running') AND request IS NULL")
        self._recoverable_imports = [dict(row) for row in self.jobs.execute(
            "SELECT id,source_id,collection_id,request FROM jobs WHERE status='queued' AND request IS NOT NULL")]
        self.jobs.commit()
        self.tasks = set()
        from .redetection import MetadataRedetection
        self.metadata_detection = MetadataRedetection(self)

    @staticmethod
    def _validate_container_id(container_id):
        if not isinstance(container_id, str) or not document_owner(container_id).is_container:
            raise ValidationError('容器标识必须符合 dc_<hex> 格式')
        return container_id

    def ensure_container(self, container_id, *, logical_source_id=None, use_model_metadata=False):
        """Return an isolated container and its target collection.

        Containers use the existing store's source_id column as an opaque
        owner key. They never require a catalog SQL source and therefore can
        be used for zero-table sessions.
        """
        container_id = self._validate_container_id(container_id)
        with self.lock:
            row = self.store.ensure_container(container_id)
            if row['state'] != 'active':
                raise Conflict('文档容器正在删除')
            collections = {c["metadata"].get("logical_source_id"): c
                           for c in self.store.list_container_collections(container_id)}
            for target in (None, logical_source_id):
                if target not in collections:
                    collections[target] = self.store.create_container_collection(
                        container_id, logical_source_id=target, use_model_metadata=use_model_metadata)
            return dict(container_id=container_id, collection_id=collections[logical_source_id]["id"],
                        default_collection_id=collections[None]["id"], generation=row["generation"],
                        revision=row["revision"])

    def put_document(self, cid, col, path, document_id, display_name, *, replace, target=None):
        from contextlib import ExitStack
        self._validate_container_id(cid)
        did = document_id or uuid.uuid4().hex
        target = target or col
        with ExitStack() as stack:
            for key in sorted({col, target}):
                stack.enter_context(self.store._mutation_lock(cid, key))
            with self.lock:
                existing = self.store.db.execute(
                    "SELECT source_id,collection_id FROM documents WHERE id=?", (did,)).fetchone()
                if replace and (not existing or tuple(existing) != (cid, col)):
                    raise NotFound("文档不存在")
                if not replace and existing:
                    raise Conflict("文档已存在")
                self.store.get_collection(cid, target)
            self.import_files(cid, target, [path], replace_missing=False, document_id=did,
                              move_from=col if target != col else None,
                              display_name=display_name or Path(path).name)
            with self.lock:
                result = next(d for d in self.list_container_documents(cid) if d["document_id"] == did)
                result["container"] = self.container_state(cid)
                return result

    def container_state(self, container_id):
        self._validate_container_id(container_id)
        with self.lock:
            try:
                row = self.store.get_container(container_id)
            except KeyError:
                raise NotFound('文档容器不存在')
            return row

    def list_container_documents(self, container_id):
        with self.lock:
            if self.container_state(container_id)['state'] != 'active':
                return []
            rows = self.store.list_container_documents(container_id)
            output = []
            for row in rows:
                ranges = self.store.db.execute('SELECT DISTINCT page_start,page_end FROM chunks WHERE document_id=?', (row['id'],)).fetchall()
                pages = {p for start, end in ranges if start and end for p in range(start, end + 1)}
                output.append({'document_id': row['id'], 'collection_id': row['collection_id'],
                    'display_name': row.get('display_name'), 'format': row.get('format'),
                    'page_count': len(pages), 'chunk_count': row.get('chunk_count', 0),
                    'logical_source_id': row.get('logical_source_id'), 'revision': row.get('revision', 1),
                    'imported_at': row.get('imported_at'), 'warnings': row.get('warnings', [])})
        return output

    def delete_container_document(self, container_id, collection_id, document_id):
        state = self.container_state(container_id)
        if state['state'] != 'active':
            raise Conflict('文档容器正在删除')
        with self.lock:
            row = self.store.db.execute('SELECT id FROM documents WHERE source_id=? AND collection_id=? AND id=?',
                                        (container_id, collection_id, document_id)).fetchone()
            if row is None:
                raise NotFound('文档不存在')
        self.store.delete_document(container_id, collection_id, document_id,
                                       expected_generation=state['generation'],
                                       batch_size=self.settings.embed_batch_size)
        return {'deleted': document_id, 'container': self.container_state(container_id)}

    def delete_container(self, container_id):
        self.container_state(container_id)
        # DocumentStore invalidates admission under the service lock and then
        # releases it before waiting on collection locks.  Holding this lock
        # across the purge would invert the keyed-lock order used by imports.
        self.store.delete_container(container_id)
        with self.lock:
            self.jobs.execute('DELETE FROM jobs WHERE source_id=?', (container_id,))
            self.jobs.commit()
        return {'container_id': container_id, 'deleted': True}

    def purge_source(self, source_id):
        """Remove legacy source-bound collections during catalog purge."""
        if document_owner(source_id).is_container:
            return
        with self.lock:
            collections = [r[0] for r in self.store.db.execute(
                'SELECT id FROM collections WHERE source_id=?', (source_id,))]
        for collection_id in collections:
            self.store.delete_collection(source_id, collection_id)
        with self.lock:
            with self.jobs:
                self.jobs.execute("DELETE FROM jobs WHERE source_id=?", (source_id,))
            path = self.root / f'dictionary-{source_id}.json'
            if path.exists():
                path.unlink()

    def start_metadata_detection(self):
        if not getattr(self, '_imports_recovered', False):
            self._imports_recovered = True
            recovery = asyncio.create_task(self._recover_imports())
            self.tasks.add(recovery)
            recovery.add_done_callback(self.tasks.discard)
        self.metadata_detection.start()

    async def _recover_imports(self):
        def read_collection(job):
            with self.lock:
                return self.store.get_collection(job['source_id'], job['collection_id'])
        for job in self._recoverable_imports:
            try:
                request = json.loads(job['request'])
                collection = await save_in_pool(read_collection, job)
                self._launch_import(collection, request.get('paths') or [], job['id'],
                                    replace_missing=request.get('replace_missing', True))
            except Exception as exc:
                from ..sources.redact import public_error
                await save_in_pool(self._update_job,
                    "UPDATE jobs SET status='failed',finished_at=?,error=? WHERE id=?",
                    (now_iso(), public_error(exc), job['id']))
        self._recoverable_imports.clear()

    def close(self):
        self.store.close()
        self.jobs.close()

    async def stop(self):
        async def drain():
            await self.metadata_detection.stop()
            # An admission can register its import while this snapshot waits.
            # Keep ownership through that handoff before closing either store.
            while self.tasks:
                await asyncio.gather(*tuple(self.tasks), return_exceptions=True)
        try:
            await finish_pool_task(asyncio.create_task(drain()))
        finally:
            await save_in_pool(self.close)

    def _collections(self, source_id):
        with self.lock:
            return self.store.list_collections(source_id, DocumentAccess({source_id: {'*'}}, {source_id: {'*'}}))

    def _canonicalizer(self, source_id):
        """Use published knowledge identities while reflecting physical tables.

        SQLite reflection may omit ``main`` although SQL tools use it. Resolve
        that difference once per operation; ambiguous bare names need a schema.
        """
        if document_owner(source_id).is_container:
            return lambda table, schema=None: f'{schema}.{table}' if schema else str(table)
        source = self.catalog.get_source(source_id)
        meta = self.catalog.knowledge_state.load_meta(source_id, source['active_version']) if source.get('active_version') else None
        tables = list(meta.tables) if meta else []
        names = {f'{table.schema}.{table.name}' if table.schema else table.name for table in tables}

        def resolve(table, schema=None):
            if hasattr(table, 'name'):
                schema, table = table.schema, table.name
            table = str(table)
            qualified = f'{schema}.{table}' if schema else table
            if qualified in names:
                return qualified
            if not schema and table in names:
                return table
            if not schema:
                matches = [f'{entry.schema}.{entry.name}' if entry.schema else entry.name
                           for entry in tables if entry.name == table]
                if len(matches) > 1:
                    raise ValidationError(f'表名 {table!r} 在多个 Schema 中存在，请指定 schema.table')
                if matches:
                    return matches[0]
            if '.' in table and not schema:
                return table
            return f'{schema or "main"}.{table}'

        return resolve

    def canonical_table(self, source_id, table, schema=None):
        return self._canonicalizer(source_id)(table, schema)

    def access(self, source_id, table_policy=None, collection_policy=None):
        # Knowledge metadata does not open a source database to enforce access.
        if document_owner(source_id).is_container:
            with self.lock:
                collections = self._collections(source_id)
            allowed = policy_ids(collection_policy, {c['id'] for c in collections})
            return DocumentAccess({source_id: {'*'}}, {source_id: allowed})
        source = self.catalog.get_source(source_id)
        meta = self.catalog.knowledge_state.load_meta(source_id, source['active_version']) if source.get('active_version') else None
        tables = set()
        if meta:
            from ..runs.policy import TablePolicy
            tables = TablePolicy.parse(table_policy).resolve(meta)[0] if table_policy is not None else {
                f'{t.schema}.{t.name}' if t.schema else t.name for t in meta.tables}
        collections = self._collections(source_id)
        allowed = policy_ids(collection_policy, {c['id'] for c in collections})
        return DocumentAccess({source_id: tables}, {source_id: allowed})

    def bind(self, scope, collection_policy=None, question='', *, document_bindings=None, mode=None):
        # Document-only runs have no SQL ScopedSource objects.  Resolve their
        # opaque container bindings directly and keep the allowlist narrow even
        # when a model later supplies a collection argument.
        selected = []
        allowed: dict[str, set[str]] = {}
        for binding in document_bindings or []:
            if not isinstance(binding, dict):
                continue
            container_id = binding.get('container_id')
            if not document_owner(container_id).is_container:
                continue
            self.container_state(container_id)
            collection_ids = binding.get('collection_ids')
            entries = self._collections(container_id)
            permitted = {item['id'] for item in entries}
            if isinstance(collection_ids, list):
                permitted.intersection_update(str(item) for item in collection_ids)
            if permitted:
                selected.append(container_id)
                allowed[container_id] = permitted
        if mode == 'documents' or (not scope.sources and document_bindings):
            if not selected:
                return ScopedDocuments(self, [], DocumentAccess({}, {}), question)
            docs = ScopedDocuments(self, selected, DocumentAccess({sid: {'*'} for sid in selected}, allowed), question)
            docs.bindings = document_bindings
            return docs
        sources = scope.sources
        tables = {s.id: set(s.allowed_tables) for s in sources}
        collections = {}
        for source in sources:
            entries = self._collections(source.id)
            policy = (collection_policy or {}).get(source.id)
            collections[source.id] = policy_ids(policy, {c['id'] for c in entries})
        # Mixed runs keep SQL sources and append only the bridge-authorized
        # container collections. A model-supplied collection cannot widen this
        # allowlist because ScopedDocuments.search narrows within it.
        for container_id in selected:
            tables[container_id] = {'*'}
            collections[container_id] = allowed[container_id]
        docs = ScopedDocuments(self, [s.id for s in sources] + selected, DocumentAccess(tables, collections), question)
        docs.bindings = document_bindings or ()
        return docs

    def scoped(self, source_id, table_policy=None, collection_policy=None, *, question=''):
        return ScopedDocuments(self, [source_id], self.access(source_id, table_policy, collection_policy), question)

    def create_collection(self, source_id, name, *, kind='files', table=None, column=None,
                          embedding_model_id=None, document_prefix='', query_prefix=''):
        if document_owner(source_id).is_container:
            raise ValidationError('请使用文档容器管理接口')
        self.catalog.get_source(source_id)
        if not isinstance(document_prefix, str) or not isinstance(query_prefix, str):
            raise ValidationError('文档和查询前缀必须是字符串')
        if embedding_model_id is not None:
            if not isinstance(embedding_model_id, str):
                raise ValidationError('检索模型标识必须是字符串')
            self.models.get_embedding(embedding_model_id)
        if kind not in ('files', 'column') or not name.strip():
            raise ValidationError('集合名称不能为空，类型必须是 files 或 column')
        if kind == 'column' and (not table or not column):
            raise ValidationError('长文本集合需要表和字段')
        if kind == 'column':
            table = self.canonical_table(source_id, table)
        with self.lock:
            metadata = {'table': table, 'column': column}
            if embedding_model_id is not None:
                metadata['embedding_model_id'] = embedding_model_id
            if document_prefix:
                metadata['document_prefix'] = document_prefix
            if query_prefix:
                metadata['query_prefix'] = query_prefix
            return self.store.create_collection(source_id, name, metadata=metadata, kind=kind)

    def _embedding_model(self, source_id, collection_id=None):
        model_id = None
        if collection_id:
            with self.lock:
                model_id = self.store.get_collection(source_id, collection_id)['metadata'].get('embedding_model_id')
        model = self.models.get_embedding(model_id) if model_id else self.models.active_embedding()
        if not model:
            raise ValidationError('请先配置检索模型')
        return model

    def embedding(self, source_id, collection_id=None):
        model = self._embedding_model(source_id, collection_id)
        return self.models.embedding_client(model.id)

    @staticmethod
    def _model_embedding_profile(model, metadata, client=None):
        if getattr(model, 'fallback_enabled', False) and getattr(model, 'fallback_ids', []):
            return None  # The actual selected model is not known before a fallback request.
        base_url = getattr(model, 'base_url', None)
        if not isinstance(base_url, str):
            return None
        profile = {'version': 1, 'embedding_model_id': model.id, 'model': getattr(model, 'model', None),
                   'base_url': base_url.rstrip('/'), 'dimension': getattr(model, 'dimension', None),
                   'document_prefix': metadata.get('document_prefix', ''), 'query_prefix': metadata.get('query_prefix', ''),
                   'config_revision': getattr(model, 'updated_at', None)}
        if not valid_embedding_profile(profile):
            return None
        spec = getattr(client, 'spec', None)
        if spec is not None and (spec.model != profile['model'] or spec.base_url.rstrip('/') != profile['base_url']):
            return None
        return profile

    def embedding_profile(self, source_id, collection_id):
        """Public configuration only; no credential is read or returned."""
        with self.lock:
            metadata = self.store.get_collection(source_id, collection_id)['metadata']
        return self._model_embedding_profile(self._embedding_model(source_id, collection_id), metadata)

    def _model_embedding_config_revision(self, model, metadata):
        """Track saved configuration changes without recording an unsafe URL."""
        enabled = bool(getattr(model, 'fallback_enabled', False))
        fallbacks = []
        if enabled:
            for identity in getattr(model, 'fallback_ids', []):
                try:
                    candidate = self.models.get_embedding(identity)
                except NotFound:
                    return None
                fallbacks.append({'embedding_model_id': candidate.id, 'config_revision': getattr(candidate, 'updated_at', None)})
        revision = {'version': 1, 'embedding_model_id': model.id, 'config_revision': getattr(model, 'updated_at', None),
                    'document_prefix': metadata.get('document_prefix', ''), 'query_prefix': metadata.get('query_prefix', ''),
                    'fallback_enabled': enabled, 'fallbacks': fallbacks}
        return revision if valid_embedding_config_revision(revision) else None

    def set_legacy_embedding_profile(self, source_id, collection_id, profile, *, evidence_ref):
        """Trusted, explicit migration for one collection with original evidence.

        This is not automatic discovery of a legacy vector's provenance. A
        caller must have original import evidence and pass the matching current
        public configuration. Unknown legacy data stays ineligible for reuse.
        """
        if not isinstance(evidence_ref, str) or not evidence_ref.strip():
            raise ValidationError('旧向量配置迁移需要原始导入证据引用')
        if not same_embedding_profile(profile, self.embedding_profile(source_id, collection_id)):
            raise ValidationError('旧向量配置与当前检索模型配置不一致或缺乏可用配置')
        with self.lock:
            collection = self.store.get_collection(source_id, collection_id)
            return self.store.update_collection(source_id, collection_id, metadata={**collection['metadata'],
                'legacy_embedding_profile': dict(profile), 'legacy_embedding_profile_evidence': evidence_ref})

    def _sync(self, source_id, collection_id, documents, previous, client, *, profile=_PROFILE_UNSET, config_revision=_PROFILE_UNSET,
              on_document_error=None, preserve_document_ids=None, replace_missing=True,
              expected_generation=None):
        """Consume one document and one embedding batch at a time."""
        with self.lock:
            collection = self.store.get_collection(source_id, collection_id)
        document_prefix = collection['metadata'].get('document_prefix', '')
        if profile is _PROFILE_UNSET or config_revision is _PROFILE_UNSET:
            model = self._embedding_model(source_id, collection_id)
            if profile is _PROFILE_UNSET:
                profile = self._model_embedding_profile(model, collection['metadata'], client)
            if config_revision is _PROFILE_UNSET:
                config_revision = self._model_embedding_config_revision(model, collection['metadata'])
        canonical = self._canonicalizer(source_id)
        resolved = {}
        old = {doc['id']: doc['content_hash'] for doc in previous.values()}
        old_metadata = {doc['id']: doc.get('metadata') or {} for doc in previous.values()}
        sync_errors = set()

        def failed_sync(document, exc):
            sync_errors.add(document['document_id'])
            on_document_error(document, exc)

        def normalized():
            for document in documents:
                document.setdefault('document_id', document.get('id') or uuid.uuid4().hex)
                for field in ('owners', 'row_links'):
                    entries = []
                    for entry in document.get(field, []):
                        entry = dict(entry)
                        table = entry.get('table', entry.get('table_name'))
                        if table:
                            if table not in resolved:
                                resolved[table] = canonical(table)
                            entry['table'] = resolved[table]
                        entries.append(entry)
                    document[field] = entries
                metadata = dict(document.get('metadata', old_metadata.get(document['document_id'], {})) or {})
                metadata.update(index_revision=INDEX_REVISION, embedding_profile=profile, embedding_config_revision=config_revision)
                document['metadata'] = metadata
                changed = (old.get(document['document_id']) != document['content_hash'] or
                           not same_index_metadata(old_metadata.get(document['document_id'], {}), metadata))
                explicit = metadata.get('schema_version') == METADATA_VERSION
                backfill = (changed and not explicit) or metadata.get('schema_version') != METADATA_VERSION
                if changed:
                    if not explicit:
                        document['metadata'] = dict(document.get('metadata') or {})
                        document['metadata'].pop('schema_version', None)
                    document.setdefault('title', None)
                identity = document['document_id']
                yield document
                if backfill and identity not in sync_errors:
                    self.backfill_metadata(source_id, collection_id, document_ids=[identity])
                del document

        embed_batch = getattr(client, 'embed_batch', client.embed_many)
        batch_size = getattr(client, 'batch_size', None) or self.settings.embed_batch_size
        if getattr(client, 'batch_limit', None) is not None:
            batch_size = min(batch_size, client.batch_limit)
        stats = {'reused_chunks': 0, 'embedded_chunks': 0}
        result = self.store.sync_documents(source_id, collection_id, normalized(),
            embed_many=lambda texts: embed_batch([document_prefix + text for text in texts]),
            batch_size=batch_size, lock=self.lock,
            legacy_embedding_profile=collection['metadata'].get('legacy_embedding_profile')
                if collection['metadata'].get('legacy_embedding_profile_evidence') else None,
            reuse_stats=stats, on_document_error=failed_sync if on_document_error else None,
            preserve_document_ids=preserve_document_ids, replace_missing=replace_missing,
            expected_generation=expected_generation)
        result.update(stats)
        return result

    def backfill_metadata(self, source_id, collection_id=None, *, document_ids=None, prepared_pages=None):
        """Infer display metadata from persisted chunks, without parsing/embedding.

        Prepared Page objects retain their original normalized page provenance.
        Without those, existing chunks are the explicit fallback. Either path
        examines the first two distinct logical pages as a heuristic. No file
        parser or embedding client is invoked. Current metadata is reused unless
        prepared pages are explicitly supplied for that document.
        """
        if not document_owner(source_id).is_container:
            self.catalog.get_source(source_id)
        with self.lock:
            collections = {item['id']: item for item in self._collections(source_id)}
            if collection_id is not None and collection_id not in collections:
                raise NotFound('文档集合不存在')
            documents = list(self.store.iter_metadata_documents(source_id, collection_id, document_ids))
        updates, current = [], 0
        for document in documents:
            cached_pages = (prepared_pages or {}).get(document['id'])
            if document['metadata'].get('schema_version') == METADATA_VERSION and cached_pages is None:
                current += 1
                continue
            collection = collections[document['collection_id']]['metadata']
            is_column = collection.get('kind') == 'column'
            pages = cached_pages if cached_pages is not None else [{**chunk, 'chunk_id': chunk['id'], 'offset_basis': 'chunk_text',
                      'source_table': collection.get('table') if is_column else None,
                      'source_column': collection.get('column') if is_column else None}
                     for chunk in document['chunks']]
            metadata = infer_document_metadata(
                path=None if is_column else document['path'], pages=pages,
                source_table=collection.get('table') if is_column else None,
                text_column=collection.get('column') if is_column else None)
            title = metadata.pop('title', None)
            warning_metadata = {key: document['metadata'][key] for key in ('parse_warnings', 'warning_count', 'index_revision', 'embedding_profile', 'embedding_config_revision',
                              'display_name', 'logical_source_id', 'document_revision', 'metadata_method', 'use_model_metadata')
                                if key in document['metadata']}
            updates.append({'document_id': document['id'], 'title': title,
                            'metadata': {**metadata, **warning_metadata, 'schema_version': METADATA_VERSION}})
        with self.lock:
            updated = self.store.update_document_metadata(source_id, updates)
        return {'updated': updated, 'already_current': current, 'content_changed': 0, 'reembedded': 0}

    @contextmanager
    def source(self, source_id):
        spec = self.catalog.source_spec(source_id)
        handle = open_database(spec.kind, spec.connection, timeout_s=self.settings.sql_timeout_s,
                               source_key=source_id, isolated=True)
        try:
            yield handle, spec
        finally:
            handle.dispose()

    @staticmethod
    def _table(handle, table):
        return sa.Table(table.name, sa.MetaData(), schema=table.schema, autoload_with=handle.engine)

    def dictionary(self, source_id):
        if document_owner(source_id).is_container:
            return None
        canonical = self._canonicalizer(source_id)
        with self.source(source_id) as (handle, spec):
            schema = introspect(handle, spec, include_counts=False)
            tables = []
            for table in schema.tables:
                if not table.primary_key:
                    continue
                physical = self._table(handle, table)
                # Reflect names first, then read only key and text candidates;
                # long review bodies never enter the owner dictionary.
                columns = [c for c in table.columns if c.pk or ('char' in c.type.lower() or 'text' in c.type.lower() or 'string' in c.type.lower())]
                if not columns:
                    continue
                with handle.engine.connect() as connection:
                    rows = [dict(r) for r in connection.execute(sa.select(*(physical.c[c.name] for c in columns))).mappings()]
                tables.append({'table': canonical(table), 'columns': [{'name': c.name, 'type': c.type} for c in columns],
                               'primary_key': table.primary_key, 'rows': rows})
            dictionary = build_dictionary(tables)
        path = self.root / f'dictionary-{source_id}.json'
        path.write_text(json.dumps(dictionary, ensure_ascii=False, default=str), encoding='utf-8')
        return dictionary

    def expand_query(self, source_id, query, entities, access):
        path = self.root / f'dictionary-{source_id}.json'
        if not entities or not path.exists():
            return query
        dictionary = json.loads(path.read_text(encoding='utf-8'))
        canonical = self._canonicalizer(source_id)
        names = []
        # Profiles/entries are independent from permissions; only matching
        # authorized keys can contribute their public name-like values.
        for index, owner in enumerate(dictionary.get('owners', [])):
            if not isinstance(owner, dict):
                continue
            keys, values = owner.get('key'), owner.get('value')
            row_key = dict(zip(keys, values)) if isinstance(keys, list) else {keys: values}
            if any(e['table'] == canonical(owner.get('table')) and e['row_key'] == row_key for e in entities):
                names.extend(str(entry['matched_value']) for entry in dictionary.get('entries', [])
                             if entry['owner'] == index and entry.get('confidence') == 'high')
        return ' '.join([query, *dict.fromkeys(names)])

    def import_files(self, source_id, collection_id, paths, *, prepared_documents=None, _warning_report=None,
                     replace_missing=True, document_id=None, display_name=None, move_from=None):
        from .redetection import FAILURE_REASONS
        warning_report = _warning_report if _warning_report is not None else []
        failed_files = []
        preserved_ids = set()

        def failed(document, exc):
            if document_owner(source_id).is_container:
                if isinstance(exc, ValidationError) and exc.code != 'validation_error':
                    raise exc
                cause = exc
                while cause is not None:
                    if type(cause).__name__ in ('PDFPasswordIncorrect', 'PDFEncryptionError'):
                        raise ValidationError('该文档已加密或受密码保护，请先取消密码后再导入。',
                                              code='encrypted_document') from exc
                    cause = cause.__cause__ or cause.__context__
                text = str(exc).lower()
                if 'encrypt' in text or 'password' in text or '加密' in text:
                    raise ValidationError('该文档已加密或受密码保护，请先取消密码后再导入。',
                                          code='encrypted_document') from exc
                raise ValidationError('文档解析或索引失败') from exc
            from ..sources.redact import public_error
            failed_files.append({'path': document['path'], 'error': public_error(exc)})

        def needs_metadata_retry(metadata):
            if metadata.get('metadata_method') == 'local_only':
                return False
            if (metadata.get('metadata_method') != 'model_with_page_evidence'
                    or metadata.get('metadata_format_version') != METADATA_FORMAT_VERSION):
                return True
            reason = metadata.get('title_unknown_reason')
            if not metadata.get('metadata_detection_error') and reason not in FAILURE_REASONS:
                return False
            if reason == FAILURE_REASONS[0]:
                # Parsing identical text cannot repair a missing chat model.
                # Keep the failed marker for bounded background retries; an
                # explicit import retries once a model is configured.
                default_chat = getattr(self.models, 'default_chat', None)
                return callable(default_chat) and default_chat() is not None
            return True

        def report(document_id, path, warnings):
            warning_report.extend({'doc_id': document_id, 'path': path,
                                   'page_number': item['page_number'], 'warning': item['warning']}
                                  for item in warnings)

        with self.lock:
            collection = self.store.get_collection(source_id, collection_id)
        if collection['metadata'].get('kind') != 'files':
            raise ValidationError('这个集合来自长文本字段，请使用字段索引入口')
        use_model_metadata = bool(collection['metadata'].get('use_model_metadata', True))
        expected_generation = self.container_state(source_id)['generation'] if document_owner(source_id).is_container else None
        dictionary = self.dictionary(source_id) if prepared_documents is None and not document_owner(source_id).is_container else None
        model = self._embedding_model(source_id, collection_id)
        client = self.models.embedding_client(model.id)
        profile = self._model_embedding_profile(model, collection['metadata'], client)
        config_revision = self._model_embedding_config_revision(model, collection['metadata'])
        with tempfile.TemporaryDirectory(prefix='document-import-', dir=self.root) as scratch:
            files = []
            unreadable_archive = False
            for location in paths if prepared_documents is None else []:
                path = Path(location).resolve()
                if path.is_dir():
                    files.extend((p, p.relative_to(path).as_posix()) for p in sorted(path.rglob('*')) if p.is_file() and p.suffix.lower() in FORMATS)
                elif path.suffix.lower() == '.zip':
                    unpacked = Path(scratch) / uuid.uuid4().hex
                    unpacked.mkdir()
                    expanded_size = 0
                    archive_files = []
                    try:
                        with zipfile.ZipFile(path) as archive:
                            for item in archive.infolist():
                                target = (unpacked / item.filename).resolve()
                                if unpacked.resolve() not in target.parents or item.filename.startswith(('/', '\\')):
                                    raise ValidationError('压缩包含有非法路径')
                                if item.is_dir() or target.suffix.lower() not in FORMATS:
                                    continue
                                expanded_size += item.file_size
                                if expanded_size > self.catalog.uploads.max_bytes:
                                    raise ValidationError('解压后的文档超过上传大小限制')
                                archive_files.append((target, item))
                            for target, item in archive_files:
                                target.parent.mkdir(parents=True, exist_ok=True)
                                with archive.open(item) as source, target.open('wb') as output:
                                    import shutil
                                    shutil.copyfileobj(source, output)
                    except (zipfile.BadZipFile, RuntimeError, OSError) as exc:
                        failed({'path': path.name}, exc)
                        unreadable_archive = True
                    else:
                        files.extend((target, item.filename) for target, item in archive_files)
                elif path.is_file() and path.suffix.lower() in FORMATS:
                    files.append((path, str(path)))
                else:
                    raise ValidationError(f'不支持或不存在的文件：{path.name}')
            # Stable identities use path within a collection. Content digests
            # are product incremental-index semantics, never a delivery check.
            seen = set()
            old_access = DocumentAccess({source_id: {'*'}}, {source_id: {'*'}})
            with self.lock:
                old = {d['path']: d for d in self.store.list_documents(source_id, old_access, collection_id=collection_id)}
            if unreadable_archive:
                preserved_ids.update(doc['id'] for doc in old.values())
            def parsed_document(path, relative, base):
                document_id = base['document_id']
                pages = parse_file(path, document_id=document_id)
                parse_warnings = [{'page_number': page.page_number, 'warning': warning}
                                  for page in pages for warning in page.warnings]
                report(document_id, relative, parse_warnings)
                owners = infer_owner([{'text': p.text, 'page': p.page_number} for p in pages], dictionary) if dictionary else []
                for owner in owners:
                    owner['row_key'] = dict(zip(owner['key'], owner['value'])) if isinstance(owner['key'], list) else {owner['key']: owner['value']}
                chunks = chunk_pages(pages)
                if not chunks and not use_model_metadata:
                    if any('pdf_no_extractable_text' in str(w.get('warning', '')) for w in parse_warnings):
                        raise ValidationError('该 PDF 未包含可提取的文字（可能是扫描图片），请先 OCR 处理后再导入。',
                                              code='pdf_no_extractable_text')
                    raise ValidationError('该文档是空的，没有可索引的文字内容。', code='empty_document')
                if use_model_metadata:
                    metadata = read_file_metadata_sync(self.models, pages)
                    title = metadata.pop('title', None)
                else:
                    # Container imports are local-only. infer_document_metadata
                    # extracts headings and filename hints without a chat call.
                    metadata = infer_document_metadata(path=display_name or relative,
                        pages=[{**asdict(p), 'chunk_id': None} for p in pages])
                    # Inference ranks structural headings ahead of filename evidence.
                    title = metadata.pop('title', None) or Path(display_name or relative).stem
                    if any(item.get('source') == 'page_heading' for item in metadata.get('title_evidence', [])):
                        title = title.lstrip('# ').strip() or Path(display_name or relative).stem
                    metadata.update(metadata_method='local_only', metadata_detection_error=None,
                                    display_name=display_name or relative,
                                    use_model_metadata=False, logical_source_id=collection['metadata'].get('logical_source_id'),
                                    )
                del pages  # Chunks carry strings/JSON, never Page or PDF page objects.
                return {**base, 'owners': owners, 'chunks': ({**asdict(c), 'path': relative} for c in chunks), 'title': title,
                        'metadata': {**metadata, 'schema_version': METADATA_VERSION,
                                     'parse_warnings': parse_warnings, 'warning_count': len(parse_warnings)}}

            def documents():
                if prepared_documents is not None:
                    for document in prepared_documents:
                        report(document.get('document_id', document.get('id')), document['path'],
                               document.get('metadata', {}).get('parse_warnings', []))
                        yield document
                        del document
                    return
                for path, relative in files:
                    if relative in seen:
                        raise ValidationError(f'导入文件路径重复：{relative}')
                    seen.add(relative)
                    previous = old.get(relative)
                    if document_id:
                        previous = next((item for item in old.values() if item['id'] == document_id), None)
                    try:
                        with path.open('rb') as stream:
                            content_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
                        identity = previous['id'] if previous else (document_id or uuid.uuid4().hex)
                        base = {'document_id': identity, 'path': relative, 'content_hash': content_hash, 'mtime': path.stat().st_mtime}
                        if (not document_id and previous and previous['content_hash'] == content_hash and same_index_metadata(previous['metadata'],
                                {'index_revision': INDEX_REVISION, 'embedding_config_revision': config_revision})
                                and not needs_metadata_retry(previous['metadata'])):
                            report(identity, relative, previous.get('parse_warnings', []))
                            unchanged_metadata = dict(previous.get('metadata') or {})
                            if display_name:
                                unchanged_metadata['display_name'] = display_name
                            elif document_owner(source_id).is_container:
                                unchanged_metadata.setdefault('display_name', relative)
                            yield {**base, 'owners': previous['owners'], 'row_links': [],
                                   'metadata': unchanged_metadata}
                        else:
                            parsed = parsed_document(path, relative, base)
                            if display_name:
                                parsed.setdefault('metadata', {})['display_name'] = display_name
                            if move_from:
                                parsed['move_from'] = move_from
                            yield parsed
                    except Exception as exc:
                        failed({'path': relative}, exc)
                        if previous:
                            # Mark the failed replacement as present without
                            # publishing partial content or deleting its old version.
                            preserved_ids.add(previous['id'])
            result = self._sync(source_id, collection_id, documents(), old, client, profile=profile,
                                config_revision=config_revision, on_document_error=failed,
                                preserve_document_ids=preserved_ids, replace_missing=replace_missing,
                                expected_generation=expected_generation)
            result.update(warnings=warning_report, warning_count=len(warning_report),
                          failed_files=failed_files, failed_count=len(failed_files))
            if unreadable_archive:
                result['deletion_deferred'] = True
            with self.lock:
                self.store.update_collection(source_id, collection_id, metadata={**collection['metadata'], 'embedding_model_id': model.id,
                    'embedding_profile': profile, 'embedding_config_revision': config_revision, 'index_revision': INDEX_REVISION})
        return result

    def column_candidates(self, source_id, table_policy=None):
        from math import ceil

        access = self.access(source_id, table_policy)
        canonical = self._canonicalizer(source_id)
        candidates = []
        with self.source(source_id) as (handle, spec):
            schema = introspect(handle, spec, include_counts=False)
            for table in schema.tables:
                identity = canonical(table)
                if identity not in access.tables[source_id] or not table.primary_key:
                    continue
                physical = self._table(handle, table)
                for column in table.columns:
                    if not any(t in column.type.lower() for t in ('text', 'char', 'string')):
                        continue
                    # A bounded preview suggests columns; acceptance remains
                    # the only user action required. Indexing reads every row.
                    with handle.engine.connect() as connection:
                        values = [r[0] for r in connection.execute(sa.select(physical.c[column.name]).where(physical.c[column.name].is_not(None)).limit(200))]
                    lengths = [len(str(v)) for v in values]
                    distinct = len(set(map(str, values)))
                    median = statistics.median(lengths) if lengths else 0
                    p95 = sorted(lengths)[ceil(.95 * len(lengths)) - 1] if lengths else 0
                    if lengths and (median >= 200 or p95 >= 200) and distinct / len(values) >= .5:
                        candidates.append({'table': identity, 'column': column.name, 'primary_key': table.primary_key,
                                           'sample_count': len(values), 'median_characters': median, 'p95_characters': p95,
                                           'max_characters': max(lengths), 'length_reason': 'strong' if median >= 200 else 'longtail',
                                           'distinct_ratio': distinct / len(values),
                                           'suggestion_basis': '最多200条非空预览：中位长度≥200或最近秩P95长度≥200，去重比例≥50%；仅为产品建议启发式，需手动确认启用'})
        return {'columns': candidates}

    def import_column(self, source_id, collection_id, table=None, column=None, key_columns=None):
        with self.lock:
            collection = self.store.get_collection(source_id, collection_id)
        metadata = collection['metadata']
        table, column = table or metadata.get('table'), column or metadata.get('column')
        canonical = self._canonicalizer(source_id)
        table = canonical(table)
        if metadata.get('kind') != 'column':
            raise ValidationError('这个集合不是长文本字段')
        with self.lock:
            old = {d['path']: d for d in self.store.list_documents(source_id, DocumentAccess({source_id: {'*'}}, {}), collection_id=collection_id)}

        def documents():
            with self.source(source_id) as (handle, spec):
                schema = introspect(handle, spec, include_counts=False)
                info = next((t for t in schema.tables if canonical(t) == table), None)
                if info is None or not info.primary_key or column not in {c.name for c in info.columns}:
                    raise ValidationError('长文本字段需要有效表、字段及原生主键')
                physical = self._table(handle, info)
                with handle.engine.connect() as connection:
                    for row in connection.execution_options(stream_results=True).execute(sa.select(physical)).mappings():
                        key = {k: row[k] for k in info.primary_key}
                        text = str(row[column] or '')
                        if not text.strip():
                            continue
                        # Paths and content identity retain the product's existing semantics.
                        path = info.qualified_name + '/' + json.dumps(key, sort_keys=True, ensure_ascii=False, default=str)
                        document_id = old[path]['id'] if path in old else uuid.uuid4().hex
                        links = [{'table': table, 'row_key': key}]
                        for fk in info.foreign_keys:
                            cols, targets = fk.get('constrained_columns', []), fk.get('referred_columns', [])
                            if cols and len(cols) == len(targets) and all(row.get(c) is not None for c in cols):
                                target = canonical(fk.get('referred_table'), fk.get('referred_schema') or info.schema or (table.rpartition('.')[0] or None))
                                links.append({'table': target, 'row_key': {t: row[c] for c, t in zip(cols, targets)}})
                        page = Page(document_id, path, 1, text, 0, len(text), ())
                        chunks = chunk_pages([page])
                        del page
                        yield {'document_id': document_id, 'path': path, 'content_hash': hashlib.sha256(text.encode()).hexdigest(),
                               'mtime': None, 'chunks': (asdict(c) for c in chunks), 'row_links': links, 'owners': []}
                        del chunks, text
        model = self._embedding_model(source_id, collection_id)
        client = self.models.embedding_client(model.id)
        profile = self._model_embedding_profile(model, metadata, client)
        config_revision = self._model_embedding_config_revision(model, metadata)
        result = self._sync(source_id, collection_id, documents(), old, client, profile=profile, config_revision=config_revision)
        with self.lock:
            self.store.update_collection(source_id, collection_id, metadata={**metadata, 'table': table, 'column': column, 'embedding_model_id': model.id,
                'embedding_profile': profile, 'embedding_config_revision': config_revision, 'index_revision': INDEX_REVISION})
        return result

    def get_job(self, source_id, collection_id, job_id):
        with self.lock:
            row = self.jobs.execute('SELECT * FROM jobs WHERE id=? AND source_id=? AND collection_id=?', (job_id, source_id, collection_id)).fetchone()
        if row is None:
            raise NotFound('文档导入任务不存在')
        result = dict(row)
        result.pop('request', None)  # Durable local input paths are not an API field.
        result['result'] = json.loads(result['result']) if result['result'] else None
        return result

    def list_jobs(self, source_id, collection_id):
        with self.lock:
            ids = [r[0] for r in self.jobs.execute('SELECT id FROM jobs WHERE source_id=? AND collection_id=? ORDER BY created_at DESC', (source_id, collection_id))]
        return {'jobs': [self.get_job(source_id, collection_id, job_id) for job_id in ids]}

    def _prepare_import(self, source_id, collection_id, paths, upload_id, replace_missing=True):
        if upload_id:
            paths = [str(p) for p in self.catalog.uploads.files(upload_id, 'documents')]
        with self.lock:
            collection = self.store.get_collection(source_id, collection_id)
            if collection['metadata'].get('kind') == 'files' and not paths:
                raise ValidationError('请提供文档文件、目录或上传件')
            running = self.jobs.execute("SELECT 1 FROM jobs WHERE source_id=? AND collection_id=? AND status IN ('queued','running')", (source_id, collection_id)).fetchone()
            if running:
                raise Conflict('这个集合已有导入任务')
            job_id = uuid.uuid4().hex
            self.jobs.execute("INSERT INTO jobs(id,source_id,collection_id,status,created_at,request) VALUES(?,?,?,'queued',?,?)",
                              (job_id, source_id, collection_id, now_iso(),
                               json.dumps({'paths': list(paths or []), 'replace_missing': replace_missing}, ensure_ascii=False)))
            self.jobs.commit()
            queued = self.get_job(source_id, collection_id, job_id)
        return collection, paths, job_id, queued

    async def start_import(self, source_id, collection_id, paths=None, upload_id=None, upload_ids=None,
                           replace_missing=True):
        if upload_ids is not None:
            if upload_id or paths or not upload_ids or len(set(upload_ids)) != len(upload_ids):
                raise ValidationError('请只提供一组不重复的文档上传件')
            def uploaded_paths():
                uploads = self.catalog.uploads
                for identity in upload_ids:
                    uploads.staging(identity)  # Validate the upload identity before resolving files.
                return [str(path) for identity in upload_ids for path in uploads.files(identity, 'documents')]
            paths = await save_in_pool(uploaded_paths)
        # Own the short admission task before its first worker await. The
        # request may be canceled, but stop must still see its eventual job.
        admission = asyncio.create_task(self._admit_import(source_id, collection_id, paths, upload_id, replace_missing))
        self.tasks.add(admission)
        admission.add_done_callback(self.tasks.discard)
        return await finish_pool_task(admission)

    async def _admit_import(self, source_id, collection_id, paths, upload_id, replace_missing=True):
        collection, paths, job_id, queued = await save_in_pool(self._prepare_import, source_id, collection_id, paths, upload_id, replace_missing)
        self._launch_import(collection, paths, job_id, replace_missing=replace_missing)
        return queued

    def _update_job(self, statement, parameters):
        with self.lock:
            self.jobs.execute(statement, parameters)
            self.jobs.commit()

    def _launch_import(self, collection, paths, job_id, *, replace_missing=True):
        source_id, collection_id = collection['source_id'], collection['id']
        async def execute():
            warning_report = []
            await save_in_pool(self._update_job, "UPDATE jobs SET status='running' WHERE id=?", (job_id,))
            try:
                if collection['metadata'].get('kind') == 'column':
                    importing = submit_in_pool('builds', self.import_column, source_id, collection_id)
                else:
                    importing = submit_in_pool('builds', partial(self.import_files, source_id, collection_id,
                                                                paths or [], _warning_report=warning_report,
                                                                replace_missing=replace_missing))
                result = await finish_pool_task(importing)
                status, error = 'done', None
            except Exception as exc:
                from ..sources.redact import public_error
                status, error, result = 'failed', public_error(exc), None
                if warning_report:
                    result = {'warnings': warning_report, 'warning_count': len(warning_report)}
            await save_in_pool(self._update_job, 'UPDATE jobs SET status=?,finished_at=?,result=?,error=? WHERE id=?',
                               (status, now_iso(), json.dumps(result, ensure_ascii=False), error, job_id))
        task = asyncio.create_task(execute())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
