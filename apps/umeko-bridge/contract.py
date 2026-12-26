"""Versioned public status and per-call cancellation state."""
import os
from pathlib import Path
import re
import sqlite3
import threading
from contextlib import closing
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from mcp.types import CallToolResult, TextContent

import rubik

VERSION = '0.5.0'
PROTOCOL_VERSION = 5
CAPABILITIES = ['scopes_v3', 'schema_v1', 'lazy_stdio', 'history_v1', 'documents_v1',
                'document_only_runs_v1', 'knowledge_v1', 'history_v2',
                'multisource_ask_v1', 'knowledge_preview_v1',
                'run_events_v1', 'run_snapshot_v1', 'frame_preview_v1',
                'clarification_choice_v1', 'answer_updates_v1', 'sqlite_snapshot_v1',
                'knowledge_synonyms_v1', 'knowledge_examples_v1',
                'diagnosis_summary_v1', 'number_provenance_v1']
DOCUMENT_FORMATS = ['docx', 'md', 'txt', 'pdf', 'html', 'htm', 'eml']


class Record(BaseModel):
    model_config=ConfigDict(extra='forbid')


class FileInfo(Record):
    file: str
    source_id: str | None
    state: Literal['received','reading','learning','resuming','rebuilding','ready','paused','failed']
    progress: int | None = Field(ge=0,le=100)
    error_code: Literal['file_error','build_error','chat_model_required'] | None
    scope: Literal['session','project','global'] | None = None
    scope_id: str | None = None
    starters: list[str] = Field(max_length=5)


class Versions(Record):
    engine: str | None
    bridge: str
    schema_version: int | None = Field(alias='schema')
    embed_model: str


class Status(Record):
    file: FileInfo | None
    error_code: Literal['source_not_found','ambiguous_source'] | None
    candidates: list[dict] | None = None
    versions: Versions


def versions(root,bridge=None):
    db=Path(root)/'data'/'engine.db'
    applied=None
    if db.exists():
        try:
            with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=.3)) as conn:
                keys=conn.execute("SELECT key FROM settings WHERE key LIKE 'migration:%'")
                applied=max((int(m[1]) for key, in keys if (m:=re.match(r'migration:(\d+)',key))),default=None)
        except sqlite3.Error:
            pass
    return dict(engine=getattr(bridge,'engine_version',None),bridge=VERSION,schema=applied,
                embed_model=os.environ.get('RUBIK_EMBED_MODEL','bge-small-zh-v1.5'))


def result(text,data=None):
    return CallToolResult(content=[TextContent(type='text',text=text)],structured_content=data,
                          is_error=text==rubik.START_ERROR)


def status(b,source=None,scope=None):
    b.started.wait()
    if b.failed:
        return result(rubik.START_ERROR)
    data=dict(file=None,error_code=None,versions=versions(b.root,b))
    with b.mutex:
        ambiguity = None
        try:
            resolver = getattr(b, '_resolve_row', None)
            if resolver is not None:
                row, ambiguity = resolver(source, scope=scope)
                if row is None:
                    if ambiguity:
                        data.update(ambiguity)
                        data['error_code'] = 'ambiguous_source'
                    elif source is None:
                        return result(rubik.EMPTY,data)
                    else:
                        data['error_code']='source_not_found'
                    return result(rubik.SOURCE_ERROR,data)
            else:
                row=b.select(source)
        except ValueError:
            if source is None:
                return result(rubik.EMPTY,data)
            data['error_code']='source_not_found'
            return result(rubik.SOURCE_ERROR,data)
        error=None
        pct=row.get('progress_pct')
        if row.get('error'):
            state='failed'
            error='file_error' if row['error']==rubik.FILE_ERROR else 'build_error'
            pct=None
        elif row.get('paused') or row.get('state') == 'paused':
            state='paused'
            error='chat_model_required' if row.get('error_code') == 'chat_model_required' else None
            pct=row.get('progress_pct')
        elif row.get('converting'):
            state='reading' if row.get('reading') else 'received'
        elif b.state.get('rebuild') and not b.available.is_set():
            state='rebuilding'
            pct=b.state['rebuild']['pct']
        elif row.get('ready'):
            state='ready'
        else:
            state='resuming' if row.get('resumed') else 'learning'
        data['file']=dict(file=row['name'],source_id=row.get('source_id') or row.get('engine_id'),state=state,
                          progress=pct,error_code=error,starters=row.get('suggested_questions',[]),
                          scope=row.get('scope'),scope_id=row.get('scope_id'))
        return result(b.line(row),data)


class Call:
    def __init__(self):
        self.lock=threading.Lock()
        self.cancelled=False
        self.run=self.export=None
        self.sent=set()

    def update(self,bridge,*,run=None,export=None,cancel=False):
        with self.lock:
            self.cancelled |= cancel
            self.run=run or self.run
            self.export=export or self.export
            if not self.cancelled:
                return
            # The engine can already be exporting a frame before run.done.
            exports=[self.export] if self.export else []
            if self.run and not exports:
                db=bridge.root/'data'/'engine.db'
                try:
                    with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=.15)) as conn:
                        exports=[self.run+'/exports/'+eid for eid, in conn.execute(
                            "SELECT export_id FROM result_exports WHERE run_id=? AND status IN ('queued','running')",
                            (self.run.rsplit('/',1)[1],))]
                except sqlite3.Error:
                    pass
            urls=[u for u in (*exports,self.run) if u and u not in self.sent]
            self.sent.update(urls)
        for url in urls:
            try:
                bridge.api(url+'/cancel',{})
            except Exception:
                # Completion can win the race with Stop.
                pass
        if not cancel:
            raise InterruptedError
