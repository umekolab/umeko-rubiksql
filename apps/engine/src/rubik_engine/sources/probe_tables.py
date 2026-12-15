"""Two-minute, flow-bound reuse of successful table/view name enumeration only.

Actual builds never create a lease. Secrets are only used to compute an identity
digest; entries retain names, that digest and the opaque web flow identity.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

TTL_S = 120.0
MAX_ENTRIES = 32
MAX_BYTES = 4 * 1024 * 1024
_METHODS = {"get_table_names", "get_view_names"}


def connection_fingerprint(spec, source_id=None):
    raw = json.dumps([source_id, spec.kind, spec.connection], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass
class _Entry:
    context: str
    fingerprint: str
    expires: float
    names: dict
    size: int


class Enumeration:
    def __init__(self, context, fingerprint, *, token=None, expires=None, names=None):
        self.context, self.fingerprint = context, fingerprint
        self.token, self.expires = token, expires
        self.names = dict(names or {})
        self.reused, self.fetched = 0, 0
        self._lock = threading.Lock()

    def wrap(self, inspector):
        owner = self

        class Names:
            def __getattr__(self, name):
                method = getattr(inspector, name)
                if name not in _METHODS:
                    return method

                def call(*args, **kwargs):
                    key = name, json.dumps([args, kwargs], sort_keys=True)
                    with owner._lock:
                        if key in owner.names:
                            owner.reused += 1
                            return list(owner.names[key])
                        owner.fetched += 1
                    result = method(*args, **kwargs)
                    with owner._lock:
                        owner.names[key] = tuple(result)
                    return list(owner.names[key])

                return call

        return Names()

    def stats(self):
        return {"reused": self.reused, "fetched": self.fetched}


class ProbeTables:
    def __init__(self, *, clock=time.monotonic):
        self.clock = clock
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._lock = threading.Lock()

    def begin(self, context, spec, receipt=None, *, source_id=None):
        if not context:
            return None
        fingerprint = connection_fingerprint(spec, source_id)
        with self._lock:
            for token, entry in list(self._entries.items()):
                if entry.expires <= self.clock():
                    del self._entries[token]
            entry = self._entries.get(receipt) if receipt else None
            if entry and entry.context == context and entry.fingerprint == fingerprint:
                self._entries.move_to_end(receipt)
                return Enumeration(context, fingerprint, token=receipt, expires=entry.expires, names=entry.names)
        return Enumeration(context, fingerprint)

    def finish(self, enumeration, *, success):
        if enumeration is None:
            return {}
        out = {"table_enumeration": enumeration.stats()}
        size = sum(len(key[1].encode()) + sum(len(str(name).encode()) + 64 for name in names)
                   for key, names in enumeration.names.items()) + 256
        with self._lock:
            if not success:
                if enumeration.token:
                    self._entries.pop(enumeration.token, None)
                return out
            expires = enumeration.expires if enumeration.expires is not None else self.clock() + TTL_S
            if expires <= self.clock() or size > MAX_BYTES:
                return out
            token = enumeration.token or secrets.token_urlsafe(32)
            self._entries[token] = _Entry(enumeration.context, enumeration.fingerprint, expires, dict(enumeration.names), size)
            self._entries.move_to_end(token)
            while len(self._entries) > MAX_ENTRIES or sum(entry.size for entry in self._entries.values()) > MAX_BYTES:
                self._entries.popitem(last=False)
            out["probe_receipt"] = token
        return out
