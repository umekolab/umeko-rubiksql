"""Read-only on-site Elasticsearch self-check CLI implementation.

Runs the product's real data-side code paths against the target cluster:
  1. Environment & per-node connectivity;
  2. Connection test (exact ``catalog.service.probe_spec`` flow);
  3. REST interface status & latency table;
  4. Per-index field discovery (exact ``mapping.read_table``), scale, mapping structure & bounded stats;
  5. Data-side knowledge base build in an isolated temporary workspace (``knowledge.builder.Builder``);
  6. 12 query shapes through real execution paths (``dbapi``, ``count_documents_by_date``, ``ExportService``, ``probe_value``);
  7. Run telemetry (retries, 429/503, circuit breakers, partial shards, timeouts, backoff, heap).

Strictly read-only (no writes, no settings changes, no ``_cancel``; only ``DELETE /_search/scroll``
for scroll contexts opened by this run). Always finishes and atomically rewrites a single
sanitized UTF-8 output file (<= 5 MB) after every step and every index.
"""

from __future__ import annotations

import asyncio
import csv
from dataclasses import dataclass, field
import datetime as dt
import email.utils
import inspect
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping
from urllib.parse import parse_qs, quote, urlencode, urlparse, urlunparse

from contextlib import nullcontext

try:
    from rubiksql_hb.database_concurrency import DatabaseConcurrency
except ImportError:  # pragma: no cover - old-commit replay compatibility
    DatabaseConcurrency = None  # type: ignore[assignment]


def _make_single_concurrency() -> Any:
    """Create a 1-slot concurrency limiter compatible across historical DatabaseConcurrency signatures."""
    if DatabaseConcurrency is None:
        return None
    try:
        return DatabaseConcurrency(1, adaptive=False, kind="elasticsearch", manual_cap=1)
    except TypeError:
        try:
            return DatabaseConcurrency(1, adaptive=False, kind="elasticsearch")
        except TypeError:
            return DatabaseConcurrency(1)
from rubiksql_hb.identifiers import RelationIdentifier

from ....build_version import get_build_version
from ....sources import SourceSpec, SourceSpecError, kinds, open_database
from ....sources.allowlist import expand_rules, parse_rules
from ....sources.redact import redact
from ..config import secret_values
from ..net.errors import AuthRejected, AuthRequired, ConnectError
from ..net.steps import StepFailure
from ..net.tls import TlsOptions
try:
    from .auth import authenticated_request
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def authenticated_request(  # type: ignore[misc]
        runtime: Any, session: Any, host: str, method: str, url: str, *,
        node: Any = None, headers: Mapping[str, str] | None = None,
        data: bytes | None = None, timeout: Any = None, allow_redirects: bool = False,
    ) -> Any:
        auth = runtime.requests_auth(host) if hasattr(runtime, "requests_auth") else None
        return session.request(
            method, url, headers=headers, data=data, timeout=timeout,
            allow_redirects=allow_redirects, auth=auth,
        )
from .client import EsHttpClient, EsTimeout, Op
try:
    from .client import _failed_shards
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def _failed_shards(body: Any) -> int | None:  # type: ignore[misc]
        if not isinstance(body, Mapping):
            return None
        shards = body.get("_shards")
        if not isinstance(shards, Mapping):
            return None
        failed = shards.get("failed")
        total = shards.get("total")
        successful = shards.get("successful")
        skipped = shards.get("skipped", 0)
        if isinstance(failed, int) and failed > 0:
            return failed
        if isinstance(total, int) and isinstance(successful, int) and total > 0:
            sk = skipped if isinstance(skipped, int) else 0
            if successful + sk < total:
                return max(1, total - successful - sk)
        return 0
try:
    from .client import es_progress
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def es_progress(*_args: Any, **_kwargs: Any):  # type: ignore[misc]
        return nullcontext()
try:
    from .client import selfcheck_transport_guard
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def selfcheck_transport_guard(_guard: Any):  # type: ignore[misc]
        return nullcontext()
try:
    from .date_counts import count_documents_by_date
except ImportError:  # pragma: no cover - old-commit replay compatibility
    count_documents_by_date = None  # type: ignore[assignment]
try:
    from .doctor import _failure
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def _failure(exc: BaseException) -> str:  # type: ignore[misc]
        return getattr(exc, "diagnostic", None) or f"{type(exc).__name__}，检查未完成（不输出原始异常正文）"
try:
    from .doctor import _desensitized_error
except ImportError:  # pragma: no cover - old-commit replay compatibility
    _desensitized_error = _failure  # type: ignore[assignment]
try:
    from .doctor import _result_stat
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def _result_stat(body: Mapping[str, Any], section: str, key: str) -> int | None:  # type: ignore[misc]
        val = ((((body.get("_all") or {}).get("primaries") or {}).get(section) or {}).get(key))
        return val if isinstance(val, int) else None
try:
    from .doctor import _setting_value
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def _setting_value(body: Mapping[str, Any], section: str) -> Any:  # type: ignore[misc]
        sec = body.get(section)
        if not isinstance(sec, Mapping):
            return None
        if "index.max_result_window" in sec:
            return sec["index.max_result_window"]
        idx = sec.get("index")
        return idx.get("max_result_window") if isinstance(idx, Mapping) else None
try:
    from .doctor import _frozen_flag
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def _frozen_flag(body: Mapping[str, Any]) -> bool:  # type: ignore[misc]
        return str((body.get("settings") or {}).get("index.frozen", "")).lower() == "true"
from .errors import EsError, auth_schemes, classify, parse_error
try:
    from .errors import is_deterministic_sql_error
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def is_deterministic_sql_error(err: Any) -> bool:  # type: ignore[misc]
        txt = f"{getattr(err, 'type', '')} {getattr(err, 'root_cause_type', '')}".lower()
        return any(k in txt for k in ("expressionevaluationexception", "semanticcheckexception", "syntaxanalysisexception", "semanticanalysisexception"))
try:
    from .errors import is_sql_duplicate_field_error
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def is_sql_duplicate_field_error(_err: Any) -> bool:  # type: ignore[misc]
        return False
try:
    from .errors import is_memory_protection
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def is_memory_protection(err: Any) -> bool:  # type: ignore[misc]
        txt = f"{getattr(err, 'type', '')} {getattr(err, 'reason', '')}".lower()
        return "circuit_breaking_exception" in txt or "memory circuit" in txt
try:
    from .errors import is_rejected_work
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def is_rejected_work(err: Any) -> bool:  # type: ignore[misc]
        st = getattr(err, "status", None)
        txt = f"{getattr(err, 'type', '')} {getattr(err, 'reason', '')}".lower()
        return st in (429, 503) or "rejected_execution" in txt
from .mapping import (
    _merge_mappings,
    list_relations,
    read_table,
)
try:
    from .mapping import read_document_count
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def read_document_count(client: Any, name: str, *, flavor: str) -> int | None:  # type: ignore[misc]
        body = client.call(Op.COUNT, index=name).body or {}
        if (_failed_shards(body) or 0) == 0 and isinstance(body.get("count"), int):
            return int(body["count"])
        return None
try:
    from .mapping import _mapping_flags
except ImportError:  # pragma: no cover - old-commit replay compatibility
    def _mapping_flags(_body: Mapping[str, Any]) -> dict[str, Any]:  # type: ignore[misc]
        return {}
from .runtime import EsRuntime

__all__ = [
    "DEFAULT_AUTO_INDEX_CAP",
    "DEFAULT_MAX_EXPORT_ROWS",
    "DEFAULT_STEP_TIMEOUT_S",
    "DEFAULT_TOTAL_TIMEOUT_S",
    "MAX_OUTPUT_BYTES",
    "SelfCheckOptions",
    "SelfCheckSanitizer",
    "run_selfcheck",
]

DEFAULT_AUTO_INDEX_CAP = 20
DEFAULT_STEP_TIMEOUT_S = 300.0
DEFAULT_TOTAL_TIMEOUT_S = 3000.0
DEFAULT_MAX_EXPORT_ROWS = 200_000
DEFAULT_QUERY_INDEX_CAP = 5
MAX_OUTPUT_BYTES = 5 * 1024 * 1024

JSON_BEGIN_MARKER = "----- BEGIN SELFCHECK JSON -----"
JSON_END_MARKER = "----- END SELFCHECK JSON -----"

_STATUS_LABEL = {
    "ok": "通过",
    "warn": "警告",
    "failed": "失败",
    "skipped": "未运行",
}

_READ_ONLY_POST_SUFFIXES = (
    "/_search",
    "/_msearch",
    "/_count",
    "/_search/scroll",
    "/_sql",
    "/_sql/_explain",
    "/_sql/close",
    "/_xpack/sql",
    "/_xpack/sql/_explain",
    "/_xpack/sql/close",
    "/_xpack/sql/translate",
    "/_opendistro/_sql",
    "/_opendistro/_sql/_explain",
    "/_opendistro/_sql/close",
    "/_plugins/_sql",
    "/_plugins/_sql/_explain",
    "/_plugins/_sql/close",
    "/_nlpcn/sql",
    "/_nlpcn/sql/explain",
    "/_security/user/_has_privileges",
    "/_xpack/security/user/_has_privileges",
    "/_field_caps",
)

_HEAVY_SUFFIXES = (
    "/_search",
    "/_msearch",
    "/_sql",
    "/_xpack/sql",
    "/_opendistro/_sql",
    "/_plugins/_sql",
    "/_nlpcn/sql",
    "/_search/scroll",
)

_ENDPOINT_ORDER: tuple[tuple[str, str], ...] = (
    ("GET", "/"),
    ("GET", "/_cluster/health"),
    ("GET", "/_cluster/settings"),
    ("GET", "/_cat/plugins"),
    ("GET", "/_nodes/stats"),
    ("GET", "/_xpack"),
    ("GET", "/elasticsearch/serverrealm"),
    ("GET", "/_resolve/index/{index}"),
    ("GET", "/{index}/_alias"),
    ("GET", "/{index}/_mapping"),
    ("GET", "/{index}/_field_caps"),
    ("GET", "/{index}/_settings"),
    ("GET", "/{index}/_stats"),
    ("GET", "/{index}/_count"),
    ("POST", "/{index}/_search"),
    ("POST", "/{index}/_msearch"),
    ("POST", "/_search/scroll"),
    ("DELETE", "/_search/scroll"),
    ("GET", "/_tasks"),
    ("POST", "/_sql"),
    ("POST", "/_sql/close"),
    ("POST", "/_opendistro/_sql"),
    ("POST", "/_opendistro/_sql/_explain"),
    ("POST", "/_opendistro/_sql/close"),
    ("POST", "/_plugins/_sql"),
    ("POST", "/_plugins/_sql/close"),
    ("POST", "/_nlpcn/sql"),
    ("POST", "/_nlpcn/sql/explain"),
    ("POST", "/_sql/_explain"),
)

_AUTH_HEADER_RE = re.compile(
    r"(?i)(authorization\s*[:=]\s*|bearer\s+|basic\s+|apikey\s+|negotiate\s+|cookie\s*[:=]\s*|set-cookie\s*[:=]\s*)([^\s,;\"'<>]{4,})"
)
_KEYTAB_B64_RE = re.compile(r"\bBQI[A-Za-z0-9+/=]{24,}\b")
_IPV4_RE = re.compile(
    r"(?<![0-9A-Za-z._-])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![0-9A-Za-z._-])"
)
_IPV6_RE = re.compile(
    r"(?<![0-9A-Fa-f:])(?:"
    r"(?:[0-9A-Fa-f]{1,4}:){3,7}[0-9A-Fa-f]{1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,7}:(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4})*)?"
    r"|::(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4})*)"
    r")(?![0-9A-Fa-f:])"
)


@dataclass(slots=True)
class SelfCheckOptions:
    output_path: Path | None = None
    step_timeout_s: float = DEFAULT_STEP_TIMEOUT_S
    total_timeout_s: float = DEFAULT_TOTAL_TIMEOUT_S
    hide_names: bool = False
    max_export_rows: int = DEFAULT_MAX_EXPORT_ROWS
    auto_index_cap: int = DEFAULT_AUTO_INDEX_CAP
    query_index_cap: int = DEFAULT_QUERY_INDEX_CAP
    extra_secret_markers: tuple[str, ...] = ()
    source_id: str | None = None
    tables_explicit: bool = False
    progress_cb: Callable[[str], None] | None = None


class SelfCheckSanitizer:
    """Scrub secrets, credential paths, and sampled document values; optionally anonymize names."""

    def __init__(self, *, hide_names: bool = False) -> None:
        self.hide_names = hide_names
        self._lock = threading.Lock()
        self._secrets: set[str] = set()
        self._doc_values: set[str] = set()
        self._host_map: dict[str, str] = {}
        self._ip_map: dict[str, str] = {}
        self._user_map: dict[str, str] = {}
        self._cluster_map: dict[str, str] = {}
        self._index_map: dict[str, str] = {}
        self._field_map: dict[str, str] = {}

    def add_secret(self, value: str | None) -> None:
        if not value or not isinstance(value, str):
            return
        text = value.strip()
        if len(text) < 3:
            return
        with self._lock:
            self._secrets.add(text)
            encoded = quote(text, safe="")
            if encoded != text and len(encoded) >= 3:
                self._secrets.add(encoded)

    def add_path_markers(self, path_str: str | None) -> None:
        if not path_str or not isinstance(path_str, str):
            return
        p = path_str.strip()
        if not p:
            return
        self.add_secret(p)
        try:
            po = Path(p)
            if po.name and len(po.name) >= 3:
                self.add_secret(po.name)
            if po.stem and len(po.stem) >= 4:
                self.add_secret(po.stem)
            for part in po.parts:
                if len(part) >= 5 and part.lower() not in {"users", "tmp", "var", "etc", "app", "data", "home", "mnt", "opt"}:
                    self.add_secret(part)
        except Exception:
            pass

    _RESERVED_DOC_SKIP = frozenset({
        "ok", "warn", "failed", "skipped", "true", "false", "none", "null", "error",
        "pass", "passed", "basic", "kerberos", "opendistro", "opensearch", "xpack", "nlpcn",
    })
    _PROTECTED_METADATA_KEYS = frozenset({
        "status", "step", "name", "method", "type", "error_type", "sql_flavor",
        "auth_method", "columns_source", "export_status", "stage", "endpoint",
        "node", "index", "started_at", "updated_at", "product_version", "git_commit",
        "min_date", "max_date", "date_format", "analyzer", "search_analyzer", "category",
    })

    def add_doc_value(self, value: Any) -> None:
        if value is None or isinstance(value, (bool, int, float)):
            return
        text = str(value).strip()
        if len(text) < 4 or text.lower() in self._RESERVED_DOC_SKIP:
            return
        with self._lock:
            self._doc_values.add(text)
            if len(text) > 5:
                for token in re.split(r"[\s,;|/\\]+", text):
                    if len(token) >= 4 and token.lower() not in self._RESERVED_DOC_SKIP:
                        self._doc_values.add(token)

    def register_ip(self, ip: str) -> str:
        text = (ip or "").strip().strip("[]")
        if not text:
            return ip
        with self._lock:
            if not self.hide_names:
                return text
            if text not in self._ip_map:
                self._ip_map[text] = f"IP_{len(self._ip_map) + 1:03d}"
            return self._ip_map[text]

    def register_user(self, user: str) -> str:
        text = (user or "").strip()
        if not text:
            return user
        with self._lock:
            if not self.hide_names:
                return text
            if text not in self._user_map:
                self._user_map[text] = f"USER_{len(self._user_map) + 1:03d}"
            return self._user_map[text]

    def register_cluster(self, cluster: str) -> str:
        text = (cluster or "").strip()
        if not text:
            return cluster
        with self._lock:
            if not self.hide_names:
                return text
            if text not in self._cluster_map:
                self._cluster_map[text] = f"CLUSTER_{len(self._cluster_map) + 1:03d}"
            return self._cluster_map[text]

    def register_host(self, host: str) -> str:
        text = (host or "").strip()
        if not text:
            return host
        try:
            ipaddress.ip_address(text.strip("[]"))
            return self.register_ip(text)
        except ValueError:
            pass
        with self._lock:
            if not self.hide_names:
                return text
            if text not in self._host_map:
                self._host_map[text] = f"HOST_{len(self._host_map) + 1:03d}"
            return self._host_map[text]

    def register_index(self, index_name: str) -> str:
        with self._lock:
            if not self.hide_names:
                return index_name
            if index_name not in self._index_map:
                self._index_map[index_name] = f"IDX_{len(self._index_map) + 1:03d}"
            return self._index_map[index_name]

    def register_field(self, field_name: str) -> str:
        with self._lock:
            if not self.hide_names:
                return field_name
            if field_name not in self._field_map:
                self._field_map[field_name] = f"FLD_{len(self._field_map) + 1:03d}"
            return self._field_map[field_name]

    def _scrub_ips(self, text: str) -> str:
        def _rep_v4(m: re.Match[str]) -> str:
            cand = m.group(0)
            try:
                ipaddress.IPv4Address(cand)
            except ValueError:
                return cand
            return self.register_ip(cand)

        def _rep_v6(m: re.Match[str]) -> str:
            cand = m.group(0)
            try:
                ipaddress.IPv6Address(cand)
            except ValueError:
                return cand
            return self.register_ip(cand)

        out = _IPV4_RE.sub(_rep_v4, text)
        out = _IPV6_RE.sub(_rep_v6, out)
        return out

    def scrub_text(self, text: str, *, hide_names_in_prose: bool = False, scrub_doc_values: bool = True) -> str:
        if not text:
            return text
        out = _AUTH_HEADER_RE.sub(r"\1<已脱敏>", text)
        out = _KEYTAB_B64_RE.sub("<已脱敏凭据>", out)
        with self._lock:
            secrets_sorted = sorted(self._secrets, key=len, reverse=True)
            doc_vals_sorted = sorted(self._doc_values, key=len, reverse=True) if scrub_doc_values else []
            name_pairs = []
            if self.hide_names and hide_names_in_prose:
                name_pairs = sorted(
                    [
                        *self._cluster_map.items(),
                        *self._user_map.items(),
                        *self._host_map.items(),
                        *self._ip_map.items(),
                        *self._index_map.items(),
                        *self._field_map.items(),
                    ],
                    key=lambda kv: len(kv[0]),
                    reverse=True,
                )
        for secret in secrets_sorted:
            if secret in out:
                out = out.replace(secret, "<已脱敏>")
        for dv in doc_vals_sorted:
            if dv in out:
                out = out.replace(dv, "<已脱敏文档值>")
        for raw_name, code in name_pairs:
            if raw_name in out:
                out = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(raw_name) + r"(?![A-Za-z0-9_])", code, out)
        if self.hide_names and hide_names_in_prose:
            out = self._scrub_ips(out)
        return out

    def _map_props_tree(self, props: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in props.items():
            full = f"{prefix}.{k}" if prefix else k
            mapped_k = self.register_field(full)
            if isinstance(v, Mapping):
                nv = dict(v)
                if isinstance(nv.get("properties"), Mapping):
                    nv["properties"] = self._map_props_tree(nv["properties"], full)
                if isinstance(nv.get("path"), str):
                    nv["path"] = self.register_field(nv["path"])
                out[mapped_k] = nv
            else:
                out[mapped_k] = v
        return out

    def anonymize_report(self, report: dict[str, Any]) -> dict[str, Any]:
        """Return a deep-copied report with secrets scrubbed and (if hide_names) identifiers coded cleanly."""
        data = json.loads(json.dumps(report, ensure_ascii=False))
        if self.hide_names:
            for idx in data.get("indices") or []:
                if isinstance(idx.get("name"), str):
                    idx["name"] = self.register_index(idx["name"])
                if isinstance(idx.get("aliases"), list):
                    idx["aliases"] = [self.register_index(a) for a in idx["aliases"]]
                if isinstance(idx.get("raw_properties"), Mapping):
                    idx["raw_properties"] = self._map_props_tree(idx["raw_properties"])
                if isinstance(idx.get("analyzed_text_fields"), Mapping):
                    idx["analyzed_text_fields"] = {
                        self.register_field(k): v for k, v in idx["analyzed_text_fields"].items()
                    }
                if isinstance(idx.get("field_stats"), Mapping):
                    new_fs: dict[str, Any] = {}
                    for fn, fs in idx["field_stats"].items():
                        fs_c = dict(fs) if isinstance(fs, Mapping) else fs
                        if isinstance(fs_c, dict):
                            for ref_k in ("nested_path", "keyword_child", "alias_target"):
                                if isinstance(fs_c.get(ref_k), str):
                                    fs_c[ref_k] = self.register_field(fs_c[ref_k])
                        new_fs[self.register_field(fn)] = fs_c
                    idx["field_stats"] = new_fs
            ct = data.get("connection_test")
            if isinstance(ct, dict):
                srv = ct.get("server")
                if isinstance(srv, dict) and isinstance(srv.get("cluster_name"), str) and srv["cluster_name"]:
                    srv["cluster_name"] = self.register_cluster(srv["cluster_name"])
                if isinstance(ct.get("es_indices"), list):
                    for ei in ct["es_indices"]:
                        if isinstance(ei, dict) and isinstance(ei.get("name"), str):
                            ei["name"] = self.register_index(ei["name"])
            q = data.get("queries")
            if isinstance(q, dict) and isinstance(q.get("by_index"), list):
                for iq in q["by_index"]:
                    if isinstance(iq, dict):
                        if isinstance(iq.get("index"), str):
                            iq["index"] = self.register_index(iq["index"])
                        if isinstance(iq.get("skipped_udf_fields"), list):
                            iq["skipped_udf_fields"] = [
                                self.register_field(fn) for fn in iq["skipped_udf_fields"] if isinstance(fn, str)
                            ]

        def walk_scrub(obj: Any, parent_key: str = "") -> Any:
            if isinstance(obj, str):
                scrub_dv = parent_key not in self._PROTECTED_METADATA_KEYS
                return self.scrub_text(obj, hide_names_in_prose=self.hide_names, scrub_doc_values=scrub_dv)
            if isinstance(obj, list):
                return [walk_scrub(v, parent_key) for v in obj]
            if isinstance(obj, dict):
                return {str(k): walk_scrub(v, str(k)) for k, v in obj.items()}
            return obj

        return walk_scrub(data)

    def scrub_obj(self, obj: Any) -> Any:
        if isinstance(obj, dict) and "schema_version" in obj:
            return self.anonymize_report(obj)
        if isinstance(obj, str):
            return self.scrub_text(obj, hide_names_in_prose=self.hide_names)
        if isinstance(obj, list):
            return [self.scrub_obj(v) for v in obj]
        if isinstance(obj, tuple):
            return [self.scrub_obj(v) for v in obj]
        if isinstance(obj, dict):
            return {str(k): self.scrub_obj(v) for k, v in obj.items()}
        return obj


def _normalize_endpoint(method: str, path: str) -> tuple[str, str]:
    clean = path.partition("?")[0]
    if clean in ("/", "/_cluster/health", "/_cluster/settings", "/_cat/plugins", "/_xpack",
                 "/elasticsearch/serverrealm", "/_tasks", "/_search/scroll",
                 "/_sql", "/_sql/close", "/_sql/_explain",
                 "/_xpack/sql", "/_xpack/sql/close", "/_xpack/sql/_explain", "/_xpack/sql/translate",
                 "/_opendistro/_sql", "/_opendistro/_sql/close", "/_opendistro/_sql/_explain",
                 "/_plugins/_sql", "/_plugins/_sql/close", "/_plugins/_sql/_explain",
                 "/_nlpcn/sql", "/_nlpcn/sql/explain",
                 "/_security/_authenticate", "/_security/user/_has_privileges",
                 "/_xpack/security/user/_has_privileges",
                 "/_alias", "/_aliases"):
        return (method.upper(), clean)
    if clean.startswith("/_nodes/stats"):
        return (method.upper(), "/_nodes/stats")
    if clean.startswith("/_resolve/index/"):
        return (method.upper(), "/_resolve/index/{index}")
    if clean.startswith("/_tasks/") and clean.endswith("/_cancel"):
        return (method.upper(), "/_tasks/{task}/_cancel")
    for suffix in ("/_field_caps", "/_mapping", "/_settings", "/_stats", "/_count", "/_search", "/_msearch", "/_alias"):
        if clean.endswith(suffix) and len(clean) > len(suffix):
            return (method.upper(), "/{index}" + suffix)
        if suffix == "/_stats" and "/_stats/" in clean:
            return (method.upper(), "/{index}/_stats")
    return (method.upper(), clean)


def _is_write_or_forbidden_request(method: str, path: str) -> bool:
    m = method.upper()
    clean = path.partition("?")[0]
    if m in ("GET", "HEAD", "OPTIONS"):
        return False
    if m == "PUT":
        return True
    if m == "DELETE":
        return clean != "/_search/scroll"
    if m == "POST":
        if clean.startswith("/_tasks/") and clean.endswith("/_cancel"):
            return True
        if any(clean == s or clean.endswith(s) for s in _READ_ONLY_POST_SUFFIXES):
            return False
        return True
    return True


def _is_heavy_request(method: str, path: str, body: bytes | None) -> bool:
    m = method.upper()
    if m == "DELETE":
        return False
    clean = path.partition("?")[0]
    if any(clean == s or clean.endswith(s) for s in _HEAVY_SUFFIXES):
        if clean.endswith("/_search") and body:
            try:
                parsed = json.loads(body.decode("utf-8", errors="replace"))
                if (isinstance(parsed, dict) and parsed.get("size") == 0
                        and not parsed.get("aggs") and not parsed.get("aggregations")
                        and parsed.get("terminate_after") == 1):
                    return False
            except Exception:
                pass
        return True
    return False


def _ensure_search_timeout(method: str, path: str, body: bytes | None, timeout_s: float) -> tuple[str, bytes | None]:
    """Ensure every POST .../_search carries a server-side timeout."""
    if method.upper() != "POST":
        return path, body
    clean, sep, query = path.partition("?")
    if not clean.endswith("/_search"):
        return path, body
    qs = parse_qs(query)
    if "timeout" in qs:
        return path, body
    server_ms = max(1000, int(max(1.0, min(timeout_s, 180.0)) * 900))
    if body:
        try:
            parsed = json.loads(body.decode("utf-8", errors="replace"))
            if isinstance(parsed, dict):
                if parsed.get("timeout"):
                    return path, body
                parsed["timeout"] = f"{server_ms}ms"
                return path, json.dumps(parsed, ensure_ascii=False).encode("utf-8")
        except Exception:
            pass
    extra = f"timeout={server_ms}ms"
    new_path = f"{clean}?{query}&{extra}" if query else f"{clean}?{extra}"
    return new_path, body


class SelfCheckGuard:
    """Enforces read-only, max-1-heavy-request, server timeouts, adaptive backoff, and telemetry."""

    def __init__(self, *, deadline_monotonic: float) -> None:
        self.deadline = deadline_monotonic
        self._stats_lock = threading.Lock()
        self._heavy_lock = threading.Lock()
        self._active_heavy = 0
        self.max_concurrent_heavy = 0
        self.total_requests = 0
        self.retries = 0
        self.http_429 = 0
        self.http_503 = 0
        self.circuit_breakers = 0
        self.partial_shards = 0
        self.timeouts = 0
        self.write_blocked = 0
        self.scrolls_opened: set[str] = set()
        self.scrolls_cleared: set[str] = set()
        self.backoff_events: list[dict[str, Any]] = []
        self.consecutive_pressure = 0
        self.pressure_skip_heavy = False
        self.pressure_skip_reason = ""
        self._baseline_heavy_ms: float | None = None
        self._slow_streak = 0
        # (method, endpoint) -> stats dict
        self.endpoints: dict[tuple[str, str], dict[str, Any]] = {}
        self.empty_field_caps_observed = False
        self.jdbc_format_status: int | None = None
        self.jdbc_fallback_observed = False

    def note_progress_event(self, event: Mapping[str, Any]) -> None:
        kind = str(event.get("event") or "")
        with self._stats_lock:
            if kind in ("request_retry", "index_retry", "field_retry"):
                self.retries += 1

    def before_request(self, method: str, path: str, body: bytes | None, timeout_s: float) -> tuple[str, bytes | None, dict[str, Any]]:
        if _is_write_or_forbidden_request(method, path):
            with self._stats_lock:
                self.write_blocked += 1
            raise PermissionError(f"自检只读守卫已拦截非只读或取消请求：{method} {path.partition('?')[0]}")
        path, body = _ensure_search_timeout(method, path, body, timeout_s)
        heavy = _is_heavy_request(method, path, body)
        acquired = False
        if heavy:
            self._heavy_lock.acquire()
            acquired = True
            with self._stats_lock:
                self._active_heavy += 1
                if self._active_heavy > self.max_concurrent_heavy:
                    self.max_concurrent_heavy = self._active_heavy
        # Track DELETE /_search/scroll clear and POST /_search/scroll rotation
        req_scroll_id: str | None = None
        if method.upper() == "POST" and path.partition("?")[0] == "/_search/scroll" and body:
            try:
                parsed = json.loads(body.decode("utf-8", errors="replace"))
                if isinstance(parsed, Mapping) and isinstance(parsed.get("scroll_id"), str):
                    req_scroll_id = parsed["scroll_id"]
            except Exception:
                pass
        if method.upper() == "DELETE" and path.partition("?")[0] == "/_search/scroll" and body:
            try:
                parsed = json.loads(body.decode("utf-8", errors="replace"))
                sids = parsed.get("scroll_id")
                if isinstance(sids, str):
                    sids = [sids]
                if isinstance(sids, list):
                    with self._stats_lock:
                        for sid in sids:
                            if isinstance(sid, str) and sid:
                                self.scrolls_cleared.add(sid)
            except Exception:
                pass
        return path, body, {"heavy": heavy, "acquired": acquired, "req_scroll_id": req_scroll_id}

    def after_response(
        self,
        method: str,
        path: str,
        status: int | None,
        text: str,
        elapsed_ms: float,
        error: BaseException | None,
        token: dict[str, Any] | None,
    ) -> None:
        heavy = bool((token or {}).get("heavy"))
        if (token or {}).get("acquired"):
            with self._stats_lock:
                self._active_heavy = max(0, self._active_heavy - 1)
            self._heavy_lock.release()

        ep_key = _normalize_endpoint(method, path)
        err_type = "OK"
        parsed: Any = None
        if text:
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None

        if error is not None:
            status_val, err_type = _desensitized_error(error)
            if status is None:
                status = status_val
        elif status is not None and status >= 400:
            err_type = f"HTTP_{status}"
            if isinstance(parsed, Mapping):
                e_obj = parsed.get("error")
                if isinstance(e_obj, Mapping) and isinstance(e_obj.get("type"), str):
                    err_type = e_obj["type"]

        # Detect pressure / partial shards / empty _field_caps / jdbc status / scroll ids.
        # OpenDistro SQL wraps deterministic SQL errors (e.g. ExpressionEvaluationException on
        # binary/geo_point fields, or Duplicate key) in HTTP 503; those are NOT cluster overload
        # and must never trigger pressure backoff or skip remaining selfcheck steps.
        pressure_hit = False
        pressure_kind = ""
        is_det_sql_503 = False
        if status == 503:
            if isinstance(error, EsError) and (is_deterministic_sql_error(error) or is_sql_duplicate_field_error(error)):
                is_det_sql_503 = True
            elif isinstance(parsed, Mapping):
                parsed_err = parse_error(status, parsed, flavor="opendistro")
                if parsed_err is not None and (is_deterministic_sql_error(parsed_err) or is_sql_duplicate_field_error(parsed_err)):
                    is_det_sql_503 = True
        if status == 429:
            pressure_hit, pressure_kind = True, "HTTP 429"
        elif status == 503 and not is_det_sql_503:
            pressure_hit, pressure_kind = True, "HTTP 503"
        if isinstance(parsed, Mapping):
            err_str = json.dumps(parsed.get("error"), ensure_ascii=False).lower() if parsed.get("error") else ""
            if "circuit_breaking_exception" in err_str or "es_rejected_execution_exception" in err_str or "memory" in err_str and status in (429, 503):
                pressure_hit = True
                pressure_kind = "circuit_breaker"
            if ep_key[1] == "/{index}/_field_caps" and status == 200:
                f_obj = parsed.get("fields")
                if isinstance(f_obj, Mapping) and len(f_obj) == 0:
                    with self._stats_lock:
                        self.empty_field_caps_observed = True
            sid = parsed.get("_scroll_id")
            if isinstance(sid, str) and sid:
                req_sid = (token or {}).get("req_scroll_id")
                with self._stats_lock:
                    if ep_key == ("POST", "/{index}/_search"):
                        self.scrolls_opened.add(sid)
                    elif ep_key == ("POST", "/_search/scroll") and isinstance(req_sid, str) and req_sid and req_sid != sid:
                        if req_sid in self.scrolls_opened:
                            self.scrolls_opened.discard(req_sid)
                            self.scrolls_opened.add(sid)
            if (_failed_shards(parsed) or 0) > 0:
                with self._stats_lock:
                    self.partial_shards += 1
            if parsed.get("timed_out") is True:
                with self._stats_lock:
                    self.timeouts += 1

        if isinstance(error, (EsTimeout, TimeoutError)):
            with self._stats_lock:
                self.timeouts += 1
        elif isinstance(error, EsError):
            if is_memory_protection(error) or is_rejected_work(error):
                pressure_hit = True
                pressure_kind = error.type or f"HTTP {error.status}"
            if error.type == "partial_shard_response":
                with self._stats_lock:
                    self.partial_shards += 1

        if ep_key == ("POST", "/_opendistro/_sql") and "format=jdbc" in path:
            with self._stats_lock:
                if self.jdbc_format_status is None or status == 200:
                    self.jdbc_format_status = status

        sleep_s = 0.0
        with self._stats_lock:
            self.total_requests += 1
            if status == 429:
                self.http_429 += 1
            if status == 503 and not is_det_sql_503:
                self.http_503 += 1
            if pressure_kind == "circuit_breaker":
                self.circuit_breakers += 1

            rec = self.endpoints.get(ep_key)
            if rec is None:
                rec = {
                    "method": ep_key[0],
                    "endpoint": ep_key[1],
                    "status": status,
                    "error_type": err_type,
                    "count": 0,
                    "min_ms": round(elapsed_ms, 1),
                    "max_ms": round(elapsed_ms, 1),
                    "total_ms": 0.0,
                }
                self.endpoints[ep_key] = rec
            rec["count"] += 1
            rec["total_ms"] += elapsed_ms
            rec["min_ms"] = round(min(rec["min_ms"], elapsed_ms), 1)
            rec["max_ms"] = round(max(rec["max_ms"], elapsed_ms), 1)
            rec["avg_ms"] = round(rec["total_ms"] / rec["count"], 1)
            # Keep OK status if any call succeeded, otherwise record latest non-OK status
            if rec["error_type"] != "OK" and err_type == "OK":
                rec["status"] = status
                rec["error_type"] = err_type
            elif rec["status"] is None and status is not None:
                rec["status"] = status
                rec["error_type"] = err_type

            if pressure_hit:
                self.consecutive_pressure += 1
                sleep_s = min(16.0, 2.0 ** min(self.consecutive_pressure, 4))
                self.backoff_events.append({
                    "at": _now_iso(),
                    "kind": pressure_kind,
                    "endpoint": ep_key[1],
                    "delay_s": sleep_s,
                })
                if self.consecutive_pressure >= 3:
                    self.pressure_skip_heavy = True
                    self.pressure_skip_reason = f"集群连续出现 {self.consecutive_pressure} 次限流/过载响应（{pressure_kind}），为保护生产集群已跳过剩余重查询"
            elif heavy and error is None and status == 200:
                self.consecutive_pressure = 0
                if self._baseline_heavy_ms is None:
                    self._baseline_heavy_ms = max(elapsed_ms, 200.0)
                else:
                    if elapsed_ms > max(5000.0, self._baseline_heavy_ms * 4.0):
                        self._slow_streak += 1
                        if self._slow_streak >= 3:
                            sleep_s = min(8.0, 2.0 * self._slow_streak)
                            self.backoff_events.append({
                                "at": _now_iso(),
                                "kind": "rising_latency",
                                "endpoint": ep_key[1],
                                "elapsed_ms": round(elapsed_ms, 1),
                                "delay_s": sleep_s,
                            })
                            if self._slow_streak >= 5:
                                self.pressure_skip_heavy = True
                                self.pressure_skip_reason = f"重查询延迟连续 {self._slow_streak} 次显著升高（最近 {elapsed_ms:.0f} ms），为保护集群已跳过剩余重查询"
                    else:
                        self._slow_streak = 0
                        self._baseline_heavy_ms = 0.8 * self._baseline_heavy_ms + 0.2 * max(elapsed_ms, 200.0)

        if sleep_s > 0 and time.monotonic() + 1.0 < self.deadline:
            time.sleep(min(sleep_s, max(0.0, self.deadline - time.monotonic() - 1.0)))

    def endpoints_list(self) -> list[dict[str, Any]]:
        with self._stats_lock:
            out: list[dict[str, Any]] = []
            seen: set[tuple[str, str]] = set()
            for key in _ENDPOINT_ORDER:
                seen.add(key)
                rec = self.endpoints.get(key)
                if rec is not None:
                    item = {k: v for k, v in rec.items() if k != "total_ms"}
                    if key[1] == "/{index}/_field_caps":
                        item["empty_fields"] = self.empty_field_caps_observed
                    if key == ("POST", "/_opendistro/_sql") and self.jdbc_format_status is not None:
                        item["jdbc_format_status"] = self.jdbc_format_status
                    out.append(item)
                else:
                    is_scroll_del = (key == ("DELETE", "/_search/scroll"))
                    entry: dict[str, Any] = {
                        "method": key[0],
                        "endpoint": key[1],
                        "status": None,
                        "error_type": "not_probed_standalone" if is_scroll_del else "not_called",
                        "count": 0,
                        "min_ms": None,
                        "avg_ms": None,
                        "max_ms": None,
                    }
                    if is_scroll_del:
                        entry["note"] = "仅在自检创建 scroll 后释放，不单独探测"
                    out.append(entry)
            for key, rec in sorted(self.endpoints.items()):
                if key not in seen:
                    out.append({k: v for k, v in rec.items() if k != "total_ms"})
            return out

    def telemetry_snapshot(self, *, peak_heap_pct: float | None = None) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "total_http_requests": self.total_requests,
                "retries": self.retries,
                "http_429_count": self.http_429,
                "http_503_count": self.http_503,
                "circuit_breaker_count": self.circuit_breakers,
                "partial_shard_count": self.partial_shards,
                "timeout_count": self.timeouts,
                "backoff_events": list(self.backoff_events[-50:]),
                "skipped_due_to_pressure": self.pressure_skip_heavy,
                "pressure_skip_reason": self.pressure_skip_reason,
                "scrolls_opened": len(self.scrolls_opened),
                "scrolls_cleared": len(self.scrolls_cleared),
                "unclosed_scrolls": len(self.scrolls_opened - self.scrolls_cleared),
                "max_concurrent_heavy_client": self.max_concurrent_heavy,
                "write_requests_blocked": self.write_blocked,
                "peak_heap_percent": peak_heap_pct,
            }


def _now_iso() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _detect_git_commit() -> str:
    env_commit = (os.environ.get("RUBIK_GIT_COMMIT") or os.environ.get("GIT_COMMIT") or "").strip()
    if env_commit and env_commit.lower() != "unknown":
        return env_commit[:12]
    for candidate in (Path(__file__).resolve().parents[4] / ".git_commit", Path("/app/engine/.git_commit")):
        try:
            if candidate.is_file():
                text = candidate.read_text(encoding="utf-8").strip()
                if text and text.lower() != "unknown":
                    return text[:12]
        except OSError:
            pass
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            capture_output=True, text=True, timeout=3, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()[:12]
    except Exception:
        pass
    return "unknown"


def _detect_container_resources(output_dir: Path) -> dict[str, Any]:
    cpu_cores: float | None = float(os.cpu_count() or 1)
    # Linux cgroup v2 CPU quota
    for path in (Path("/sys/fs/cgroup/cpu.max"),):
        try:
            if path.is_file():
                parts = path.read_text(encoding="utf-8").strip().split()
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) > 0:
                    cpu_cores = round(int(parts[0]) / int(parts[1]), 2)
        except OSError:
            pass
    # cgroup v1 fallback
    try:
        q = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        p = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q.is_file() and p.is_file():
            qv, pv = int(q.read_text().strip()), int(p.read_text().strip())
            if qv > 0 and pv > 0:
                cpu_cores = round(qv / pv, 2)
    except Exception:
        pass

    mem_limit_mb: int | None = None
    mem_avail_mb: int | None = None
    for path in (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        try:
            if path.is_file():
                raw = path.read_text(encoding="utf-8").strip()
                if raw.isdigit():
                    val = int(raw)
                    if 0 < val < (1 << 50):
                        mem_limit_mb = val // (1024 * 1024)
                        break
        except OSError:
            pass
    if Path("/proc/meminfo").is_file():
        try:
            info = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
            m_tot = re.search(r"MemTotal:\s+(\d+)\s+kB", info)
            m_av = re.search(r"MemAvailable:\s+(\d+)\s+kB", info)
            if m_tot and mem_limit_mb is None:
                mem_limit_mb = int(m_tot.group(1)) // 1024
            if m_av:
                mem_avail_mb = int(m_av.group(1)) // 1024
        except OSError:
            pass
    elif sys.platform == "win32":
        try:
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "ev")
                ]

            m = _MS()
            m.len = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            mem_limit_mb = int(m.tp // (1024 * 1024))
            mem_avail_mb = int(m.ap // (1024 * 1024))
        except Exception:
            pass

    disk_free_mb: int | None = None
    try:
        disk_free_mb = int(shutil.disk_usage(str(output_dir)).free // (1024 * 1024))
    except OSError:
        pass
    data_free_mb: int | None = None
    if Path("/data").is_dir():
        try:
            data_free_mb = int(shutil.disk_usage("/data").free // (1024 * 1024))
        except OSError:
            pass

    return {
        "cpu_limit_cores": cpu_cores,
        "memory_limit_mb": mem_limit_mb,
        "memory_available_mb": mem_avail_mb,
        "output_disk_free_mb": disk_free_mb,
        "data_disk_free_mb": data_free_mb,
    }


def _default_output_path() -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"rubiksql-selfcheck-{stamp}.txt"
    for base in (Path(tempfile.gettempdir()), Path.cwd()):
        try:
            probe = base / f".rubik_selfcheck_write_test_{os.getpid()}"
            probe.write_text("", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return (base / name).resolve()
        except OSError:
            continue
    return (Path(tempfile.gettempdir()) / name).resolve()


def _guarded_http_call(
    runtime: EsRuntime,
    guard: SelfCheckGuard,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | bytes | None = None,
    timeout_s: float = 30.0,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any] | None, str, float]:
    """Send one authenticated read-only HTTP request via runtime's own auth/TLS/nodes under SelfCheckGuard."""
    from urllib3.util import Timeout

    raw_body: bytes | None
    hdrs = {"Accept": "application/json", **(headers or {})}
    if isinstance(body, dict):
        raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(body, bytes):
        raw_body = body
        hdrs.setdefault("Content-Type", "application/json")
    else:
        raw_body = None

    path, raw_body, token = guard.before_request(method, path, raw_body, timeout_s)
    started = time.monotonic()
    last_exc: BaseException | None = None
    session = runtime.new_session()
    try:
        for node in runtime.nodes.order():
            host, _port = node
            try:
                if getattr(runtime, "auth_method", None) == "kerberos":
                    runtime.prepare_kerberos_node(node, min(5.0, timeout_s))
                url = runtime.base_url(node) + path
                resp = authenticated_request(
                    runtime, session, host, method, url, node=node, data=raw_body, headers=hdrs,
                    timeout=Timeout(total=timeout_s, connect=min(10.0, timeout_s), read=timeout_s),
                    allow_redirects=False,
                )
                text = resp.content.decode("utf-8", "replace")
                elapsed_ms = (time.monotonic() - started) * 1000.0
                parsed = None
                try:
                    parsed = json.loads(text) if text else None
                except ValueError:
                    parsed = None
                guard.after_response(method, path, resp.status_code, text, elapsed_ms, None, token)
                token = None
                return resp.status_code, parsed if isinstance(parsed, dict) else None, text, elapsed_ms
            except Exception as exc:
                last_exc = exc
                continue
        elapsed_ms = (time.monotonic() - started) * 1000.0
        guard.after_response(method, path, getattr(last_exc, "status", None), "", elapsed_ms, last_exc, token)
        token = None
        if last_exc is not None:
            raise last_exc
        raise ConnectError("没有可用的 Elasticsearch 节点")
    finally:
        if token is not None:
            guard.after_response(method, path, None, "", (time.monotonic() - started) * 1000.0, last_exc, token)
        session.close()


def _read_cluster_heap_percent(runtime: EsRuntime, guard: SelfCheckGuard, timeout_s: float = 10.0) -> float | None:
    try:
        status, body, _, _ = _guarded_http_call(
            runtime, guard, "GET",
            "/_nodes/stats/jvm?filter_path=nodes.*.jvm.mem.heap_used_percent",
            timeout_s=min(timeout_s, 10.0),
        )
        if status == 200 and isinstance(body, Mapping):
            vals = []
            for n in (body.get("nodes") or {}).values():
                pct = ((n.get("jvm") or {}).get("mem") or {}).get("heap_used_percent")
                if isinstance(pct, (int, float)):
                    vals.append(float(pct))
            if vals:
                return round(max(vals), 1)
    except Exception:
        pass
    return None


def _extract_mapping_metadata(mapping_body: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Extract raw sanitized properties + flat field descriptors from ES _mapping response."""
    raw_properties: dict[str, Any] = {}
    source_disabled = False
    for idx_body in (mapping_body or {}).values():
        if not isinstance(idx_body, Mapping):
            continue
        m = idx_body.get("mappings")
        if not isinstance(m, Mapping):
            continue
        if isinstance(m.get("_source"), Mapping) and m["_source"].get("enabled") is False:
            source_disabled = True
        props = m.get("properties")
        if isinstance(props, Mapping):
            raw_properties = _deep_merge_props(raw_properties, props)

    fields_meta: list[dict[str, Any]] = []

    def walk(props: Mapping[str, Any], prefix: str, nested_path: str | None) -> None:
        for name, spec in props.items():
            if not isinstance(name, str) or name.startswith("_") or not isinstance(spec, Mapping):
                continue
            full = f"{prefix}.{name}" if prefix else name
            ftype = spec.get("type")
            sub_props = spec.get("properties")
            if ftype == "nested":
                fields_meta.append({
                    "name": full, "type": "nested", "container": True, "nested_path": full,
                    "enabled": spec.get("enabled", True),
                })
                if isinstance(sub_props, Mapping):
                    walk(sub_props, full, full)
                continue
            if (ftype == "object" or (ftype is None and isinstance(sub_props, Mapping))):
                if spec.get("enabled") is False:
                    fields_meta.append({
                        "name": full, "type": "object", "container": False, "nested_path": nested_path,
                        "enabled": False, "doc_values": False, "index": False,
                    })
                elif isinstance(sub_props, Mapping):
                    walk(sub_props, full, nested_path)
                continue
            if not isinstance(ftype, str):
                continue
            kw_child = None
            sub_fields = spec.get("fields")
            if isinstance(sub_fields, Mapping):
                for sf_name, sf_spec in sub_fields.items():
                    if isinstance(sf_spec, Mapping) and sf_spec.get("type") == "keyword":
                        kw_child = f"{full}.{sf_name}"
                        break
            fields_meta.append({
                "name": full,
                "type": ftype,
                "container": False,
                "nested_path": nested_path,
                "analyzer": spec.get("analyzer"),
                "search_analyzer": spec.get("search_analyzer"),
                "keyword_child": kw_child,
                "date_format": spec.get("format") if ftype in ("date", "date_nanos") else None,
                "doc_values": spec.get("doc_values", True),
                "index": spec.get("index", True),
                "enabled": spec.get("enabled", True),
                "alias_target": spec.get("path") if ftype == "alias" else None,
            })

    walk(raw_properties, "", None)
    return raw_properties, fields_meta, source_disabled


def _deep_merge_props(base: dict[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in incoming.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, Mapping):
            merged = dict(out[k])
            if isinstance(merged.get("properties"), Mapping) and isinstance(v.get("properties"), Mapping):
                merged["properties"] = _deep_merge_props(dict(merged["properties"]), v["properties"])
            out[k] = merged
        elif isinstance(v, Mapping):
            out[k] = json.loads(json.dumps(v))
    return out


def _collect_field_stats(
    runtime: EsRuntime,
    guard: SelfCheckGuard,
    index: str,
    total_docs: int | None,
    fields_meta: list[dict[str, Any]],
    *,
    step_deadline: float,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Collect per-field presence share, bounded cardinality, and date min/max (read-only, serial)."""
    notes: list[str] = []
    stats: dict[str, dict[str, Any]] = {}
    for fm in fields_meta:
        if fm.get("container"):
            continue
        stats[fm["name"]] = {
            "type": fm["type"],
            "nested_path": fm.get("nested_path"),
            "analyzer": fm.get("analyzer"),
            "search_analyzer": fm.get("search_analyzer"),
            "keyword_child": fm.get("keyword_child"),
            "date_format": fm.get("date_format"),
            "doc_values": fm.get("doc_values", True),
            "index": fm.get("index", True),
            "enabled": fm.get("enabled", True),
            "alias_target": fm.get("alias_target"),
            "present_docs": None,
            "share": None,
            "cardinality": None,
            "min_date": None,
            "max_date": None,
        }

    if not total_docs or total_docs <= 0 or not stats:
        return stats, notes

    # 1. Presence share via batched `filters` of `exists` queries
    # Group by nested_path (None for top-level/object, or nested path string)
    by_nested: dict[str | None, list[dict[str, Any]]] = {}
    for fm in fields_meta:
        if fm.get("container") or fm.get("enabled") is False or fm.get("index") is False or fm["type"] == "alias":
            continue
        by_nested.setdefault(fm.get("nested_path"), []).append(fm)

    encoded_idx = quote(index, safe=",*:")
    for nested_path, group in by_nested.items():
        batch_size = 35
        for pos in range(0, len(group), batch_size):
            if guard.pressure_skip_heavy:
                notes.append(guard.pressure_skip_reason)
                return stats, notes
            rem = step_deadline - time.monotonic()
            if rem < 3.0:
                notes.append("索引统计达到单步时限，已保留已完成字段统计")
                return stats, notes
            batch = group[pos:pos + batch_size]
            filters_map = {f"f{i}": {"exists": {"field": fm["name"]}} for i, fm in enumerate(batch)}
            if nested_path:
                aggs_body: dict[str, Any] = {
                    "n": {
                        "nested": {"path": nested_path},
                        "aggs": {"ex": {"filters": {"filters": filters_map}}},
                    }
                }
            else:
                aggs_body = {"ex": {"filters": {"filters": filters_map}}}
            try:
                status, body, _, _ = _guarded_http_call(
                    runtime, guard, "POST", f"/{encoded_idx}/_search",
                    body={"size": 0, "track_total_hits": False, "aggs": aggs_body},
                    timeout_s=min(30.0, rem),
                )
                if status == 200 and isinstance(body, Mapping):
                    aggs = body.get("aggregations") or {}
                    buckets = (((aggs.get("n") or {}).get("ex") if nested_path else aggs.get("ex")) or {}).get("buckets") or {}
                    denom = total_docs
                    if nested_path and isinstance((aggs.get("n") or {}).get("doc_count"), int) and aggs["n"]["doc_count"] > 0:
                        # For nested documents, cap share at 1.0 relative to parent docs
                        denom = max(total_docs, aggs["n"]["doc_count"])
                    for i, fm in enumerate(batch):
                        b = buckets.get(f"f{i}")
                        if isinstance(b, Mapping) and isinstance(b.get("doc_count"), int):
                            cnt = b["doc_count"]
                            stats[fm["name"]]["present_docs"] = cnt
                            stats[fm["name"]]["share"] = round(min(1.0, cnt / denom), 10) if denom > 0 else 0.0
            except Exception as exc:
                notes.append(f"字段存在率批次统计异常（{type(exc).__name__}）")

    # 2. Min / Max ONLY for date fields (1 fast agg call; run BEFORE cardinality so it is never starved by step_timeout!)
    date_fields = [
        fm for fm in fields_meta
        if not fm.get("container") and fm["type"] in ("date", "date_nanos")
        and fm.get("doc_values") is not False and fm.get("enabled") is not False
        and fm.get("nested_path") is None
    ]
    if date_fields and not guard.pressure_skip_heavy:
        rem = step_deadline - time.monotonic()
        if rem >= 3.0:
            date_aggs: dict[str, Any] = {}
            for i, fm in enumerate(date_fields[:20]):
                date_aggs[f"min_{i}"] = {"min": {"field": fm["name"]}}
                date_aggs[f"max_{i}"] = {"max": {"field": fm["name"]}}
            try:
                status, body, _, _ = _guarded_http_call(
                    runtime, guard, "POST", f"/{encoded_idx}/_search",
                    body={"size": 0, "track_total_hits": False, "aggs": date_aggs},
                    timeout_s=min(30.0, rem),
                )
                if status == 200 and isinstance(body, Mapping):
                    aggs = body.get("aggregations") or {}
                    for i, fm in enumerate(date_fields[:20]):
                        mn = (aggs.get(f"min_{i}") or {}).get("value")
                        mx = (aggs.get(f"max_{i}") or {}).get("value")
                        if isinstance(mn, (int, float)) and math.isfinite(mn):
                            stats[fm["name"]]["min_date"] = dt.datetime.fromtimestamp(mn / 1000.0, dt.UTC).isoformat().replace("+00:00", "Z")
                        if isinstance(mx, (int, float)) and math.isfinite(mx):
                            stats[fm["name"]]["max_date"] = dt.datetime.fromtimestamp(mx / 1000.0, dt.UTC).isoformat().replace("+00:00", "Z")
            except Exception as exc:
                notes.append(f"日期极值统计异常（{type(exc).__name__}）")

    # 3. Bounded cardinality (precision_threshold=1000) for aggregatable fields with present_docs > 0
    non_agg_types = {"text", "match_only_text", "search_as_you_type", "binary", "geo_point", "geo_shape", "object", "nested", "alias"}
    card_by_nested: dict[str | None, list[tuple[str, str]]] = {}
    for fm in fields_meta:
        if fm.get("container") or fm.get("enabled") is False or fm.get("doc_values") is False:
            continue
        name = fm["name"]
        if stats[name]["present_docs"] == 0:
            stats[name]["cardinality"] = 0
            continue
        ftype = fm["type"]
        if ftype in non_agg_types:
            if fm.get("keyword_child"):
                card_by_nested.setdefault(fm.get("nested_path"), []).append((name, fm["keyword_child"]))
            continue
        card_by_nested.setdefault(fm.get("nested_path"), []).append((name, name))

    for nested_path, pairs in card_by_nested.items():
        batch_size = 15
        for pos in range(0, len(pairs), batch_size):
            if guard.pressure_skip_heavy:
                notes.append(guard.pressure_skip_reason)
                return stats, notes
            rem = step_deadline - time.monotonic()
            if rem < 3.0:
                notes.append("字段基数统计达到单步时限，已跳过剩余字段基数")
                return stats, notes
            batch = pairs[pos:pos + batch_size]
            sub_aggs = {
                f"c{i}": {"cardinality": {"field": target_field, "precision_threshold": 1000}}
                for i, (_orig, target_field) in enumerate(batch)
            }
            if nested_path:
                aggs_body = {"n": {"nested": {"path": nested_path}, "aggs": sub_aggs}}
            else:
                aggs_body = sub_aggs
            try:
                status, body, _, _ = _guarded_http_call(
                    runtime, guard, "POST", f"/{encoded_idx}/_search",
                    body={"size": 0, "track_total_hits": False, "aggs": aggs_body},
                    timeout_s=min(35.0, rem),
                )
                if status == 200 and isinstance(body, Mapping):
                    aggs = body.get("aggregations") or {}
                    holder = (aggs.get("n") or {}) if nested_path else aggs
                    for i, (orig, _target) in enumerate(batch):
                        val = (holder.get(f"c{i}") or {}).get("value")
                        if isinstance(val, (int, float)):
                            stats[orig]["cardinality"] = int(val)
            except Exception as exc:
                notes.append(f"字段基数批次统计异常（{type(exc).__name__}）")

    return stats, notes


def _quote_ident(name: str, flavor: str) -> str:
    q = '"' if flavor == "xpack" else "`"
    return q + name.replace(q, q + q) + q


def _table_ref(index: str, flavor: str) -> str:
    return f"{_quote_ident('es', flavor)}.{_quote_ident(index, flavor)}"


def _pick_sample_scalar(
    runtime: EsRuntime,
    guard: SelfCheckGuard,
    sanitizer: SelfCheckSanitizer,
    index: str,
    field_name: str,
    timeout_s: float,
) -> str | None:
    """Fetch 1 document value in memory ONLY for filtered/text query construction; register with sanitizer."""
    encoded_idx = quote(index, safe=",*:")
    try:
        status, body, _, _ = _guarded_http_call(
            runtime, guard, "POST", f"/{encoded_idx}/_search",
            body={
                "size": 1,
                "terminate_after": 1,
                "track_total_hits": False,
                "_source": [field_name],
                "query": {"exists": {"field": field_name}},
            },
            timeout_s=min(10.0, timeout_s),
        )
        if status != 200 or not isinstance(body, Mapping):
            return None
        hits = ((body.get("hits") or {}).get("hits") or [])
        if not hits:
            return None
        src = hits[0].get("_source") or {}
        from .client import flatten_source
        val = flatten_source(src, field_name)
        if isinstance(val, list):
            val = next((v for v in val if v is not None), None)
        if val is None:
            return None
        sval = str(val).strip()
        if not sval:
            return None
        sanitizer.add_doc_value(sval)
        return sval
    except Exception:
        return None


def _exact_filter_count(
    runtime: EsRuntime,
    guard: SelfCheckGuard,
    index: str,
    query_dsl: dict[str, Any],
    timeout_s: float,
) -> int | None:
    encoded_idx = quote(index, safe=",*:")
    status, body, _, _ = _guarded_http_call(
        runtime, guard, "POST", f"/{encoded_idx}/_count",
        body={"query": query_dsl},
        timeout_s=min(20.0, timeout_s),
    )
    if status == 200 and isinstance(body, Mapping) and isinstance(body.get("count"), int):
        if (_failed_shards(body) or 0) == 0:
            return int(body["count"])
    return None


def _run_sql_cursor(handle: Any, sql: str, *, fetch_limit: int | None = None) -> dict[str, Any]:
    """Execute one SQL statement through the product's real DB-API Connection/Cursor."""
    t0 = time.monotonic()
    raw_conn = handle.engine.raw_connection()
    cur = raw_conn.cursor()
    try:
        cur.execute(sql)
        rows = cur.fetchall() if fetch_limit is None else cur.fetchmany(fetch_limit)
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "elapsed_ms": elapsed_ms,
            "rows": rows,
            "row_count": len(rows),
            "possibly_truncated": bool(getattr(cur, "possibly_truncated", False)),
            "truncation_kind": getattr(cur, "truncation_kind", None),
            "truncation_limit": getattr(cur, "truncation_limit", None),
            "source_result_notice": str(getattr(cur, "source_result_notice", "") or ""),
            "sql_shard_notice": getattr(cur, "_sql_shard_notice", None),
        }
    finally:
        try:
            cur.close()
        except Exception:
            pass
        try:
            raw_conn.close()
        except Exception:
            pass


def _open_db_compat(conn_cfg: Mapping[str, Any], *, timeout_s: float, source_key: str,
                    max_connections: int = 1, isolated: bool = True,
                    source_allowlist: tuple[str, ...] | None = None) -> Any:
    params = inspect.signature(open_database).parameters
    kw: dict[str, Any] = {"timeout_s": timeout_s}
    if "source_key" in params:
        kw["source_key"] = source_key
    if "max_connections" in params:
        kw["max_connections"] = max_connections
    if "isolated" in params:
        kw["isolated"] = isolated
    if source_allowlist is not None and "source_allowlist" in params:
        kw["source_allowlist"] = source_allowlist
    return open_database("elasticsearch", conn_cfg, **kw)


def _run_export_via_service(
    spec: SourceSpec,
    index: str,
    sql: str,
    expected_count: int,
    *,
    timeout_s: float,
    flavor: str,
) -> dict[str, Any]:
    """Run complete CSV export through the product's real ExportService in an isolated temp dir."""
    from types import SimpleNamespace
    from ....runs.exports import ExportService
    from ....storage import Database

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="rubik_selfcheck_exp_") as tmp:
        tmp_path = Path(tmp)
        db = Database(tmp_path / "selfcheck_export.db")
        # Satisfy result_exports.run_id -> runs(id) foreign key inside this isolated temp DB
        try:
            db.execute(
                "INSERT OR IGNORE INTO runs(id,project_id,scope_json,chat_model_id,question,history_json,status,created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                ("selfcheck_run", "selfcheck", "[]", "none", "selfcheck", "[]", "running", _now_iso()),
            )
        except Exception:
            pass
        exp_dir = tmp_path / "exports"
        exp_dir.mkdir(parents=True, exist_ok=True)
        svc = ExportService(db, exp_dir)

        conn_cfg = dict(spec.connection)
        conn_cfg["sql_flavor_resolved"] = flavor

        def open_query_handle(*, timeout_s: float, cancelled=None):
            h = _open_db_compat(
                conn_cfg, timeout_s=timeout_s, source_key="selfcheck_export",
                max_connections=1, isolated=True, source_allowlist=(index,),
            )
            if DatabaseConcurrency is not None and hasattr(h.runtime, "build_concurrency"):
                h.runtime.build_concurrency = _make_single_concurrency()
            return h, None

        @dataclass
        class _TempSource:
            id: str
            kind: str
            spec: SourceSpec
            sql_timeout_s: float
            allowed_tables: set[str]
            visible_tables: list[Any]
            meta: Any
            _handle: Any = None
            _query_lease: Any = None
            _open_cancelled: Any = None
            _open_lock: Any = None

            def open_query_handle(self, *, timeout_s: float, cancelled=None):
                return open_query_handle(timeout_s=timeout_s, cancelled=cancelled)

            def cancel_sql(self):
                pass

        rel = RelationIdentifier(index, "es")
        src = _TempSource(
            id="selfcheck_tmp",
            kind="elasticsearch",
            spec=SourceSpec(kind="elasticsearch", connection=conn_cfg, allowlist=(index,)),
            sql_timeout_s=timeout_s,
            allowed_tables={f"es.{index}"},
            visible_tables=[SimpleNamespace(schema="es", name=index, relation=rel)],
            meta=SimpleNamespace(version=1),
        )
        job = svc.start("selfcheck_run", "selfcheck_frame", src, sql, owner="selfcheck")
        export_id = job["export_id"]
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            cur = svc.get("selfcheck_run", export_id)
            if cur["status"] not in ("queued", "running"):
                break
            time.sleep(0.25)
        else:
            svc.cancel("selfcheck_run", export_id)
            cur = svc.get("selfcheck_run", export_id)
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        csv_rows = 0
        if cur["status"] == "success":
            try:
                csv_path = svc.download("selfcheck_run", export_id)
                with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                    reader = csv.reader(fh)
                    next(reader, None)  # header
                    for _ in reader:
                        csv_rows += 1
            except Exception:
                csv_rows = int(cur.get("row_count") or 0)
        else:
            csv_rows = int(cur.get("rows_written") or 0)
        try:
            asyncio.run(svc.stop())
        except Exception:
            pass
        try:
            db.close()
        except Exception:
            pass
        comp = cur.get("completeness") or {}
        complete = bool(cur["status"] == "success" and comp.get("complete") and csv_rows == expected_count)
        return {
            "export_status": cur["status"],
            "complete": complete,
            "row_count": csv_rows,
            "expected_count": expected_count,
            "elapsed_ms": elapsed_ms,
            "possibly_truncated": not bool(comp.get("complete")),
            "error": cur.get("error"),
        }


def _render_report(
    report: dict[str, Any],
    sanitizer: SelfCheckSanitizer,
    *,
    compact_details: bool = False,
) -> str:
    safe = sanitizer.scrub_obj(report)
    lines: list[str] = []
    lines.append("============================================================")
    lines.append("RubikSQL Elasticsearch 现场只读自检报告")
    lines.append("============================================================")
    lines.append(f"开始时间：{safe.get('started_at', '')} | 最近更新：{safe.get('updated_at', '')} | 总耗时：{safe.get('elapsed_s', 0)} 秒")
    lines.append(f"产品版本：{safe.get('env', {}).get('product_version', 'unknown')} | 提交：{safe.get('env', {}).get('git_commit', 'unknown')} | 名称脱敏：{'开启' if safe.get('hide_names') else '关闭'}")
    lines.append("")
    lines.append("## 一、自检汇总")
    summary_rows = safe.get("summary") or []
    for item in summary_rows:
        st_lbl = _STATUS_LABEL.get(item.get("status", "skipped"), item.get("status", ""))
        cause = item.get("summary") or ""
        lines.append(f"- [{st_lbl}] {item.get('label', item.get('step', ''))}：{cause}")
    lines.append("")

    # Step 1
    env = safe.get("env") or {}
    lines.append("## 二、环境与节点连通性")
    res = env.get("resources") or {}
    lines.append(
        f"- 容器资源：CPU 上限={res.get('cpu_limit_cores')} 核，内存上限={res.get('memory_limit_mb')} MB，"
        f"可用内存={res.get('memory_available_mb')} MB，输出盘可用={res.get('output_disk_free_mb')} MB"
    )
    for node in env.get("nodes") or []:
        lines.append(
            f"- 节点 {node.get('node')}：TCP={'通过' if node.get('tcp_ok') else '失败'}({node.get('tcp_ms')} ms)，"
            f"GET /={node.get('http_status')}({node.get('http_ms')} ms)，时钟差={node.get('clock_skew_s')} 秒"
            + (f"，备注={node.get('note')}" if node.get("note") else "")
        )
    lines.append("")

    # Step 2
    ct = safe.get("connection_test") or {}
    lines.append("## 三、连接测试（产品「测试连接」真实路径）")
    lines.append(
        f"- 状态：{_STATUS_LABEL.get(ct.get('status', 'skipped'), '')} | 耗时：{ct.get('elapsed_ms')} ms | "
        f"认证方式：{ct.get('auth_method')} | SQL 风味：{ct.get('sql_flavor')} | 匹配索引数：{ct.get('tables_matched')}"
    )
    if ct.get("fallbacks"):
        lines.append(f"- 触发的回退/兼容路径：{'；'.join(ct['fallbacks'])}")
    if ct.get("error"):
        lines.append(f"- 产品报错：{ct.get('error')}")
    for st in ct.get("steps") or []:
        lines.append(f"  - 步骤 {st.get('label', st.get('key'))}：{st.get('status')} ({st.get('ms')} ms) {st.get('detail') or ''}")
    lines.append("")

    # Step 3
    lines.append("## 四、REST 接口状态与耗时汇总")
    for ep in safe.get("rest_endpoints") or []:
        if ep.get("count"):
            st_txt = f"HTTP {ep['status']}" if ep.get("status") is not None else "请求异常"
            lat = f"平均 {ep['avg_ms']} ms（最小 {ep['min_ms']} / 最大 {ep['max_ms']}，{ep['count']} 次）"
        elif ep.get("method") == "DELETE" and ep.get("endpoint") == "/_search/scroll":
            st_txt = "未触发（不单独探测）"
            lat = ep.get("note") or "仅在自检创建 scroll 后释放，不单独探测"
        else:
            st_txt = "未响应/未调用"
            lat = "未调用"
        extra = ""
        if ep.get("empty_fields"):
            extra += " [空 fields]"
        if ep.get("jdbc_format_status") is not None:
            extra += f" [format=jdbc -> HTTP {ep['jdbc_format_status']}]"
        ep_cat = ep.get("category")
        if ep.get("count") and (
            (isinstance(ep.get("status"), int) and ep["status"] >= 400)
            or (ep.get("status") is None and ep.get("error_type") not in ("OK", "not_called", "not_probed_standalone"))
        ):
            if ep_cat in ("other_flavor", "probe"):
                extra += " [未安装/不适用]"
            elif ep_cat == "optional":
                extra += " [可选接口未开放/不适用]"
        lines.append(f"- {ep.get('method')} {ep.get('endpoint')}：{st_txt}（{ep.get('error_type')}），{lat}{extra}")
    lines.append("")

    # Step 4
    lines.append("## 五、逐索引结构与统计")
    for idx in safe.get("indices") or []:
        st_lbl = _STATUS_LABEL.get(idx.get("status", "skipped"), "")
        lines.append(
            f"- 索引 {idx.get('name')} [{st_lbl}]：文档数={idx.get('doc_count')}，主分片={idx.get('shards')}，"
            f"存储字节={idx.get('store_bytes')}，发现字段={idx.get('columns_found')}/{idx.get('mapping_leaf_fields')}（路径={idx.get('columns_source')}，耗时={idx.get('discovery_ms')} ms），"
            f"max_result_window={idx.get('max_result_window')}，冻结={idx.get('frozen')}，禁用_source={idx.get('source_disabled')}"
        )
        if idx.get("error"):
            lines.append(f"  错误：{idx['error']}")
        if idx.get("notes"):
            lines.append(f"  说明：{'；'.join(idx['notes'][:6])}")
        if not compact_details and idx.get("field_stats"):
            sample_fields = list(idx["field_stats"].items())[:25]
            for fn, fs in sample_fields:
                share_str = f"{fs['share'] * 100:.2f}%" if isinstance(fs.get("share"), (int, float)) else "未知"
                d_range = f"，日期范围={fs['min_date']}..{fs['max_date']}" if fs.get("min_date") else ""
                lines.append(f"  - 字段 {fn}（{fs.get('type')}）：存在率={share_str}，基数≈{fs.get('cardinality')}{d_range}")
            if len(idx["field_stats"]) > 25:
                lines.append(f"  - （其余 {len(idx['field_stats']) - 25} 个字段统计见末尾 JSON 段）")
    lines.append("")

    # Step 5
    kb = safe.get("knowledge_build") or {}
    lines.append("## 六、临时隔离知识库构建（仅数据侧）")
    lines.append(
        f"- 状态：{_STATUS_LABEL.get(kb.get('status', 'skipped'), '')} | 耗时：{kb.get('elapsed_ms')} ms | "
        f"构建表数：{kb.get('tables_built')} | 字段数：{kb.get('columns_built')} | 临时目录已清理：{kb.get('cleaned_up')}"
    )
    if kb.get("skipped_substeps"):
        lines.append(f"- 跳过子步骤：{'；'.join(kb['skipped_substeps'])}")
    if kb.get("warnings"):
        lines.append(f"- 告警（{len(kb['warnings'])} 条）：")
        for w in kb["warnings"][:10]:
            lines.append(f"  - {w}")
    if kb.get("info_notes"):
        lines.append(f"- 按字段类型预期跳过的统计说明（{len(kb['info_notes'])} 条，不影响问答）：")
        for note in kb["info_notes"][:15]:
            lines.append(f"  - {note}")
    if kb.get("error"):
        lines.append(f"- 说明/错误：{kb['error']}")
    lines.append("")

    # Step 6
    lines.append("## 七、全形态查询与导出自检")
    q_step = safe.get("queries") or {}
    if q_step.get("status") == "skipped":
        lines.append(f"- {q_step.get('summary') or '未运行'}")
    for iq in q_step.get("by_index") or []:
        lines.append(f"- 索引 {iq.get('index')}（总状态：{_STATUS_LABEL.get(iq.get('status', 'skipped'), '')}）：")
        skipped_udf = iq.get("skipped_udf_fields") or []
        if skipped_udf:
            lines.append(
                f"  - 说明：步骤 6 选列已跳过以 UDF_ 开头的字段（{', '.join(str(x) for x in skipped_udf)}），"
                "原因：MRS OpenDistro SQL 不支持查询以 UDF_ 开头的字段"
            )
        for item in iq.get("cases") or []:
            st_lbl = _STATUS_LABEL.get(item.get("status", "skipped"), "")
            flags = []
            if item.get("possibly_truncated"):
                flags.append("可能截断")
            if item.get("failed_shards"):
                flags.append("分片失败")
            if item.get("timed_out"):
                flags.append("服务端超时")
            if item.get("consistency_ok") is False:
                flags.append("口径不一致")
            flag_txt = f" [{'、'.join(flags)}]" if flags else ""
            lines.append(
                f"  - {item.get('name')} [{st_lbl}]：耗时={item.get('elapsed_ms')} ms，行数={item.get('row_count')}{flag_txt}"
                + (f"，说明={item.get('detail')}" if item.get("detail") else "")
            )
    lines.append("")

    # Step 7
    tel = safe.get("telemetry") or {}
    lines.append("## 八、运行期间异常与负载统计")
    lines.append(
        f"- 总请求数={tel.get('total_http_requests')}，重试={tel.get('retries')}，HTTP 429={tel.get('http_429_count')}，"
        f"HTTP 503={tel.get('http_503_count')}，熔断={tel.get('circuit_breaker_count')}，缺片={tel.get('partial_shard_count')}，"
        f"超时={tel.get('timeout_count')}，退避次数={len(tel.get('backoff_events') or [])}，"
        f"打开/释放 Scroll={tel.get('scrolls_opened')}/{tel.get('scrolls_cleared')}，最大重查询并发={tel.get('max_concurrent_heavy_client')}，"
        f"堆内存峰值={tel.get('peak_heap_percent')}%，拦截非只读请求={tel.get('write_requests_blocked')}"
    )
    if tel.get("skipped_due_to_pressure"):
        lines.append(f"- 压力保护触发：{tel.get('pressure_skip_reason')}")
    lines.append("")

    json_str = json.dumps(safe, ensure_ascii=False, separators=(",", ":"))
    lines.append(JSON_BEGIN_MARKER)
    lines.append(json_str)
    lines.append(JSON_END_MARKER)
    return "\n".join(lines) + "\n"


def _atomic_write_report(path: Path, report: dict[str, Any], sanitizer: SelfCheckSanitizer) -> int:
    report["updated_at"] = _now_iso()
    text = _render_report(report, sanitizer, compact_details=False)
    raw = text.encode("utf-8")
    if len(raw) > MAX_OUTPUT_BYTES:
        text = _render_report(report, sanitizer, compact_details=True)
        raw = text.encode("utf-8")
    if len(raw) > MAX_OUTPUT_BYTES:
        # Trim raw_properties only if still over 5 MB (preserve field_stats & replica essentials)
        slim = json.loads(json.dumps(report, ensure_ascii=False))
        for idx in slim.get("indices") or []:
            idx.pop("raw_properties", None)
        text = _render_report(slim, sanitizer, compact_details=True)
        raw = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with tmp.open("wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return len(raw)


_CORE_REST_ENDPOINTS: frozenset[tuple[str, str]] = frozenset({
    ("GET", "/"),
    ("GET", "/_resolve/index/{index}"),
    ("GET", "/{index}/_alias"),
    ("GET", "/{index}/_mapping"),
    ("GET", "/{index}/_field_caps"),
    ("GET", "/{index}/_stats"),
    ("GET", "/{index}/_count"),
    ("POST", "/{index}/_search"),
})

_OPTIONAL_REST_ENDPOINTS: frozenset[tuple[str, str]] = frozenset({
    ("GET", "/_cluster/health"),
    ("GET", "/_cluster/settings"),
    ("GET", "/_cat/plugins"),
    ("GET", "/_nodes/stats"),
    ("GET", "/_tasks"),
    ("GET", "/{index}/_settings"),
    ("POST", "/{index}/_msearch"),
})

_FLAVOR_CORE_SQL_ENDPOINTS: dict[str, frozenset[tuple[str, str]]] = {
    "opendistro": frozenset({("POST", "/_opendistro/_sql"), ("POST", "/_opendistro/_sql/_explain")}),
    "opensearch": frozenset({("POST", "/_plugins/_sql"), ("POST", "/_plugins/_sql/_explain")}),
    "xpack": frozenset({("POST", "/_sql"), ("POST", "/_xpack/sql")}),
    "nlpcn": frozenset({("POST", "/_nlpcn/sql"), ("POST", "/_nlpcn/sql/explain")}),
}

_ALL_SQL_ENDPOINTS: frozenset[tuple[str, str]] = frozenset({
    ("POST", "/_sql"),
    ("POST", "/_sql/close"),
    ("POST", "/_sql/_explain"),
    ("POST", "/_xpack/sql"),
    ("POST", "/_xpack/sql/close"),
    ("POST", "/_xpack/sql/_explain"),
    ("POST", "/_xpack/sql/translate"),
    ("POST", "/_opendistro/_sql"),
    ("POST", "/_opendistro/_sql/_explain"),
    ("POST", "/_opendistro/_sql/close"),
    ("POST", "/_plugins/_sql"),
    ("POST", "/_plugins/_sql/_explain"),
    ("POST", "/_plugins/_sql/close"),
    ("POST", "/_nlpcn/sql"),
    ("POST", "/_nlpcn/sql/explain"),
})

_CURSOR_CLOSE_ENDPOINTS: frozenset[tuple[str, str]] = frozenset({
    ("POST", "/_sql/close"),
    ("POST", "/_xpack/sql/close"),
    ("POST", "/_opendistro/_sql/close"),
    ("POST", "/_plugins/_sql/close"),
})


def _classify_rest_endpoint(
    method: str,
    endpoint: str,
    *,
    sql_flavor: str | None,
    cursor_paging: bool | None = None,
    status: int | None = None,
) -> str:
    """Classify an endpoint into core / other_flavor / probe / optional for Step 3 grading."""
    key = (method.upper(), endpoint)
    flavor = (sql_flavor or "opendistro").strip().lower()
    if key == ("DELETE", "/_search/scroll"):
        return "probe"
    if key == ("POST", "/_search/scroll"):
        # Synthetic empty/probe scroll_id returns HTTP 400; 403/5xx indicates a real scroll failure
        return "probe" if status == 400 else "core"
    if key in _CORE_REST_ENDPOINTS:
        return "core"
    if key in _OPTIONAL_REST_ENDPOINTS:
        return "optional"
    if key in (("GET", "/_xpack"), ("GET", "/elasticsearch/serverrealm")):
        return "other_flavor"
    if key in _CURSOR_CLOSE_ENDPOINTS:
        # Empty-cursor probe returns 400/404/405/500 even when cursor exists, and is unused when cursor is off
        return "other_flavor" if (not cursor_paging or status in (400, 404, 405, 500)) else "core"
    if key in _ALL_SQL_ENDPOINTS:
        core_sql = _FLAVOR_CORE_SQL_ENDPOINTS.get(flavor, frozenset())
        return "core" if key in core_sql else "other_flavor"
    return "optional"


def _compute_step5_budget_s(remaining_total_s: float, step_budget_s: float, readable_count: int) -> float:
    """Allocate Step 5 knowledge-build budget proportional to readable indices (capped at 10 * 90s)."""
    per_idx_budget = min(max(0, int(readable_count)), 10) * 90.0
    return max(0.0, min(float(remaining_total_s), max(float(step_budget_s), per_idx_budget)))


_EXPECTED_KB_STAT_MARKERS = (
    "SemanticAnalysisException",
    "SemanticCheckException",
    "ExpressionEvaluationException",
    "SyntaxAnalysisException",
    "text 全文字段",
    "禁用了 doc_values",
    "当前映射未允许它用于分组、排序或聚合",
    "不能用于分组、排序或聚合",
    "当前 SQL 插件不支持的参数或操作",
    "fielddata",
)


def _is_expected_kb_stat_skip(msg: str) -> bool:
    """Return True when a Step 5 column-statistics warning is an expected ES field-type limitation."""
    if "读取统计时出错，已跳过这项统计" not in msg:
        return False
    low = msg.lower()
    if any(k in low for k in (
        "429", "circuit_breaking", "rejected_execution", "timeout", "超时",
        "取消", "cancel", "403", "security_exception", "权限不足",
    )):
        return False
    return any(m in msg for m in _EXPECTED_KB_STAT_MARKERS)


def _is_index_partial_or_timed_out(item: Mapping[str, Any]) -> bool:
    if item.get("partial") is True or item.get("timed_out") is True:
        return True
    notes = item.get("notes") or []
    for n in notes:
        txt = str(n)
        if any(k in txt for k in ("单步时限", "总时长上限", "超时", "ReadTimeout", "Timeout", "跳过剩余", "跳过字段存在率", "压力保护")):
            return True
    if item.get("doc_count") is None and (item.get("columns_found") or 0) > 0:
        return True
    return False


def _is_abnormal_query_skip(case: Mapping[str, Any]) -> bool:
    if case.get("status") != "skipped":
        return False
    detail = str(case.get("detail") or "")
    return any(k in detail for k in ("总时长上限", "时限", "超时", "压力", "过载", "限流", "依赖", "初始化失败", "SQL 阶段失败"))


def _rebuild_summary(report: dict[str, Any]) -> None:
    rows = []
    for key, label in (
        ("env", "1. 环境与节点连通性"),
        ("connection_test", "2. 连接测试"),
        ("rest_endpoints", "3. REST 接口检查"),
        ("indices", "4. 逐索引字段与统计"),
        ("knowledge_build", "5. 临时隔离知识库构建"),
        ("queries", "6. 全形态查询与导出"),
        ("telemetry", "7. 运行期间负载与异常"),
    ):
        sec = report.get(key)
        if key == "env":
            obj = sec if isinstance(sec, Mapping) else {}
            nodes = list(obj.get("nodes") or [])
            st = obj.get("status", "skipped")
            msg = obj.get("summary", "尚未运行")
            if nodes:
                ok_n = sum(1 for n in nodes if n.get("tcp_ok") and isinstance(n.get("http_status"), int) and n["http_status"] < 500)
                auth_n = sum(1 for n in nodes if n.get("http_status") in (401, 403))
                if ok_n == 0:
                    st = "failed"
                    msg = f"全部 {len(nodes)} 个配置节点均不可达或服务端 5xx"
                elif ok_n < len(nodes):
                    st = "warn"
                    msg = f"仅 {ok_n}/{len(nodes)} 个节点连通正常，{len(nodes) - ok_n} 个节点不可达或异常"
                elif auth_n > 0:
                    st = "warn"
                    msg = f"{ok_n}/{len(nodes)} 个节点连通，其中 {auth_n} 个节点 GET / 返回 401/403"
                elif st not in ("ok", "warn", "failed"):
                    st = "ok"
                    msg = f"{ok_n}/{len(nodes)} 个节点 TCP 与 HTTP 连通正常"
                if isinstance(sec, dict):
                    sec["status"] = st
                    sec["summary"] = msg
            rows.append({"step": key, "label": label, "status": st, "summary": msg})
        elif key == "connection_test":
            obj = sec if isinstance(sec, Mapping) else {}
            st = obj.get("status", "skipped")
            msg = obj.get("summary", "尚未运行")
            steps = list(obj.get("steps") or [])
            if obj.get("ok") is False and st == "ok":
                st = "failed"
            elif any(s.get("status") == "failed" for s in steps) and st == "ok":
                st = "failed"
            if isinstance(sec, dict) and st != sec.get("status"):
                sec["status"] = st
            rows.append({"step": key, "label": label, "status": st, "summary": msg})
        elif key == "rest_endpoints":
            eps = sec or []
            called = [e for e in eps if e.get("count")]
            uncalled_probeable = [
                e for e in eps
                if not e.get("count") and not (e.get("method") == "DELETE" and e.get("endpoint") == "/_search/scroll")
            ]
            if not called:
                st = report.get("rest_status", "skipped")
                msg = report.get("rest_summary", "尚未运行")
            else:
                ct_obj = report.get("connection_test") if isinstance(report.get("connection_test"), Mapping) else {}
                sql_flavor = ct_obj.get("sql_flavor") or "opendistro"
                cursor_paging = ct_obj.get("cursor_paging")
                core_errors: list[dict[str, Any]] = []
                non_core_errors: list[dict[str, Any]] = []
                for e in eps:
                    cat = _classify_rest_endpoint(
                        str(e.get("method") or "GET"),
                        str(e.get("endpoint") or ""),
                        sql_flavor=sql_flavor,
                        cursor_paging=cursor_paging,
                        status=e.get("status"),
                    )
                    if isinstance(e, dict):
                        e["category"] = cat
                    if not e.get("count"):
                        continue
                    is_err = (
                        (isinstance(e.get("status"), int) and e["status"] >= 400)
                        or (e.get("status") is None and e.get("error_type") not in ("OK", "not_called", "not_probed_standalone"))
                    )
                    if is_err:
                        if cat == "core":
                            core_errors.append(e)
                        else:
                            non_core_errors.append(e)
                empty_fc = any(e.get("empty_fields") for e in called)
                st = "warn" if (core_errors or uncalled_probeable) else "ok"
                parts = [f"已实测 {len(called)} 个接口"]
                if core_errors:
                    ep_names = "、".join(f"{e.get('method')} {e.get('endpoint')}" for e in core_errors[:4])
                    parts.append(f"当前风味（{sql_flavor}）所需核心接口异常 {len(core_errors)} 个（{ep_names}）")
                else:
                    parts.append(f"当前风味（{sql_flavor}）所需核心接口全部正常")
                if empty_fc:
                    parts.append("_field_caps 返回空（已改用 _mapping）")
                if non_core_errors:
                    parts.append(f"另有 {len(non_core_errors)} 个其他插件或可选探测接口未安装/不适用")
                if uncalled_probeable:
                    parts.append(f"另有 {len(uncalled_probeable)} 个只读接口未探测")
                msg = "，".join(parts)
                report["rest_status"] = st
                report["rest_summary"] = msg
            rows.append({"step": key, "label": label, "status": st, "summary": msg})
        elif key == "indices":
            items = sec or []
            if not items:
                st, msg = report.get("indices_status", "skipped"), report.get("indices_summary", "未运行")
            else:
                skipped_items = [x for x in items if x.get("status") == "skipped"]
                failed_items = [x for x in items if x.get("status") == "failed"]
                done_items = [x for x in items if x.get("status") not in ("skipped", "failed")]
                partial_items = [x for x in done_items if _is_index_partial_or_timed_out(x)]
                closed_or_unreadable_items = [
                    x for x in done_items
                    if x not in partial_items and (
                        x.get("closed") is True
                        or x.get("unreadable") is True
                        or (
                            (x.get("columns_found") or 0) == 0
                            and x.get("doc_count") is None
                            and any(
                                k in " ".join(str(n) for n in (x.get("notes") or [])).lower()
                                for k in ("index_closed_exception", "indexclosedexception", "已关闭", "拒绝当前账号访问", "权限不足", "403")
                            )
                        )
                    )
                ]
                empty_items = [
                    x for x in done_items
                    if x not in partial_items
                    and x not in closed_or_unreadable_items
                    and (x.get("columns_found") or 0) == 0
                ]
                warn_items = [
                    x for x in done_items
                    if x not in partial_items
                    and x not in closed_or_unreadable_items
                    and x not in empty_items
                    and x.get("status") == "warn"
                ]
                skip_reasons = list(dict.fromkeys(
                    str(x.get("error") or (x.get("notes") or ["未说明跳过原因"])[0])
                    for x in skipped_items
                ))
                skip_reason_txt = "；".join(skip_reasons[:3])
                if len(skipped_items) == len(items):
                    st = "skipped"
                    msg = f"全部 {len(items)} 个索引未运行（完成 0/{len(items)}，跳过 {len(skipped_items)} 个，原因：{skip_reason_txt}）"
                elif len(failed_items) == len(items):
                    st = "failed"
                    msg = f"全部 {len(items)} 个索引读取失败（{', '.join(x['name'] for x in failed_items[:5])}）"
                elif len(done_items) == 0:
                    st = "failed"
                    msg = (
                        f"完成 0/{len(items)} 个索引，失败 {len(failed_items)} 个（{', '.join(x['name'] for x in failed_items[:5])}），"
                        f"跳过 {len(skipped_items)} 个（原因：{skip_reason_txt}）"
                    )
                elif failed_items or skipped_items or partial_items or closed_or_unreadable_items or empty_items or warn_items:
                    st = "warn"
                    parts = [f"完成 {len(done_items)}/{len(items)} 个索引"]
                    if partial_items:
                        parts.append(f"部分超时/统计不完整 {len(partial_items)} 个（{', '.join(x['name'] for x in partial_items[:5])}）")
                    if closed_or_unreadable_items:
                        parts.append(f"已关闭或不可读 {len(closed_or_unreadable_items)} 个（{', '.join(x['name'] for x in closed_or_unreadable_items[:5])}）")
                    if empty_items:
                        parts.append(f"空索引 {len(empty_items)} 个（{', '.join(x['name'] for x in empty_items[:5])}）")
                    if warn_items:
                        parts.append(f"有告警 {len(warn_items)} 个")
                    if failed_items:
                        parts.append(f"失败 {len(failed_items)} 个（{', '.join(x['name'] for x in failed_items[:5])}）")
                    if skipped_items:
                        parts.append(f"跳过 {len(skipped_items)} 个（原因：{skip_reason_txt}）")
                    msg = "，".join(parts)
                else:
                    st = "ok"
                    msg = f"全部 {len(items)} 个索引完成发现与统计"
                report["indices_status"] = st
                report["indices_summary"] = msg
            rows.append({"step": key, "label": label, "status": st, "summary": msg})
        elif key == "knowledge_build":
            obj = sec if isinstance(sec, Mapping) else {}
            st = obj.get("status", "skipped")
            msg = obj.get("summary", "尚未运行")
            if obj.get("error") and st == "ok":
                st = "failed"
            elif obj.get("warnings") and st == "ok":
                st = "warn"
            if isinstance(sec, dict) and st != sec.get("status"):
                sec["status"] = st
            rows.append({"step": key, "label": label, "status": st, "summary": msg})
        elif key == "queries":
            obj = sec if isinstance(sec, Mapping) else {}
            by_idx = obj.get("by_index") or []
            if by_idx:
                rebuilt_q = _summarize_queries(by_idx, note=obj.get("note"))
                st, msg = rebuilt_q["status"], rebuilt_q["summary"]
                if isinstance(sec, dict):
                    sec["status"] = st
                    sec["summary"] = msg
            else:
                st = obj.get("status", "skipped")
                msg = obj.get("summary", "尚未运行")
            rows.append({"step": key, "label": label, "status": st, "summary": msg})
        elif key == "telemetry":
            tel = sec if isinstance(sec, Mapping) else {}
            if not tel:
                st, msg = "skipped", "尚未采集运行遥测"
            else:
                st = "ok"
                issues = []
                if tel.get("retries"):
                    issues.append(f"请求重试 {tel['retries']} 次（网络或集群短暂异常，已自动恢复）")
                    st = "warn"
                if tel.get("circuit_breaker_count"):
                    issues.append(f"内存熔断 {tel['circuit_breaker_count']} 次")
                    st = "warn"
                if tel.get("http_429_count") or tel.get("http_503_count"):
                    issues.append(f"429/503 共 {tel.get('http_429_count', 0) + tel.get('http_503_count', 0)} 次")
                    st = "warn"
                if tel.get("partial_shard_count"):
                    issues.append(f"缺片 {tel['partial_shard_count']} 次")
                    st = "warn"
                if tel.get("timeout_count"):
                    issues.append(f"超时 {tel['timeout_count']} 次")
                    st = "warn"
                if tel.get("unclosed_scrolls"):
                    issues.append(f"未释放 scroll {tel['unclosed_scrolls']} 个")
                    st = "warn"
                if tel.get("skipped_due_to_pressure"):
                    issues.append(f"触发压力保护（{tel.get('pressure_skip_reason') or '已跳过部分重查询'}）")
                    st = "warn"
                if tel.get("write_requests_blocked"):
                    issues.append(f"拦截非只读/取消请求 {tel['write_requests_blocked']} 次")
                    st = "warn"
                peak_hp = tel.get("peak_heap_percent")
                if isinstance(peak_hp, (int, float)) and peak_hp >= 85.0:
                    issues.append(f"堆内存峰值偏高（{peak_hp}%）")
                    st = "warn"
                if not issues and tel.get("backoff_events"):
                    issues.append(f"延迟退避 {len(tel['backoff_events'])} 次")
                    st = "warn"
                msg = "运行平稳，无异常压力事件" if not issues else "；".join(issues)
            rows.append({"step": key, "label": label, "status": st, "summary": msg})
        else:
            obj = sec if isinstance(sec, Mapping) else {}
            rows.append({
                "step": key,
                "label": label,
                "status": obj.get("status", "skipped"),
                "summary": obj.get("summary", "尚未运行"),
            })
    report["summary"] = rows


def _emit_progress(opts: SelfCheckOptions, msg: str) -> None:
    line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
    if opts.progress_cb is not None:
        opts.progress_cb(line)
    else:
        print(line, flush=True)


def run_selfcheck(spec: SourceSpec, options: SelfCheckOptions | None = None) -> tuple[Path, dict[str, Any]]:
    """Run full read-only Elasticsearch self-check and return (output_path, report_dict)."""
    from .... import assist  # noqa: F401
    from ....catalog.service import probe_spec
    from ....hb.value_probe_source import probe_value
    from ....knowledge.builder import BuildInput, BuildObserver, Builder
    from . import ensure_registered

    ensure_registered()
    opts = options or SelfCheckOptions()
    out_path = (opts.output_path or _default_output_path()).resolve()
    t_start = time.monotonic()
    total_deadline = t_start + max(30.0, float(opts.total_timeout_s))
    step_timeout = max(10.0, float(opts.step_timeout_s))

    kd = kinds.get("elasticsearch")
    sanitizer = SelfCheckSanitizer(hide_names=opts.hide_names)
    for sec in secret_values(kd, spec.connection):
        sanitizer.add_secret(sec)
    for key in ("password", "api_key", "bearer_token", "krb_password", "krb_keytab"):
        val = spec.connection.get(key)
        if isinstance(val, str) and val:
            sanitizer.add_secret(val)
    for marker in opts.extra_secret_markers:
        sanitizer.add_path_markers(marker)
    # Register login username and Kerberos principal / service for --hide-names anonymization
    raw_user = spec.connection.get("username")
    if isinstance(raw_user, str) and raw_user.strip():
        sanitizer.register_user(raw_user)
    raw_princ = spec.connection.get("krb_principal")
    if isinstance(raw_princ, str) and raw_princ.strip():
        princ_s = raw_princ.strip()
        sanitizer.register_user(princ_s)
        if "@" in princ_s:
            bare_u, realm_u = princ_s.split("@", 1)
            if bare_u.strip():
                sanitizer.register_user(bare_u.strip())
            if len(realm_u.strip()) >= 3:
                sanitizer.register_host(realm_u.strip())
    raw_spn = spec.connection.get("krb_service")
    if isinstance(raw_spn, str) and raw_spn.strip():
        spn_s = raw_spn.strip()
        sanitizer.register_user(spn_s)
        if "/" in spn_s:
            host_realm = spn_s.split("/", 1)[1]
            spn_host = host_realm.split("@", 1)[0].strip()
            if spn_host:
                sanitizer.register_host(spn_host)
            if "@" in host_realm:
                spn_realm = host_realm.split("@", 1)[1].strip()
                if len(spn_realm) >= 3:
                    sanitizer.register_host(spn_realm)

    guard = SelfCheckGuard(deadline_monotonic=total_deadline)
    peak_heap_pct: float | None = None

    report: dict[str, Any] = {
        "schema_version": 1,
        "started_at": _now_iso(),
        "updated_at": _now_iso(),
        "elapsed_s": 0.0,
        "hide_names": opts.hide_names,
        "source_id": opts.source_id,
        "auto_index_cap": opts.auto_index_cap,
        "summary": [],
        "env": {"status": "skipped", "summary": "尚未运行"},
        "connection_test": {"status": "skipped", "summary": "尚未运行"},
        "rest_endpoints": [],
        "rest_status": "skipped",
        "rest_summary": "尚未运行",
        "indices": [],
        "indices_status": "skipped",
        "indices_summary": "尚未运行",
        "knowledge_build": {"status": "skipped", "summary": "尚未运行"},
        "queries": {"status": "skipped", "summary": "尚未运行", "by_index": []},
        "telemetry": {},
    }

    def checkpoint() -> None:
        report["elapsed_s"] = round(time.monotonic() - t_start, 2)
        report["rest_endpoints"] = guard.endpoints_list()
        report["telemetry"] = guard.telemetry_snapshot(peak_heap_pct=peak_heap_pct)
        _rebuild_summary(report)
        _atomic_write_report(out_path, report, sanitizer)

    def remaining_total() -> float:
        return max(0.0, total_deadline - time.monotonic())

    def step_budget(cap: float | None = None) -> float:
        rem = remaining_total()
        limit = step_timeout if cap is None else min(step_timeout, cap)
        return max(0.0, min(rem, limit))

    _emit_progress(opts, f"开始 Elasticsearch 只读自检，输出文件：{out_path}")
    checkpoint()

    # Validate connection config first (still write file on config error)
    try:
        spec.validate()
    except SourceSpecError as exc:
        msg = sanitizer.scrub_text(str(exc))
        report["env"] = {
            "status": "ok",
            "summary": "已采集运行环境，但连接配置校验未通过",
            "product_version": get_build_version(),
            "git_commit": _detect_git_commit(),
            "resources": _detect_container_resources(out_path.parent),
            "nodes": [],
        }
        report["connection_test"] = {"status": "failed", "summary": f"配置不合法：{msg}", "error": msg}
        for k in ("knowledge_build", "queries"):
            report[k] = {"status": "skipped", "summary": "未运行：依赖的连接配置校验失败"}
        report["indices_status"] = "skipped"
        report["indices_summary"] = "未运行：依赖的连接配置校验失败"
        report["rest_status"] = "skipped"
        report["rest_summary"] = "未运行：依赖的连接配置校验失败"
        checkpoint()
        return out_path, report

    def _make_runtime(conn_dict: Mapping[str, Any], timeout_val: float, skey: str, allow: tuple[str, ...]) -> EsRuntime:
        try:
            return EsRuntime(
                connection=conn_dict, kd=kd, timeout_s=timeout_val,
                source_key=skey, tls=tls, source_allowlist=allow,
            )
        except TypeError:
            return EsRuntime(
                connection=conn_dict, kd=kd, timeout_s=timeout_val,
                source_key=skey, tls=tls,
            )

    tls = TlsOptions.from_connection(kd, spec.connection, source_key="selfcheck")
    runtime = _make_runtime(spec.connection, min(step_timeout, 60.0), "selfcheck", spec.allowlist)
    if DatabaseConcurrency is not None:
        runtime.build_concurrency = _make_single_concurrency()
    for host, _port in runtime.nodes.nodes:
        sanitizer.register_host(host)

    with selfcheck_transport_guard(guard), es_progress(guard.note_progress_event, phase="selfcheck"):
        # =====================================================================
        # Step 1: Environment & per-node connectivity
        # =====================================================================
        _emit_progress(opts, "步骤 1/7：采集运行环境与逐节点连通性...")
        node_results: list[dict[str, Any]] = []
        any_http_reachable = False
        try:
            resources = _detect_container_resources(out_path.parent)
            for host, port in runtime.nodes.nodes:
                node_label = f"{sanitizer.register_host(host)}:{port}"
                nrec: dict[str, Any] = {
                    "node": node_label,
                    "tcp_ok": False,
                    "tcp_ms": None,
                    "http_status": None,
                    "http_ms": None,
                    "clock_skew_s": None,
                    "note": "",
                }
                t_tcp = time.monotonic()
                try:
                    with socket.create_connection((host, port), timeout=min(10.0, max(2.0, step_budget(15.0)))):
                        nrec["tcp_ok"] = True
                        nrec["tcp_ms"] = round((time.monotonic() - t_tcp) * 1000.0, 1)
                except Exception as exc:
                    nrec["tcp_ms"] = round((time.monotonic() - t_tcp) * 1000.0, 1)
                    nrec["note"] = f"TCP 建连失败（{type(exc).__name__}）"
                if nrec["tcp_ok"]:
                    sess = runtime.new_session()
                    sess.trust_env = False
                    t_http = time.monotonic()
                    try:
                        from urllib3.util import Timeout
                        if runtime.auth_method == "kerberos":
                            runtime.prepare_kerberos_node((host, port), min(5.0, max(2.0, step_budget(10.0))))
                        resp = authenticated_request(
                            runtime, sess, host, "GET", runtime.base_url((host, port)) + "/",
                            node=(host, port), headers={"Accept": "application/json"},
                            timeout=Timeout(total=10.0, connect=5.0, read=10.0), allow_redirects=False,
                        )
                        nrec["http_ms"] = round((time.monotonic() - t_http) * 1000.0, 1)
                        nrec["http_status"] = resp.status_code
                        any_http_reachable = True
                        date_hdr = resp.headers.get("Date")
                        if date_hdr:
                            try:
                                nrec["clock_skew_s"] = round(time.time() - email.utils.parsedate_to_datetime(date_hdr).timestamp(), 1)
                            except Exception:
                                pass
                        if resp.status_code == 200:
                            try:
                                body_j = resp.json()
                                ver = (body_j.get("version") or {}).get("number")
                                if ver:
                                    nrec["es_version"] = str(ver)
                                cname = body_j.get("cluster_name")
                                if isinstance(cname, str) and cname.strip():
                                    sanitizer.register_cluster(cname)
                                nname = body_j.get("name")
                                if isinstance(nname, str) and nname.strip():
                                    sanitizer.register_host(nname)
                            except Exception:
                                pass
                        elif resp.status_code in (401, 403):
                            nrec["note"] = f"GET / 返回 HTTP {resp.status_code}"
                        elif resp.status_code >= 500:
                            nrec["note"] = f"GET / 返回服务端异常 HTTP {resp.status_code}"
                        resp.close()
                    except Exception as exc:
                        nrec["http_ms"] = round((time.monotonic() - t_http) * 1000.0, 1)
                        nrec["note"] = f"GET / 失败（{type(exc).__name__}）"
                    finally:
                        sess.close()
                node_results.append(nrec)
            ok_nodes = sum(1 for n in node_results if n["tcp_ok"] and isinstance(n["http_status"], int) and n["http_status"] < 500)
            if ok_nodes == len(node_results) and node_results:
                env_status = "ok"
                env_summary = f"{ok_nodes}/{len(node_results)} 个节点 TCP 与 HTTP 连通正常"
            elif ok_nodes > 0:
                env_status = "warn"
                env_summary = f"仅 {ok_nodes}/{len(node_results)} 个节点连通，存在不可达节点"
            else:
                env_status = "failed"
                env_summary = f"全部 {len(node_results)} 个配置节点均不可达"
            report["env"] = {
                "status": env_status,
                "summary": env_summary,
                "product_version": get_build_version(),
                "git_commit": _detect_git_commit(),
                "resources": resources,
                "nodes": node_results,
            }
        except Exception as exc:
            report["env"] = {"status": "failed", "summary": f"环境检查异常：{type(exc).__name__}", "nodes": node_results}
        checkpoint()

        # Resolve effective allowlist when --tables omitted and no saved allowlist
        effective_allowlist: tuple[str, ...] = spec.allowlist
        auto_discovered_note = ""
        if not effective_allowlist and any_http_reachable and remaining_total() > 15.0:
            try:
                c = runtime.client()
                try:
                    try:
                        rels = list_relations(c, (("*", False),), scope=False)
                    except TypeError:
                        rels = list_relations(c, (("*", False),))
                finally:
                    c.close()
                all_visible = list(dict.fromkeys([*rels.tables, *rels.views]))
                if len(all_visible) > opts.auto_index_cap:
                    auto_discovered_note = f"未指定 --tables，已自动发现 {len(all_visible)} 个可见索引，按上限截取前 {opts.auto_index_cap} 个"
                    effective_allowlist = tuple(all_visible[:opts.auto_index_cap])
                elif all_visible:
                    auto_discovered_note = f"未指定 --tables，已自动发现 {len(all_visible)} 个可见索引（上限 {opts.auto_index_cap}）"
                    effective_allowlist = tuple(all_visible)
                else:
                    effective_allowlist = ("*",)
            except Exception:
                effective_allowlist = ("*",)
        elif not effective_allowlist:
            effective_allowlist = ("*",)

        effective_spec = SourceSpec(kind="elasticsearch", connection=dict(spec.connection), allowlist=effective_allowlist)

        # =====================================================================
        # Step 2: Connection test (exact web「测试连接」code path: probe_spec)
        # =====================================================================
        _emit_progress(opts, "步骤 2/7：执行产品「测试连接」（probe_spec）...")
        probe_result: dict[str, Any] = {}
        sql_working = False
        auth_failed = False
        resolved_flavor = str(spec.connection.get("sql_flavor_resolved") or spec.connection.get("sql_flavor") or "opendistro")
        if resolved_flavor == "auto":
            resolved_flavor = "opendistro"
        fallbacks_taken: list[str] = []

        if not any_http_reachable:
            report["connection_test"] = {
                "status": "failed",
                "summary": "连接测试失败：全部 Elasticsearch 节点均不可达",
                "auth_method": runtime.auth_method,
                "sql_flavor": None,
                "tables_matched": 0,
                "elapsed_ms": 0,
                "error": "全部配置的 Elasticsearch 节点均不可达，请核对地址、端口与网络连通性",
                "steps": [],
                "fallbacks": [],
            }
        else:
            t_ct = time.monotonic()
            try:
                probe_result = probe_spec(
                    effective_spec,
                    timeout_s=max(10.0, step_budget()),
                    source_key="selfcheck",
                )
                elapsed_ct = probe_result.get("elapsed_ms", round((time.monotonic() - t_ct) * 1000.0))
                srv = probe_result.get("server") or {}
                if isinstance(srv.get("cluster_name"), str) and srv["cluster_name"].strip():
                    sanitizer.register_cluster(srv["cluster_name"])
                updates = probe_result.get("connection_updates") or {}
                if updates.get("sql_flavor_resolved"):
                    resolved_flavor = str(updates["sql_flavor_resolved"])
                elif srv.get("flavor"):
                    resolved_flavor = str(srv["flavor"])
                if updates:
                    merged_conn = dict(effective_spec.connection)
                    for k in ("sql_flavor_resolved", "sql_cursor_paging", "sql_opendistro_format",
                              "server_mrs_detected", "server_cluster_uuid", "server_version"):
                        if k in updates and updates[k] is not None:
                            merged_conn[k] = updates[k]
                    effective_spec = SourceSpec(kind="elasticsearch", connection=merged_conn, allowlist=effective_allowlist)
                if probe_result.get("ok"):
                    sql_working = True
                else:
                    stage = probe_result.get("stage")
                    if stage in ("resolve", "tcp", "tls", "ticket", "handshake", "auth"):
                        auth_failed = True
                    # Check if SQL step itself succeeded even when scope failed
                    step_by_key = {s.get("key"): s for s in (probe_result.get("steps") or [])}
                    if (step_by_key.get("sql") or {}).get("status") == "ok":
                        sql_working = True

                # Extract fallback paths taken from es_indices & server evidence
                if guard.empty_field_caps_observed:
                    fallbacks_taken.append("_field_caps 返回空，触发映射/采样可见性回退链")
                if guard.jdbc_format_status is not None and guard.jdbc_format_status >= 400:
                    fallbacks_taken.append(f"SQL ?format=jdbc 返回 HTTP {guard.jdbc_format_status}，触发返回格式兼容回退")
                for item in probe_result.get("es_indices") or []:
                    if item.get("columns_source") and item["columns_source"] != "field_caps":
                        fallbacks_taken.append(f"索引 {item['name']} 使用 {item['columns_source']} 回退发现字段")
                    if item.get("reason"):
                        fallbacks_taken.append(f"索引 {item['name']} 跳过：{item['reason']}")
                fallbacks_taken = list(dict.fromkeys(fallbacks_taken))

                ct_status = "ok" if probe_result.get("ok") else "failed"
                if ct_status == "ok" and elapsed_ct > 60_000:
                    ct_status = "warn"
                    ct_summary = f"连接测试通过但耗时偏长（{elapsed_ct / 1000.0:.1f} 秒），匹配 {probe_result.get('tables_matched', 0)} 个索引"
                elif ct_status == "ok" and any(item.get("reason") for item in (probe_result.get("es_indices") or [])):
                    ct_status = "warn"
                    skipped_n = sum(1 for item in probe_result["es_indices"] if item.get("reason"))
                    ct_summary = f"连接测试通过（{elapsed_ct / 1000.0:.1f} 秒），匹配 {probe_result.get('tables_matched', 0)} 个索引，{skipped_n} 个索引不可读已跳过"
                elif ct_status == "ok":
                    ct_summary = f"连接测试通过（{elapsed_ct / 1000.0:.1f} 秒），风味={resolved_flavor}，匹配 {probe_result.get('tables_matched', 0)} 个索引"
                else:
                    ct_summary = f"连接测试失败于「{probe_result.get('stage') or 'unknown'}」：{sanitizer.scrub_text(str(probe_result.get('error') or '未知错误'))[:180]}"

                report["connection_test"] = {
                    "status": ct_status,
                    "summary": ct_summary,
                    "ok": bool(probe_result.get("ok")),
                    "elapsed_ms": elapsed_ct,
                    "auth_method": runtime.auth_method,
                    "tls_enabled": tls.enabled,
                    "tls_verify": tls.verify,
                    "sql_flavor": resolved_flavor,
                    "cursor_paging": updates.get("sql_cursor_paging"),
                    "tables_matched": probe_result.get("tables_matched", 0),
                    "stage": probe_result.get("stage"),
                    "error": sanitizer.scrub_text(str(probe_result.get("error") or "")) if probe_result.get("error") else None,
                    "server": srv,
                    "steps": probe_result.get("steps") or [],
                    "es_indices": probe_result.get("es_indices") or [],
                    "fallbacks": fallbacks_taken,
                    "auto_discovered_note": auto_discovered_note,
                }
            except Exception as exc:
                err_txt = sanitizer.scrub_text(_failure(exc))
                report["connection_test"] = {
                    "status": "failed",
                    "summary": f"连接测试异常：{err_txt}",
                    "ok": False,
                    "elapsed_ms": round((time.monotonic() - t_ct) * 1000.0),
                    "auth_method": runtime.auth_method,
                    "sql_flavor": None,
                    "tables_matched": 0,
                    "error": err_txt,
                    "steps": [],
                    "fallbacks": fallbacks_taken,
                }
        checkpoint()

        # If cluster is completely unreachable or auth failed, mark dependent steps skipped and finish cleanly!
        if not any_http_reachable or auth_failed:
            dep_reason = "未运行：依赖的连接测试失败（集群不可达或认证未通过）"
            report["rest_status"] = "warn" if any_http_reachable else "skipped"
            report["rest_summary"] = dep_reason
            report["indices_status"] = "skipped"
            report["indices_summary"] = dep_reason
            report["knowledge_build"] = {"status": "skipped", "summary": dep_reason, "cleaned_up": True}
            report["queries"] = {"status": "skipped", "summary": dep_reason, "by_index": []}
            checkpoint()
            _emit_progress(opts, f"自检结束（集群不可达或认证未通过），已写入报告：{out_path}")
            return out_path, report

        # Resolve list of concrete target indices from Step 2 & allowlist (so Step 4 still runs even when SQL fails!)
        target_indices: list[str] = []
        for item in (probe_result.get("es_indices") or []):
            nm = item.get("name")
            if isinstance(nm, str) and nm and nm not in target_indices:
                target_indices.append(nm)
        if not target_indices:
            try:
                rules = parse_rules("\n".join(effective_allowlist), kd.allowlist, kd.caps.pseudo_schema)
                c = runtime.client()
                try:
                    try:
                        rels = list_relations(c, ((r.pattern, r.literal) for r in rules), scope=True)
                    except TypeError:
                        rels = list_relations(c, ((r.pattern, r.literal) for r in rules))
                finally:
                    c.close()
                catalog = [(kd.caps.pseudo_schema, n) for n in (*rels.tables, *rels.views)]
                for r in rules:
                    hits = expand_rules([r], catalog, case_sensitive=False, allow_empty=True)
                    for _, nm in hits:
                        if nm not in target_indices:
                            target_indices.append(nm)
                    if not hits and not r.is_wildcard and r.pattern not in target_indices:
                        target_indices.append(r.pattern)
            except Exception:
                for pat in effective_allowlist:
                    if "*" not in pat and "?" not in pat and pat not in target_indices:
                        target_indices.append(pat)

        for idx_name in target_indices:
            sanitizer.register_index(idx_name)

        # Ensure runtime flavor reflects Step 2 result (if established)
        runtime.flavor_name = resolved_flavor
        if probe_result.get("server"):
            runtime.server.update(probe_result["server"])
        if (probe_result.get("connection_updates") or {}).get("sql_cursor_paging") is not None:
            runtime.cursor_paging = bool(probe_result["connection_updates"]["sql_cursor_paging"])

        # Initial heap reading
        hp0 = _read_cluster_heap_percent(runtime, guard)
        if hp0 is not None:
            peak_heap_pct = hp0

        # =====================================================================
        # Step 3: REST interface status table (actively probe every read-only endpoint in _ENDPOINT_ORDER)
        # =====================================================================
        _emit_progress(opts, "步骤 3/7：主动探测全部只读 REST 接口状态与耗时...")
        first_idx = target_indices[0] if target_indices else None
        probe_to = min(10.0, max(3.0, step_budget(30.0)))

        def _probe_if_missing(
            method: str,
            path: str,
            *,
            key_ep: str | None = None,
            body: dict[str, Any] | bytes | None = None,
            headers: dict[str, str] | None = None,
            force: bool = False,
        ) -> None:
            ep = (method.upper(), key_ep or path.partition("?")[0])
            if (not force and ep in guard.endpoints) or remaining_total() < 5.0:
                return
            try:
                _guarded_http_call(runtime, guard, method, path, body=body, headers=headers, timeout_s=probe_to)
            except Exception:
                pass

        # Cluster-level read-only probes
        _probe_if_missing("GET", "/")
        _probe_if_missing("GET", "/_cluster/health")
        _probe_if_missing("GET", "/_cluster/settings?include_defaults=true")
        _probe_if_missing("GET", "/_cat/plugins?format=json&h=component,version")
        _probe_if_missing("GET", "/_nodes/stats/thread_pool,breaker,jvm")
        _probe_if_missing("GET", "/_xpack")
        _probe_if_missing("GET", "/elasticsearch/serverrealm")
        _probe_if_missing("GET", "/_tasks?actions=indices:data/read/*&detailed=false")

        # Index-level read-only probes (when at least one concrete target index is known)
        if first_idx:
            enc = quote(first_idx, safe=",*:")
            _probe_if_missing("GET", f"/_resolve/index/{enc}?expand_wildcards=open,closed", key_ep="/_resolve/index/{index}")
            _probe_if_missing("GET", f"/{enc}/_alias?expand_wildcards=open", key_ep="/{index}/_alias")
            _probe_if_missing("GET", f"/{enc}/_mapping?expand_wildcards=open", key_ep="/{index}/_mapping")
            _probe_if_missing("GET", f"/{enc}/_field_caps?fields=*&expand_wildcards=open", key_ep="/{index}/_field_caps")
            _probe_if_missing("GET", f"/{enc}/_settings?include_defaults=true&flat_settings=true", key_ep="/{index}/_settings")
            _probe_if_missing("GET", f"/{enc}/_stats/docs,store?expand_wildcards=open", key_ep="/{index}/_stats")
            _probe_if_missing("GET", f"/{enc}/_count?expand_wildcards=open", key_ep="/{index}/_count")
            _probe_if_missing(
                "POST",
                f"/{enc}/_search",
                key_ep="/{index}/_search",
                body={"size": 0, "terminate_after": 1, "timeout": "5000ms", "query": {"match_all": {}}},
            )
            _probe_if_missing(
                "POST",
                f"/{enc}/_msearch",
                key_ep="/{index}/_msearch",
                body=b'{}\n{"size":0,"terminate_after":1,"timeout":"5000ms","query":{"match_all":{}}}\n',
                headers={"Content-Type": "application/x-ndjson"},
            )

        # Scroll read-only probe (DELETE /_search/scroll is NEVER probed standalone — only used to clear scrolls we opened)
        _probe_if_missing("POST", "/_search/scroll", body={"scroll": "1m", "scroll_id": "selfcheck_probe"})

        # SQL flavor & cursor close read-only probes (always test ?format=jdbc if not yet observed)
        sample_sql_od = f"SELECT * FROM `{first_idx}` LIMIT 1" if first_idx else "SELECT 1"
        sample_sql_nlpcn = f"SELECT * FROM {first_idx} LIMIT 1" if first_idx else "SELECT 1"
        _probe_if_missing("POST", "/_sql", body={"query": "SELECT 1"})
        _probe_if_missing("POST", "/_sql/close", body={"cursor": ""})
        _probe_if_missing(
            "POST", "/_opendistro/_sql?format=jdbc", key_ep="/_opendistro/_sql",
            body={"query": "SELECT 1"}, force=(guard.jdbc_format_status is None),
        )
        _probe_if_missing("POST", "/_opendistro/_sql/_explain", body={"query": sample_sql_od})
        _probe_if_missing("POST", "/_opendistro/_sql/close", body={"cursor": ""})
        _probe_if_missing("POST", "/_plugins/_sql", body={"query": "SELECT 1"})
        _probe_if_missing("POST", "/_plugins/_sql/close", body={"cursor": ""})
        _probe_if_missing("POST", "/_nlpcn/sql", body={"sql": sample_sql_nlpcn})
        _probe_if_missing("POST", "/_nlpcn/sql/explain", body={"sql": sample_sql_nlpcn})
        _probe_if_missing("POST", "/_sql/_explain", body={"sql": sample_sql_nlpcn})

        # Step 3 summary & core-vs-optional classification are computed uniformly inside _rebuild_summary()
        checkpoint()

        # =====================================================================
        # Step 4: Per-index discovery (exact「保存」path), scale, mapping & stats
        # =====================================================================
        _emit_progress(opts, f"步骤 4/7：逐索引检查结构与统计（共 {len(target_indices)} 个索引）...")
        readable_indices: list[dict[str, Any]] = []
        for pos, idx_name in enumerate(target_indices, 1):
            if remaining_total() < 15.0:
                report["indices"].append({
                    "name": idx_name, "status": "skipped",
                    "error": "达到总时长上限，未继续检查该索引", "notes": [],
                })
                checkpoint()
                continue
            _emit_progress(opts, f"  索引 [{pos}/{len(target_indices)}] {idx_name}：字段发现与统计...")
            idx_deadline = time.monotonic() + step_budget()
            idx_rec: dict[str, Any] = {
                "name": idx_name,
                "status": "ok",
                "columns_found": 0,
                "mapping_leaf_fields": None,
                "columns_source": None,
                "discovery_ms": None,
                "doc_count": None,
                "shards": None,
                "store_bytes": None,
                "max_result_window": None,
                "frozen": False,
                "source_disabled": False,
                "aliases": [],
                "analyzed_text_fields": {},
                "skipped_types": {},
                "raw_properties": {},
                "field_stats": {},
                "notes": [],
                "error": None,
            }
            client = runtime.client()
            try:
                t_disc = time.monotonic()
                # 4.0 Fast closed-index / permission check via _count before running full discovery
                # so closed indices short-circuit cleanly in <1s instead of retrying SQL/search fallbacks.
                count_err: Exception | None = None
                is_closed_idx = False
                try:
                    idx_rec["doc_count"] = read_document_count(client, idx_name, flavor=resolved_flavor)
                except Exception as exc:
                    count_err = exc
                    if isinstance(exc, EsError) and (
                        (exc.kinds() & {"index_closed_exception", "indexclosedexception"})
                        or "目标索引已关闭" in str(exc)
                        or "index_closed_exception" in str(exc).lower()
                    ):
                        is_closed_idx = True
                if is_closed_idx:
                    idx_rec["closed"] = True
                    idx_rec["status"] = "warn"
                    idx_rec["discovery_ms"] = round((time.monotonic() - t_disc) * 1000.0, 1)
                    idx_rec["notes"].append(f"索引已关闭（index_closed_exception），已停止继续检查该索引：{_failure(count_err)}")
                else:
                    # 4.1 Real 「保存」 field discovery path: mapping.read_table
                    shape = read_table(client, idx_name, flavor=resolved_flavor)
                    idx_rec["discovery_ms"] = round((time.monotonic() - t_disc) * 1000.0, 1)
                    idx_rec["columns_found"] = len(shape.columns)
                    idx_rec["mapping_leaf_fields"] = getattr(shape, "mapping_fields", None)
                    idx_rec["columns_source"] = getattr(shape, "columns_source", None)
                    idx_rec["source_disabled"] = bool(getattr(shape, "source_disabled", False))
                    idx_rec["analyzed_text_fields"] = dict(getattr(shape, "analyzed_text_fields", {}) or {})
                    idx_rec["skipped_types"] = dict(getattr(shape, "skipped_types", {}) or {})
                    if getattr(shape, "discovery", None):
                        idx_rec["notes"].extend(shape.discovery)
                    if getattr(shape, "visibility_note", None):
                        idx_rec["notes"].append(shape.visibility_note)
                    if getattr(shape, "visibility_unverified", None):
                        idx_rec["notes"].append(shape.visibility_unverified)
                        idx_rec["status"] = "warn"
                    if idx_rec["columns_source"] and idx_rec["columns_source"] != "field_caps":
                        if idx_rec["columns_source"] == "mapping":
                            idx_rec["notes"].append("已改用 _mapping 发现字段")
                        else:
                            idx_rec["notes"].append(f"已改用 {idx_rec['columns_source']} 发现字段")
                    if idx_rec["source_disabled"]:
                        idx_rec["notes"].append("索引禁用了 _source 字段")
                        idx_rec["status"] = "warn"
                    for col in shape.columns:
                        sanitizer.register_field(col["name"])

                    def _call_opt(op_name: str) -> Any:
                        op_val = getattr(Op, op_name, None)
                        if op_val is None:
                            return None
                        try:
                            return client.call(op_val, index=idx_name, retry_window_s=0)
                        except TypeError:
                            return client.call(op_val, index=idx_name)

                    # 4.2 Exact doc count error note (already attempted in 4.0)
                    if count_err is not None:
                        idx_rec["notes"].append(f"文档计数失败：{_failure(count_err)}")
                        idx_rec["status"] = "warn"
                        if (not shape.columns and isinstance(count_err, EsError)
                                and (count_err.status == 403 or "security" in " ".join(count_err.kinds()))):
                            idx_rec["unreadable"] = True

                    # 4.3 Shards & store size
                    try:
                        st_resp = _call_opt("INDEX_STATS")
                        if st_resp is not None and st_resp.body and (_failed_shards(st_resp.body) or 0) == 0:
                            idx_rec["store_bytes"] = _result_stat(st_resp.body, "store", "size_in_bytes")
                            sh = st_resp.body.get("_shards")
                            if isinstance(sh, Mapping) and isinstance(sh.get("total"), int):
                                idx_rec["shards"] = sh["total"]
                    except Exception as exc:
                        idx_rec["notes"].append(f"索引统计未读到：{_failure(exc)}")

                    # 4.4 Settings (max_result_window, frozen)
                    try:
                        set_resp = _call_opt("INDEX_SETTINGS")
                        for _k, sbody in ((set_resp.body if set_resp is not None else None) or {}).items():
                            if isinstance(sbody, Mapping):
                                win = _setting_value(sbody, "settings") or _setting_value(sbody, "defaults")
                                if win is not None and str(win).isdigit():
                                    idx_rec["max_result_window"] = int(win)
                                if _frozen_flag(sbody):
                                    idx_rec["frozen"] = True
                                    idx_rec["status"] = "warn"
                                    idx_rec["notes"].append("索引处于冻结状态（index.frozen=true）")
                    except Exception as exc:
                        idx_rec["notes"].append(f"索引设置未读到：{_failure(exc)}")

                    # 4.5 Aliases
                    try:
                        al_resp = _call_opt("ALIASES")
                        aliases: list[str] = []
                        for _k, abody in ((al_resp.body if al_resp is not None else None) or {}).items():
                            if isinstance(abody, Mapping) and isinstance(abody.get("aliases"), Mapping):
                                aliases.extend(abody["aliases"].keys())
                        idx_rec["aliases"] = sorted(set(aliases))
                        for a in idx_rec["aliases"]:
                            sanitizer.register_index(a)
                    except Exception:
                        pass

                    # 4.6 Mapping structure + bounded per-field statistics
                    raw_props: dict[str, Any] = {}
                    fields_meta: list[dict[str, Any]] = []
                    try:
                        mp_resp = _call_opt("MAPPING")
                        raw_props, fields_meta, src_dis = _extract_mapping_metadata((mp_resp.body if mp_resp is not None else None) or {})
                        idx_rec["raw_properties"] = raw_props
                        if src_dis:
                            idx_rec["source_disabled"] = True
                        for fm in fields_meta:
                            sanitizer.register_field(fm["name"])
                    except Exception as exc:
                        idx_rec["notes"].append(f"映射详情未读到：{_failure(exc)}")

                    if not shape.columns and (idx_rec["doc_count"] or 0) > 0:
                        idx_rec["status"] = "failed"
                        idx_rec["error"] = "索引非空但未能发现可查询字段"
                    elif not shape.columns and idx_rec["doc_count"] == 0:
                        idx_rec["status"] = "warn"
                        idx_rec["notes"].append("空索引（0 条文档、0 个字段）")
                    elif fields_meta and (idx_rec["doc_count"] or 0) > 0:
                        fstats, fnotes = _collect_field_stats(
                            runtime, guard, idx_name, idx_rec["doc_count"], fields_meta,
                            step_deadline=idx_deadline,
                        )
                        idx_rec["field_stats"] = fstats
                        idx_rec["notes"].extend(fnotes)
                        if fnotes:
                            idx_rec["status"] = "warn"
                            if any(any(k in n for k in ("单步时限", "跳过剩余", "压力", "超时", "Timeout")) for n in fnotes):
                                idx_rec["partial"] = True
                    elif shape.columns and idx_rec["doc_count"] is None:
                        idx_rec["status"] = "warn"
                        idx_rec["partial"] = True
                        idx_rec["notes"].append("文档数未能读到完整基线（可能因缺片或权限不足），已跳过字段存在率与基数统计")

                    # Track readable indices for Steps 5 & 6
                    if shape.columns:
                        readable_indices.append({
                            "name": idx_name,
                            "shape": shape,
                            "doc_count": idx_rec["doc_count"],
                            "source_disabled": idx_rec["source_disabled"],
                            "fields_meta": fields_meta,
                            "field_stats": idx_rec["field_stats"],
                        })
            except Exception as exc:
                idx_rec["status"] = "failed"
                idx_rec["error"] = sanitizer.scrub_text(_failure(exc))
            finally:
                client.close()

            hp = _read_cluster_heap_percent(runtime, guard)
            if hp is not None:
                peak_heap_pct = hp if peak_heap_pct is None else max(peak_heap_pct, hp)
            report["indices"].append(idx_rec)
            checkpoint()

        # =====================================================================
        # Step 5: Isolated data-side Knowledge Base build (real Builder)
        # =====================================================================
        _emit_progress(opts, "步骤 5/7：在临时隔离目录运行知识库数据侧构建...")
        all_indices_skipped_timeout = bool(report["indices"]) and all(
            x.get("status") == "skipped"
            and any(k in str(x.get("error") or "") for k in ("总时长上限", "超时", "时限"))
            for x in report["indices"]
        )
        if remaining_total() < 20.0 or all_indices_skipped_timeout:
            report["knowledge_build"] = {
                "status": "skipped",
                "summary": "未运行：达到总时长上限",
                "cleaned_up": True,
            }
        elif not readable_indices:
            report["knowledge_build"] = {
                "status": "skipped",
                "summary": "未运行：依赖的索引发现未找到可读索引",
                "cleaned_up": True,
            }
        elif not sql_working:
            report["knowledge_build"] = {
                "status": "skipped",
                "summary": "未运行：依赖的连接测试 SQL 阶段失败",
                "cleaned_up": True,
            }
        else:
            t_kb = time.monotonic()
            kb_tmp = Path(tempfile.mkdtemp(prefix="rubik_selfcheck_kb_"))
            kb_warnings: list[str] = []
            kb_events: list[str] = []
            builder = None
            kb_budget_s = _compute_step5_budget_s(remaining_total(), step_budget(), len(readable_indices))
            kb_deadline = time.monotonic() + kb_budget_s
            try:
                class _SelfCheckObserver(BuildObserver):
                    def info(self, phase: str, message: str, **payload: Any) -> None:
                        if len(kb_events) < 30:
                            kb_events.append(f"[{phase}] {message}")

                    def warn(self, phase: str, message: str, **payload: Any) -> None:
                        kb_warnings.append(f"[{phase}] {message}")

                kb_conn = dict(effective_spec.connection)
                kb_conn["sql_flavor_resolved"] = resolved_flavor
                kb_spec = SourceSpec(
                    kind="elasticsearch",
                    connection=kb_conn,
                    allowlist=tuple(r["name"] for r in readable_indices),
                )
                kb_inp = BuildInput(
                    source_id="selfcheck_tmp",
                    kind="elasticsearch",
                    spec=kb_spec,
                    options={
                        "database_max_concurrency": 1,
                        "load_throttle": False,
                        "sample_row_threshold": 5_000_000,
                        "sample_size": 1000,
                    },
                    knowledge_root=kb_tmp,
                    version=1,
                    embedding_model_id="selfcheck_skipped",
                    embedding_model_name="selfcheck_skipped",
                    dimension=8,
                    embed=lambda _t: [0.0] * 8,
                    embed_many=None,
                    profile_client=None,
                    profile_timeout_s=10.0,
                    sql_timeout_s=max(10.0, min(60.0, step_budget(60.0))),
                    descriptions_dir=None,
                    rules_path=None,
                    previous_rules=[],
                    generate_descriptions=False,
                    reuse_database_readings=False,
                )
                builder = Builder(
                    kb_inp,
                    progress=lambda _p, _pct, _m: None,
                    cancelled=lambda: time.monotonic() > kb_deadline or guard.pressure_skip_heavy,
                    observer=_SelfCheckObserver(),
                )
                # Data-side only: connect -> introspect -> statistics (skip model-dependent profile/embedding/write/publish)
                builder.phases = ["connect", "introspect", "statistics"]
                skipped_substeps = [
                    "profile（需要对话模型，已跳过）",
                    "embedding（需要向量模型，已跳过）",
                    "write / verify / publish（依赖向量生成，已跳过）",
                ]
                asyncio.run(builder.run())
                elapsed_kb = round((time.monotonic() - t_kb) * 1000.0, 1)
                all_warns = list(dict.fromkeys([*kb_warnings, *builder.warnings]))
                expected_notes = [w for w in all_warns if _is_expected_kb_stat_skip(w)]
                real_warns = [w for w in all_warns if w not in expected_notes]
                kb_summary = (
                    f"临时知识库数据侧构建完成（{elapsed_kb / 1000.0:.1f} 秒，{len(readable_indices)} 个索引，已跳过模型步骤"
                    + (f"；{len(expected_notes)} 列按类型预期跳过统计" if expected_notes else "")
                    + "）"
                    + (f"，含 {len(real_warns)} 条告警" if real_warns else "")
                )
                report["knowledge_build"] = {
                    "status": "warn" if real_warns else "ok",
                    "summary": kb_summary,
                    "elapsed_ms": elapsed_kb,
                    "budget_s": round(kb_budget_s, 1),
                    "tables_built": len(readable_indices),
                    "columns_built": sum(len(r["shape"].columns) for r in readable_indices),
                    "phases_executed": ["connect", "introspect", "statistics"],
                    "skipped_substeps": skipped_substeps,
                    "warnings": [sanitizer.scrub_text(w) for w in real_warns[:20]],
                    "info_notes": [sanitizer.scrub_text(n) for n in expected_notes[:30]],
                    "cleaned_up": True,
                }
            except Exception as exc:
                elapsed_kb = round((time.monotonic() - t_kb) * 1000.0, 1)
                is_cancel_or_timeout = (
                    type(exc).__name__ == "BuildCancelled"
                    or time.monotonic() > kb_deadline
                    or guard.pressure_skip_heavy
                )
                if is_cancel_or_timeout:
                    reason_txt = (
                        guard.pressure_skip_reason
                        if guard.pressure_skip_heavy
                        else f"达到知识库构建时限（{kb_budget_s:.0f} 秒），已跳过剩余统计并继续后续步骤"
                    )
                    report["knowledge_build"] = {
                        "status": "warn",
                        "summary": f"临时知识库数据侧构建未完成：{reason_txt}",
                        "elapsed_ms": elapsed_kb,
                        "budget_s": round(kb_budget_s, 1),
                        "tables_built": len(readable_indices),
                        "columns_built": sum(len(r["shape"].columns) for r in readable_indices),
                        "timed_out": not guard.pressure_skip_heavy,
                        "skipped_substeps": ["profile（需要对话模型，已跳过）", "embedding（需要向量模型，已跳过）"],
                        "warnings": [sanitizer.scrub_text(reason_txt)],
                        "cleaned_up": True,
                    }
                else:
                    err_txt = sanitizer.scrub_text(_failure(exc))
                    report["knowledge_build"] = {
                        "status": "failed",
                        "summary": f"临时知识库数据侧构建失败：{err_txt}",
                        "elapsed_ms": elapsed_kb,
                        "tables_built": 0,
                        "columns_built": 0,
                        "skipped_substeps": ["profile（需要对话模型，已跳过）", "embedding（需要向量模型，已跳过）"],
                        "error": err_txt,
                        "cleaned_up": True,
                    }
            finally:
                if builder is not None:
                    for close_fn in (
                        getattr(builder, "close_source", None),
                        getattr(getattr(builder, "cache", None), "close", None),
                    ):
                        if callable(close_fn):
                            try:
                                close_fn()
                            except Exception:
                                pass
                    builder = None
                shutil.rmtree(kb_tmp, ignore_errors=True)
                if kb_tmp.exists():
                    import gc
                    gc.collect()
                    shutil.rmtree(kb_tmp, ignore_errors=True)
                if isinstance(report.get("knowledge_build"), dict):
                    report["knowledge_build"]["cleaned_up"] = not kb_tmp.exists()
        checkpoint()

        # =====================================================================
        # Step 6: 12 Query shapes through product's real execution paths
        # =====================================================================
        _emit_progress(opts, "步骤 6/7：通过产品真实执行路径运行全形态查询自检...")
        non_empty_readable = [r for r in readable_indices if r["doc_count"] is None or r["doc_count"] > 0]
        # Order largest indices first so the primary customer-scale index is always tested
        non_empty_readable.sort(key=lambda r: -1 if r["doc_count"] is None else int(r["doc_count"]), reverse=True)
        query_targets = non_empty_readable[:opts.query_index_cap]

        def _run_non_sql_only_queries(sql_skip_reason: str, summary_note: str, sql_case_status: str = "skipped") -> None:
            by_idx_res: list[dict[str, Any]] = []
            q_conn_local = dict(spec.connection)
            q_conn_local["sql_flavor_resolved"] = resolved_flavor
            for item in query_targets:
                idx_name = item["name"]
                cases: list[dict[str, Any]] = []
                for cname in (
                    "total_count", "filtered_keyword_count", "group_by_keyword",
                    "group_by_multi_sort", "distinct_count", "text_search",
                    "nested_query", "sort_with_limit", "detail_past_10k", "export_200k",
                ):
                    cases.append({
                        "name": cname, "status": sql_case_status, "elapsed_ms": 0, "row_count": None,
                        "detail": sql_skip_reason,
                    })
                # Independent native date histogram & value probe always run even when SQL is unavailable
                cases.append(_run_date_histogram_case(runtime, idx_name, item["field_stats"], max(10.0, step_budget(30.0)), sanitizer))
                cases.append(_run_value_probe_case(runtime, guard, sanitizer, idx_name, item, q_conn_local, max(10.0, step_budget(20.0))))
                picks_non_sql = _pick_fields_for_queries(item)
                by_idx_res.append({
                    "index": idx_name,
                    "status": "warn",
                    "skipped_udf_fields": picks_non_sql["skipped_udf_fields"],
                    "cases": cases,
                })
                report["queries"] = _summarize_queries(by_idx_res, note=summary_note)
                checkpoint()

        if remaining_total() < 15.0 or all_indices_skipped_timeout:
            report["queries"] = {
                "status": "skipped",
                "summary": "未运行：达到总时长上限",
                "by_index": [],
            }
        elif not query_targets:
            report["queries"] = {
                "status": "skipped",
                "summary": "未运行：没有可读且非空的索引",
                "by_index": [],
            }
        elif not sql_working:
            _run_non_sql_only_queries(
                "未运行：依赖的连接测试 SQL 阶段失败",
                "SQL 类查询因依赖连接测试 SQL 失败而跳过，原生按日计数与取值探测已独立执行",
            )
        else:
            q_conn = dict(effective_spec.connection)
            q_conn["sql_flavor_resolved"] = resolved_flavor
            by_index_results: list[dict[str, Any]] = []
            handle = None
            init_err_txt: str | None = None
            try:
                sql_to = max(10.0, min(60.0, step_budget(60.0)))
                handle = _open_db_compat(
                    q_conn, timeout_s=sql_to,
                    source_key="selfcheck_queries", max_connections=1, isolated=True,
                    source_allowlist=tuple(r["name"] for r in query_targets),
                )
                if DatabaseConcurrency is not None and hasattr(handle.runtime, "build_concurrency"):
                    handle.runtime.build_concurrency = _make_single_concurrency()
                # Never send _cancel probes during read-only selfcheck (also exposes #186 on old packages!)
                handle.runtime.can_cancel = False
                if probe_result.get("server"):
                    handle.runtime.server.update(probe_result["server"])
                if (probe_result.get("connection_updates") or {}).get("sql_cursor_paging") is not None:
                    handle.runtime.cursor_paging = bool(probe_result["connection_updates"]["sql_cursor_paging"])
            except Exception as exc:
                init_err_txt = sanitizer.scrub_text(_failure(exc))

            if handle is None:
                # SQL handle init failed: never drop independent non-SQL checks (daily_histogram_30d, value_probe)
                _run_non_sql_only_queries(
                    f"SQL 句柄初始化失败：{init_err_txt}",
                    f"SQL 句柄初始化失败（{init_err_txt}），原生按日计数与取值探测已独立执行",
                    sql_case_status="failed",
                )
            else:
                try:
                    for item in query_targets:
                        if remaining_total() < 15.0:
                            by_index_results.append({
                                "index": item["name"], "status": "skipped",
                                "cases": [{"name": "all", "status": "skipped", "detail": "未运行：达到总时长上限"}],
                            })
                            continue
                        doc_label = f"{item['doc_count']:,}" if isinstance(item.get("doc_count"), int) else "文档数未知"
                        _emit_progress(opts, f"  查询自检索引 {item['name']}（{doc_label}）...")
                        idx_q = _run_index_queries(
                            handle, runtime, guard, sanitizer, effective_spec, item,
                            flavor=resolved_flavor,
                            step_timeout_s=step_budget(),
                            max_export_rows=opts.max_export_rows,
                        )
                        by_index_results.append(idx_q)
                        hp = _read_cluster_heap_percent(runtime, guard)
                        if hp is not None:
                            peak_heap_pct = hp if peak_heap_pct is None else max(peak_heap_pct, hp)
                        report["queries"] = _summarize_queries(by_index_results)
                        checkpoint()
                finally:
                    try:
                        handle.dispose()
                    except Exception:
                        pass
                if by_index_results:
                    report["queries"] = _summarize_queries(by_index_results)
        checkpoint()

    # Final heap check & clean finish
    _emit_progress(opts, f"步骤 7/7：汇总运行遥测并落盘最终报告：{out_path}")
    checkpoint()
    return out_path, report


def _summarize_queries(by_index: list[dict[str, Any]], *, note: str | None = None) -> dict[str, Any]:
    if not by_index:
        return {"status": "skipped", "summary": "未运行查询自检", "by_index": []}
    for x in by_index:
        c_list = x.get("cases") or []
        if not c_list or all(c.get("status") == "skipped" for c in c_list):
            x["status"] = "skipped"
        elif any(c.get("status") == "failed" for c in c_list):
            x["status"] = "failed"
        elif any(c.get("status") == "warn" for c in c_list) or any(_is_abnormal_query_skip(c) for c in c_list):
            x["status"] = "warn"
        else:
            x["status"] = "ok"
    all_cases = [c for x in by_index for c in (x.get("cases") or [])]
    total_cases = len(all_cases)
    failed = sum(1 for c in all_cases if c.get("status") == "failed")
    warned = sum(1 for c in all_cases if c.get("status") == "warn")
    passed = sum(1 for c in all_cases if c.get("status") == "ok")
    skipped = sum(1 for c in all_cases if c.get("status") == "skipped")
    abnormal_skipped = [c for c in all_cases if _is_abnormal_query_skip(c)]
    skip_suffix = f"，未运行 {skipped}" if skipped else ""
    if total_cases == 0 or skipped == total_cases:
        st = "skipped"
        reasons = list(dict.fromkeys(str(c.get("detail") or "未说明") for c in all_cases))
        reason_txt = f"（原因：{'；'.join(reasons[:2])}）" if reasons else ""
        msg = f"共 {len(by_index)} 个索引 {total_cases} 项查询全部未运行{reason_txt}"
    elif failed:
        st = "failed"
        msg = f"共 {len(by_index)} 个索引 {total_cases} 项查询：通过 {passed}，警告 {warned}，失败 {failed}{skip_suffix}"
    elif warned or abnormal_skipped:
        st = "warn"
        msg = f"共 {len(by_index)} 个索引 {total_cases} 项查询：通过 {passed}，警告 {warned}{skip_suffix}"
    else:
        st = "ok"
        if skipped:
            msg = f"共 {len(by_index)} 个索引 {total_cases} 项查询：通过 {passed}，不适用/未运行 {skipped}"
        else:
            msg = f"共 {len(by_index)} 个索引 {total_cases} 项查询，全部通过"
    if note:
        msg = f"{msg}（{note}）"
    res: dict[str, Any] = {"status": st, "summary": msg, "by_index": by_index}
    if note:
        res["note"] = note
    return res


def _is_udf_field(name: str) -> bool:
    """MRS OpenDistro SQL rejects identifiers prefixed with UDF_ during lexing/parsing."""
    return any(seg.casefold().startswith("udf_") for seg in str(name or "").split("."))


def _pick_fields_for_queries(item: dict[str, Any]) -> dict[str, Any]:
    fstats: dict[str, dict[str, Any]] = item.get("field_stats") or {}
    cols = {c["name"] for c in item["shape"].columns}
    skipped_udf = sorted({c for c in cols if _is_udf_field(c)} | {fn for fn in fstats if _is_udf_field(fn)})
    kw_candidates = []
    date_candidates = []
    num_candidates = []
    text_candidates = []
    nested_candidates = []

    for name, fs in fstats.items():
        if name not in cols or _is_udf_field(name):
            continue
        if fs.get("enabled") is False or fs.get("index") is False:
            continue
        ftype = fs.get("type") or ""
        share = fs.get("share") if isinstance(fs.get("share"), (int, float)) else 0.0
        card = fs.get("cardinality")
        if fs.get("nested_path"):
            if ftype in ("keyword", "long", "integer", "double", "float", "date"):
                nested_candidates.append((share, name, fs))
            continue
        if ftype == "keyword" and fs.get("doc_values") is not False:
            kw_candidates.append((share, card if isinstance(card, int) else 999999, name, fs))
        elif ftype in ("date", "date_nanos") and fs.get("doc_values") is not False:
            date_candidates.append((share, name, fs))
        elif ftype in ("long", "integer", "double", "float", "short") and fs.get("doc_values") is not False:
            num_candidates.append((share, name, fs))
        elif ftype in ("text", "match_only_text", "search_as_you_type"):
            has_ik = "ik" in str(fs.get("analyzer") or "").lower() or "ik" in str(fs.get("search_analyzer") or "").lower()
            text_candidates.append((1 if has_ik else 0, share, name, fs))

    # Prefer high-presence keyword field; for group_by prefer low-medium cardinality (2..20)
    kw_candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    kw_group = sorted(
        kw_candidates,
        key=lambda x: (0 if (2 <= x[1] <= 20 and x[0] >= 0.5) else 1, -x[0], x[1], x[2]),
    )
    date_candidates.sort(key=lambda x: (-x[0], x[1]))
    num_candidates.sort(key=lambda x: (-x[0], x[1]))
    text_candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
    nested_candidates.sort(key=lambda x: (-x[0], x[1]))

    # Fallback to shape columns if field_stats was empty/skipped (still excluding UDF_ fields)
    non_udf_shape_cols = [c for c in item["shape"].columns if not _is_udf_field(c["name"])]
    if not kw_candidates:
        for c in non_udf_shape_cols:
            tname = str(c["type"]).upper()
            if "VARCHAR" in tname or "STRING" in tname:
                kw_candidates.append((0.0, 999, c["name"], {}))
                kw_group.append((0.0, 999, c["name"], {}))
                break
    if not text_candidates:
        for c in non_udf_shape_cols:
            if "TEXT" in str(c["type"]).upper():
                text_candidates.append((0, 0.0, c["name"], {}))
                break
    if not num_candidates:
        for c in non_udf_shape_cols:
            tname = str(c["type"]).upper()
            if any(k in tname for k in ("INT", "FLOAT", "DOUBLE", "NUM")):
                num_candidates.append((0.0, c["name"], {}))
                break
    if not date_candidates:
        for c in non_udf_shape_cols:
            if "DATE" in str(c["type"]).upper() or "TIME" in str(c["type"]).upper():
                date_candidates.append((0.0, c["name"], {}))
                break

    return {
        "keyword_filter": kw_candidates[0][2] if kw_candidates else None,
        "keyword_group": kw_group[0][2] if kw_group else None,
        "keyword_group_meta": kw_group[0][3] if kw_group else {},
        "date": date_candidates[0][1] if date_candidates else None,
        "date_meta": date_candidates[0][2] if date_candidates else {},
        "numeric": num_candidates[0][1] if num_candidates else None,
        "text": text_candidates[0][2] if text_candidates else None,
        "nested": nested_candidates[0][1] if nested_candidates else None,
        "detail_cols": [x for x in (
            num_candidates[0][1] if num_candidates else None,
            kw_candidates[0][2] if kw_candidates else None,
        ) if x][:2] or ([non_udf_shape_cols[0]["name"]] if non_udf_shape_cols else []),
        "skipped_udf_fields": skipped_udf,
    }


def _run_date_histogram_case(
    runtime: EsRuntime,
    index: str,
    field_stats: Mapping[str, Mapping[str, Any]],
    timeout_s: float,
    sanitizer: SelfCheckSanitizer,
) -> dict[str, Any]:
    date_field = None
    max_date = None
    for fn, fs in field_stats.items():
        if _is_udf_field(fn):
            continue
        if fs.get("type") in ("date", "date_nanos") and fs.get("max_date") and not fs.get("nested_path"):
            date_field = fn
            max_date = fs["max_date"]
            break
    if count_documents_by_date is None:
        return {"name": "daily_histogram_30d", "status": "warn", "elapsed_ms": 0, "row_count": None,
                "detail": "告警：当前旧版引擎缺少原生按日文档计数模块（date_counts），无法校验按日直方图口径"}
    if not date_field or not max_date:
        return {"name": "daily_histogram_30d", "status": "skipped", "elapsed_ms": 0, "row_count": None,
                "detail": "跳过：未找到带有效日期范围的 date 字段"}
    t0 = time.monotonic()
    try:
        end_dt = dt.datetime.fromisoformat(max_date.replace("Z", "+00:00")) + dt.timedelta(seconds=1)
        start_dt = end_dt - dt.timedelta(days=30)
        start_s = start_dt.astimezone(dt.UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
        end_s = end_dt.astimezone(dt.UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
        daily = count_documents_by_date(runtime, index, date_field, start_s, end_s, group_by_day=True, time_zone="UTC")
        total = count_documents_by_date(runtime, index, date_field, start_s, end_s, group_by_day=False, time_zone="UTC")
        day_sum = sum(int(b["n"]) for b in daily)
        range_total = int(total[0]["n"]) if total else 0
        consistent = (day_sum == range_total)
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {
            "name": "daily_histogram_30d",
            "status": "ok" if consistent else "failed",
            "elapsed_ms": elapsed_ms,
            "row_count": len(daily),
            "consistency_ok": consistent,
            "possibly_truncated": False,
            "failed_shards": False,
            "timed_out": False,
            "detail": f"最近 30 天共 {len(daily)} 天，按日合计={day_sum}，区间总数={range_total}",
        }
    except Exception as exc:
        return {
            "name": "daily_histogram_30d",
            "status": "failed",
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "row_count": None,
            "consistency_ok": False,
            "failed_shards": "partial_shard" in str(exc).lower() or "分片" in str(exc),
            "timed_out": isinstance(exc, (EsTimeout, TimeoutError)),
            "detail": sanitizer.scrub_text(_failure(exc)),
        }


def _run_value_probe_case(
    runtime: EsRuntime,
    guard: SelfCheckGuard,
    sanitizer: SelfCheckSanitizer,
    index: str,
    item: dict[str, Any],
    conn_cfg: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    from types import SimpleNamespace
    from ....hb.value_probe_source import probe_value

    picks = _pick_fields_for_queries(item)
    probe_field = picks["text"] or picks["keyword_filter"]
    if not probe_field:
        return {"name": "value_probe", "status": "skipped", "elapsed_ms": 0, "row_count": None,
                "detail": "跳过：未找到适合取值探测的文本或 keyword 字段"}
    fmeta = (item.get("field_stats") or {}).get(probe_field) or {}
    dtype_orig = "TEXT" if (fmeta.get("type") in ("text", "match_only_text", "search_as_you_type") or probe_field == picks["text"]) else "KEYWORD"
    timeout_s = max(5.0, float(timeout_s))
    sample_val = _pick_sample_scalar(runtime, guard, sanitizer, index, probe_field, min(8.0, timeout_s))
    token = sample_val[:4] if sample_val and len(sample_val) >= 2 else "test"
    sanitizer.add_doc_value(token)

    t0 = time.monotonic()
    # Use a fresh isolated runtime with can_cancel=False so ZERO _cancel requests are ever issued
    try:
        rt_copy = EsRuntime(
            connection=conn_cfg, kd=runtime.kd, timeout_s=min(15.0, timeout_s),
            source_key="selfcheck_vp", tls=runtime.tls, source_allowlist=(index,),
        )
    except TypeError:
        rt_copy = EsRuntime(
            connection=conn_cfg, kd=runtime.kd, timeout_s=min(15.0, timeout_s),
            source_key="selfcheck_vp", tls=runtime.tls,
        )
    rt_copy.flavor_name = runtime.flavor_name
    rt_copy.can_cancel = False
    if DatabaseConcurrency is not None:
        rt_copy.build_concurrency = _make_single_concurrency()
    source_obj = SimpleNamespace(
        kind="elasticsearch",
        sql_timeout_s=min(15.0, timeout_s),
        match_visible=lambda _t: True,
        _handle=SimpleNamespace(runtime=rt_copy, secrets=()),
    )
    try:
        res = probe_value(
            source_obj,
            {"table_name": f"es.{index}", "name": probe_field, "datatype_orig": dtype_orig},
            token, 5, min(15.0, timeout_s),
            query=lambda *_a, **_kw: {"rows": [], "error": "selfcheck_no_sql_fallback"},
        )
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        if res is None:
            return {
                "name": "value_probe", "status": "warn", "elapsed_ms": elapsed_ms, "row_count": 0,
                "detail": "取值探测返回 None（当前版本对该类型回退到 SQL LIKE，未启用有界原生探测）",
            }
        # Register any returned candidate strings with sanitizer so they never appear anywhere
        for r in res.get("rows") or []:
            if isinstance(r, Mapping):
                sanitizer.add_doc_value(r.get("v"))
        if res.get("error"):
            return {
                "name": "value_probe", "status": "failed", "elapsed_ms": elapsed_ms, "row_count": 0,
                "detail": f"取值探测报错：{sanitizer.scrub_text(str(res['error']))}",
            }
        if res.get("skipped"):
            tasks_rec = guard.endpoints.get(("GET", "/_tasks"))
            tasks_st = tasks_rec.get("status") if isinstance(tasks_rec, Mapping) else None
            extra_403 = f"（GET /_tasks 返回 HTTP {tasks_st}）" if isinstance(tasks_st, int) and tasks_st >= 400 else ""
            return {
                "name": "value_probe", "status": "warn", "elapsed_ms": elapsed_ms, "row_count": 0,
                "detail": f"取值探测被跳过（{res['skipped']}）：当前版本需要任务取消权限才能执行取值探测{extra_403}",
            }
        return {
            "name": "value_probe", "status": "ok", "elapsed_ms": elapsed_ms,
            "row_count": len(res.get("rows") or []),
            "possibly_truncated": bool(res.get("truncated", False)),
            "failed_shards": False,
            "timed_out": False,
            "detail": f"命中 {len(res.get('rows') or [])} 个候选值（方式={res.get('via')}/{res.get('method')}，候选值已脱敏）",
        }
    except Exception as exc:
        return {
            "name": "value_probe", "status": "failed",
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "row_count": None,
            "detail": sanitizer.scrub_text(_failure(exc)),
        }


def _select_export_slice(
    runtime: EsRuntime,
    guard: SelfCheckGuard,
    sanitizer: SelfCheckSanitizer,
    index: str,
    item: dict[str, Any],
    flavor: str,
    max_export_rows: int,
    timeout_s: float,
) -> tuple[str, int, str] | None:
    """Choose a deterministic slice up to max_export_rows (preferring >10,000 rows) without hardcoding."""
    picks = _pick_fields_for_queries(item)
    cols_sql = ", ".join(_quote_ident(c, flavor) for c in picks["detail_cols"])
    tbl = _table_ref(index, flavor)
    total = int(item["doc_count"] or 0)
    if total <= 0:
        return None
    if total <= max_export_rows:
        return f"SELECT {cols_sql} FROM {tbl}", total, "全表导出"

    # 1. Prefer any indexed field whose exact doc_count is already in (10000, max_export_rows].
    # Prefer keyword fields first because OpenDistro SQL compiles equality (= 'val') into an
    # indexed term query, whereas IS NOT NULL compiles into a full-index Java script scan.
    best_field = None
    best_meta: dict[str, Any] = {}
    best_rank = (-1, -1)
    for fn, fs in (item.get("field_stats") or {}).items():
        if _is_udf_field(fn):
            continue
        if fs.get("nested_path") or fs.get("enabled") is False or fs.get("index") is False or fs.get("type") == "alias":
            continue
        pdocs = fs.get("present_docs")
        if isinstance(pdocs, int) and 10_001 <= pdocs <= max_export_rows:
            is_kw = 1 if fs.get("type") in ("keyword", "constant_keyword") else 0
            rank = (is_kw, pdocs)
            if rank > best_rank:
                best_field = fn
                best_meta = fs
                best_rank = rank
    if best_field:
        # For keyword fields, prefer indexed equality (= 'val') over IS NOT NULL:
        # OpenDistro SQL compiles IS NOT NULL into a full-index Java script scan,
        # whereas equality compiles into a fast indexed term query.
        if best_meta.get("type") in ("keyword", "constant_keyword"):
            val = _pick_sample_scalar(runtime, guard, sanitizer, index, best_field, min(8.0, timeout_s))
            if val:
                exact_term = _exact_filter_count(runtime, guard, index, {"term": {best_field: val}}, timeout_s)
                if exact_term is not None and 10_001 <= exact_term <= max_export_rows:
                    esc_val = val.replace("'", "''")
                    return (
                        f"SELECT {cols_sql} FROM {tbl} WHERE {_quote_ident(best_field, flavor)} = '{esc_val}'",
                        exact_term,
                        f"按字段 {best_field} 等值切片（{exact_term} 行，筛选值已脱敏）",
                    )
        exact = _exact_filter_count(runtime, guard, index, {"exists": {"field": best_field}}, timeout_s)
        if exact is not None and 1 <= exact <= max_export_rows:
            return (
                f"SELECT {cols_sql} FROM {tbl} WHERE {_quote_ident(best_field, flavor)} IS NOT NULL",
                exact,
                f"按字段 {best_field} 非空切片（{exact} 行）",
            )

    # 2. Try shrinking date ranges from max_date until 10,001 <= count <= max_export_rows
    date_field = picks["date"]
    max_date = (picks.get("date_meta") or {}).get("max_date")
    if date_field and max_date:
        try:
            end_dt = dt.datetime.fromisoformat(max_date.replace("Z", "+00:00")) + dt.timedelta(seconds=1)
            for delta in (
                dt.timedelta(days=7), dt.timedelta(days=1), dt.timedelta(hours=6),
                dt.timedelta(hours=2), dt.timedelta(hours=1), dt.timedelta(minutes=20), dt.timedelta(minutes=5),
            ):
                start_dt = end_dt - delta
                s_iso = start_dt.astimezone(dt.UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
                e_iso = end_dt.astimezone(dt.UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
                cnt = _exact_filter_count(
                    runtime, guard, index,
                    {"range": {date_field: {"gte": s_iso, "lt": e_iso, "format": "strict_date_optional_time"}}},
                    timeout_s,
                )
                if cnt is not None and 1 <= cnt <= max_export_rows:
                    df_q = _quote_ident(date_field, flavor)
                    if flavor in ("opendistro", "opensearch"):
                        s_lit = f"TIMESTAMP('{start_dt.astimezone(dt.UTC).strftime('%Y-%m-%d %H:%M:%S')}')"
                        e_lit = f"TIMESTAMP('{end_dt.astimezone(dt.UTC).strftime('%Y-%m-%d %H:%M:%S')}')"
                    elif flavor == "xpack":
                        s_lit = f"CAST('{s_iso}' AS TIMESTAMP)"
                        e_lit = f"CAST('{e_iso}' AS TIMESTAMP)"
                    else:
                        s_lit = f"'{s_iso}'"
                        e_lit = f"'{e_iso}'"
                    return (
                        f"SELECT {cols_sql} FROM {tbl} WHERE {df_q} >= {s_lit} AND {df_q} < {e_lit}",
                        cnt,
                        f"按时间区间切片（{cnt} 行）",
                    )
        except Exception:
            pass

    # 3. Fallback: explicit LIMIT up to max_export_rows
    target_n = min(max_export_rows, total)
    return f"SELECT {cols_sql} FROM {tbl} LIMIT {target_n}", target_n, f"LIMIT {target_n} 切片"


def _run_index_queries(
    handle: Any,
    runtime: EsRuntime,
    guard: SelfCheckGuard,
    sanitizer: SelfCheckSanitizer,
    spec: SourceSpec,
    item: dict[str, Any],
    *,
    flavor: str,
    step_timeout_s: float,
    max_export_rows: int,
) -> dict[str, Any]:
    idx = item["name"]
    total_expected_raw = item["doc_count"]
    total_expected = int(total_expected_raw) if isinstance(total_expected_raw, int) else 0
    count_unavailable = total_expected_raw is None
    tbl = _table_ref(idx, flavor)
    picks = _pick_fields_for_queries(item)
    cases: list[dict[str, Any]] = []
    idx_deadline = time.monotonic() + step_timeout_s

    def run_case(name: str, fn: Callable[[], dict[str, Any]], *, heavy: bool = True) -> None:
        if heavy and guard.pressure_skip_heavy:
            cases.append({"name": name, "status": "skipped", "elapsed_ms": 0, "row_count": None,
                          "detail": f"跳过：{guard.pressure_skip_reason}"})
            return
        if time.monotonic() >= idx_deadline - 2.0:
            cases.append({"name": name, "status": "skipped", "elapsed_ms": 0, "row_count": None,
                          "detail": "跳过：已达单索引查询步时限"})
            return
        t0 = time.monotonic()
        try:
            res = fn()
            res.setdefault("name", name)
            cases.append(res)
        except Exception as exc:
            err_txt = sanitizer.scrub_text(_failure(exc))
            cases.append({
                "name": name,
                "status": "failed",
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "row_count": None,
                "possibly_truncated": False,
                "failed_shards": "partial_shard" in str(exc).lower() or "分片" in str(exc),
                "timed_out": isinstance(exc, (EsTimeout, TimeoutError)) or "超时" in err_txt,
                "detail": err_txt,
            })

    # 1. total_count
    def q_total_count() -> dict[str, Any]:
        r = _run_sql_cursor(handle, f"SELECT COUNT(*) AS cnt FROM {tbl}")
        val = int(r["rows"][0][0]) if r["rows"] and r["rows"][0][0] is not None else -1
        if count_unavailable:
            return {
                "status": "failed",
                "elapsed_ms": r["elapsed_ms"],
                "row_count": r["row_count"],
                "consistency_ok": False,
                "possibly_truncated": True,
                "failed_shards": True,
                "timed_out": False,
                "detail": f"SQL COUNT(*)={val}，但 _count 因分片异常未返回完整基线，存在静默缺片/口径不一致风险",
            }
        consistent = (val == total_expected) if total_expected > 0 else (val >= 0)
        hard_trunc = r["possibly_truncated"] and r["truncation_kind"] != "shards"
        return {
            "status": "ok" if (consistent and not hard_trunc) else "failed",
            "elapsed_ms": r["elapsed_ms"],
            "row_count": r["row_count"],
            "consistency_ok": consistent,
            "possibly_truncated": hard_trunc,
            "failed_shards": False if consistent else bool(r["sql_shard_notice"]),
            "timed_out": False,
            "detail": f"SQL COUNT(*)={val}，与 _count={total_expected} {'一致' if consistent else '不一致'}",
        }

    run_case("total_count", q_total_count)

        # 2. filtered_keyword_count
    def q_filtered_kw() -> dict[str, Any]:
        kw = picks["keyword_filter"]
        if not kw:
            return {"status": "skipped", "elapsed_ms": 0, "row_count": None, "detail": "跳过：无可用 keyword 字段"}
        val = _pick_sample_scalar(runtime, guard, sanitizer, idx, kw, 8.0)
        if not val:
            return {"status": "skipped", "elapsed_ms": 0, "row_count": None, "detail": f"跳过：未能从 {kw} 取得筛选样本值"}
        esc_val = val.replace("'", "''")
        r = _run_sql_cursor(handle, f"SELECT COUNT(*) AS cnt FROM {tbl} WHERE {_quote_ident(kw, flavor)} = '{esc_val}'")
        cnt = int(r["rows"][0][0]) if r["rows"] and r["rows"][0][0] is not None else -1
        hard_trunc = r["possibly_truncated"] and r["truncation_kind"] != "shards"
        ok = cnt >= 1 and (count_unavailable or cnt <= total_expected) and not hard_trunc and not count_unavailable
        return {
            "status": "ok" if ok else "failed",
            "elapsed_ms": r["elapsed_ms"],
            "row_count": r["row_count"],
            "consistency_ok": (not count_unavailable) and (1 <= cnt <= total_expected),
            "possibly_truncated": hard_trunc,
            "failed_shards": count_unavailable,
            "timed_out": False,
            "detail": f"WHERE {kw} = <已脱敏筛选值> 命中 {cnt} 条",
        }

    run_case("filtered_keyword_count", q_filtered_kw)

    # 3. group_by_keyword (+ consistency check)
    def q_group_by_kw() -> dict[str, Any]:
        kw = picks["keyword_group"]
        if not kw:
            return {"status": "skipped", "elapsed_ms": 0, "row_count": None, "detail": "跳过：无可用于分组的 keyword 字段"}
        kq = _quote_ident(kw, flavor)
        r = _run_sql_cursor(handle, f"SELECT {kq}, COUNT(*) AS n FROM {tbl} GROUP BY {kq} ORDER BY n DESC LIMIT 20")
        for row in r["rows"]:
            sanitizer.add_doc_value(row[0])
        gsum = sum(int(row[1]) for row in r["rows"] if row[1] is not None)
        share = (picks.get("keyword_group_meta") or {}).get("share")
        hard_trunc = r["possibly_truncated"] and r["truncation_kind"] != "shards"
        full_cover = (not count_unavailable and isinstance(share, (int, float))
                      and share >= 0.999 and len(r["rows"]) < 20 and not hard_trunc)
        if count_unavailable:
            consistent = False
        else:
            consistent = (gsum == total_expected) if full_cover else (0 < gsum <= total_expected)
        st = "ok" if (consistent and not hard_trunc) else "failed"
        return {
            "status": st,
            "elapsed_ms": r["elapsed_ms"],
            "row_count": r["row_count"],
            "consistency_ok": consistent,
            "possibly_truncated": hard_trunc,
            "failed_shards": count_unavailable or (not consistent and bool(r["sql_shard_notice"])),
            "timed_out": False,
            "detail": f"按 {kw} 分组返回 {r['row_count']} 组，分组计数合计={gsum}，总数={total_expected_raw}（{'口径一致' if consistent else '口径不一致或截断'}）",
        }

    run_case("group_by_keyword", q_group_by_kw)

    # 4. group_by_multi_sort (#108)
    def q_group_by_multi_sort() -> dict[str, Any]:
        kw = picks["keyword_group"]
        if not kw:
            return {"status": "skipped", "elapsed_ms": 0, "row_count": None, "detail": "跳过：无可用于多键排序分组的 keyword 字段"}
        kq = _quote_ident(kw, flavor)
        r = _run_sql_cursor(handle, f"SELECT {kq}, COUNT(*) AS n FROM {tbl} GROUP BY {kq} ORDER BY n DESC, {kq} ASC LIMIT 10")
        for row in r["rows"]:
            sanitizer.add_doc_value(row[0])
        ordered = True
        for prev, curr in zip(r["rows"], r["rows"][1:]):
            k1, n1 = ("" if prev[0] is None else str(prev[0])), int(prev[1] or 0)
            k2, n2 = ("" if curr[0] is None else str(curr[0])), int(curr[1] or 0)
            if n1 < n2 or (n1 == n2 and k1 > k2):
                ordered = False
                break
        hard_trunc = r["possibly_truncated"] and r["truncation_kind"] != "shards"
        return {
            "status": "ok" if (ordered and not hard_trunc and not count_unavailable) else "warn",
            "elapsed_ms": r["elapsed_ms"],
            "row_count": r["row_count"],
            "consistency_ok": ordered,
            "possibly_truncated": hard_trunc,
            "failed_shards": count_unavailable,
            "timed_out": False,
            "detail": f"ORDER BY n DESC, {kw} ASC 返回 {r['row_count']} 组，排序{'完全符合' if ordered else '存在同值次排序键顺序偏差（#108）'}",
        }

    run_case("group_by_multi_sort", q_group_by_multi_sort)

    # 5. daily_histogram_30d (real count_documents_by_date)
    run_case("daily_histogram_30d", lambda: _run_date_histogram_case(runtime, idx, item["field_stats"], 30.0, sanitizer))

    # 6. distinct_count
    def q_distinct_count() -> dict[str, Any]:
        kw = picks["keyword_group"] or picks["keyword_filter"]
        if not kw:
            return {"status": "skipped", "elapsed_ms": 0, "row_count": None, "detail": "跳过：无可用 keyword 字段"}
        r = _run_sql_cursor(handle, f"SELECT COUNT(DISTINCT {_quote_ident(kw, flavor)}) AS d FROM {tbl}")
        val = int(r["rows"][0][0]) if r["rows"] and r["rows"][0][0] is not None else -1
        return {
            "status": "ok" if (val >= 1 and not count_unavailable) else "failed",
            "elapsed_ms": r["elapsed_ms"],
            "row_count": r["row_count"],
            "possibly_truncated": r["possibly_truncated"] and r["truncation_kind"] != "shards",
            "failed_shards": count_unavailable,
            "timed_out": False,
            "detail": f"COUNT(DISTINCT {kw}) = {val}",
        }

    run_case("distinct_count", q_distinct_count)

    # 7. text_search (IK or text field with product syntax)
    def q_text_search() -> dict[str, Any]:
        tf = picks["text"]
        if not tf:
            return {"status": "skipped", "elapsed_ms": 0, "row_count": None, "detail": "跳过：索引不含 text 全文字段"}
        sample_txt = _pick_sample_scalar(runtime, guard, sanitizer, idx, tf, 8.0)
        term = sample_txt[:2] if sample_txt and len(sample_txt) >= 2 else "test"
        sanitizer.add_doc_value(term)
        esc_term = term.replace("'", "''")
        fq = _quote_ident(tf, flavor)
        if flavor in ("opendistro", "opensearch"):
            pred = f"MATCH_QUERY({fq}, '{esc_term}')"
        elif flavor == "nlpcn":
            pred = f"matchQuery({fq}, '{esc_term}')"
        else:
            pred = f"MATCH({fq}, '{esc_term}')"
        r = _run_sql_cursor(handle, f"SELECT COUNT(*) AS cnt FROM {tbl} WHERE {pred}")
        cnt = int(r["rows"][0][0]) if r["rows"] and r["rows"][0][0] is not None else 0
        return {
            "status": "ok" if not count_unavailable else "warn",
            "elapsed_ms": r["elapsed_ms"],
            "row_count": r["row_count"],
            "possibly_truncated": r["possibly_truncated"] and r["truncation_kind"] != "shards",
            "failed_shards": count_unavailable,
            "timed_out": False,
            "detail": f"全文检索字段 {tf}（语法={flavor}）命中 {cnt} 条（检索词已脱敏）",
        }

    run_case("text_search", q_text_search)

    # 8. nested_query (if index has nested fields)
    def q_nested() -> dict[str, Any]:
        nf = picks["nested"]
        if not nf:
            return {"status": "skipped", "elapsed_ms": 0, "row_count": None, "detail": "跳过：索引不含 nested 字段"}
        if flavor in ("opendistro", "opensearch"):
            n_expr = nf if re.fullmatch(r"[A-Za-z0-9_.-]+", nf) else _quote_ident(nf, flavor)
            sql = f"SELECT nested({n_expr}) FROM {tbl} LIMIT 5"
        else:
            nq = _quote_ident(nf, flavor)
            sql = f"SELECT {nq} FROM {tbl} WHERE {nq} IS NOT NULL LIMIT 5"
        r = _run_sql_cursor(handle, sql)
        for row in r["rows"]:
            for cell in row:
                sanitizer.add_doc_value(cell)
        hard_trunc = r["possibly_truncated"] and r["truncation_kind"] != "shards"
        return {
            "status": "ok",
            "elapsed_ms": r["elapsed_ms"],
            "row_count": r["row_count"],
            "possibly_truncated": hard_trunc,
            "failed_shards": False,
            "timed_out": False,
            "detail": f"nested 字段 {nf} 查询返回 {r['row_count']} 行",
        }

    run_case("nested_query", q_nested)

    # 9. sort_with_limit
    def q_sort_limit() -> dict[str, Any]:
        sort_col = picks["date"] or picks["numeric"] or picks["keyword_filter"]
        if not sort_col:
            return {"status": "skipped", "elapsed_ms": 0, "row_count": None, "detail": "跳过：无可用于排序的字段"}
        sq = _quote_ident(sort_col, flavor)
        r = _run_sql_cursor(handle, f"SELECT {sq} FROM {tbl} ORDER BY {sq} DESC LIMIT 20")
        for row in r["rows"]:
            sanitizer.add_doc_value(row[0])
        hard_trunc = r["possibly_truncated"] and r["truncation_kind"] != "shards"
        return {
            "status": "ok" if (r["row_count"] > 0 and r["row_count"] <= 20) else "warn",
            "elapsed_ms": r["elapsed_ms"],
            "row_count": r["row_count"],
            "possibly_truncated": hard_trunc,
            "failed_shards": False,
            "timed_out": False,
            "detail": f"ORDER BY {sort_col} DESC LIMIT 20 返回 {r['row_count']} 行",
        }

    run_case("sort_with_limit", q_sort_limit)

    # 10. detail_past_10k (only if total_expected > 10,000)
    def q_detail_past_10k() -> dict[str, Any]:
        if total_expected <= 10_000:
            return {"status": "skipped", "elapsed_ms": 0, "row_count": None, "detail": f"跳过：索引文档数（{total_expected}）未超过 10000"}
        if item.get("source_disabled"):
            return {"status": "warn", "elapsed_ms": 0, "row_count": 0, "detail": "索引禁用了 _source，明细查询受限"}
        cols_sql = ", ".join(_quote_ident(c, flavor) for c in picks["detail_cols"])
        r = _run_sql_cursor(handle, f"SELECT {cols_sql} FROM {tbl} LIMIT 10500")
        hard_trunc = r["possibly_truncated"] and r["truncation_kind"] != "shards"
        ok = r["row_count"] == 10_500 and not hard_trunc
        return {
            "status": "ok" if ok else "failed",
            "elapsed_ms": r["elapsed_ms"],
            "row_count": r["row_count"],
            "possibly_truncated": hard_trunc or r["row_count"] < 10_500,
            "failed_shards": False,
            "timed_out": False,
            "detail": (
                f"超过 10000 行明细读取成功（实际返回 {r['row_count']} 行）"
                if ok else f"超过 10000 行明细未能完整返回（期望 10500，实际 {r['row_count']}，截断={hard_trunc or r['row_count'] < 10_500}）"
            ),
        }

    run_case("detail_past_10k", q_detail_past_10k)

    # 11. export_200k (through real ExportService, verified against _count)
    def q_export_200k() -> dict[str, Any]:
        if item.get("source_disabled"):
            return {"status": "warn", "elapsed_ms": 0, "row_count": 0, "detail": "索引禁用了 _source，完整明细导出受限"}
        sl = _select_export_slice(runtime, guard, sanitizer, idx, item, flavor, max_export_rows, min(20.0, max(5.0, idx_deadline - time.monotonic())))
        if sl is None:
            return {"status": "skipped", "elapsed_ms": 0, "row_count": None, "detail": "跳过：索引为空"}
        exp_sql, exp_expected, desc = sl
        rem = max(30.0, min(step_timeout_s, idx_deadline - time.monotonic()))
        er = _run_export_via_service(spec, idx, exp_sql, exp_expected, timeout_s=rem, flavor=flavor)
        ok = er["complete"] and er["row_count"] == exp_expected
        return {
            "status": "ok" if ok else "failed",
            "elapsed_ms": er["elapsed_ms"],
            "row_count": er["row_count"],
            "consistency_ok": er["row_count"] == exp_expected,
            "possibly_truncated": er["possibly_truncated"],
            "failed_shards": False,
            "timed_out": er["export_status"] == "cancelled",
            "detail": (
                f"完整导出通过（{desc}，CSV 行数={er['row_count']}/{exp_expected}，临时文件已清理）"
                if ok else f"完整导出未通过（{desc}，状态={er['export_status']}，CSV 行数={er['row_count']}/{exp_expected}，错误={sanitizer.scrub_text(str(er.get('error') or ''))}）"
            ),
        }

    run_case("export_200k", q_export_200k)

    # 12. value_probe (real probe_value, zero _cancel)
    run_case(
        "value_probe",
        lambda: _run_value_probe_case(runtime, guard, sanitizer, idx, item, dict(spec.connection), 20.0),
        heavy=False,
    )

    if not cases or all(c.get("status") == "skipped" for c in cases):
        idx_st = "skipped"
    elif any(c.get("status") == "failed" for c in cases):
        idx_st = "failed"
    elif any(c.get("status") == "warn" for c in cases) or any(_is_abnormal_query_skip(c) for c in cases):
        idx_st = "warn"
    else:
        idx_st = "ok"
    return {
        "index": idx,
        "status": idx_st,
        "skipped_udf_fields": picks["skipped_udf_fields"],
        "cases": cases,
    }
