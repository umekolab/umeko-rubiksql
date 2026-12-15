"""Use stored build observations and compiler plans before external SQL.

Large size and slow samples are advice, never a rejection. A sample timeout
pauses only automatic samples for that source and resolved schema-qualified table.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import asyncio
from contextlib import contextmanager
import json
import logging
from pathlib import Path
import re
import sqlite3
import time

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

from rubiksql_hb.sampling import DEFAULT_SAMPLE_ROW_THRESHOLD
from ..hb.main_runtime import relation_id
from ..sources.guard import folds_upper
from ..sources.kinds import get as get_kind
from ..settings import DEFAULT_SAMPLE_COOLDOWN_INITIAL_S, DEFAULT_SAMPLE_COOLDOWN_MAX_S
from .source_query import PROBE_TIMEOUT_S
from .sql_review import looks_like_timeout, probe_target
from .threads import Threads

logger = logging.getLogger(__name__)


def referenced_tables(sql, dialect):
    """Resolve physical objects, excluding CTE aliases and derived tables."""
    try:
        statement = sqlglot.parse_one(sql, read=dialect)
        # Upper-folding dialects (Oracle) keep case: unquoted parts fold up, quoted stay; others compare lowercased.
        upper = folds_upper(dialect)
        tables = {}
        for scope in traverse_scope(statement):
            for _, (_, source) in scope.selected_sources.items():
                if isinstance(source, exp.Table):
                    name = ".".join(part.name.upper() if upper and not part.args.get("quoted") else part.name
                                    for part in source.parts)
                    if not upper:
                        name = name.lower()
                    table = source.copy()
                    table.set("alias", None)
                    tables[name] = table
        return tables
    except Exception:
        return {}


class SampleCooldownStore:
    """Per-source sample failures; expired rows retain backoff until success.

    The legacy ``unreadable`` table is deliberately never read. Old 24-hour
    marks cannot suppress samples or queries after upgrading.
    """
    def __init__(self, source, *, now=time.time,
                 initial_s=DEFAULT_SAMPLE_COOLDOWN_INITIAL_S, max_s=DEFAULT_SAMPLE_COOLDOWN_MAX_S):
        self.source, self.now = source, now
        self.initial_s, self.max_s = initial_s, max_s
        self.path = Path(source.ws.directory).parent / "question-probes.sqlite3"
        # Version and build time are existing identities, not recomputed digests.
        self.build = json.dumps([source.meta.version, source.meta.built_at])

    @contextmanager
    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS slow_samples (source TEXT, object TEXT, build TEXT, failures INTEGER, cooldown_s REAL, expires_at REAL, evidence TEXT, PRIMARY KEY(source,object,build))")
                yield db
        finally:
            db.close()

    def load(self):
        with self._connect() as db:
            return {name: self._record(row) for name, *row in db.execute(
                "SELECT object,failures,cooldown_s,expires_at,evidence FROM slow_samples WHERE source=? AND build=? AND expires_at>?",
                (self.source.id, self.build, self.now()))}

    @staticmethod
    def _record(row):
        return dict(zip(("failures", "cooldown_s", "expires_at", "evidence"), row, strict=True))

    def mark(self, name, evidence):
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT failures,cooldown_s,expires_at,evidence FROM slow_samples WHERE source=? AND object=? AND build=?",
                             (self.source.id, name, self.build)).fetchone()
            now = self.now()
            # Concurrent questions may finish the same sample together.
            if old and old[2] > now:
                return self._record(old)
            failures = old[0] + 1 if old else 1
            duration = min(self.max_s, old[1] * 2 if old else self.initial_s)
            row = (failures, duration, now + duration, evidence)
            db.execute("INSERT OR REPLACE INTO slow_samples VALUES (?,?,?,?,?,?,?)",
                       (self.source.id, name, self.build, *row))
            return self._record(row)

    def clear(self, name):
        with self._connect() as db:
            db.execute("DELETE FROM slow_samples WHERE source=? AND object=? AND build=?",
                       (self.source.id, name, self.build))


def table_info(source, table_ref):
    """Only expose visible relations; n_rows is stored build evidence, not live truth."""
    matches = source.match_visible(table_ref)
    if len(matches) != 1:
        return {"table": table_ref, "n_rows": None, "size_status": "unknown",
                "large_threshold": DEFAULT_SAMPLE_ROW_THRESHOLD}
    table = matches[0]
    key = relation_id(table)
    rows = source.ws.rows(source.ws.entities.Table, {"name": {"$eq": key}},
                          select=["n_rows", "knowledge_metadata"])
    row = rows[0] if rows else {}
    statistics = (row.get("knowledge_metadata") or {}).get("statistics") or {}
    n_rows = row.get("n_rows", table.row_count)
    # New builds carry the exact configured threshold; legacy builds use their
    # original default, imported from the build implementation.
    threshold = statistics.get("sample_row_threshold", statistics.get("threshold", DEFAULT_SAMPLE_ROW_THRESHOLD))
    try:
        threshold = int(threshold)
    except (ValueError, TypeError):
        threshold = DEFAULT_SAMPLE_ROW_THRESHOLD
    large = isinstance(n_rows, (int, float)) and n_rows > threshold
    status = "large" if large else "unknown" if n_rows is None or statistics.get("skipped") else "within_build_threshold"
    return {"table": source.relation_name(table), "n_rows": n_rows, "size_status": status,
            "large_threshold": threshold, "sampled": bool(statistics.get("sampled")),
            "statistics_skipped": bool(statistics.get("skipped")),
            "is_view": bool(statistics.get("is_view")), "row_count_is_estimate": bool(statistics.get("row_count_is_estimate")),
            "observation": "stored_at_build", "build_version": source.meta.version}


def explain_sql(sql, prefix):
    """``prefix`` is ``SqlTraits.explain_prefix``; None = no read-only plan statement.

    This is plain EXPLAIN, not EXPLAIN ANALYZE. Server versions and expressions
    can still perform work during optimization, so the caller retains the
    bounded probe deadline rather than assuming that explanation is free.
    """
    return None if prefix is None else prefix + sql


def plan_evidence(result, threshold):
    """Keep estimates distinct from exact COUNT; Hive job stages are heavy."""
    if result.get("error"):
        return {"status": "unavailable", "reason": str(result["error"])}
    text = json.dumps(result.get("rows", []), ensure_ascii=False, default=str)
    estimates = []
    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).casefold() in {"rows", "plan rows", "rows_examined_per_scan", "rows_produced_per_join", "rowcount", "estimate_rows", "outputrowcount"}:
                    try:
                        estimates.append(float(item))
                    except (TypeError, ValueError):
                        pass
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str):
            try:
                nested = json.loads(value)
            except (ValueError, TypeError):
                return
            if not isinstance(nested, str):
                walk(nested)
    walk(result.get("rows", []))
    estimates.extend(float(n) for n in re.findall(r"(?:rows|numRows|rowCount)\s*[=:]\s*(\d+(?:\.\d+)?)", text, re.I))
    maximum = max(estimates) if estimates else None
    heavy = bool(re.search(r"Map Reduce|MapReduce|Tez|Spark|Stage-\d+.*(?:MAP|REDUCE)", text, re.I))
    return {"status": "available", "estimated_rows": maximum,
            "large_scan": maximum is not None and maximum > threshold, "heavy_plan": heavy}


@dataclass
class ProbeDecision:
    error: str | None = None
    evidence: dict = field(default_factory=dict)
    hints: list[str] = field(default_factory=list)


class SizeProbe:
    def __init__(self, *, now=time.time, threads=None,
                 initial_s=DEFAULT_SAMPLE_COOLDOWN_INITIAL_S, max_s=DEFAULT_SAMPLE_COOLDOWN_MAX_S):
        self.now = now
        self.threads = threads if threads is not None else Threads()
        self.initial_s, self.max_s = initial_s, max_s
        self.checked = {}
        self.tried = {}

    def _store(self, source):
        return SampleCooldownStore(source, now=self.now, initial_s=self.initial_s, max_s=self.max_s)

    def slow_samples(self, source):
        return self._store(source).load()

    def table_info(self, source, table_ref):
        result = table_info(source, table_ref)
        note = self.slow_samples(source).get(result["table"])
        if note:
            result["slow_sample"] = note
        return result

    def _observations(self, source, tables):
        return self.slow_samples(source), [(name, table_info(source, name)) for name in tables]

    async def before_sql(self, source, sql, dialect, execute):
        """execute is async (sql, timeout_s, *, explain=False) -> result dict."""
        if not get_kind(source.kind).remote:
            return ProbeDecision()
        tables = referenced_tables(sql, dialect)
        marked, observations = await self.threads.run(self._observations, source, tables)
        cards = [card for _, card in observations]
        evidence = {"tables": cards, "trial_timeout_s": min(PROBE_TIMEOUT_S, source.sql_timeout_s)}
        # Compiler estimates are query-specific, so retain the full query identity
        # in this question's in-memory cache. No digest and no query persisted.
        key = (source.id, source.meta.version, sql)
        threshold = min((card["large_threshold"] for card in cards), default=DEFAULT_SAMPLE_ROW_THRESHOLD)
        plan_sql = explain_sql(sql, get_kind(source.kind).sql.explain_prefix)
        # Stored evidence can already require a trial, independently of EXPLAIN.
        # Start only those original trials now; plan-only trials still wait for
        # their real dependency. Source admission remains inside execute().
        early_trials = {}
        # Preserve the original one-at-a-time trial dispatch. Isolated probe
        # handles each own a pool, so launching every relation would otherwise
        # multiply connections without a shared source limiter.
        trial_serial = asyncio.Lock()
        async def early_execute(query):
            async with trial_serial:
                return await execute(query, PROBE_TIMEOUT_S, explain=False)
        requested_probe = probe_target(sql, dialect)
        for name, card in observations:
            canonical = card["table"]
            trial_key = (source.id, source.meta.version, source.meta.built_at, canonical)
            independently_required = (card["size_status"] in {"large", "unknown"} or
                                      card.get("sampled") or card.get("is_view"))
            if (independently_required and len(source.match_visible(name)) == 1 and
                    canonical not in marked and trial_key not in self.tried and
                    not (requested_probe is not None and requested_probe == name.lower())):
                query = exp.select("*").from_(tables[name]).limit(10).sql(dialect=dialect)
                early_trials[name] = asyncio.create_task(early_execute(query))
        try:
            return await self._finish_before_sql(source, sql, dialect, execute, tables, observations, marked,
                                                  evidence, key, threshold, plan_sql, requested_probe, early_trials)
        finally:
            # Shield real driver work through its original timeout so failure or
            # cancellation cannot leave an untracked probe/isolated handle.
            if early_trials:
                await asyncio.shield(asyncio.gather(*early_trials.values(), return_exceptions=True))

    async def _finish_before_sql(self, source, sql, dialect, execute, tables, observations, marked,
                                 evidence, key, threshold, plan_sql, requested_probe, early_trials):
        if key in self.checked:
            evidence["plan"] = self.checked[key]
        elif plan_sql:
            plan = await execute(plan_sql, PROBE_TIMEOUT_S, explain=True)
            evidence["plan"] = plan_evidence(plan, threshold)
        else:
            reason = ("Oracle EXPLAIN PLAN writes PLAN_TABLE; stored observations and short read used"
                      if source.kind == "oracle" else
                      "Read-only plan unavailable for this source; stored observations and short read used")
            evidence["plan"] = {"status": "unavailable", "reason": reason}
        plan = evidence["plan"]
        self.checked[key] = plan
        trials = []
        hints = []
        for name, card in observations:
            if len(source.match_visible(name)) != 1:
                continue
            canonical = card["table"]
            hint = f"{canonical} 试读较慢，请添加筛选条件或 LIMIT。"
            if canonical in marked:
                trials.append({"table": canonical, "status": "cooldown", **marked[canonical]})
                hints.append(hint)
                logger.info("sample_probe source=%s table=%s status=cooldown expires_at=%s", source.id, canonical, marked[canonical]["expires_at"])
                continue
            needs_trial = (card["size_status"] in {"large", "unknown"} or card.get("sampled") or
                           card.get("is_view") or plan.get("large_scan") or plan.get("heavy_plan") or
                           plan.get("status") == "unavailable")
            if not needs_trial:
                continue
            trial_key = (source.id, source.meta.version, source.meta.built_at, canonical)
            if trial_key in self.tried:
                trials.append(self.tried[trial_key])
                continue
            if requested_probe is not None and requested_probe == name.lower():
                # The caller executes this already-simple read once with the
                # same short deadline. Model queries never maintain cooldown.
                trial = {"table": card["table"], "status": "requested_short_read"}
                trials.append(trial)
                self.tried[trial_key] = trial
                continue
            trial_sql = exp.select("*").from_(tables[name]).limit(10).sql(dialect=dialect)
            result = await early_trials[name] if name in early_trials else await execute(trial_sql, PROBE_TIMEOUT_S, explain=False)
            error = str(result.get("error") or "")
            trial = {"table": card["table"], "sql": trial_sql,
                     "status": "timeout" if looks_like_timeout(error) else "error" if error else "readable"}
            trials.append(trial)
            if error and looks_like_timeout(error):
                seconds = min(PROBE_TIMEOUT_S, source.sql_timeout_s)
                # Persist only our own SQL + budget, never a source error/credential.
                note = f"LIMIT 10 试读超过 {seconds:g} 秒"
                record = await self.threads.run(self._store(source).mark, canonical, note)
                trial["slow_sample"] = record
                hints.append(hint)
                logger.info("sample_probe source=%s table=%s status=timeout cooldown_s=%s failures=%s", source.id, canonical, record["cooldown_s"], record["failures"])
            elif not error:
                await self.threads.run(self._store(source).clear, canonical)
                self.tried[trial_key] = trial
                logger.info("sample_probe source=%s table=%s status=readable cooldown_cleared=true", source.id, canonical)
            else:
                self.tried[trial_key] = trial
        evidence["trials"] = trials
        return ProbeDecision(evidence=evidence, hints=list(dict.fromkeys(hints)))
