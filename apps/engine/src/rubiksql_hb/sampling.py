"""Read a bounded source sample once; preserve it in one build's checkpoint.

Catalog row counts above the threshold select sampling; smaller estimates are
verified by a bounded count before full statistics are permitted. MySQL instead
uses the first introspection's TABLE_ROWS estimate directly below 2,500,000,
and runs a bounded count for larger or missing estimates. A
bounded-count result above the threshold is a lower bound, so it uses first-N rather than deriving
a potentially expensive block-sampling fraction from that lower bound.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from decimal import Decimal, InvalidOperation
import json
import math
import re
import threading
import time
import copy
from datetime import datetime, timezone

import sqlalchemy as sa

from .dialect_traits import traits_for
from .identifiers import RelationIdentifier, normalize_identifier

DEFAULT_SAMPLE_ROW_THRESHOLD = 5_000_000
DEFAULT_SAMPLE_SIZE = 10_000
#: MySQL TABLE_ROWS below this cutoff avoids a separate size probe. This is
#: independent of the configured threshold that chooses full or sampled reads.
MYSQL_ESTIMATE_COUNT_THRESHOLD = 2_500_000
#: Build-time size probes use the user's short 20-second exploration budget,
#: independently of the source's ordinary (normally 120-second) SQL timeout.
BOUNDED_COUNT_TIMEOUT_S = 20.0
PROBABILITY_MARGIN = 1.2
SAMPLE_SEED = 201


def sample_percentage(estimated_rows: int | None, sample_size: int, *, margin: float = PROBABILITY_MARGIN) -> float:
    """Compute the confirmed size/estimate ratio with a 20% retrieval margin."""
    if sample_size < 1 or margin <= 0 or not math.isfinite(margin):
        raise ValueError("sample size and finite margin must be positive")
    if estimated_rows is None or estimated_rows <= 0:
        return 100.0
    percentage = Decimal(100) * Decimal(sample_size) / Decimal(estimated_rows) * Decimal(str(margin))
    return min(100.0, max(math.nextafter(0.0, 1.0), float(percentage)))


def _percentage_text(estimated_rows, sample_size):
    # Decimal notation avoids dialect-dependent scientific-notation literals.
    value = sample_percentage(estimated_rows, sample_size)
    return format(Decimal(str(value)), "f").rstrip("0").rstrip(".")


def _oracle_percentage_text(estimated_rows, sample_size):
    # Oracle accepts [.000001, 100), unlike SYSTEM's generic (0, 100].
    value = max(Decimal("0.000001"), Decimal(_percentage_text(estimated_rows, sample_size)))
    return format(value, "f").rstrip("0").rstrip(".")


def bounded_count_sql(dialect: str, table_sql: str, threshold: int) -> str:
    """Count at most threshold+1 rows without evaluating COUNT over the table."""
    if threshold < 0:
        raise ValueError("sample threshold must be nonnegative")
    if (traits := traits_for(dialect)) is not None and traits.bounded_count_sql is not None:
        return traits.bounded_count_sql(table_sql, int(threshold))
    limit = int(threshold) + 1
    if dialect == "hive":
        # Hive COUNT over even a LIMIT subquery launches an aggregate job.
        # Its fetch-task LIMIT path is measured separately and counted by the
        # client without retaining the threshold-sized set of dummy rows.
        return f"SELECT 1 FROM {table_sql} LIMIT {limit}"
    rows = (f"SELECT 1 FROM {table_sql} FETCH FIRST {limit} ROWS ONLY" if dialect == "oracle" else
            f"SELECT 1 FROM {table_sql} LIMIT {limit}")
    alias = "rubik_count_rows" if dialect == "oracle" else "AS rubik_count_rows"
    return f"SELECT COUNT(*) FROM ({rows}) {alias}"


def sample_sql(dialect: str, table_sql: str, sample_size: int, estimated_rows: int | None = None,
               *, columns_sql: str = "*", sampling_key: bool = False, seed: int = SAMPLE_SEED,
               use_block: bool = True) -> str:
    """Return one SELECT with a maximum returned row count; never ORDER BY RAND."""
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 1:
        raise ValueError("sample size must be a positive integer")
    if (traits := traits_for(dialect)) is not None and traits.sample_sql is not None:
        return traits.sample_sql(table_sql, columns_sql, sample_size, estimated_rows)
    dialect = "clickhouse" if dialect == "clickhousedb" else dialect
    fraction = _percentage_text(estimated_rows, sample_size)
    clause = ""
    hint = ""
    if use_block:
        if dialect == "postgresql":
            clause = f" TABLESAMPLE SYSTEM ({fraction}) REPEATABLE ({int(seed)})"
        elif dialect == "oracle" and Decimal(fraction) < 100:
            fraction = _oracle_percentage_text(estimated_rows, sample_size)
            clause = f" SAMPLE BLOCK ({fraction}) SEED ({int(seed)}) rubik_sample_source"
            # Block sampling requires a full/fast-full access path; force the
            # documented FULL hint so an index choice cannot bypass sampling.
            hint = "/*+ FULL(rubik_sample_source) */ "
        elif dialect == "trino":
            clause = f" TABLESAMPLE SYSTEM ({fraction})"
        elif dialect == "clickhouse" and sampling_key:
            # SAMPLE is legal only for MergeTree relations with a sampling key.
            ratio = format(Decimal(fraction) / 100, "f").rstrip("0").rstrip(".")
            clause = f" SAMPLE {ratio}"
    ending = f"FETCH FIRST {sample_size} ROWS ONLY" if dialect == "oracle" else f"LIMIT {sample_size}"
    return f"SELECT {hint}{columns_sql} FROM {table_sql}{clause} {ending}"


def _rows_text(value):
    if value >= 100_000_000:
        return f"{value / 100_000_000:g} 亿"
    if value >= 10_000:
        return f"{value / 10_000:g} 万"
    return str(value)


def normalized_sampling_metadata(metadata: dict) -> dict:
    """Correct legacy subset-sampling completeness without changing stored input.

    A short plain LIMIT read can exhaust the source. Exhausting blocks or a
    sampling-key subset cannot prove that the rest of the source was read.
    """
    result = dict(metadata)
    if result.get("skipped"):
        from .knowledge_profile import _failure_note, _restored_failure
        reason = str(result.get("skip_reason") or "")
        policy = result.get("skip_reason_code") == "policy"
        # Old policy skips are internal, fixed messages, unlike driver text.
        if not result.get("skip_reason_code") and "读取样本需要在 Hive 上启动 MapReduce/Tez 任务" in reason:
            reason = "读取样本需要在 Hive 上启动 MapReduce/Tez 任务，为不占用集群资源已跳过"
            policy = True
        if not policy:
            failure = _restored_failure({"observation_error": reason,
                                         "observation_error_code": result.get("skip_reason_code")})
            reason = _failure_note(failure)
            result["skip_reason_code"] = failure.code
        else:
            result["skip_reason_code"] = "policy"
        result["skip_reason"] = reason
        result["label"] = f"该表的统计已跳过（{reason}）。"
    method = str(result.get("method") or "")
    if result.get("sampled") and any(marker in method for marker in
            ("块采样", "采样键采样", "TABLESAMPLE", "SAMPLE BLOCK")):
        result.update(exact=False, coverage_basis="sample")
        result["label"] = _sampling_label(result)
    return result


def sampling_label(metadata: dict) -> str:
    return _sampling_label(normalized_sampling_metadata(metadata))


def _sampling_label(metadata: dict) -> str:
    """Describe the rows used; sampling mechanics remain in structured metadata."""
    view = metadata.get("is_view") or metadata.get("row_count_source") == "视图（无目录行数）"
    prefix = "这是视图，" if view else ""
    count = metadata.get("row_count")
    if metadata.get("exact"):
        rows = metadata.get("sample_rows") if metadata.get("sampled") else count
        return f"{prefix}统计读取了全部 {rows} 行。" if rows is not None else ""
    if not metadata.get("sampled"):
        return ""
    rows = int(metadata.get("sample_rows") or 0)
    if count is None:
        return f"{prefix}没有现成的行数，统计只读取了前 {rows} 行。"
    at_least = metadata.get("row_count_is_estimate") and metadata.get("row_count_source") in {"有界计数（阈值 + 1）", "bounded_count"}
    total = f"至少 {count}" if at_least else f"约 {count}"
    subject = prefix if view else "这张表"
    return f"{subject}{total} 行，统计只读取了其中 {rows} 行。"


def _valid_count(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
        return int(number) if number.is_finite() and number >= 0 else None
    except (TypeError, ValueError, OverflowError, InvalidOperation):
        return None


def _checkpoint_value(value):
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, tuple):
        return [_checkpoint_value(item) for item in value]
    if isinstance(value, list):
        return [_checkpoint_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _checkpoint_value(item) for key, item in value.items()}
    return value


def _value_size(value):
    if isinstance(value, (str, bytes)):
        return len(value)
    if isinstance(value, (list, dict)):
        return len(str(value))
    return 8


#: Hive's own default ``hive.fetch.task.conversion.threshold``. A Hive table
#: holding more data than this is not treated as small, whatever its numRows
#: says: external writers (Spark, Flink, LOAD DATA) leave numRows 0 or stale.
HIVE_EXACT_MAX_BYTES = 1 << 30
#: Hive keeps numRows and totalSize, still marked accurate, when files change
#: outside it (Spark, Flink, a copy into the table directory). A table they call
#: small is read once through a fetch task, at most numRows + 1 rows of
#: ``SELECT 1``, before it gets exact statistics; a read longer than this means
#: the table is treated as large instead.
HIVE_VERIFY_MAX_S = 60.0
#: A sample stops growing once its values pass this size, so wide tables or
#: long text cannot exhaust the server; the label reports the rows read.
SAMPLE_MAX_BYTES = 256 << 20
#: HiveServer2 builds every fetch batch in memory. Measured on Hive 4.0 with
#: 100 KB rows: 257 MB took 208 s in batches of 1,000 rows and 3 s in batches
#: of 8, and the large batches slowed the server for everyone. A Hive sample
#: starts with the smallest batch and then sizes batches to about 2 MB.
HIVE_FETCH_ROWS = (8, 256)
HIVE_FETCH_BYTES = 2 << 20
#: Block sample read when a plain LIMIT would start a job; well under Hive's
#: 200 MB default fetch threshold, and about 10,000 rows of 3 KB.
HIVE_BLOCK_SAMPLE_MB = 32
#: Partitioned Hive tables are sampled from their newest partitions, widening
#: until the sample fills. The partition filter also satisfies strict mode.
PARTITION_STEPS = (1, 2, 4, 8, 16, 32, 64)
MAX_PARTITION_NAMES = 2_000_000
_HIVE_NULL_PARTITION = "__HIVE_DEFAULT_PARTITION__"
#: Any stage after Stage-0 (the fetch) is a MapReduce/Tez/Spark job, in both the
#: extended and the user-level EXPLAIN formats.
_HIVE_JOB_PLAN = re.compile(r"\bStage-[1-9]\d*\b|^\s*(?:Map Reduce|Tez|Spark)\s*$|Vertex dependency", re.M)
_MISSING = object()


class SampleSkipped(RuntimeError):
    """A table whose sample cannot be read cheaply; only its statistics are skipped."""


class _SampleRows(list):
    """Fetched rows, and whether the byte cap ended the read early."""
    byte_capped = False


def hive_plan_launches_job(plan: str) -> bool:
    return bool(_HIVE_JOB_PLAN.search(plan))


def _cell(value):
    return str(value).strip() if value is not None else ""


def hive_table_info(rows) -> dict:
    """Table facts from ``DESCRIBE FORMATTED``: row count, size, basic-stats accuracy, type, partitioning."""
    info = {"num_rows": None, "total_size": None, "basic_accurate": False, "table_type": None, "partitioned": False}
    for row in rows:
        cells = [_cell(value) for value in row]
        if any("partition information" in cell.casefold() for cell in cells):
            info["partitioned"] = True
        if cells and cells[0].casefold().startswith("table type"):
            value = cells[1] if len(cells) > 1 and cells[1] else cells[0].split(":", 1)[-1]
            info["table_type"] = value.strip().upper() or None
        for key, field in (("numrows", "num_rows"), ("totalsize", "total_size")):
            index = next((i for i, cell in enumerate(cells[:-1]) if cell.casefold() == key), None)
            if index is not None:
                info[field] = _valid_count(row[index + 1])
            elif info[field] is None and (match := re.search(rf"\b{key}\s*[=:]\s*(-?\d+)", " ".join(cells), re.I)):
                info[field] = _valid_count(match.group(1))
        for index, cell in enumerate(cells[:-1]):
            if cell.casefold() == "column_stats_accurate":
                encoded = cells[index + 1]
                # Formatted output escapes the JSON quotes, sometimes twice.
                for _ in range(3):
                    encoded = encoded.replace('\\"', '"')
                try:
                    value = json.loads(encoded)
                except ValueError:
                    value = None
                info["basic_accurate"] = isinstance(value, dict) and str(value.get("BASIC_STATS", "")).casefold() == "true"
    return info


def _partition_spec(text):
    from urllib.parse import unquote

    spec = []
    for item in str(text).strip().split("/"):
        key, sep, value = item.partition("=")
        if not sep or not key:
            return None
        spec.append((key, None if value == _HIVE_NULL_PARTITION else unquote(value)))
    return spec or None


def newest_partitions(specs):
    """Newest first. Integer-valued keys compare as numbers, others as text; NULL sorts oldest."""
    if not specs:
        return []
    width = max(len(spec) for spec in specs)
    numeric = []
    for position in range(width):
        values = [spec[position][1] for spec in specs if len(spec) > position and spec[position][1] is not None]
        numeric.append(bool(values) and all(re.fullmatch(r"-?\d+", value) for value in values))
    def order(spec):
        return tuple((0, 0) if value is None else (1, int(value) if numeric[i] else value)
                     for i, (_, value) in enumerate(spec))
    return sorted(specs, key=order, reverse=True)


def _hive_literal(value):
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def partition_filter(specs, quote):
    groups = []
    for spec in specs:
        conditions = [f"{quote(key)} IS NULL" if value is None else f"{quote(key)} = {_hive_literal(value)}"
                      for key, value in spec]
        groups.append("(" + " AND ".join(conditions) + ")")
    return " OR ".join(groups)


def _skip_reason(exc):
    if isinstance(exc, SampleSkipped):
        return str(exc)
    from .knowledge_profile import _failure_note, _log_failure
    _log_failure(exc, "sampling")
    return _failure_note(exc)


class _ListResult:
    """Expose already-drawn rows through the ``fetchmany`` the byte cap reads."""

    def __init__(self, rows):
        self._rows = iter(rows)

    def fetchmany(self, size):
        return [row for _, row in zip(range(size), self._rows)]


class TableSampler:
    def __init__(self, database, *, threshold=DEFAULT_SAMPLE_ROW_THRESHOLD, sample_size=DEFAULT_SAMPLE_SIZE,
                 checkpoint=None, concurrency=None, check_cancelled=lambda: None, on_sample=lambda name, meta: None,
                 table_readings: dict[str, dict] | None = None,
                 catalog_counts: Mapping[str, object] | None = None):
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
            raise ValueError("sample threshold must be a nonnegative integer")
        if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 1:
            raise ValueError("sample size must be a positive integer")
        self.engine = database.engine
        self.dialect = self.engine.dialect.name
        self.threshold, self.sample_size = threshold, sample_size
        self.checkpoint = checkpoint.child("sampling") if checkpoint else None
        self.concurrency = concurrency
        self.check_cancelled, self.on_sample = check_cancelled, on_sample
        self.table_readings = table_readings
        # Stable relation IDs match prepare(name), including quoted components.
        # A supplied mapping is the complete first-introspection result: missing
        # entries mean unknown, rather than another per-table catalog request.
        self.catalog_counts = catalog_counts
        self._results = {}
        self._catalog_statistics = {}
        self.skip_details = {}
        self._rows_cache = OrderedDict()
        self._rows_lock = threading.Lock()

    def get(self, name):
        """Return only prepared results; never query the source from a getter.

        With a checkpoint the sample rows live there, and only the two most
        recently read tables stay in memory: a build over many wide tables must
        not hold every sample at once.
        """
        result = self._results.get(name)
        if result is None:
            return result
        result = {**result, "metadata": normalized_sampling_metadata(result["metadata"])}
        if "rows_key" not in result:
            return result
        with self._rows_lock:
            rows = self._rows_cache.pop(name, None)
            if rows is None:
                rows = self.checkpoint.get(result["rows_key"], [])
            self._rows_cache[name] = rows
            while len(self._rows_cache) > 2:
                self._rows_cache.popitem(last=False)
        return {"metadata": result["metadata"], "columns": result["columns"], "rows": rows}

    def _sql_identifier(self, name):
        relation = RelationIdentifier.from_stable_id(name)
        preparer = self.engine.dialect.identifier_preparer
        table = ".".join(preparer.quote_identifier(part) for part in (relation.schema, relation.relation) if part is not None)
        return relation, table

    @contextmanager
    def _connection(self, kind):
        with self.engine.connect() as connection:
            if self.dialect == "hive" and kind in {"sample", "bounded_count"}:
                # Isolated session settings, verified on local HiveServer2;
                # exact under-threshold profiling uses its existing sessions.
                # Do not return these settings to the shared engine pool.
                connection.detach()
                try:
                    connection.execute(sa.text("SET hive.fetch.task.conversion=more"))
                    connection.execute(sa.text("SET hive.fetch.task.conversion.threshold=-1"))
                except sa.exc.SQLAlchemyError:
                    self.check_cancelled()
                    # A server whitelist may refuse these settings, and the
                    # refused statement closed that session. Hive's own fetch
                    # rules then apply; EXPLAIN still guards every sample.
                    with self.engine.connect() as fallback:
                        fallback.detach()
                        yield fallback
                    return
            yield connection

    def _execute(self, name, kind, statement, parameters=None):
        from .publication_retry import retry_source_read

        try:
            return retry_source_read(lambda _: self._execute_read(name, kind, statement, parameters),
                                     self.check_cancelled)
        except Exception:
            if self.table_readings is not None and name in self.table_readings:
                self.table_readings[name]["complete"] = False
            raise

    @contextmanager
    def _bounded_count_timeout(self, connection, statement):
        """Apply a real driver/server deadline only to non-Hive size probes.

        Changed external sessions are detached and closed, so their short
        timeout cannot leak into exact profiling or another concurrent build.
        Hive retains its fetch-task guard and existing 60-second budget.
        """
        budget = BOUNDED_COUNT_TIMEOUT_S
        milliseconds = max(1, math.ceil(budget * 1000))
        raw = connection.connection.driver_connection
        timer = None
        expired = threading.Event()
        try:
            if self.dialect == "sqlite":
                # interrupt() is safe across threads and preserves any existing
                # SQLite progress handler installed by the source handle.
                def interrupt():
                    expired.set()
                    raw.interrupt()
                timer = threading.Timer(budget, interrupt)
                timer.daemon = True
                timer.start()
            elif self.dialect == "postgresql":
                connection.execute(sa.text(f"SET LOCAL statement_timeout = {milliseconds}"))
            elif self.dialect == "mysql":
                raw._read_timeout = budget
                statement = statement.replace("SELECT ", f"SELECT /*+ MAX_EXECUTION_TIME({milliseconds}) */ ", 1)
            elif self.dialect == "oracle":
                raw.call_timeout = milliseconds
            elif self.dialect == "trino":
                raw.request_timeout = budget
                connection.execute(sa.text(f"SET SESSION query_max_run_time = '{math.ceil(budget)}s'"))
            elif self.dialect in {"clickhouse", "clickhousedb"}:
                client = raw.client
                client.timeout = type(client.timeout)(connect=budget, read=budget)
                statement += f" SETTINGS max_execution_time={math.ceil(budget)}, timeout_overflow_mode='throw'"
            elif (traits := traits_for(self.dialect)) is not None and traits.bounded_count_sql is not None:
                pass  # A registered bounded count declares itself cheap; no short deadline.
            else:
                raise SampleSkipped(f"{self.dialect} 未配置有界计数的短时限")
            yield statement
            if expired.is_set():
                raise SampleSkipped(f"核实行数超过 {budget:.0f} 秒")
        finally:
            if timer is not None:
                timer.cancel()
                timer.join()
            if self.dialect != "sqlite":
                # Keep driver_connection available to the build's pause/load
                # listeners through execute and fetch. Detach only afterwards,
                # before the outer connection context closes this short session.
                connection.detach()

    def _execute_read(self, name, kind, statement, parameters=None):
        self.check_cancelled()
        with self.concurrency.measure((name, kind)) if self.concurrency else nullcontext(), self._connection(kind) as connection, \
                self._bounded_count_timeout(connection, statement) if kind == "bounded_count" and self.dialect != "hive" else nullcontext(statement) as statement:
            if self.dialect == "hive" and kind in {"sample", "bounded_count"}:
                plan = "\n".join(_cell(cell) for row in connection.execute(sa.text("EXPLAIN " + statement)).fetchall() for cell in row)
                if hive_plan_launches_job(plan):
                    raise SampleSkipped("读取样本需要在 Hive 上启动 MapReduce/Tez 任务（视图或不能直接读取的表），为不占用集群资源已跳过"
                                        if kind == "sample" else "核实行数需要在 Hive 上启动任务")
            result = connection.execute(sa.text(statement), parameters or {})
            if self.dialect == "hive" and kind == "bounded_count":
                # A fetch task reads only as far as the client fetches, so
                # stopping here also stops the server. Rows are one integer:
                # large batches (measured: 2 M rows in 11 s instead of 23 s).
                if (cursor := getattr(result, "cursor", None)) is not None:
                    cursor.arraysize = 10_000
                count, started = 0, time.monotonic()
                while chunk := result.fetchmany(10_000):
                    count += len(chunk)
                    self.check_cancelled()
                    if time.monotonic() - started > HIVE_VERIFY_MAX_S:
                        raise SampleSkipped(f"核实行数超过 {HIVE_VERIFY_MAX_S:.0f} 秒")
                return ["row_count"], [[count]]
            keys = list(result.keys())
            if kind == "sample":
                return keys, self._bounded_rows(result)
            if kind == "partitions":
                names = []
                while chunk := result.fetchmany(10_000):
                    names.extend([_cell(row[0])] for row in chunk if row)
                    if len(names) > MAX_PARTITION_NAMES:
                        raise ValueError(f"分区超过 {MAX_PARTITION_NAMES:,} 个")
                return keys, names
            return keys, [[_checkpoint_value(value) for value in row] for row in result.fetchall()]

    def _call_traits(self, name, kind, call):
        """Run one registered dialect hook in the same slot and connection as SQL reads."""
        self.check_cancelled()
        with self.concurrency.measure((name, kind)) if self.concurrency else nullcontext(), self._connection(kind) as connection:
            return call(connection)

    def _bounded_rows(self, result):
        # The server-side LIMIT bounds the rows; this also bounds their bytes.
        rows, size = _SampleRows(), 0
        cursor = getattr(result, "cursor", None) if self.dialect == "hive" else None
        # Small chunks: rows of large text must not overshoot the cap by a whole chunk.
        fetch = 100
        if cursor is not None:
            cursor.arraysize = fetch = HIVE_FETCH_ROWS[0]
        while len(rows) < self.sample_size and not rows.byte_capped:
            chunk = result.fetchmany(min(fetch, self.sample_size - len(rows)))
            if not chunk:
                break
            for record in chunk:
                values = [_checkpoint_value(value) for value in record]
                rows.append(values)
                size += 16 * len(values) + sum(_value_size(value) for value in values if value is not None)
                if size > SAMPLE_MAX_BYTES:
                    rows.byte_capped = True
                    break
            if cursor is not None:
                low, high = HIVE_FETCH_ROWS
                cursor.arraysize = fetch = max(low, min(high, HIVE_FETCH_BYTES * len(rows) // max(size, 1)))
        return rows

    def _catalog_count(self, name, relation, table_sql):
        dialect = self.dialect
        source = None
        sampling_key = False
        if dialect == "mysql" and self.catalog_counts is not None:
            return _valid_count(self.catalog_counts.get(name)), "MySQL information_schema.tables.TABLE_ROWS", False, False
        if (traits := traits_for(dialect)) is not None and traits.catalog_rows is not None:
            try:
                found = self._call_traits(name, "catalog_count", lambda connection: traits.catalog_rows(connection, relation))
            except Exception:
                self.check_cancelled()
                found = None
            if found is None:
                return None, None, False, False
            count, source = found
            return _valid_count(count), source, False, False
        try:
            params = {"table": relation.relation}
            if dialect == "mysql":
                params["schema"] = relation.schema or self.engine.url.database
                sql = "SELECT TABLE_ROWS FROM information_schema.tables WHERE TABLE_SCHEMA = :schema AND TABLE_NAME = :table AND TABLE_TYPE = 'BASE TABLE'"
                source = "MySQL information_schema.tables.TABLE_ROWS"
            elif dialect == "postgresql":
                params["schema"] = relation.schema
                sql = ("SELECT c.reltuples FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                       "WHERE c.relname = :table AND n.nspname = COALESCE(:schema, current_schema()) AND c.relkind IN ('r', 'p', 'm')")
                source = "PostgreSQL pg_class.reltuples"
            elif dialect == "oracle":
                params["schema"] = relation.schema
                sql = "SELECT NUM_ROWS FROM ALL_TABLES WHERE OWNER = COALESCE(:schema, SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')) AND TABLE_NAME = :table"
                source = "Oracle ALL_TABLES.NUM_ROWS"
            elif dialect == "trino":
                sql, params = f"SHOW STATS FOR {table_sql}", {}
                source = "Trino SHOW STATS FOR"
            elif dialect in {"clickhousedb", "clickhouse"}:
                params["schema"] = relation.schema
                sql = "SELECT total_rows, sampling_key FROM system.tables WHERE database = COALESCE(:schema, currentDatabase()) AND name = :table"
                source = "ClickHouse system.tables.total_rows"
            else:
                return None, None, False, False
            keys, rows = self._execute(name, "catalog_count", sql, params)
            if dialect == "trino":
                self._catalog_statistics[name] = [keys, rows]
                index = next((i for i, key in enumerate(keys) if key.casefold() == "row_count"), None)
                count = next((_valid_count(row[index]) for row in rows if row and row[0] is None), None) if index is not None else None
            else:
                count = _valid_count(rows[0][0]) if rows else None
                if dialect in {"clickhousedb", "clickhouse"} and rows and len(rows[0]) > 1:
                    sampling_key = bool(rows[0][1] and str(rows[0][1]).strip())
            return count, source, sampling_key, False
        except sa.exc.SQLAlchemyError:
            # A requested pause must not turn into a fallback source query.
            self.check_cancelled()
            return None, None, False, False

    def _hive_decide(self, name, table_sql):
        """Hive table stats are trusted only when Hive marks them accurate.

        Untrusted, zero or missing counts mean "large": a sample of a small
        table is complete anyway, while exact statistics on a 10-billion-row
        table would scan it many times. Accurate stats that call the table
        small are confirmed by one fetch-task read (see HIVE_VERIFY_MAX_S),
        because Hive keeps them unchanged when files change outside it.
        """
        info = None
        try:
            keys, rows = self._execute(name, "catalog_count", f"DESCRIBE FORMATTED {table_sql}")
            self._catalog_statistics[name] = [keys, rows]
            info = hive_table_info(rows)
        except Exception:
            self.check_cancelled()
        base = {"sampling_key": False, "use_block": False, "partitioned": bool(info and info["partitioned"]),
                **({"catalog_statistics": self._catalog_statistics[name]} if name in self._catalog_statistics else {})}
        if info is None:
            return {**base, "sampled": True, "row_count": None, "row_count_source": "Hive 表信息读取失败",
                    "row_count_is_estimate": True, "sample_reason": "表信息读取失败，按大表处理"}
        if info["table_type"] == "VIRTUAL_VIEW":
            return {**base, "sampled": True, "view": True, "row_count": None, "row_count_source": "视图（无目录行数）",
                    "row_count_is_estimate": True, "sample_reason": "视图直接采样"}
        count, size = info["num_rows"], info["total_size"]
        if not (info["basic_accurate"] and count):
            source = ("Hive 元数据没有行数" if count is None else "Hive 元数据行数为 0" if count == 0
                      else f"Hive 元数据行数 {count:,} 未标记为准确")
            return {**base, "sampled": True, "row_count": None, "row_count_source": source,
                    "row_count_is_estimate": True, "sample_reason": "元数据行数不可靠，按大表处理"}
        decision = {**base, "row_count": count, "row_count_source": "Hive 表统计信息（numRows）", "row_count_is_estimate": True}
        if count > self.threshold:
            return {**decision, "sampled": True, "sample_reason": f"超过阈值 {self.threshold:,}"}
        if size is not None and size > HIVE_EXACT_MAX_BYTES:
            return {**decision, "sampled": True, "sample_reason": f"数据量 {size / (1 << 30):.1f} GB 超过 1 GB，按大表处理"}
        try:
            _, rows = self._execute(name, "bounded_count", f"SELECT 1 FROM {table_sql} LIMIT {count + 1}")
        except Exception as exc:
            self.check_cancelled()
            return {**decision, "sampled": True, "row_count": None, "row_count_source": f"Hive 元数据行数 {count:,}（未能核实）",
                    "sample_reason": f"无法核实元数据行数（{_skip_reason(exc)}），按大表处理"}
        actual = _valid_count(rows[0][0]) if rows else None
        if actual is None or actual > count:
            return {**decision, "sampled": True, "row_count": None, "row_count_source": f"Hive 元数据行数 {count:,} 已过期（实际更多）",
                    "sample_reason": "元数据行数过期，按大表处理"}
        return {**decision, "sampled": False, "row_count": actual, "row_count_is_estimate": False,
                "row_count_source": "Hive 表统计信息（numRows），已直读核实"}

    def _decide(self, name, relation, table_sql, is_view):
        if self.threshold == 0:
            return {"sampled": False, "row_count": None, "row_count_source": "采样已关闭", "row_count_is_estimate": False,
                    "sampling_key": False, "partitioned": False, "use_block": False}
        if is_view:
            return {"sampled": True, "row_count": None, "row_count_source": "视图（无目录行数）", "row_count_is_estimate": True,
                    "sampling_key": False, "partitioned": False, "use_block": False, "sample_reason": "视图直接采样", "view": True}
        if self.dialect == "hive":
            return self._hive_decide(name, table_sql)
        count, source, sampling_key, partitioned = self._catalog_count(name, relation, table_sql)
        estimate = count is not None
        use_block = estimate
        if self.dialect == "mysql":
            needs_count = count is None or count >= MYSQL_ESTIMATE_COUNT_THRESHOLD
        else:
            needs_count = count is None or count <= self.threshold
        if needs_count:
            _, rows = self._execute(name, "bounded_count", bounded_count_sql(self.dialect, table_sql, self.threshold))
            count = _valid_count(rows[0][0]) if rows else None
            if count is None:
                raise ValueError(f"bounded row count unavailable for {name}")
            estimate = count > self.threshold
            use_block = False
            source = "有界计数（阈值 + 1）"
        return {"sampled": count > self.threshold, "row_count": count, "row_count_source": source,
                "data_read": needs_count,
                "row_count_is_estimate": estimate, "sampling_key": sampling_key, "partitioned": partitioned,
                "use_block": use_block, **({"sample_reason": f"超过阈值 {self.threshold:,}"} if count > self.threshold else {}),
                **({"catalog_statistics": self._catalog_statistics[name]} if name in self._catalog_statistics else {})}

    def _sample_info(self, rows, method, *, complete=None, **extra):
        capped = getattr(rows, "byte_capped", False)
        if capped:
            method += f"；样本超过 {SAMPLE_MAX_BYTES >> 20} MB，只读取了 {_rows_text(len(rows))}行"
        if complete is None:
            complete = len(rows) < self.sample_size
        return list(rows), {"method": method, "complete": bool(complete and not capped), "byte_capped": capped, **extra}

    def _newest_partitions(self, name, table_sql):
        try:
            _, rows = self._execute(name, "partitions", f"SHOW PARTITIONS {table_sql}")
        except Exception:
            self.check_cancelled()
            return None
        specs = [spec for row in rows if row and (spec := _partition_spec(row[0])) is not None]
        return newest_partitions(specs) if len(specs) == len(rows) else None

    def _hive_sample_rows(self, name, table_sql, columns, decision, where=""):
        """Rows and whether they came from a block sample.

        The plain LIMIT is a fetch task only while Hive's fetch threshold allows
        it (200 MB by default when the server refuses our SET). A table, not a
        view, then reads its first HIVE_BLOCK_SAMPLE_MB through TABLESAMPLE,
        which Hive 4 also serves as a fetch task.
        """
        try:
            return self._execute(name, "sample", f"SELECT {columns} FROM {table_sql}{where} LIMIT {self.sample_size}")[1], False
        except SampleSkipped:
            if decision.get("view"):
                raise
            block = f"SELECT {columns} FROM {table_sql} TABLESAMPLE({HIVE_BLOCK_SAMPLE_MB}M){where} LIMIT {self.sample_size}"
            return self._execute(name, "sample", block)[1], True

    def _read_hive_sample(self, name, table_sql, columns, decision):
        newest = self._newest_partitions(name, table_sql) if decision.get("partitioned") else None
        if newest:
            quote = self.engine.dialect.identifier_preparer.quote_identifier
            read = None
            for step in PARTITION_STEPS:
                chosen = newest[:step]
                try:
                    rows, block = self._hive_sample_rows(name, table_sql, columns, decision, f" WHERE {partition_filter(chosen, quote)}")
                except Exception:
                    self.check_cancelled()
                    if read is None:
                        raise
                    # Older partitions would need a cluster job, or cannot be read:
                    # keep what the newer ones gave.
                    break
                read = chosen, rows, block
                if len(rows) >= self.sample_size or getattr(rows, "byte_capped", False) or len(chosen) == len(newest):
                    break
            chosen, rows, block = read
            if len(chosen) == len(newest):
                method = f"全部 {len(newest)} 个分区中的前 {_rows_text(self.sample_size)}行"
                scope = f"样本覆盖全部 {len(newest)} 个分区"
            else:
                method = f"最近 {len(chosen)} 个分区（共 {len(newest)} 个）中的前 {_rows_text(self.sample_size)}行"
                scope = f"样本只来自最近 {len(chosen)} 个分区，较早分区里的取值可能没有出现"
            if block:
                method += f"（每次只读前 {HIVE_BLOCK_SAMPLE_MB} MB 数据）"
            return self._sample_info(rows, method, complete=len(chosen) == len(newest) and len(rows) < self.sample_size and not block,
                                     partition_scope=scope, partitions_read=len(chosen), partitions_total=len(newest))
        rows, block = self._hive_sample_rows(name, table_sql, columns, decision)
        method, extra = f"前 {_rows_text(self.sample_size)}行", {}
        if block:
            method = f"前 {HIVE_BLOCK_SAMPLE_MB} MB 数据中的前 {_rows_text(self.sample_size)}行（Hive 块采样）"
            extra["complete"] = False
        if decision.get("partitioned"):
            extra["partition_scope"] = "未指定分区过滤；样本来自 Hive 执行读取顺序返回的分区，不保证覆盖所有分区"
            method += "；分区由 Hive 读取顺序决定，不保证覆盖所有分区"
        return self._sample_info(rows, method, **extra)

    def _read_sample(self, name, table_sql, names, decision):
        columns = ", ".join(self.engine.dialect.identifier_preparer.quote_identifier(column) for column in names)
        if self.dialect == "hive":
            return self._read_hive_sample(name, table_sql, columns, decision)
        if (traits := traits_for(self.dialect)) is not None and traits.sample_rows is not None:
            relation = RelationIdentifier.from_stable_id(name)
            try:
                drawn = self._call_traits(name, "sample", lambda connection: traits.sample_rows(connection, relation, list(names), self.sample_size))
            except Exception as exc:
                # Fall back to the SQL sample below; a pause still propagates.
                self.check_cancelled()
                if self.dialect in {"elasticsearch", "es"}:
                    from .knowledge_profile import _heavy_source_error
                    if _heavy_source_error(exc):
                        raise  # Even the minimum sample was refused; don't replay a larger SQL read.
                drawn = None
            if drawn is not None:
                rows, method = drawn
                extra = {}
                if self.dialect in {"elasticsearch", "es"} and ("样本上限已减为" in method or self.sample_size > 10_000):
                    # A smaller successful request is not a full-table read,
                    # even when it returned fewer rows than the configured size.
                    extra["complete"] = False
                return self._sample_info(self._bounded_rows(_ListResult(rows)), method, **extra)
        sql = sample_sql(self.dialect, table_sql, self.sample_size, decision["row_count"],
                         columns_sql=columns, sampling_key=decision["sampling_key"], use_block=decision["use_block"])
        rows = self._execute(name, "sample", sql)[1]
        percent = _percentage_text(decision["row_count"], self.sample_size)
        if "TABLESAMPLE SYSTEM" in sql:
            method = f"SYSTEM 块采样（{percent}%，最多 {_rows_text(self.sample_size)}行）"
        elif "SAMPLE BLOCK" in sql:
            percent = _oracle_percentage_text(decision["row_count"], self.sample_size)
            method = f"BLOCK 块采样（{percent}%，最多 {_rows_text(self.sample_size)}行）"
        elif " SAMPLE " in sql:
            method = f"采样键采样（{percent}%，最多 {_rows_text(self.sample_size)}行）"
        else:
            method = f"前 {_rows_text(self.sample_size)}行"
        extra = {"partition_scope": "未指定分区过滤；样本来自 Hive 执行读取顺序返回的分区，不保证覆盖所有分区"} if decision.get("partitioned") else {}
        if "TABLESAMPLE SYSTEM" in sql or "SAMPLE BLOCK" in sql or " SAMPLE " in sql:
            # Exhausting a sampled subset says nothing about the unsampled rows.
            extra["complete"] = False
        return self._sample_info(rows, method, **extra)

    def _fetch(self, name, relation, table_sql, names, decision, is_view):
        metadata = {key: decision[key] for key in ("sampled", "row_count", "row_count_source", "row_count_is_estimate")}
        metadata.update(exact=not decision["sampled"], sample_rows=0, sample_size=self.sample_size,
                        method="全表精确统计", threshold=self.threshold, sample_row_threshold=self.threshold, probability_margin=PROBABILITY_MARGIN,
                         coverage_basis="full_statistics", label="", is_view=is_view,
                         data_read=decision.get("data_read", False))
        if decision.get("sample_reason"):
            metadata["sample_reason"] = decision["sample_reason"]
        if not decision["sampled"]:
            if (self.dialect in {"elasticsearch", "es"} and decision["row_count"] == 0
                    and not decision["row_count_is_estimate"] and decision.get("data_read")):
                # The same scoped SQL account already confirmed an empty snapshot.
                # Reuse the empty observation instead of one aggregate per column.
                metadata.update(method="SQL COUNT(*) 确认当前账号可见文档数为 0",
                                row_count_source="Elasticsearch SQL COUNT(*)", coverage_basis="exact_empty_count")
                metadata["label"] = sampling_label(metadata)
                return {"metadata": metadata, "columns": names, "rows": []}
            return {"metadata": metadata, "columns": names, "rows": None}
        rows_key, info_key = json.dumps(["rows", name]), json.dumps(["sample_info", name])
        info = self.checkpoint.get(info_key, _MISSING) if self.checkpoint else _MISSING
        rows = self.checkpoint.get(rows_key, _MISSING) if self.checkpoint and info is not _MISSING else _MISSING
        durable = rows is not _MISSING
        if info is _MISSING or rows is _MISSING:
            try:
                rows, info = self._read_sample(name, table_sql, names, decision)
            except Exception as exc:
                from .knowledge_profile import _failure_code
                if _failure_code(exc) != "permission":
                    raise
                readable = self._readable_projection(name, relation, names)
                if not readable or readable == names:
                    raise
                rows, info = self._read_sample(name, table_sql, readable, decision)
                info["denied_columns"] = [column for column in names if column not in readable]
            if self.checkpoint is not None:
                # Persist a successful sample before the next metadata query's
                # pause boundary; an interrupted catalog read must not redraw it.
                durable = self.checkpoint.set(rows_key, rows) is not False
                if durable:
                    self.checkpoint.set(info_key, info)
        denied = decision.get("denied_columns", []) + info.get("denied_columns", [])
        names = [column for column in names if column not in denied]
        metadata.update(sample_rows=len(rows), exact=info["complete"], method=info["method"], data_read=True,
                        coverage_basis="short_sample_policy" if info["complete"] else "sample")
        if denied:
            metadata["denied_columns"] = list(denied)
        for key in ("partition_scope", "partitions_read", "partitions_total", "byte_capped"):
            if key in info:
                metadata[key] = info[key]
        metadata = normalized_sampling_metadata(metadata)
        metadata["label"] = sampling_label(metadata)
        from .database_statistics import read_statistics
        metadata["database_statistics"] = read_statistics(self, name, relation, table_sql, names, decision)
        metadata["database_statistics_missing_columns"] = [column for column in names if column not in metadata["database_statistics"]]
        if self.checkpoint is not None and durable:
            return {"metadata": metadata, "columns": names, "rows_key": rows_key}
        return {"metadata": metadata, "columns": names, "rows": rows}

    def _readable_projection(self, name, relation, names):
        """Isolate denied columns by probing only the failed, selected projection."""
        from .knowledge_profile import _failure_code, _observation_table

        table = _observation_table(relation.stable_id)

        def probe(columns):
            select = sa.select(*(sa.column(sa.sql.quoted_name(column, True)) for column in columns))
            query = select.select_from(table).limit(0)
            statement = str(query.compile(dialect=self.engine.dialect, compile_kwargs={"literal_binds": True}))
            try:
                self._execute(name, "access", statement)
                return columns
            except Exception as exc:
                if _failure_code(exc) != "permission":
                    raise
                if len(columns) == 1:
                    return []
            middle = len(columns) // 2
            return probe(columns[:middle]) + probe(columns[middle:])

        return probe(names)

    def _prepare(self, name, column_names, is_view):
        from .knowledge_profile import _ProfileFailure, _failure_code

        relation, table_sql = self._sql_identifier(name)
        names = [normalize_identifier(column, field="sample column") for column in column_names]
        if not names:
            raise _ProfileFailure("no_columns")
        decision_key, result_key = json.dumps(["decision", name]), json.dumps(["result", name])
        saved = self.checkpoint.get(result_key, _MISSING) if self.checkpoint else _MISSING
        if saved is not _MISSING and saved["metadata"].get("skipped"):
            return saved, False
        def decide():
            try:
                return self._decide(name, relation, table_sql, is_view)
            except Exception as exc:
                if _failure_code(exc) != "permission":
                    raise
                readable = self._readable_projection(name, relation, names)
                if not readable:
                    raise
                return {"sampled": True, "row_count": None, "row_count_source": "未能核实行数",
                        "row_count_is_estimate": True, "sampling_key": False, "use_block": False,
                        "partitioned": False, "denied_columns": [column for column in names if column not in readable]}

        decision = self.checkpoint.compute(decision_key, decide) if self.checkpoint else decide()
        is_view = is_view or bool(decision.get("view"))
        if saved is not _MISSING and ("rows_key" not in saved or self.checkpoint.get(saved["rows_key"], _MISSING) is not _MISSING):
            saved["metadata"].setdefault("is_view", is_view)
            return saved, False
        result = self._fetch(name, relation, table_sql,
                             [column for column in names if column not in decision.get("denied_columns", ())],
                             decision, is_view)
        if self.checkpoint is not None:
            self.checkpoint.set(result_key, result)
        return result, True

    def _skipped(self, column_names, is_view, exc):
        from .knowledge_profile import _failure_code
        reason = _skip_reason(exc)
        columns = [str(column) for column in column_names]
        metadata = {"sampled": True, "skipped": True, "skip_reason": reason, "exact": False, "sample_rows": 0,
                    "skip_reason_code": "policy" if isinstance(exc, SampleSkipped) else _failure_code(exc),
                    "sample_size": self.sample_size, "row_count": None, "row_count_source": "未读取",
                    "row_count_is_estimate": True, "method": "未取样", "threshold": self.threshold, "sample_row_threshold": self.threshold,
                    "probability_margin": PROBABILITY_MARGIN, "coverage_basis": "skipped", "is_view": is_view,
                    "database_statistics": {}, "database_statistics_missing_columns": columns,
                    "label": f"该表的统计已跳过（{reason}）。"}
        return {"metadata": metadata, "columns": columns, "rows": []}

    def _restore_result(self, result):
        metadata = result["metadata"]
        normalized = normalized_sampling_metadata(metadata)
        if metadata.get("skipped") and metadata.get("skip_reason") != normalized.get("skip_reason"):
            from .knowledge_profile import _log_failure
            _log_failure(RuntimeError(str(metadata.get("skip_reason", ""))), "restored sampling")
        return {**result, "metadata": normalized}

    def prepare(self, name, column_names, *, is_view=False):
        if name in self._results:
            return self.get(name)
        self.check_cancelled()
        reading = self.table_readings.get(name) if self.table_readings is not None else None
        if reading is not None and reading.get("reuse"):
            # A committed observation is self-contained: checkpoint row keys are
            # build-local and must never escape into a later build's cache.
            result = self._restore_result(copy.deepcopy(reading["sampling"]))
            self._results[name] = result
            return self.get(name)
        try:
            result, fresh = self._prepare(name, column_names, is_view)
        except Exception as exc:
            # Pause, cancel and shutdown win over a skip (LoadInterrupted is a
            # BaseException). Anything else costs this table its statistics,
            # never the build, and never a fallback to full-table statistics.
            self.check_cancelled()
            from .redaction import public_error_text
            detail = f"{type(exc).__name__}: {exc}"
            self.skip_details[name] = public_error_text(detail, max_chars=len(detail))
            result, fresh = self._skipped(column_names, is_view, exc), True
            # A skip is final for this job, just like a completed sample. A new
            # build has a separate checkpoint and can try the table again.
            if self.checkpoint is not None:
                self.checkpoint.set(json.dumps(["result", name]), result)
        result = self._restore_result(result)
        self._results[name] = result
        if reading is not None:
            reading["sampling"] = copy.deepcopy(self.get(name))
            observed_at = (self.checkpoint.compute("observed_at", lambda: datetime.now(timezone.utc).isoformat())
                           if self.checkpoint else datetime.now(timezone.utc).isoformat())
            reading["observed_at"] = observed_at
            if result["metadata"].get("skipped"):
                reading["complete"] = False
        if fresh and result["metadata"]["sampled"]:
            self.on_sample(name, result["metadata"])
        # A completed sample is saved before the user-pause boundary; resume
        # retrieves exactly those values instead of drawing again.
        self.check_cancelled()
        return self.get(name)

    def retry_failed(self, name, column_names, *, is_view=False):
        """Retry one failed sample after peer tables without redrawing successes."""
        result = self._results.get(name)
        if result is not None and not result["metadata"].get("skipped"):
            return self.get(name)
        self._results.pop(name, None)
        if self.checkpoint is not None:
            self.checkpoint.delete(json.dumps(["result", name]))
        return self.prepare(name, column_names, is_view=is_view)

    def annotate_metadata(self, name, **updates):
        """Persist a scope explanation together with the already-read rows."""
        result = self._results[name]
        result["metadata"].update(updates)
        if self.checkpoint is not None:
            self.checkpoint.set(json.dumps(["result", name]), result)
        if self.table_readings is not None and name in self.table_readings:
            self.table_readings[name]["sampling"] = copy.deepcopy(self.get(name))
        return self.get(name)

    def force_sample(self, name, column_names, *, reason):
        """Replace refused exact statistics with a bounded, honestly labelled sample."""
        self.check_cancelled()
        saved = self.get(name)
        if saved and saved["metadata"].get("sampled") and not saved["metadata"].get("skipped"):
            return saved
        relation, table_sql = self._sql_identifier(name)
        metadata = saved["metadata"] if saved else {}
        decision = {"sampled": True, "row_count": metadata.get("row_count"),
                    "row_count_source": metadata.get("row_count_source", "未能核实行数"),
                    "row_count_is_estimate": metadata.get("row_count_is_estimate", True),
                    "sampling_key": False, "use_block": False, "sample_reason": reason}
        if self.checkpoint is not None:
            self.checkpoint.set(json.dumps(["decision", name]), decision)
            self.checkpoint.delete(json.dumps(["result", name]))
        self._results.pop(name, None)
        # prepare owns failure handling and checkpoints; the forced decision
        # must also apply when a caller uses an in-memory sampler.
        if self.checkpoint is not None:
            return self.prepare(name, column_names, is_view=metadata.get("is_view", False))
        try:
            result = self._fetch(name, relation, table_sql, list(column_names), decision, metadata.get("is_view", False))
        except Exception as exc:
            self.check_cancelled()
            result = self._skipped(column_names, metadata.get("is_view", False), exc)
        self._results[name] = self._restore_result(result)
        self.on_sample(name, result["metadata"])
        return self.get(name)
