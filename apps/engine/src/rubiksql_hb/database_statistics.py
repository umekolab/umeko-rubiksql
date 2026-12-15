"""Optional catalog column facts for sampled tables; no data-table probes."""
import csv
import io
import json
import math

from .dialect_traits import traits_for


def _number(value):
    try:
        result = float(value)
        return int(result) if result.is_integer() else result if math.isfinite(result) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _put(facts, name, value, *, numeric=False):
    if value is None or value == "":
        return
    value = _number(value) if numeric else value
    if value is not None and (not numeric or value >= 0):
        facts[name] = value


def hive_accuracy(rows):
    """Only explicit per-column COLUMN_STATS=true establishes accuracy."""
    for row in rows:
        cells = [str(cell).strip() if cell is not None else "" for cell in row]
        for index, cell in enumerate(cells[:-1]):
            if cell.casefold() == "column_stats_accurate":
                try:
                    encoded = cells[index + 1]
                    # Hive formatted output escapes JSON quotes (and some
                    # transports preserve a second escape layer).
                    for _ in range(3):
                        if '\\"' in encoded:
                            encoded = encoded.replace('\\"', '"')
                    value = json.loads(encoded)
                    columns = value.get("COLUMN_STATS", {}) if isinstance(value, dict) else {}
                    return {str(name) for name, accurate in columns.items() if str(accurate).casefold() == "true"}
                except (ValueError, TypeError, AttributeError):
                    return set()
    return set()


def parse_hive(keys, rows, column, accurate):
    if column not in accurate:
        return {}
    headers = [str(key).strip().lower().lstrip("# ") for key in keys]
    # HiveServer2's formatted output can be a transposed key/value result,
    # while CLI/older drivers expose the header plus one wide data row.
    if rows and all(len(row) == 2 for row in rows):
        transposed = {str(row[0]).strip().lstrip("# ").lower(): row[1] for row in rows}
        if str(transposed.get("col_name", "")).strip() == column:
            headers, rows = list(transposed), [list(transposed.values())]
    facts = {"source": "Hive DESCRIBE FORMATTED", "accuracy_basis": "COLUMN_STATS_ACCURATE.COLUMN_STATS=true"}
    for row in rows:
        cells = [str(cell).strip() if cell is not None else "" for cell in row]
        if cells and cells[0].lstrip("# ").lower() == "col_name":
            headers = [cell.lower().lstrip("# ") for cell in cells]
            continue
        values = dict(zip(headers, row))
        if str(values.get("col_name", "")).strip() != column:
            continue
        for name, field in [("distinct_count", "distinct_count"), ("num_nulls", "null_count"),
                            ("avg_col_len", "avg_length"), ("max_col_len", "max_length")]:
            _put(facts, field, values.get(name), numeric=True)
        for field in ("min", "max"):
            value = values.get(field)
            if value not in (None, ""):
                facts[field] = _number(value) if _number(value) is not None else str(value)
    return facts if len(facts) > 2 else {}


def _array(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str) and value.startswith("{") and value.endswith("}"):
        return next(csv.reader(io.StringIO(value[1:-1]), escapechar="\\")) if value != "{}" else []
    return []


def parse_statistics(dialect, keys, rows, row_count=None):
    """Normalize only available facts; zero, missing and fractions stay distinct."""
    result = {}
    for values in rows:
        row = dict(zip([str(key).lower() for key in keys], values))
        name = row.get("column_name") or row.get("attname")
        if name is None:
            continue
        facts = {}
        if dialect == "postgresql":
            facts["source"] = "PostgreSQL pg_stats"
            distinct = _number(row.get("n_distinct"))
            if distinct is not None:
                if distinct >= 0:
                    facts["distinct_count"] = distinct
                elif row_count is not None:
                    facts["distinct_count"] = -distinct * row_count
                    facts["distinct_count_basis"] = "-n_distinct × estimated table rows"
            _put(facts, "null_fraction", row.get("null_frac"), numeric=True)
            common, frequencies = _array(row.get("most_common_vals")), _array(row.get("most_common_freqs"))
            facts["most_common_values"] = [{"value": value, "frequency": _number(frequency)}
                                           for value, frequency in zip(common, frequencies) if _number(frequency) is not None]
            bounds = _array(row.get("histogram_bounds"))
            if bounds:
                facts["histogram_bounds"] = bounds
        elif dialect == "oracle":
            facts["source"] = "Oracle ALL_TAB_COL_STATISTICS"
            _put(facts, "distinct_count", row.get("num_distinct"), numeric=True)
            _put(facts, "null_count", row.get("num_nulls"), numeric=True)
            _put(facts, "avg_length", row.get("avg_col_len"), numeric=True)
            # RAW encoding depends on type/charset. Deliberately skip min/max
            # instead of presenting opaque bytes as literal source values.
        elif dialect == "trino":
            facts["source"] = "Trino SHOW STATS FOR"
            _put(facts, "distinct_count", row.get("distinct_values_count"), numeric=True)
            _put(facts, "null_fraction", row.get("nulls_fraction", row.get("nulls_fractions")), numeric=True)
            _put(facts, "min", row.get("low_value"))
            _put(facts, "max", row.get("high_value"))
        elif dialect == "mysql":
            histogram = row.get("histogram")
            try:
                histogram = json.loads(histogram) if isinstance(histogram, (str, bytes)) else histogram
                if not isinstance(histogram, dict):
                    continue
                buckets, kind = histogram["buckets"], histogram["histogram-type"]
                if kind not in {"singleton", "equi-height"}:
                    continue
                facts = {"source": "MySQL information_schema.COLUMN_STATISTICS", "histogram_type": kind,
                         "histogram_buckets": buckets, "histogram_bounds":
                         [bucket[0] for bucket in buckets] if kind == "singleton" else [[bucket[0], bucket[1]] for bucket in buckets]}
                _put(facts, "distinct_count", len(buckets) if kind == "singleton" else sum(bucket[3] for bucket in buckets), numeric=True)
                _put(facts, "null_fraction", histogram.get("null-values"), numeric=True)
                _put(facts, "histogram_sampling_rate", histogram.get("sampling-rate"), numeric=True)
                _put(facts, "last_updated", histogram.get("last-updated"))
                facts["distinct_count_basis"] = "histogram singleton buckets" if kind == "singleton" else "sum of histogram bucket distinct counts"
            except (KeyError, ValueError, TypeError, IndexError):
                continue
        if facts.get("null_fraction") is not None and row_count is not None:
            facts["null_count"] = facts["null_fraction"] * row_count
        facts = {key: value for key, value in facts.items() if value != []}
        if len(facts) > 1:
            result[str(name)] = facts
    return result


def read_statistics(sampler, name, relation, table_sql, columns, decision):
    """Read once within the sampler result checkpoint and source engine hooks."""
    dialect, catalog = sampler.dialect, decision.get("catalog_statistics")
    count = decision.get("row_count") if decision.get("row_count_source") != "有界计数（阈值 + 1）" else None
    execute = lambda sql, params=None: sampler._execute(name, "database_statistics", sql, params)
    if (traits := traits_for(dialect)) is not None:
        # A registered dialect states its statistics itself; None means it has none.
        if traits.statistics is None:
            return {}
        try:
            facts = traits.statistics(sampler, name, relation, table_sql, columns, decision)
            return {column: value for column, value in (facts or {}).items() if column in columns}
        except Exception:
            sampler.check_cancelled()
            return {}
    try:
        if dialect == "hive":
            if catalog is None:
                catalog = execute(f"DESCRIBE FORMATTED {table_sql}")
            accurate = hive_accuracy(catalog[1])
            result = {}
            for column in columns:
                if column in accurate:
                    try:
                        quoted = sampler.engine.dialect.identifier_preparer.quote_identifier(column)
                        keys, rows = execute(f"DESCRIBE FORMATTED {table_sql} {quoted}")
                        facts = parse_hive(keys, rows, column, accurate)
                        if facts:
                            result[column] = facts
                    except Exception:
                        sampler.check_cancelled()
            return result
        if dialect == "trino":
            keys, rows = catalog if catalog is not None else execute(f"SHOW STATS FOR {table_sql}")
        elif dialect == "postgresql":
            keys, rows = execute("SELECT attname, n_distinct, null_frac, most_common_vals::text, most_common_freqs, histogram_bounds::text "
                                 "FROM pg_stats WHERE schemaname = COALESCE(:schema, current_schema()) AND tablename = :table AND inherited = false",
                                 {"schema": relation.schema, "table": relation.relation})
        elif dialect == "oracle":
            keys, rows = execute("SELECT COLUMN_NAME, NUM_DISTINCT, NUM_NULLS, LOW_VALUE, HIGH_VALUE, AVG_COL_LEN "
                                 "FROM ALL_TAB_COL_STATISTICS WHERE OWNER = COALESCE(:schema, SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA')) AND TABLE_NAME = :table",
                                 {"schema": relation.schema, "table": relation.relation})
        elif dialect == "mysql":
            keys, rows = execute("SELECT COLUMN_NAME, HISTOGRAM FROM information_schema.COLUMN_STATISTICS WHERE SCHEMA_NAME = :schema AND TABLE_NAME = :table",
                                 {"schema": relation.schema or sampler.engine.url.database, "table": relation.relation})
        else:
            return {}
        return {column: facts for column, facts in parse_statistics(dialect, keys, rows, count).items() if column in columns}
    except Exception:
        sampler.check_cancelled()
        return {}


def statistics_lines(facts):
    if not facts:
        return []
    parts = []
    if "distinct_count" in facts:
        parts.append(f"约 {facts['distinct_count']:g} 个不同值")
    if "null_count" in facts:
        parts.append(f"空值 {facts['null_count']:g}")
    elif "null_fraction" in facts:
        parts.append(f"空值占比 {facts['null_fraction']:.1%}")
    for key, label in [("min", "最小值"), ("max", "最大值"), ("avg_length", "平均长度"), ("max_length", "最大长度")]:
        if key in facts:
            parts.append(f"{label} {facts[key]}")
    lines = ["数据库统计信息（全表估计，可能过期）：" + "，".join(parts)]
    if facts.get("most_common_values"):
        lines.append("来自数据库统计的常见值：" + "，".join(f"{json.dumps(item['value'], ensure_ascii=False)} ({item['frequency']:.1%})" for item in facts["most_common_values"]))
    if facts.get("histogram_bounds"):
        lines.append("来自数据库统计的直方图边界：" + json.dumps(facts["histogram_bounds"], ensure_ascii=False))
    return lines
