"""Register external database schema metadata in the RubikSQL knowledge base."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
import copy
import hashlib
import json
import math
from typing import Any

import heavenbase as hb
import sqlalchemy as sa
from sqlalchemy import inspect as sa_inspect

from .embedding import embed
from .database_concurrency import timed_out
from .identifiers import RelationIdentifier
from .redaction import public_error_text
from .schema import ColumnEntity, DatabaseEntity, EnumValueEntity, TableEntity
from .table_tasks import map_tables


class KnowledgeStorageLengthError(ValueError):
    """Identify an unsupported knowledge storage length without exposing values."""

    code = "KNOWLEDGE_STORAGE_TEXT_LENGTH"
    category = "product_issue"

    def __init__(self, entity: type[hb.Entity], row: Mapping[str, Any], name: str,
                 actual_chars: int, max_chars: int) -> None:
        kind = {"TableEntity": "table", "ColumnEntity": "column",
                "EnumValueEntity": "enum_value", "DatabaseEntity": "database"}[entity.__name__]
        table = row.get("name") if kind == "table" else row.get("table_name")
        column = row.get("name") if kind == "column" else row.get("col_name")
        self.details = {
            "kind": kind,
            "table": public_error_text(table) if table is not None else None,
            "column": public_error_text(column) if column is not None else None,
            "field": name, "actual_chars": actual_chars, "max_chars": max_chars,
        }
        super().__init__(
            f"{self.code}: product issue; kind={kind}; table={self.details['table']!r}; "
            f"column={self.details['column']!r}; field={name}; "
            f"actual_chars={actual_chars}; max_chars={max_chars}; "
            "administrator settings cannot resolve this storage limit"
        )


def _raise_storage_length(entity: type[hb.Entity], row: Mapping[str, Any]) -> None:
    """Add source-object context after HB rejects a bounded text field."""
    for name, descriptor in entity.schema().fields.items():
        value = row.get(name)
        limit = getattr(descriptor.dtype, "max_chars", None)
        if value is not None and isinstance(limit, int) and len(str(value)) > limit:
            raise KnowledgeStorageLengthError(entity, row, name, len(str(value)), limit) from None


@dataclass
class SourceSchema:
    """Hold a reflected source batch before embeddings or knowledge writes occur.

    Args:
        source_id (str): Logical source identity shared by all rows.
        tables (list[dict[str, Any]]): Complete table metadata rows.
        columns (list[dict[str, Any]]): Complete column metadata rows.
        enum_values (list[dict[str, Any]]): Optional explicitly collected values.
        overview (str | None): Optional source description written by setup.
        knowledge_metadata (dict[str, Any]): Source documentation with provenance.
    """

    source_id: str
    tables: list[dict[str, Any]] = field(default_factory=list)
    columns: list[dict[str, Any]] = field(default_factory=list)
    enum_values: list[dict[str, Any]] = field(default_factory=list)
    overview: str | None = None
    knowledge_metadata: dict[str, Any] = field(default_factory=dict)

    def embed(self, *, embedder: Callable[[str], list[float]] | None = None) -> None:
        """Prepare every column and enum vector before writing either store.

        Args:
            embedder: Optional caller-owned embedding function. Omission uses the
                normal fixed-model embedding route; update jobs can memoize one
                unchanged prepared batch across bounded retries.

        Returns:
            None: Attaches vectors to this detached batch after all calls succeed.

        Notes:
            Provider errors propagate; no knowledge store is mutated here.
        """
        embedding = embed if embedder is None else embedder
        columns = [dict(row) for row in self.columns]
        enums = [dict(row) for row in self.enum_values]
        for row in columns:
            description = "\n".join(value for value in (row.get("desc"), row.get("profile_desc")) if value)
            row["desc_vec"] = embedding(description or (
                f"{row['table_name']}.{row['name']} ({row.get('datatype_orig') or 'unknown'})"
            ))
        for row in enums:
            row["value_vec"] = embedding(row.get("value") or "")
        prepared = [(TableEntity, self.tables), (ColumnEntity, columns), (EnumValueEntity, enums)]
        if self.overview is not None:
            prepared.append((DatabaseEntity, [{"object_id": self.source_id, "db_id": self.source_id,
                                               "profile_desc": self.overview, "knowledge_metadata": self.knowledge_metadata}]))
        for entity, rows in prepared:
            schema = entity.schema()
            for row in rows:
                for name, descriptor in schema.fields.items():
                    if name not in row and descriptor.has_default:
                        row[name] = copy.deepcopy(descriptor.default)
                    value = row.get(name)
                    if value is None:
                        if descriptor.required:
                            raise ValueError(f"prepared {entity.__name__} row lacks required field {name}")
                        continue
                    try:
                        descriptor.dtype.validate(value)
                    except ValueError:
                        _raise_storage_length(entity, row)
                        raise
                for name in ("desc_vec", "value_vec"):
                    if name in row and not all(math.isfinite(float(value)) for value in row[name]):
                        raise ValueError("prepared knowledge vectors must contain only finite numbers")
        self.columns, self.enum_values = columns, enums

    def write(self, workspace: hb.HeavenBase) -> dict[str, int]:
        """Embed prepared descriptions and persist this batch to the caller's workspace.

        This is an upsert, not schema synchronization. Existing rows are replaced;
        callers that initialize a source must reject an existing source first.
        All embeddings are computed before the first write. Writes across row and
        vector stores are not transactional; interrupted writes need operator repair.

        Args:
            workspace (hb.HeavenBase): Caller-owned knowledge workspace.

        Returns:
            dict[str, int]: Written table, column, and enum-value counts.
        """
        self.embed()
        workspace.upsert_many(TableEntity, self.tables)
        workspace.upsert_many(ColumnEntity, self.columns)
        workspace.upsert_many(EnumValueEntity, self.enum_values)
        if self.overview is not None:
            workspace.upsert(DatabaseEntity, {
                "object_id": self.source_id,
                "db_id": self.source_id,
                "profile_desc": self.overview,
                "knowledge_metadata": self.knowledge_metadata,
            })
        return {"tables": len(self.tables), "columns": len(self.columns), "enum_values": len(self.enum_values)}


#: Longer values are free text, not enum categories; the statistics queries
#: also keep only the first 200 characters of a value.
ENUM_VALUE_MAX_CHARS = 200


def _safe_id(*parts: object, max_len: int = 60) -> str:
    """Return one stable, readable schema object id or a bounded hash."""
    text_parts = tuple(str(part) for part in parts)
    raw = "__".join(text_parts)
    readable_is_unambiguous = all(
        part and "__" not in part and not part.startswith("_") and not part.endswith("_")
        for part in text_parts
    )
    if len(raw) <= max_len and readable_is_unambiguous:
        return raw
    # Hash the structured tuple, not the ambiguous joined text: ("a__b", "c") and
    # ("a", "b__c") are distinct legal provider identifiers but share the same join.
    payload = json.dumps(text_parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:max_len]


def _schema_names(schemas: Iterable[str]) -> tuple[str | None, ...]:
    """Normalize an optional schema allowlist without ever enumerating a whole catalog."""
    normalized = tuple(
        dict.fromkeys(str(name) for name in schemas if str(name))
    )
    return normalized or (None,)


def _qualified_table(schema_name: str | None, table_name: str) -> str:
    """Return the SQL name stored in knowledge metadata."""
    return f"{schema_name}.{table_name}" if schema_name else table_name


def _relation_identifier(value: object) -> RelationIdentifier:
    """Normalize one public relation input without splitting provider names."""
    if isinstance(value, RelationIdentifier):
        return value
    if isinstance(value, Mapping):
        return RelationIdentifier.from_dict(value)
    return RelationIdentifier.from_stable_id(value)


class _ProbeSkipped(Exception):
    """An enum probe not run because its table already timed out."""


def _relation_names(inspector: sa.Inspector, schema_name: str | None) -> tuple[str, ...]:
    """Return tables and curated views while preserving quote metadata.

    ``quoted_name("orders", True)`` and plain ``"orders"`` compare equal as
    strings, but Oracle can expose them as distinct physical objects (quoted
    lowercase versus conventional unquoted uppercase). Deduplicating through a
    plain string set would silently drop one of them.
    """
    tables = inspector.get_table_names(schema=schema_name)
    try:
        views = inspector.get_view_names(schema=schema_name)
    except NotImplementedError:
        views = []
    return (*tables, *views)


def _reflection_name(dialect: object, physical_name: str) -> str:
    """Convert one physical name to the dialect's Inspector representation."""
    dialect_name = getattr(dialect, "name", "")
    if dialect_name in {"trino", "hive"}:
        # Trino identifiers are case-insensitive even when delimited, while its
        # SQLAlchemy Inspector filters information_schema with a case-sensitive
        # string parameter. Query through one component-level semantic spelling.
        return physical_name.casefold()
    if dialect_name != "oracle":
        return physical_name
    return dialect.normalize_name(physical_name)  # type: ignore[attr-defined, no-any-return]


def _reflection_key(dialect: object, value: object) -> tuple[str, bool]:
    """Return one dialect-semantic Inspector lookup key."""
    if getattr(dialect, "name", "") in {"trino", "hive"}:
        # Quoting never makes a Trino identifier case-sensitive.
        return str(value).casefold(), False
    return str(value), getattr(value, "quote", None) is True


def _physical_name(dialect: object, reflected_name: object) -> str:
    """Recover one physical provider name from reflected dialect metadata."""
    text = str(reflected_name)
    if getattr(dialect, "name", "") != "oracle":
        return text
    if getattr(reflected_name, "quote", None) is True:
        return text
    return str(  # type: ignore[attr-defined]
        dialect.denormalize_name(reflected_name)
    )


def _constraint_metadata(
    inspector: sa.Inspector,
    method: str,
    table_name: str,
    schema_name: str | None,
) -> dict | list:
    """Read optional key metadata, tolerating dialects that omit it for views."""
    try:
        return getattr(inspector, method)(table_name, schema=schema_name)
    except (NotImplementedError, sa.exc.NoSuchTableError):
        return {} if method == "get_pk_constraint" else []


class _CheckpointType(sa.types.UserDefinedType):
    """Keep the reflected spelling without repeating a provider metadata read."""

    cache_ok = True

    def __init__(self, text: str):
        self.text = text

    def get_col_spec(self, **_kwargs):
        return self.text


class _CheckpointInspector:
    """Serve only the selected, checkpointed first-pass structure.

    The source inspector is never constructed here. In particular, ES cannot
    accidentally enumerate the entire cluster while preparing enum probes.
    Names in the checkpoint are physical names; convert them back to the
    inspector representation so the existing registration rules stay intact.
    """

    def __init__(self, dialect, tables):
        self.dialect = dialect
        self.tables = list(tables)
        self._by_key = {}
        for table in self.tables:
            schema, name = self._name(table.schema), self._name(table.name)
            key = (_reflection_key(dialect, schema), _reflection_key(dialect, name))
            self._by_key[key] = table
            if table.schema is None:
                self._by_key[(_reflection_key(dialect, "main"), _reflection_key(dialect, name))] = table

    def _name(self, value):
        return _reflection_name(self.dialect, value) if value is not None else None

    def _table(self, name, schema):
        key = (_reflection_key(self.dialect, schema), _reflection_key(self.dialect, name))
        try:
            return self._by_key[key]
        except KeyError:
            raise sa.exc.NoSuchTableError(str(name)) from None

    def get_table_names(self, *, schema=None):
        return [self._name(table.name) for table in self.tables
                if not table.is_view and (self._name(table.schema) == schema or table.schema is None and schema in (None, "main"))]

    def get_view_names(self, *, schema=None):
        return [self._name(table.name) for table in self.tables
                if table.is_view and (self._name(table.schema) == schema or table.schema is None and schema in (None, "main"))]

    def get_pk_constraint(self, name, *, schema=None):
        table = self._table(name, schema)
        return {"constrained_columns": [self._name(column) for column in table.primary_key]}

    def get_foreign_keys(self, name, *, schema=None):
        result = []
        for foreign_key in self._table(name, schema).foreign_keys:
            row = dict(foreign_key)
            for key in ("constrained_columns", "referred_columns"):
                row[key] = [self._name(value) for value in row.get(key, [])]
            for key in ("referred_schema", "referred_table"):
                row[key] = self._name(row.get(key))
            result.append(row)
        return result

    def get_columns(self, name, *, schema=None):
        return [{"name": self._name(column.name), "type": _CheckpointType(column.type),
                 "nullable": column.nullable, "default": column.default,
                 "comment": column.raw_comment}
                for column in self._table(name, schema).columns]

    def get_table_comment(self, name, *, schema=None):
        return {"text": self._table(name, schema).raw_comment}


def reflect_db(
    db_id: str,
    url: str | hb.Database,
    *,
    schemas: Iterable[str] = (),
    relations: Iterable[str | RelationIdentifier | Mapping[str, object]] = (),
    include_statistics: bool | None = None,
    include_row_counts: bool = True,
    defer_enum_values: bool = False,
    max_workers: int = 1,
    check_cancelled: Callable[[], None] = lambda: None,
    progress: Callable[[int, int], None] = lambda done, total: None,
    checkpoint=None,
    concurrency=None,
    sampling=None,
    table_readings: dict[str, dict] | None = None,
    reflected_tables=None,
    on_enum_progress: Callable[[int, int, int, int], None] = lambda done, total, tables_done, tables_total: None,
    on_enum_skipped: Callable[[str, str, BaseException, bool], None] = lambda table, column, error, timed_out: None,
    on_enum_retry: Callable[[str, str], None] = lambda table, column: None,
) -> SourceSchema:
    """Reflect an allowlisted source without embedding or writing knowledge.

    Args:
        db_id: Logical source id stored on every knowledge row.
        url: A legacy SQLAlchemy URL or a runtime-only HeavenBase database facade.
        schemas: Optional schema allowlist. When present, stored table names are qualified.
        relations: Relation allowlist. External sources require non-empty,
            structured or canonical schema-qualified names; the legacy local path
            also accepts bare names.
        include_statistics: Run exact row counts and bounded distinct-value probes. None
            preserves the historical URL behavior and selects metadata-only reflection for a
            HeavenBase Database target.
        table_readings: Optional caller-owned raw observations per stable table id.
            Reused entries bypass data reads; successful non-enum probes are retained too.
        reflected_tables: Complete checkpointed first-pass TableInfo objects. When
            supplied, structure and relation names are reused without source reads.
        include_row_counts: Defer standalone counts when the caller will collect
            them in the following combined aggregate query (no values are sampled).
        defer_enum_values: The caller will derive enums from the statistics
            grouped-value reads. Standalone callers keep the original probes.
        max_workers: Shared maximum for individual enum-column probes across all tables.
        check_cancelled: Called before dispatch and between queries; active work
            is drained before control returns to the caller.
        progress: Called with completed and total table counts.
        on_enum_skipped: Called when a column's enum probe fails; the column
            then has no enum values. After a timeout (``timed_out`` true) the
            table's remaining columns are not probed and not reported again.

    Returns:
        SourceSchema: Detached metadata batch ready for enrichment or writing.

    Notes:
        Source setup enables statistics during its authorized maintenance window.
        Each non-primary-key text column returns at most 200 distinct non-null
        values; columns with at most 100 values become enums. This bounds returned
        rows, not source work: exact counts and distinct probes may scan a relation.
        Queries use the source engine's configured timeouts and propagate failures.
    """
    external = isinstance(url, hb.Database)
    schema_names = _schema_names(schemas)
    relation_inputs = tuple(relations)
    allowed_relations: set[str]
    relation_refs: tuple[RelationIdentifier, ...] = ()
    if external:
        relation_refs = tuple(
            _relation_identifier(value) for value in relation_inputs
        )
        if not relation_refs:
            raise ValueError(
                "external source registration requires a non-empty relation allowlist"
            )
        if any(relation.schema is None for relation in relation_refs):
            raise ValueError(
                "external source relations require separate schema and relation components"
            )
        allowed_relations = {relation.stable_id for relation in relation_refs}
        if len(allowed_relations) != len(relation_refs):
            raise ValueError(
                "external source relation allowlist cannot contain duplicates"
            )
    else:
        allowed_relations = {
            str(name)
            for name in relation_inputs
            if str(name)
        }

    collect_stats = (not external) if include_statistics is None else bool(include_statistics)
    engine = url.engine if external else sa.create_engine(url)
    inspector = (_CheckpointInspector(engine.dialect, reflected_tables)
                 if reflected_tables is not None else sa_inspect(engine))
    dialect = getattr(inspector, "dialect", engine.dialect)
    if external:
        configured_schema_identities = tuple(
            _reflection_key(dialect, _reflection_name(dialect, name))
            for name in schema_names
            if name is not None
        )
        if len(configured_schema_identities) != len(
            set(configured_schema_identities)
        ):
            raise ValueError(
                "external schema allowlist is ambiguous after dialect normalization"
            )
        configured_schema_keys = set(configured_schema_identities)
        relation_schema_keys = {
            _reflection_key(
                dialect,
                _reflection_name(dialect, relation.schema),
            )
            for relation in relation_refs
            if relation.schema is not None
        }
        if configured_schema_keys and not relation_schema_keys <= configured_schema_keys:
            raise ValueError(
                "external source relation schemas must be included in the schema allowlist"
            )
    allowed_by_identity: dict[
        tuple[tuple[str, bool], tuple[str, bool]],
        RelationIdentifier,
    ] = {}
    if external:
        reflection_schemas: dict[tuple[str, bool], str] = {}
        for relation in relation_refs:
            if relation.schema is None:  # validated above; keeps narrowing explicit
                raise RuntimeError("external relation lost its configured schema")
            reflected_schema = _reflection_name(dialect, relation.schema)
            reflected_relation = _reflection_name(dialect, relation.relation)
            schema_key = _reflection_key(dialect, reflected_schema)
            identity = (
                schema_key,
                _reflection_key(dialect, reflected_relation),
            )
            previous = allowed_by_identity.get(identity)
            if previous is not None and previous != relation:
                raise ValueError(
                    "external relation allowlist is ambiguous after dialect normalization"
                )
            allowed_by_identity[identity] = relation
            reflection_schemas.setdefault(schema_key, reflected_schema)
        # Reflect only schemas that own an allowlisted relation. Oracle receives
        # normalized plain lowercase for conventional unquoted uppercase names,
        # while quoted/mixed names retain the dialect's quote metadata.
        schema_names = tuple(reflection_schemas.values())
    matched_relations: set[str] = set()

    table_rows: list[TableEntity] = []
    column_rows: list[ColumnEntity] = []
    enum_rows: list[EnumValueEntity] = []
    enum_probes = []

    try:
        for schema_name in schema_names:
            for table_name in _relation_names(inspector, schema_name):
                check_cancelled()
                reflected_table_name = table_name
                table_name = str(reflected_table_name)
                qualified_table = _qualified_table(schema_name, table_name)
                requested: RelationIdentifier | None = None
                if external:
                    if schema_name is None:
                        raise RuntimeError(
                            "external source reflection lost its configured schema"
                        )
                    requested = allowed_by_identity.get(
                        (
                            _reflection_key(dialect, schema_name),
                            _reflection_key(dialect, reflected_table_name),
                        )
                    )
                    if requested is None:
                        continue
                    if requested.stable_id in matched_relations:
                        raise ValueError(
                            "source reflection returned the same allowlisted relation more than once"
                        )
                    qualified_table = requested.stable_id
                    matched_relations.add(requested.stable_id)
                else:
                    matched = {table_name, qualified_table} & allowed_relations
                    if allowed_relations and not matched:
                        continue
                    matched_relations.update(matched)
                pk_info = _constraint_metadata(
                    inspector,
                    "get_pk_constraint",
                    reflected_table_name,
                    schema_name,
                )
                fk_infos = _constraint_metadata(
                    inspector,
                    "get_foreign_keys",
                    reflected_table_name,
                    schema_name,
                )
                col_infos = inspector.get_columns(
                    reflected_table_name,
                    schema=schema_name,
                )
                raw_pks = list(pk_info.get("constrained_columns") or [])
                pks = (
                    [_physical_name(dialect, name) for name in raw_pks]
                    if external
                    else raw_pks
                )

                fk_map: dict[str, str] = {}
                for fk in fk_infos:
                    ref_schema = fk.get("referred_schema")
                    for local_col, ref_col in zip(
                        fk["constrained_columns"],
                        fk["referred_columns"],
                    ):
                        if external:
                            if requested is None or requested.schema is None:
                                raise RuntimeError(
                                    "external reflection lost its structured relation"
                                )
                            local_name = _physical_name(dialect, local_col)
                            referred_schema = (
                                requested.schema
                                if ref_schema is None
                                else _physical_name(dialect, ref_schema)
                            )
                            referred = RelationIdentifier(
                                relation=_physical_name(
                                    dialect,
                                    fk["referred_table"],
                                ),
                                schema=referred_schema,
                            )
                            fk_map[local_name] = referred.column(
                                _physical_name(dialect, ref_col)
                            ).stable_id
                        else:
                            ref_table = str(fk["referred_table"])
                            qualified_ref = _qualified_table(ref_schema, ref_table)
                            fk_map[str(local_col)] = f"{qualified_ref}.{ref_col}"

                reflected_table = None
                n_rows = None
                reading = table_readings.get(qualified_table) if table_readings is not None else None
                if collect_stats:
                    # Reuse scoped Inspector metadata: autoload would re-reflect
                    # this table and recursively inspect unallowlisted FK targets.
                    reflected_table = sa.table(
                        reflected_table_name,
                        schema=schema_name,
                    )
                table_probes = []
                if collect_stats:
                    enum_probes.append((qualified_table, reflected_table, table_probes))
                if collect_stats and include_row_counts:
                    if reading is not None and reading.get("reuse"):
                        n_rows = reading.get("enums", {}).get("row_count")
                    else:
                        try:
                            with engine.connect() as connection:
                                n_rows = connection.execute(
                                    sa.select(sa.func.count()).select_from(reflected_table)
                                ).scalar()
                        except Exception:
                            if reading is not None:
                                reading["complete"] = False
                            raise
                if reading is not None and not reading.get("reuse"):
                    reading.setdefault("enums", {"columns": {}})["row_count"] = n_rows

                table_comment = getattr(inspector, "get_table_comment", None)
                try:
                    comment = table_comment(reflected_table_name, schema=schema_name) if callable(table_comment) else {}
                except NotImplementedError:
                    comment = {}
                table_rows.append(TableEntity.from_dict({
                    "object_id": _safe_id(db_id, qualified_table),
                    "db_id": db_id,
                    "name": qualified_table,
                    "n_rows": n_rows,
                    "pks": pks,
                    "desc": str(comment.get("text") or ""),
                }))

                for column_info in col_infos:
                    reflected_column_name = column_info["name"]
                    column_name = (
                        _physical_name(dialect, reflected_column_name)
                        if external
                        else str(reflected_column_name)
                    )
                    original_type = str(column_info["type"])
                    type_upper = original_type.upper()
                    categorical = not type_upper.startswith(("ARRAY", "MAP", "STRUCT", "UNIONTYPE", "TUPLE", "NESTED")) and any(
                        token in type_upper
                        for token in ("TEXT", "VARCHAR", "CHAR", "STRING")
                    )
                    column_rows.append(ColumnEntity.from_dict({
                        "object_id": _safe_id(db_id, qualified_table, column_name),
                        "db_id": db_id,
                        "table_name": qualified_table,
                        "name": column_name,
                        "datatype_orig": original_type,
                        "datatype_anno": "CATEGORICAL" if categorical else None,
                        "is_pk": column_name in pks,
                        "fk_ref": fk_map.get(column_name),
                        "desc": str(column_info.get("comment") or ""),
                    }))

                    if defer_enum_values or not collect_stats or not categorical or column_name in pks:
                        continue
                    if reflected_table is None:
                        raise RuntimeError("statistics registration requires a reflected table")
                    # A table column collection keys by plain string, which can
                    # conflate Oracle's unquoted ID and quoted lowercase "id".
                    source_column = sa.column(
                        reflected_column_name, column_info["type"]
                    )
                    table_probes.append((column_name, source_column))

        missing_relations = allowed_relations - matched_relations
        if missing_relations:
            missing = ", ".join(sorted(missing_relations))
            raise ValueError(
                "source relation allowlist was not fully reflected; missing: " + missing
            )

        # Flatten column probes before scheduling. A wide final table must keep
        # using the shared budget after the other tables have finished.
        tasks = [(name, table, column_name, column)
                 for name, table, probes in enum_probes for column_name, column in probes]
        remaining = {name: len(probes) for name, _, probes in enum_probes}
        tables_done = sum(count == 0 for count in remaining.values())
        columns_done = 0
        if tables_done:
            progress(tables_done, len(enum_probes))
        on_enum_progress(0, len(tasks), tables_done, len(enum_probes))

        timed_out_tables: set[str] = set()
        failed_probes = {}

        def read_enums(item, *, retrying=False):
            qualified_table, table, column_name, column = item
            result = []
            check_cancelled()
            sample = sampling.get(qualified_table) if sampling is not None else None
            reading = table_readings.get(qualified_table) if table_readings is not None else None
            if sample is not None and (sample["metadata"].get("skipped") or
                                       column_name in sample["metadata"].get("denied_columns", ())):
                # The table's statistics were skipped: never probe the full table instead.
                if reading is not None:
                    reading["complete"] = False
                return result
            def read_values():
                if qualified_table in timed_out_tables:
                    raise _ProbeSkipped
                if sample is not None and sample["rows"] is not None:
                    position = sample["columns"].index(column_name)
                    # The one checkpointed table sample serves every enum probe.
                    values = dict.fromkeys(row[position] for row in sample["rows"] if row[position] is not None)
                    return list(values)[:200]
                with concurrency.measure((qualified_table, "enum")) if concurrency else nullcontext(), engine.connect() as connection:
                    values = connection.execute(sa.select(column).select_from(table)
                                                .where(column.is_not(None)).distinct().limit(200)).fetchall()
                return [row[0] for row in values if row[0] is not None]
            key = json.dumps([qualified_table, column_name])
            try:
                if reading is not None and reading.get("reuse"):
                    distinct_values = copy.deepcopy(reading["enums"]["columns"][column_name])
                else:
                    distinct_values = checkpoint.compute(key, read_values) if checkpoint else read_values()
                    if reading is not None:
                        reading.setdefault("enums", {"columns": {}})["columns"][column_name] = copy.deepcopy(distinct_values)
            except _ProbeSkipped:
                if reading is not None:
                    reading["complete"] = False
                return result
            except Exception as exc:
                # Pause and cancel win; any other failure costs this column its
                # enum values, never the build. A timeout stops the table's other
                # probes: they scan the same table and would time out too.
                check_cancelled()
                if reading is not None:
                    reading["complete"] = False
                expired = timed_out(exc)
                if getattr(dialect, "name", "") in {"elasticsearch", "es"} and not retrying:
                    failed_probes[(qualified_table, column_name)] = item
                    on_enum_retry(qualified_table, column_name)
                    return result
                if expired and getattr(dialect, "name", "") not in {"elasticsearch", "es"}:
                    if qualified_table in timed_out_tables:
                        return result
                    timed_out_tables.add(qualified_table)
                on_enum_skipped(qualified_table, column_name, exc,
                                expired and getattr(dialect, "name", "") not in {"elasticsearch", "es"})
                return result
            if any(len(str(value)) > ENUM_VALUE_MAX_CHARS for value in distinct_values):
                # Long free text with few distinct values (product blurbs, a
                # repeated JSON document) is not a category, and an enum value
                # is stored in a 255-character field.
                return result
            common = (sample["metadata"].get("database_statistics", {}).get(column_name, {}).get("most_common_values", [])
                      if sample is not None and sample["metadata"].get("sampled") else [])
            sample_values = {str(value) for value in distinct_values}
            if len(distinct_values) <= 100:
                distinct_values = list(distinct_values) + [item["value"] for item in common if str(item["value"]) not in sample_values]
                for value in sorted(distinct_values, key=str):
                    result.append(EnumValueEntity.from_dict({
                        "object_id": _safe_id(db_id, qualified_table, column_name, value),
                        "db_id": db_id, "table_name": qualified_table,
                        "col_name": column_name, "value": str(value),
                    }))
            return result

        def completed(index, _rows):
            nonlocal columns_done, tables_done
            name = tasks[index][0]
            remaining[name] -= 1
            if remaining[name] == 0:
                tables_done += 1
                progress(tables_done, len(enum_probes))
            columns_done += 1
            on_enum_progress(columns_done, len(tasks), tables_done, len(enum_probes))

        for rows in map_tables(read_enums, tasks, workers=max_workers,
                               check_cancelled=check_cancelled, concurrency=concurrency, on_completed=completed):
            enum_rows.extend(rows)
        for item in failed_probes.values():
            check_cancelled()
            enum_rows.extend(read_enums(item, retrying=True))

    finally:
        # An HB Database owns a shared engine registry entry and stays live for execution.
        if not external:
            engine.dispose()

    detached_columns = [row.to_dict() for row in column_rows]
    detached_enums = [row.to_dict() for row in enum_rows]
    # Persisted column metadata remains the provenance authority, avoiding an
    # entity-schema change that would disable existing knowledge workspaces.
    for row in detached_enums:
        sample = sampling.get(row["table_name"]) if sampling is not None else None
        row["from_sample"] = bool(sample and sample["metadata"].get("sampled"))
    if sampling is not None:
        enum_columns = {(row["table_name"], row["col_name"]) for row in detached_enums}
        for row in detached_columns:
            sample = sampling.get(row["table_name"])
            if sample and sample["metadata"]["sampled"] and (row["table_name"], row["name"]) in enum_columns:
                row.setdefault("knowledge_metadata", {})["enum_from_sample"] = True
                common = sample["metadata"].get("database_statistics", {}).get(row["name"], {}).get("most_common_values", [])
                if common:
                    row["knowledge_metadata"]["enum_database_statistics"] = {str(item["value"]): item["frequency"] for item in common}
    return SourceSchema(
        db_id,
        tables=[row.to_dict() for row in table_rows],
        columns=detached_columns,
        enum_values=detached_enums,
    )


def register_db(
    db_id: str,
    url: str | hb.Database,
    workspace: hb.HeavenBase,
    desc: str = "",
    *,
    schemas: Iterable[str] = (),
    relations: Iterable[str | RelationIdentifier | Mapping[str, object]] = (),
    include_statistics: bool | None = None,
) -> dict[str, int]:
    """Reflect and embed a source's table and column metadata.

    Args:
        db_id (str): Logical source identifier.
        url (str | hb.Database): SQLAlchemy URL or caller-owned HB SQL facade.
        workspace (hb.HeavenBase): Knowledge workspace receiving complete rows.
        desc (str): Optional user-supplied source overview.
        schemas (Iterable[str]): Optional schema allowlist.
        relations (Iterable[str | RelationIdentifier | Mapping[str, object]]):
            Explicit relation scope; required for HB Database sources.
        include_statistics (bool | None): Optional exact counts and enum probes.
            Defaults to false for HB Database and true for legacy URLs.

    Returns:
        dict[str, int]: Written table, column, and enum-value counts.

    Notes:
        New initialization consumers should use `setup.initialize_source`, which
        rejects existing knowledge and enables statistics by default.
    """
    batch = reflect_db(
        db_id, url, schemas=schemas, relations=relations,
        include_statistics=include_statistics,
    )
    if desc:
        batch.overview = desc
    return batch.write(workspace)
