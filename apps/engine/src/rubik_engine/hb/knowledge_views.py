"""Detached projections of stored knowledge; no SQL, model calls, or prose inference.

Cards retain existing descriptions and documented SQL semantics. Measurements and
large evidence remain in explicit profile views. JSON decoding applies only to the
two object-valued storage fields, never to values inside those objects.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
import json
from typing import Any

from rubiksql_hb.sampling import normalized_sampling_metadata
from rubiksql_hb.knowledge_provenance import qualify_column_observations, qualify_table_observations

_IDENTITY = ("entity_id", "object_id", "id", "db_id", "table_name", "name", "personal_description")
_COLUMN_FIELDS = ("datatype_orig", "datatype_anno", "desc", "is_pk", "fk_ref")
_SEMANTICS = (
    "description", "meaning", "semantic_type", "data_format", "expected_values",
    "value_descriptions", "unit", "units", "format", "role", "grain",
    "relationships", "contrasts", "enum_from_sample",
)
_PROVENANCE = {"claims", "evidence", "conflicts", "description_source"}
_KNOWN_METADATA = set(_SEMANTICS) | _PROVENANCE | {"statistics", "legacy_summary", "n_rows_provenance"}
_MEASUREMENT = ("version", "observation", "observed_at", "observation_error", "sampling", "database_statistics",
                "scope", "from_sample", "metric_provenance", "statistics_guidance")
_SUMMARY = (
    "row_count", "null_count", "non_null_count", "distinct_count", "min", "max",
    "min_truncated", "max_truncated", "min_length", "max_length", "storage_types",
    "inferred_format", "text_length", "empty_string_count", "empty_string_semantics", "anomalies",
)
_VALUES = ("top_values", "value_limit", "value_character_limit", "values_complete",
           "values_scope", "values_from_sample", "values_complete_within_sample")
_DIAGNOSTICS = ("documentation_checks", "same_name_comparisons", "unsupported", "usage_notes")
_KNOWN_METRICS = set(_MEASUREMENT + _SUMMARY + _VALUES + _DIAGNOSTICS)
_MAINTENANCE_TABLE = "Maintenance observations (unsealed): relation "
_MAINTENANCE_COLUMN = "Maintenance observations (unsealed; separate reads may observe source changes)."
_PREPARED = "Automatically assembled from schema and supplied documentation: "


def _pick(source: Mapping[str, Any], fields: Iterable[str]) -> dict[str, Any]:
    return {key: deepcopy(source[key]) for key in fields if key in source}


def _object(value: Any) -> dict[str, Any] | None:
    """Decode at most two storage wrappers; do not coerce nested SQL literals."""
    for _ in range(2):
        if not isinstance(value, str):
            break
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return None
    return deepcopy(dict(value)) if isinstance(value, Mapping) else None


def _present(value: Any) -> bool:
    return value is not None and value != "" and value != {} and value != []


def _metadata(row: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    raw = row.get("knowledge_metadata")
    metadata = _object(raw)
    if metadata is None:
        return {}, ["knowledge_metadata_unstructured"] if _present(raw) else []
    reasons = ["knowledge_metadata." + str(key) for key in metadata if key not in _KNOWN_METADATA]
    if _present(metadata.get("legacy_summary")):
        reasons.append("knowledge_metadata.legacy_summary")
    return metadata, reasons


def _documentation(metadata: Mapping[str, Any], description: Any) -> dict[str, Any]:
    result = _pick(metadata, _SEMANTICS)
    if isinstance(description, str) and description.startswith("Public description:\n"):
        # Unwrap only the runtime's labelled public/personal projection before
        # removing exact public copies; independent business claims stay intact.
        for heading in ("Personal description (higher priority)", "Personal description"):
            public, marker, _ = description[len("Public description:\n"):].partition(f"\n\n{heading}:\n")
            if marker:
                description = public
                break
    # Equality and the writer's exact meaning wrapper are deterministic copies;
    # substring matching would incorrectly discard independent business claims.
    if result.get("description") == description:
        result.pop("description", None)
    meaning = result.get("meaning")
    if isinstance(description, str) and isinstance(meaning, str):
        rendered = "\n".join(part for part in (metadata.get("description"), "Business meaning: " + meaning) if part)
        if description in (meaning, rendered):
            result.pop("meaning", None)
            if rendered == description:
                result.pop("description", None)
    return result


def _provenance(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Keep field/source attribution, omitting repeated documented values."""
    result = _pick(metadata, ("description_source",))
    sources = []
    for collection in ("claims", "evidence"):
        records = metadata.get(collection)
        if not isinstance(records, list):
            continue
        for record in records:
            if isinstance(record, Mapping):
                item = _pick(record, ("field", "source", "status", "priority"))
                if item and item not in sources:
                    sources.append(item)
    if sources:
        result["sources"] = sources
    conflicts = metadata.get("conflicts")
    if isinstance(conflicts, list) and conflicts:
        brief = []
        for conflict in conflicts:
            if not isinstance(conflict, Mapping):
                brief.append({"detail_available": True})
                continue
            item = _pick(conflict, ("field", "selected_source", "retained", "overridden"))
            evidence = conflict.get("evidence")
            if isinstance(evidence, list):
                item["sources"] = list(dict.fromkeys(
                    entry["source"] for entry in evidence
                    if isinstance(entry, Mapping) and isinstance(entry.get("source"), str)
                ))
            item["detail_available"] = True
            brief.append(item)
        result["conflicts"] = brief
    elif _present(conflicts):
        result["conflicts"] = {"detail_available": True}
    return result


def _finish(result: dict[str, Any], row: Mapping[str, Any], reasons: list[str], *, card: bool = False) -> dict[str, Any]:
    raw_available = any(_present(row.get(key)) for key in ("profile_desc", "profile_metrics", "knowledge_metadata"))
    result["raw_available"] = raw_available
    result["details_available"] = (["summary", "values", "diagnostics", "full"] if card else ["values", "diagnostics", "full"]) if raw_available else []
    result["needs_detail"] = bool(reasons)
    if reasons:
        result["detail_reasons"] = list(dict.fromkeys(reasons))
    return result


def _prepared_summary(profile: Any) -> tuple[str, bool]:
    """Keep complete, independently delimited selected-evidence template lines.

    ``annotations.describe_schema`` appends this exact prefix and joins selected
    evidence with spaces. Most evidence is one line (JSON strings escape newlines).
    A source overview can contain literal newlines; without the evidence manifest
    its boundary is ambiguous, so that case stays available through full detail.
    """
    if not isinstance(profile, str) or _PREPARED not in profile:
        return "", False
    lines = profile.splitlines()
    selected = []
    unresolved = False
    for index, line in enumerate(lines):
        if _PREPARED not in line:
            continue
        following = lines[index + 1:]
        next_line = next((item for item in following if item), "")
        if not line.startswith(_PREPARED) or (
            next_line and not next_line.startswith((_PREPARED, _MAINTENANCE_COLUMN, _MAINTENANCE_TABLE))
        ):
            unresolved = True
            continue
        selected.append(line)
    return "\n".join(selected), unresolved


def _profile_reasons(row: Mapping[str, Any], metrics: Mapping[str, Any]) -> list[str]:
    profile = row.get("profile_desc")
    prepared, unresolved_prepared = _prepared_summary(profile)
    reasons = []
    if _present(profile):
        # Only this owned template with structured observations is recoverable.
        # Historical prose and appended selected evidence stay available in full.
        if isinstance(profile, str) and prepared and profile.rstrip("\r\n") == prepared:
            pass
        elif not (isinstance(profile, str) and _MAINTENANCE_COLUMN in profile and metrics):
            reasons.append("profile_desc_unstructured")
        elif not profile.startswith(_MAINTENANCE_COLUMN):
            reasons.append("profile_desc_legacy_prefix")
        if unresolved_prepared:
            reasons.append("profile_desc_prepared_evidence")
    reasons.extend("profile_metrics." + str(key) for key in metrics if key not in _KNOWN_METRICS)
    if not metrics and _present(row.get("profile_metrics")) and _object(row.get("profile_metrics")) is None:
        reasons.append("profile_metrics_unstructured")
    return reasons


def column_card(row: Mapping[str, Any]) -> dict[str, Any]:
    """Structural column card with existing prose and attributed semantic claims."""
    row = qualify_column_observations(deepcopy(dict(row)))
    result = _pick(row, _IDENTITY + _COLUMN_FIELDS)
    prepared, _ = _prepared_summary(row.get("profile_desc"))
    if prepared:
        result["prepared_summary"] = prepared
    metadata, reasons = _metadata(row)
    documentation = _documentation(metadata, row.get("desc"))
    if documentation:
        result["knowledge_metadata"] = documentation
    provenance = _provenance(metadata)
    if provenance:
        result["provenance"] = provenance
    metrics = _object(row.get("profile_metrics")) or {}
    result.update(_pick(metrics, ("scope", "from_sample", "sampling", "statistics_guidance")))
    reasons.extend(_profile_reasons(row, metrics))
    anomalies = metrics.get("anomalies")
    if isinstance(anomalies, list) and anomalies:
        result["anomaly_kinds"] = [item["kind"] for item in anomalies if isinstance(item, Mapping) and "kind" in item]
        reasons.append("profile_metrics.anomalies")
    if metadata.get("conflicts"):
        reasons.append("knowledge_metadata.conflicts")
    checks = metrics.get("documentation_checks")
    if isinstance(checks, Mapping):
        flags = {key: deepcopy(value.get("status")) for key, value in checks.items()
                 if isinstance(value, Mapping) and "status" in value}
        representation = checks.get("representation")
        if isinstance(representation, list):
            flags["representation"] = [_pick(item, ("field", "status")) for item in representation if isinstance(item, Mapping)]
        if flags:
            result["documentation_status"] = flags
        if any(isinstance(item, Mapping) and item.get("status") == "representation_difference"
               for item in (representation if isinstance(representation, list) else [])):
            reasons.append("documentation_checks.representation_difference")
    return _finish(result, row, reasons, card=True)


def table_card(row: Mapping[str, Any], columns: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Table documentation and declared key endpoints; keys never imply grain."""
    row = qualify_table_observations(deepcopy(dict(row)))
    result = _pick(row, _IDENTITY + ("desc", "pks"))
    metadata, reasons = _metadata(row)
    statistics = _object(metadata.get("statistics")) or {}
    if statistics.get("sampled"):
        result["statistics_scope"] = "table" if statistics.get("exact") else "sample"
        result["sampling"] = _pick(statistics, ("sampled", "exact", "method", "coverage_basis", "label",
                                                  "sample_rows", "row_count", "row_count_source", "row_count_is_estimate"))
    if row.get("n_rows") is not None:
        statistics = _object(metadata.get("statistics")) or {}
        provenance = _object(metadata.get("n_rows_provenance")) or {}
        result.update(n_rows=row["n_rows"], n_rows_scope=provenance.get("scope", "table"),
                      n_rows_source=provenance.get("source", statistics.get("row_count_source", "unknown")),
                      n_rows_is_estimate=provenance.get("is_estimate", statistics.get("row_count_is_estimate", True)))
    result["grain_status"] = "documented" if _present(metadata.get("grain")) else "unknown"
    documentation = _documentation(metadata, row.get("desc"))
    if documentation:
        result["knowledge_metadata"] = documentation
    provenance = _provenance(metadata)
    if provenance:
        result["provenance"] = provenance
    endpoints = []
    for column in columns:
        if column.get("table_name") == row.get("name") and (column.get("is_pk") or column.get("fk_ref")):
            endpoints.append(_pick(column, _IDENTITY + ("is_pk", "fk_ref")))
    result["key_endpoints"] = endpoints
    profile = row.get("profile_desc")
    if _present(profile):
        prepared, unresolved_prepared = _prepared_summary(profile)
        # _compose_text appends the owned maintenance block on a new line.
        # Preserve only the exact earlier prefix, without interpreting it.
        if isinstance(profile, str) and (profile.startswith(_MAINTENANCE_TABLE) or "\n" + _MAINTENANCE_TABLE in profile):
            boundary = 0 if profile.startswith(_MAINTENANCE_TABLE) else profile.index("\n" + _MAINTENANCE_TABLE)
            earlier = profile[:boundary]
            if earlier:
                result["prepared_summary"] = earlier
            if prepared and prepared not in earlier:
                result["prepared_summary"] = "\n".join(part for part in (earlier, prepared) if part)
            if unresolved_prepared:
                reasons.append("profile_desc_prepared_evidence")
        elif isinstance(profile, str) and prepared and profile.rstrip("\r\n") == prepared:
            result["prepared_summary"] = prepared
        else:
            if prepared:
                result["prepared_summary"] = prepared
            reasons.append("profile_desc_unstructured")
    if metadata.get("conflicts"):
        reasons.append("knowledge_metadata.conflicts")
    result = _finish(result, row, reasons, card=True)
    result["details_available"] = ["get_tab_info"] if result["raw_available"] else []
    return result


def column_profile(row: Mapping[str, Any], view: str = "summary") -> dict[str, Any]:
    """Read stored summary, literal values, diagnostics, or the complete raw profile.

    Missing metrics remain missing. Sampling and observation identity accompany
    every measured view so a complete sampled domain cannot imply full-table coverage.
    """
    if view not in {"summary", "values", "diagnostics", "full"}:
        raise ValueError("view must be summary, values, diagnostics, or full")
    result = _pick(row, _IDENTITY + ("desc",))
    result["view"] = view
    metrics = _object(row.get("profile_metrics")) or {}
    original_sampling = metrics.get("sampling") or {}
    sampling = normalized_sampling_metadata(original_sampling)
    if sampling.get("sampled") and not sampling.get("exact", False):
        # Qualify historical stored profiles too; rebuilding knowledge is optional.
        metrics = deepcopy(metrics)
        provenance = {"scope": "sample", "from_sample": True}
        metrics.update(provenance)
        metrics.setdefault("metric_provenance", {key: dict(provenance) for key in _SUMMARY + ("top_values",) if key in metrics})
        metrics["values_complete_within_sample"] = metrics.get("values_complete_within_sample", metrics.get("values_complete", False))
        metrics.update(values_complete=False, values_scope="sample", values_from_sample=True)
        metrics.setdefault("statistics_guidance", "Sample statistics cannot establish full-table extremes, distinct counts, totals, or absence. You must query the source with SQL MIN/MAX, COUNT(DISTINCT ...), COUNT(*), or a filtered existence query.")
        for anomaly in metrics.get("anomalies", []):
            anomaly.update(provenance)
        for check in metrics.get("documentation_checks", {}).values():
            if isinstance(check, dict):
                check.update(provenance)
        metrics["sampling"] = {key: value for key, value in sampling.items()
                               if key not in {"database_statistics", "database_statistics_missing_columns", "catalog_statistics"}}
    if view == "full":
        for key in ("profile_desc", "profile_metrics", "knowledge_metadata"):
            if key in row:
                decoded = _object(row[key]) if key != "profile_desc" else None
                result[key] = decoded if decoded is not None else deepcopy(row[key])
        if _object(row.get("profile_metrics")) is not None:
            result["profile_metrics"] = metrics
        if (isinstance(result.get("profile_desc"), str) and original_sampling.get("label")
                and sampling.get("label") != original_sampling["label"]):
            result["profile_desc"] = result["profile_desc"].replace(original_sampling["label"], sampling["label"])
        return result
    result.update(_pick(metrics, _MEASUREMENT))
    metadata, reasons = _metadata(row)
    if view == "summary":
        result.update(_pick(row, _COLUMN_FIELDS))
        prepared, _ = _prepared_summary(row.get("profile_desc"))
        if prepared:
            result["prepared_summary"] = prepared
        documentation = _documentation(metadata, row.get("desc"))
        if documentation:
            result["knowledge_metadata"] = documentation
        result.update(_pick(metrics, _SUMMARY))
        conflicts = metadata.get("conflicts")
        checks = metrics.get("documentation_checks")
        if _present(conflicts):
            result["conflicts"] = deepcopy(conflicts)
        if isinstance(checks, Mapping):
            status = {}
            representation = checks.get("representation")
            if isinstance(representation, list):
                status["representation"] = [_pick(item, ("field", "status")) for item in representation if isinstance(item, Mapping)]
            if "merge_conflicts" in checks:
                status["merge_conflicts"] = bool(checks["merge_conflicts"])
            if status:
                result["documentation_status"] = status
        reasons.extend(_profile_reasons(row, metrics))
        if not metrics:
            reasons.append("profile_metrics_unavailable")
    elif view == "values":
        result.update(_pick(metrics, _VALUES))
        reasons = [] if "top_values" in metrics else ["top_values_unavailable"]
    else:
        result.update(_pick(metrics, _DIAGNOSTICS))
        reasons = [] if metrics else ["profile_metrics_unavailable"]
    return _finish(result, row, reasons)
