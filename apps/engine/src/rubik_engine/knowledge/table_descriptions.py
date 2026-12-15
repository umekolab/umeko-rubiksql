"""Keep generated profiling diagnostics separate from table business descriptions."""
from __future__ import annotations

import re

# These are literal output templates owned by sampling.py, knowledge_profile.py,
# and annotations.py. Match their starts, rather than words such as "statistics"
# that can legitimately occur in a database comment or a supplied document.
_GENERATED_PREFIXES = (
    "Maintenance observations (unsealed): relation ",
    "Maintenance observations for source ",
    "Automatically assembled from schema and supplied documentation: ",
    "Existing prepared profile for ",
    "Collected profile evidence ",
    "该表的统计已跳过（",
    "以下统计基于 ",
    "这是视图，统计读取了全部 ",
    "这张表读取统计时出错，已跳过统计", "为了不占用集群资源，这张表没有读取样本统计",
)
_EVIDENCE_PREFIXES = (
    "Collected exact row count for ", "Collected estimated row count for ",
    "Schema relation: ", "Schema source: ", "Schema column: ",
    "Business grain for ", "No declared or documented relationships are available for ",
    "Declared primary-key column: ", "Declared foreign key: ",
    "Documented meaning for ", "Documented grain for ", "Documented relationships for ",
)
_SAMPLING_LABEL = re.compile(
    r"^(?:这是视图，)?(?:统计读取了全部 \d+ 行。|没有现成的行数，统计只读取了前 \d+ 行。"
    r"|(?:这张表)?(?:约|至少) \d+ 行，统计只读取了其中 \d+ 行。)"
)
_RELATION_OBSERVATIONS = re.compile(
    r'^relation "(?:[^"\\]|\\.)*" has (?:\d+ observed rows|an unknown number of rows[^\n]*) '
    r'and \d+ reflected columns\.'
)


def is_generated_table_description(text: str | None) -> bool:
    """Recognize engine-generated notes, including sampled and truncated copies."""
    return is_generated_profile_block(str(text or "")) or any(
        line.lstrip().startswith(_EVIDENCE_PREFIXES) for line in str(text or "").splitlines())


def is_generated_profile_block(text: str) -> bool:
    """Keep atomic measured/schema facts available to the existing selector."""
    return any(line.lstrip().startswith(_GENERATED_PREFIXES) or _SAMPLING_LABEL.match(line.lstrip())
               or _RELATION_OBSERVATIONS.match(line.lstrip())
               for line in str(text or "").splitlines())


def clear_generated_table_descriptions(source_batch) -> set[str]:
    """Discard old copied diagnostics; genuine supplied descriptions stay intact.

    Returning the affected identities lets the existing model step ignore its
    previous cached selection for these tables. With that step disabled, an
    empty business description is the honest result.
    """
    cleared = set()
    for row in source_batch.tables:
        metadata = row.get("knowledge_metadata") or {}
        if not (metadata.get("description") or metadata.get("meaning")) and is_generated_table_description(row.get("desc")):
            row["desc"] = ""
            cleared.add(row["object_id"])
    return cleared


def is_fallback_description(row) -> bool:
    """Identify copied profiles without treating supplied descriptions as generated."""
    metadata = row.get("knowledge_metadata") or {}
    if metadata.get("description") or metadata.get("meaning"):
        return False
    text = str(row.get("desc") or "")
    return bool(text.strip()) and (
        metadata.get("description_source") == "profile_fallback"
        or is_generated_table_description(text)
        or bool(re.match(r'^Column "[^\n]+"; declared type ', text))
        or text.startswith(("Rows: ", "Distinct non-null values: "))
    )


def table_description_fallback(row) -> str:
    """Only supplied prose may fill an empty table description, never diagnostics."""
    text = str(row.get("profile_desc") or "")
    return "" if is_generated_table_description(text) else text


def cached_selection_is_clean(texts: list[str] | None) -> bool:
    """A cache entry containing old diagnostic/evidence blocks must be selected anew."""
    return bool(texts) and all(not is_generated_profile_block(text) for text in texts)
