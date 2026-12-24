"""Rules users save from the question page, stored as ordinary RuleEntity rows.

No separate store: a user's rule is a rule in the data source's active knowledge
version, so retrieval (get_rules), trigger hooks and query_knowledge serve it through
their existing paths. Two tags make it the user's own:

- ``owner:<key>``: the account it belongs to. The key comes from the web layer (a
  16-hex digest of the account); the engine never sees the account itself.
  ``MainWorkspace`` removes other owners' rules before every rule query.
- ``user_scope:all``: the user applied it to all of their data sources; one copy is
  written into each source they could use when saving.

``scope`` is always ``database``: a copy applies to the source it is stored in. The
title (the rule's identity with ``db_id``) gets an owner suffix so two users cannot
overwrite each other's rule.

Rebuilds carry every rule of the old version (builder ``previous_rules``). Rules
saved, edited or deleted while the rebuild ran are copied by :meth:`UserRules.carry`
just before the new version is published.

Table/column descriptions reuse these same rows, with one ``desc_for:`` JSON
target tag. They remain searchable rules for their owner and travel through the
same rebuild carry path, but rule-management operations exclude them.
"""

from __future__ import annotations

from ..hb.aux_model_pages import stream_with_result_pages

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import threading
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
from typing import Any

from rubiksql_hb.tools.knowledge import DESC_TAG_PREFIX, OWNER_TAG_PREFIX, ORIGIN_TAG_PREFIX, USER_SCOPE_ALL_TAG, description_target, rule_origin, rule_owner

from ..errors import NotFound, Unprocessable, ValidationError
from ..hb.entities import rule_desc_text, rule_title_text
from ..llm.waits import check_deadline, request_deadline
from ..utils.jsonish import strip_fence

log = logging.getLogger(__name__)

OWNER_KEY = re.compile(r"[0-9a-f]{16}")
MAX_DESC = 2000
MAX_TRIGGERS = 8
MAX_TRIGGER_CHARS = 40
_FIELDS = ["object_id", "title", "desc", "triggers", "tags", "scope", "example"]
SAFETY_TAG_PREFIX = "knowledge_safety:"


def _saved_safety(tags: Iterable[str]) -> dict[str, Any] | None:
    for tag in tags or []:
        if str(tag).startswith(SAFETY_TAG_PREFIX):
            try:
                return json.loads(str(tag)[len(SAFETY_TAG_PREFIX):])
            except (ValueError, TypeError):
                return None
    return None


def _safety_tag(safety: dict[str, Any]) -> str:
    return SAFETY_TAG_PREFIX + json.dumps({key: safety.get(key) for key in ("status", "checked_at", "warnings")}, ensure_ascii=False, separators=(",", ":"))

NAME_SYSTEM = "你给数据查询规则起英文短名。"
NAME_PROMPT = """给下面这条数据查询规则起一个英文短名：2 到 6 个小写英文单词，用下划线连接，概括规则讲的口径（例如 paid_orders_only_for_revenue）。
只输出这个名字，不要任何其他文字。

规则：{desc}"""


def naming_total_s() -> float:
    try:
        value = float(os.environ.get("RUBIK_RULE_NAMING_TOTAL_S", 15))
    except (TypeError, ValueError):
        return 15.0
    return value if math.isfinite(value) and value > 0 else 15.0


def summary_name(desc: str) -> str:
    """Use the existing local identity fallback when the summary has no Latin words."""
    return base_title(desc) or "user_rule_" + hashlib.sha1(desc.encode("utf-8")).hexdigest()[:8]


def owner_key(value: Any) -> str:
    """The rule-owner key the web layer computed for an account; anything else means nobody."""
    text = str(value or "").strip()
    return text if OWNER_KEY.fullmatch(text) else ""


def _require_owner(value: Any) -> str:
    key = owner_key(value)
    if not key:
        raise ValidationError("owner_key 必须是 16 位小写十六进制")
    return key


def base_title(text: Any) -> str:
    """Lower snake_case from any text; empty when nothing usable remains."""
    words = re.findall(r"[a-z0-9]+", str(text or "").casefold())
    base = "_".join(words)[:80].strip("_")
    if not base:
        return ""
    return base if base[0].isalpha() else "rule_" + base


def _triggers(values: Any) -> list[str]:
    out: list[str] = []
    for value in values or []:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        if text and len(text) <= MAX_TRIGGER_CHARS and text.casefold() not in {item.casefold() for item in out}:
            out.append(text)
    return out[:MAX_TRIGGERS]


def _desc(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValidationError("规则内容不能为空")
    if len(text) > MAX_DESC:
        raise ValidationError(f"规则内容最多 {MAX_DESC} 字")
    return text


def _description_target(kind: str, table: str, column: str | None) -> dict[str, Any]:
    if kind not in {"table", "column"}:
        raise ValidationError("kind 必须是 table 或 column")
    if not isinstance(table, str) or not table:
        raise ValidationError("table 不能为空")
    if kind == "column" and (not isinstance(column, str) or not column):
        raise ValidationError("字段说明必须指定 column")
    return {"kind": kind, "table": table, "column": column if kind == "column" else None}


def _description_tag(target: dict[str, Any]) -> str:
    return DESC_TAG_PREFIX + json.dumps(target, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def rule_draft(value: Any) -> dict[str, Any] | None:
    """A rule the model proposed in its answer (``finish.rule_proposal``), cleaned for the confirmation card."""
    if not isinstance(value, dict):
        return None
    desc = str(value.get("rule") or "").strip()[:MAX_DESC]
    if not desc:
        return None
    return {"desc": desc, "triggers": [word for word in _triggers(value.get("keywords")) if len(word) > 1][:4]}


class UserRules:
    def __init__(self, catalog: Any, workspaces: Any, models: Any) -> None:
        self.catalog, self.workspaces, self.models = catalog, workspaces, models
        self._locks: dict[str, threading.RLock] = {}
        self._guard = threading.Lock()
        self._reserved_titles: set[str] = set()
        self._lease_local = threading.local()

    def lock(self, source_id: str) -> threading.RLock:
        """Saves to a source and the publish of its new version never interleave."""
        with self._guard:
            return self._locks.setdefault(source_id, threading.RLock())

    @contextmanager
    def _write_lock(self, source_id: str):
        # Source deletion also uses lock(); it must be able to release cached
        # versions before removing their directories. Only live row writes pin.
        pin = getattr(self.workspaces, "pin_source", None)
        with self.lock(source_id), pin(source_id) if callable(pin) else nullcontext():
            yield

    # ---------- reading ----------
    def _active(self, source_id: str) -> tuple[dict[str, Any], Any, Any]:
        src = self.catalog.get_source(source_id)
        if not src.get("active_version"):
            raise Unprocessable(f"数据源「{src['name']}」的知识库还没有建成，建成后才能保存规则", code="source_not_ready")
        stack = getattr(self._lease_local, "stack", None)
        ws, meta = self.workspaces.open(source_id, src["active_version"], expected_dimension=None, lease=stack is not None)
        if stack is not None:
            stack.append((source_id, src["active_version"]))
        from ..sources.identifier_case import configured_view
        ws, meta = configured_view(ws, meta, self.catalog.source_spec(source_id))
        return src, ws, meta

    @contextmanager
    def active(self, source_id: str):
        """Read an active workspace with a lease held for the caller's scope."""
        previous = getattr(self._lease_local, "stack", None)
        stack: list[tuple[str, int]] = []
        self._lease_local.stack = stack
        try:
            yield self._active(source_id)
        finally:
            for sid, version in reversed(stack):
                self.workspaces.release(sid, version)
            self._lease_local.stack = previous

    @contextmanager
    def lease_scope(self):
        """Hold all active-source leases opened during one helper operation."""
        previous = getattr(self._lease_local, "stack", None)
        stack: list[tuple[str, int]] = []
        self._lease_local.stack = stack
        try:
            yield
        finally:
            for sid, version in reversed(stack):
                self.workspaces.release(sid, version)
            self._lease_local.stack = previous

    @staticmethod
    def _rows(ws: Any, source_id: str) -> list[dict[str, Any]]:
        return ws.rows(ws.entities.Rule, {"db_id": {"$eq": source_id}}, select=_FIELDS)

    def _owned(self, ws: Any, source_id: str, owner: str | None) -> list[dict[str, Any]]:
        """``owner`` None: every user's rules in this source."""
        return [row for row in self._rows(ws, source_id)
                if (key := rule_owner(row.get("tags"))) is not None and (owner is None or key == owner)]

    def _rules(self, ws: Any, source_id: str, owner: str | None) -> list[dict[str, Any]]:
        return [row for row in self._owned(ws, source_id, owner)
                if not any(str(tag).startswith(DESC_TAG_PREFIX) for tag in row.get("tags") or [])]

    @staticmethod
    def _public(row: dict[str, Any]) -> dict[str, Any]:
        return {"title": row["title"], "desc": row.get("desc") or "", "triggers": list(row.get("triggers") or []),
                "all_sources": USER_SCOPE_ALL_TAG in (row.get("tags") or []), "owner_key": rule_owner(row.get("tags")), "origin": rule_origin(row.get("tags")), "safety": _saved_safety(row.get("tags") or [])}

    def list(self, owner: Any, source_ids: Iterable[str]) -> list[dict[str, Any]]:
        """One entry per rule: copies of a rule applied to all sources are grouped by title."""
        owner = _require_owner(owner)
        grouped: dict[str, dict[str, Any]] = {}
        for source_id in dict.fromkeys(source_ids):
            try:
                src, ws, _ = self._active(source_id)
            except (NotFound, Unprocessable):
                continue
            for row in self._rules(ws, source_id, owner):
                item = grouped.setdefault(row["title"], {**self._public(row), "sources": []})
                item["sources"].append({"id": source_id, "name": src["name"]})
        return sorted(grouped.values(), key=lambda item: item["title"])

    def list_source(self, source_id: str) -> list[dict[str, Any]]:
        """Every user's rules in one source (the administrator's view)."""
        _, ws, _ = self._active(source_id)
        return sorted((self._public(row) for row in self._rules(ws, source_id, None)),
                      key=lambda item: (item["owner_key"] or "", item["title"]))

    def list_system(self, source_id: str) -> list[dict[str, Any]]:
        """The source's own rules (built or uploaded), shown read-only next to a user's rules."""
        _, ws, _ = self._active(source_id)
        rows = [row for row in self._rows(ws, source_id) if rule_owner(row.get("tags")) is None]
        return sorted(({"title": row["title"], "desc": row.get("desc") or "", "triggers": list(row.get("triggers") or [])} for row in rows),
                      key=lambda item: item["title"])

    def list_knowledge(self, owner: Any, source_ids: Iterable[str], *, include_system: bool = False,
                       strict: bool = False) -> dict[str, Any]:
        """Page read: one RuleEntity scan per source, with the existing owner/target rules."""
        owner = _require_owner(owner)
        grouped: dict[str, dict[str, Any]] = {}
        descriptions = []
        system = {}
        for source_id in dict.fromkeys(source_ids):
            try:
                src, ws, _ = self._active(source_id)
            except (NotFound, Unprocessable):
                if strict:
                    raise
                continue
            source_system = []
            for row in self._rows(ws, source_id):
                row_owner = rule_owner(row.get("tags"))
                if row_owner is None:
                    if include_system:
                        source_system.append({"title": row["title"], "desc": row.get("desc") or "", "triggers": list(row.get("triggers") or [])})
                elif row_owner == owner:
                    tags = row.get("tags") or []
                    if description_target(tags):
                        descriptions.append(self._public_description(ws, source_id, row))
                    if not any(str(tag).startswith(DESC_TAG_PREFIX) for tag in tags):
                        item = grouped.setdefault(row["title"], {**self._public(row), "sources": []})
                        item["sources"].append({"id": source_id, "name": src["name"]})
            if include_system:
                system[source_id] = sorted(source_system, key=lambda item: item["title"])
        return {"rules": sorted(grouped.values(), key=lambda item: item["title"]),
                "descriptions": sorted(descriptions, key=lambda item: (item["source_id"], item["kind"], item["table"], item["column"] or "")),
                "system_rules": system}

    # ---------- writing ----------
    def _embed(self, meta: Any) -> Any:
        active, client = self.models.require_active_embedding_client()
        if meta.dimension != active.dimension:
            raise Unprocessable("这个数据源的知识库与当前检索模型不一致，请管理员重建后再保存规则", code="embedding_mismatch")
        return client.embed

    def _row(self, source_id: str, owner: str, title: str, desc: str, triggers: list[str], all_sources: bool, embed: Any,
             *, origin: str = "hand", extra_tags: Iterable[str] = (), safety: dict[str, Any] | None = None) -> dict[str, Any]:
        if origin not in {"auto", "confirmed", "hand", "unknown"}:
            raise ValidationError("origin 必须是 auto、confirmed 或 hand")
        tags = [OWNER_TAG_PREFIX + owner] + ([USER_SCOPE_ALL_TAG] if all_sources else [])
        tags += [str(tag) for tag in extra_tags if not str(tag).startswith((OWNER_TAG_PREFIX, ORIGIN_TAG_PREFIX)) and str(tag) != USER_SCOPE_ALL_TAG and not (safety and str(tag).startswith(SAFETY_TAG_PREFIX))]
        if origin != "unknown":
            tags.append(ORIGIN_TAG_PREFIX + origin)
        if safety:
            tags.append(_safety_tag(safety))
        return {"db_id": source_id, "title": title, "desc": desc, "tags": tags, "triggers": triggers, "scope": "database",
                "example": "", "title_vec": embed(rule_title_text(title)), "desc_vec": embed(rule_desc_text(desc, ""))}

    def _rule_vectors(self, ids: list[str], title: str, desc: str) -> dict[str, Any]:
        """Prepare each shared text once, before taking any rule write lock."""
        targets = [self._active(source_id) for source_id in ids]
        embeds = [self._embed(meta) for _, _, meta in targets]
        texts = dict.fromkeys((rule_title_text(title), rule_desc_text(desc, "")))
        return {text: embeds[0](text) for text in texts}

    async def name(self, desc: str, chat_model_id: str | None = None) -> str:
        """A meaningful English title helps retrieval: the title is one of its two vectors."""
        model = self.models.get_chat(chat_model_id) if chat_model_id else self.models.default_chat()
        if model is None:
            return summary_name(desc)
        try:
            text = ""
            total = naming_total_s()
            with request_deadline(total):
                async with asyncio.timeout(total):
                    async for chunk in stream_with_result_pages(self.models.chat_client(model.id), [{"role": "user", "content": NAME_PROMPT.format(desc=desc)}], tools=None, system=NAME_SYSTEM):
                        text += chunk.text
        except Exception as exc:  # noqa: BLE001 — ordinary failures retain the local fallback
            from ..llm.public_errors import raise_configured_parameter_error
            raise_configured_parameter_error(exc)
            log.warning("规则起名失败，改用摘要名：%s", exc)
            return summary_name(desc)
        return base_title(strip_fence(text).splitlines()[0] if text.strip() else "") or summary_name(desc)

    def _free_title(self, base: str, owner: str, targets: list[tuple[str, Any]]) -> str:
        taken = {row["title"] for source_id, ws in targets for row in self._rows(ws, source_id)}
        with self._guard:
            taken.update(self._reserved_titles)
        stem = f"{base[:200]}_u{owner[:6]}"
        title, n = stem, 2
        while title in taken:
            title, n = f"{stem}_{n}", n + 1
        return title

    def save(self, owner: Any, source_ids: Iterable[str], desc: Any, triggers: Any = (), *, all_sources: bool = False,
             base: str = "", origin: str = "hand", safety_resolution: str | None = None,
             applicability: dict[str, str] | None = None, chat_model_id: str | None = None, table_policies: dict[str, Any] | None = None) -> dict[str, Any]:
        owner, desc, triggers = _require_owner(owner), _desc(desc), _triggers(triggers)
        ids = list(dict.fromkeys(source_ids))
        if not ids:
            raise ValidationError("至少选择一个数据源")
        base = base_title(base) or summary_name(desc)
        from .safety import check_write
        safety = check_write(self, owner, ids, {"kind": "rule", "desc": desc, "triggers": triggers},
                             resolution=safety_resolution, applicability=applicability, chat_model_id=chat_model_id, table_policies=table_policies)
        desc = safety.get("proposed_desc", desc)
        # Reserve under the same locks used by writes; embedding can then release
        # them without a concurrent save choosing this not-yet-written title.
        with ExitStack() as locks:
            for source_id in sorted(ids):
                locks.enter_context(self._write_lock(source_id))
            targets = [(source_id, *self._active(source_id)) for source_id in ids]
            title = self._free_title(base, owner, [(source_id, ws) for source_id, _, ws, _ in targets])
            with self._guard:
                self._reserved_titles.add(title)
        try:
            vectors = self._rule_vectors(ids, title, desc)
            with ExitStack() as locks:
                for source_id in sorted(ids):
                    locks.enter_context(self._write_lock(source_id))
                check_deadline()
                targets = [(source_id, *self._active(source_id)) for source_id in ids]
                for source_id, _, ws, meta in targets:
                    self._embed(meta)  # Reopened versions must still match the active dimension.
                    if any(row["title"] == title for row in self._rows(ws, source_id)):
                        raise Unprocessable("同名规则已出现，请重新保存", code="rule_conflict")
                pending = [(ws, self._row(source_id, owner, title, desc, triggers, all_sources, vectors.__getitem__, origin=origin, safety=safety))
                           for source_id, _, ws, _ in targets]
                self._apply_safety(owner, safety)
                for ws, row in pending:
                    ws.upsert_many(ws.entities.Rule, [row])
        finally:
            with self._guard:
                self._reserved_titles.discard(title)
        return {"title": title, "desc": desc, "triggers": triggers, "all_sources": all_sources, "owner_key": owner, "origin": origin, "safety": safety,
                "sources": [{"id": source_id, "name": src["name"]} for source_id, src, _, _ in targets]}

    def update(self, owner: Any, title: str, source_ids: Iterable[str], desc: Any, triggers: Any = (), *, all_sources: bool,
               candidate_ids: Iterable[str] = (), origin: str | None = None, safety_resolution: str | None = None,
               applicability: dict[str, str] | None = None, chat_model_id: str | None = None, table_policies: dict[str, Any] | None = None) -> dict[str, Any]:
        """Rewrite the rule in ``source_ids`` and remove its copies from the other ``candidate_ids``."""
        owner, desc, triggers = _require_owner(owner), _desc(desc), _triggers(triggers)
        ids = list(dict.fromkeys(source_ids))
        if not ids:
            raise ValidationError("至少选择一个数据源")
        candidates = list(dict.fromkeys(candidate_ids))
        from .safety import check_write
        safety = check_write(self, owner, ids, {"kind": "rule", "desc": desc, "triggers": triggers}, exclude_titles=(title,),
                             resolution=safety_resolution, applicability=applicability, chat_model_id=chat_model_id, table_policies=table_policies)
        desc = safety.get("proposed_desc", desc)
        vectors = self._rule_vectors(ids, title, desc)
        with ExitStack() as locks:
            for source_id in sorted(set([*candidates, *ids])):
                locks.enter_context(self._write_lock(source_id))
            check_deadline()
            existing_rows = []
            for source_id in dict.fromkeys([*candidates, *ids]):
                try:
                    _, ws, _ = self._active(source_id)
                except (NotFound, Unprocessable):
                    continue
                existing_rows.extend(row for row in self._rules(ws, source_id, owner) if row["title"] == title)
            if not existing_rows:
                raise NotFound("规则不存在")
            targets = [(source_id, *self._active(source_id)) for source_id in ids]
            # Check every destination before writing any copy. A matching title alone
            # never grants ownership of a public rule or a personal description.
            for source_id, _, ws, _ in targets:
                foreign = [row for row in self._rows(ws, source_id) if row["title"] == title
                           and (rule_owner(row.get("tags")) != owner or any(str(tag).startswith(DESC_TAG_PREFIX) for tag in row.get("tags") or []))]
                if foreign:
                    raise Unprocessable("同名规则属于别人，不能覆盖", code="rule_conflict")
            origin = origin or rule_origin(existing_rows[0].get("tags"))
            pending = []
            for source_id, _, ws, meta in targets:
                self._embed(meta)
                previous = next((row for row in self._rules(ws, source_id, owner) if row["title"] == title), existing_rows[0])
                pending.append((ws, self._row(source_id, owner, title, desc, triggers, all_sources, vectors.__getitem__, origin=origin, extra_tags=previous.get("tags") or [], safety=safety)))
            self._apply_safety(owner, safety)
            for ws, row in pending:
                ws.upsert_many(ws.entities.Rule, [row])
            self._remove(owner, title, [source_id for source_id in candidates if source_id not in ids])
        return {"title": title, "desc": desc, "triggers": triggers, "all_sources": all_sources, "owner_key": owner, "origin": origin, "safety": safety,
                "sources": [{"id": source_id, "name": src["name"]} for source_id, src, _, _ in targets]}

    def _remove(self, owner: str, title: str, source_ids: Iterable[str]) -> int:
        removed = 0
        for source_id in dict.fromkeys(source_ids):
            with self._write_lock(source_id):
                try:
                    _, ws, _ = self._active(source_id)
                except (NotFound, Unprocessable):
                    continue
                ids = [row["object_id"] for row in self._rules(ws, source_id, owner) if row["title"] == title]
                removed += sum(bool(flag) for flag in ws.delete_many(ws.entities.Rule, ids))
        return removed

    def _apply_safety(self, owner: str, safety: dict[str, Any]) -> None:
        """Apply only the same-owner edits explicitly authorized by a conflict decision."""
        for item in safety.get("applicability_updates") or []:
            source_id = item["source_id"]
            _, ws, meta = self._active(source_id)
            row = next((r for r in self._owned(ws, source_id, owner) if r["title"] == item["title"]), None)
            if row is None:
                raise NotFound("需要补充适用情况的旧知识已不存在")
            vectors = ws.rows(ws.entities.Rule, {"object_id": {"$eq": row["object_id"]}}, select=["title_vec", "desc_vec"])[0]
            saved = {key: value for key, value in row.items() if key != "object_id"}
            saved.update(vectors)
            saved.update(db_id=source_id, desc=item["desc"], desc_vec=self._embed(meta)(rule_desc_text(item["desc"], row.get("example") or "")))
            ws.upsert_many(ws.entities.Rule, [saved])
        for item in safety.get("replacements") or []:
            source_id = item["source_id"]
            _, ws, _ = self._active(source_id)
            ids = [row["object_id"] for row in self._owned(ws, source_id, owner) if row["title"] == item["title"]]
            if ids:
                ws.delete_many(ws.entities.Rule, ids)

    def backfill_origins(self, entries: Iterable[dict[str, Any]]) -> dict[str, Any]:
        """Add event-backed origin tags only; never infer hand origin or rewrite known tags."""
        changed, skipped = 0, 0
        for item in entries:
            owner = _require_owner(item.get("owner_key"))
            origin = item.get("origin")
            if origin not in {"auto", "confirmed", "hand"}:
                raise ValidationError("回填来源无效")
            source_id = item["source_id"]
            with self._write_lock(source_id):
                _, ws, _ = self._active(source_id)
                if item.get("kind") == "description":
                    target = item.get("target") or {}
                    tag = _description_tag(_description_target(target.get("kind"), target.get("table"), target.get("column")))
                    row = next((r for r in self._owned(ws, source_id, owner) if tag in (r.get("tags") or [])), None)
                else:
                    row = next((r for r in self._owned(ws, source_id, owner) if r["title"] == item.get("title")), None)
                if row is None or row.get("desc") != item.get("desc") or rule_origin(row.get("tags")) != "unknown":
                    skipped += 1
                    continue
                vectors = ws.rows(ws.entities.Rule, {"object_id": {"$eq": row["object_id"]}}, select=["title_vec", "desc_vec"])[0]
                saved = {key: value for key, value in row.items() if key != "object_id"}
                saved.update(vectors)
                saved.update(db_id=source_id, tags=[*list(row.get("tags") or []), ORIGIN_TAG_PREFIX + origin])
                ws.upsert_many(ws.entities.Rule, [saved])
                changed += 1
        return {"changed": changed, "skipped": skipped}

    def delete(self, owner: Any, title: str, source_ids: Iterable[str]) -> dict[str, Any]:
        removed = self._remove(_require_owner(owner), title, source_ids)
        if not removed:
            raise NotFound("规则不存在")
        return {"title": title, "removed": removed}

    def sync(self, owner: Any, source_ids: Iterable[str]) -> dict[str, Any]:
        """Copy rules applied to all sources into the user's sources that do not have them yet."""
        from .safety import Schema, validate_references
        from ..storage.db import now_iso
        owner = _require_owner(owner)
        ids = list(dict.fromkeys(source_ids))
        warnings = []
        with ExitStack() as locks:
            for source_id in sorted(ids):
                locks.enter_context(self._write_lock(source_id))
            everywhere: dict[str, dict[str, Any]] = {}
            present: dict[str, set[str]] = {}
            targets = {}
            for source_id in ids:
                try:
                    _, ws, meta = self._active(source_id)
                except (NotFound, Unprocessable):
                    continue
                targets[source_id] = (ws, meta)
                owned = self._rules(ws, source_id, owner)
                present[source_id] = {row["title"] for row in owned}
                for row in owned:
                    if USER_SCOPE_ALL_TAG in (row.get("tags") or []):
                        everywhere.setdefault(row["title"], row)
            pending = []
            for source_id, titles in present.items():
                missing = [row for title, row in everywhere.items() if title not in titles]
                ws, meta = targets[source_id]
                taken = {row["title"] for row in self._rows(ws, source_id)}
                if any(row["title"] in taken for row in missing):
                    raise Unprocessable("同名规则属于别人，不能覆盖", code="rule_conflict")
                if missing:
                    schema = Schema.workspace(ws, source_id, meta)
                    valid = []
                    for row in missing:
                        validation = validate_references(schema, {"kind": "rule", "desc": row.get("desc") or "", "example": row.get("example") or ""})
                        if validation["errors"]:
                            warning = {"source_id": source_id, "title": row["title"], "message": "这条规则引用的表或字段不在目标数据源中，已跳过复制", "errors": validation["errors"]}
                            warnings.append(warning)
                            log.warning("规则 %s 未复制到 %s：引用的表或字段不存在", row["title"], source_id)
                            continue
                        valid.append((row, {"status": "unchecked", "checked_at": now_iso(), "warnings": validation["warnings"]}))
                    if valid:
                        pending.append((source_id, ws, meta, valid))
            copied = 0
            for source_id, ws, meta, missing in pending:
                embed = self._embed(meta)
                ws.upsert_many(ws.entities.Rule, [self._row(source_id, owner, row["title"], row["desc"], list(row.get("triggers") or []), True, embed, origin=rule_origin(row.get("tags")), extra_tags=row.get("tags") or [], safety=safety)
                                                  for row, safety in missing])
                copied += len(missing)
        return {"copied": copied, **({"warnings": warnings} if warnings else {})}

    # ---------- personal table / column descriptions ----------
    @staticmethod
    def _target_row(ws: Any, source_id: str, target: dict[str, Any]) -> dict[str, Any] | None:
        entity = ws.entities.Table if target["kind"] == "table" else ws.entities.Column
        where = {"db_id": {"$eq": source_id}, "name": {"$eq": target["table"] if target["kind"] == "table" else target["column"]}}
        if target["kind"] == "column":
            where["table_name"] = {"$eq": target["table"]}
        rows = ws.rows(entity, where, select=["object_id", "desc"])
        return rows[0] if rows else None

    def _public_description(self, ws: Any, source_id: str, row: dict[str, Any], *, admin: bool = False) -> dict[str, Any]:
        target = description_target(row["tags"])
        actual = self._target_row(ws, source_id, target)
        item = {"source_id": source_id, "owner_key": rule_owner(row["tags"]), **target, "desc": row.get("desc") or "", "title": row["title"], "origin": rule_origin(row.get("tags")),
                "exists": actual is not None, "system_desc": actual.get("desc") if actual is not None else None, "safety": _saved_safety(row.get("tags") or [])}
        return item

    def list_descriptions(self, owner: Any, source_ids: Iterable[str]) -> list[dict[str, Any]]:
        owner = _require_owner(owner)
        items = []
        for source_id in dict.fromkeys(source_ids):
            try:
                _, ws, _ = self._active(source_id)
            except (NotFound, Unprocessable):
                continue
            items.extend(self._public_description(ws, source_id, row) for row in self._owned(ws, source_id, owner)
                         if description_target(row.get("tags")))
        return sorted(items, key=lambda item: (item["source_id"], item["kind"], item["table"], item["column"] or ""))

    def list_source_descriptions(self, source_id: str) -> list[dict[str, Any]]:
        _, ws, _ = self._active(source_id)
        return sorted((self._public_description(ws, source_id, row, admin=True) for row in self._owned(ws, source_id, None)
                       if description_target(row.get("tags"))), key=lambda item: (item["owner_key"], item["title"]))

    def save_description(self, owner: Any, source_id: str, kind: str, table: str, column: str | None, desc: Any, *, origin: str | None = None,
                         safety_resolution: str | None = None, applicability: dict[str, str] | None = None, chat_model_id: str | None = None,
                         table_policies: dict[str, Any] | None = None, skip_safety: bool = False) -> dict[str, Any]:
        owner, desc = _require_owner(owner), _desc(desc)
        target = _description_target(kind, table, column)
        tag = _description_tag(target)
        from .safety import check_write
        _, current_ws, _ = self._active(source_id)
        prior = next((row for row in self._owned(current_ws, source_id, owner) if tag in (row.get("tags") or [])), None)
        safety = {} if skip_safety else check_write(
            self, owner, [source_id], {**target, "desc": desc},
            exclude_titles=(prior["title"],) if prior else (), resolution=safety_resolution,
            applicability=applicability, chat_model_id=chat_model_id, table_policies=table_policies)
        desc = safety.get("proposed_desc", desc)
        with self._write_lock(source_id):
            _, ws, meta = self._active(source_id)
            if self._target_row(ws, source_id, target) is None:
                raise Unprocessable("表或字段已不在当前知识库中", code="description_target_missing")
            existing = next((row for row in self._owned(ws, source_id, owner) if tag in (row.get("tags") or [])), None)
            title = existing["title"] if existing else self._free_title(base_title(f"desc_{kind}_{table}_{target['column'] or ''}"), owner, [(source_id, ws)])
            row = self._row(source_id, owner, title, desc, [], False, self._embed(meta), origin=origin or (rule_origin(existing.get("tags")) if existing else "hand"), extra_tags=existing.get("tags") or [] if existing else [], safety=safety)
            if tag not in row["tags"]:
                row["tags"].append(tag)
            if safety:
                self._apply_safety(owner, safety)
            ws.upsert_many(ws.entities.Rule, [row])
            return {**self._public_description(ws, source_id, row), "safety": safety}

    def delete_description(self, owner: Any, source_id: str, kind: str, table: str, column: str | None = None) -> dict[str, int]:
        owner = _require_owner(owner)
        tag = _description_tag(_description_target(kind, table, column))
        with self._write_lock(source_id):
            _, ws, _ = self._active(source_id)
            ids = [row["object_id"] for row in self._owned(ws, source_id, owner) if tag in (row.get("tags") or [])]
            removed = sum(bool(flag) for flag in ws.delete_many(ws.entities.Rule, ids)) if ids else 0
            if not removed:
                raise NotFound("个人说明不存在")
            return {"removed": removed}

    # ---------- rebuilds ----------
    def carry(self, source_id: str, old: Any, new: Any, *, same_model: bool, target_embedding_id: str | None = None) -> int:
        """Make the new version's user rules equal the old version's, right before publishing.

        The build already copied the rules it saw when it started; this catches what users
        saved, edited or deleted while it ran. Vectors are copied when both versions use
        the same embedding model, and recomputed otherwise.
        """
        with self._write_lock(source_id):
            return self._carry_locked(source_id, old, new, same_model=same_model, target_embedding_id=target_embedding_id)

    def _carry_locked(self, source_id: str, old: Any, new: Any, *, same_model: bool, target_embedding_id: str | None = None) -> int:
        def identity(row: dict[str, Any]) -> tuple[str | None, str]:
            return rule_owner(row.get("tags")), row["title"]

        fields = ("desc", "triggers", "tags", "scope", "example")
        current = {identity(row): row for row in self._owned(old, source_id, None)}
        destination = self._rows(new, source_id)
        by_title = {row["title"]: row for row in destination}
        for key, row in current.items():
            if row["title"] in by_title and identity(by_title[row["title"]]) != key:
                raise Unprocessable("个人知识与候选中的同名条目归属冲突，不能发布", code="rule_conflict")
        built = {identity(row): row for row in destination if rule_owner(row.get("tags")) is not None}
        changed = [row for key, row in current.items()
                   if key not in built or any(json.dumps(row.get(k), ensure_ascii=False) != json.dumps(built[key].get(k), ensure_ascii=False)
                                              for k in fields)]
        gone = [row["object_id"] for key, row in built.items() if key not in current]
        if changed:
            if same_model:
                vectors = {row["object_id"]: row for row in old.rows(old.entities.Rule, {"object_id": {"$in": [r["object_id"] for r in changed]}},
                                                                      select=["object_id", "title_vec", "desc_vec"])}
                rows = [{**{k: row[k] for k in ("db_id", "title", "desc", "tags", "triggers", "scope", "example") if k in row},
                         "db_id": source_id, "title_vec": vectors[row["object_id"]]["title_vec"], "desc_vec": vectors[row["object_id"]]["desc_vec"]}
                        for row in changed]
            else:
                if target_embedding_id is None:
                    _, client = self.models.require_active_embedding_client()
                else:
                    client = self.models.embedding_client(target_embedding_id)
                rows = [{"db_id": source_id, "title": row["title"], "desc": row["desc"], "tags": list(row.get("tags") or []),
                         "triggers": list(row.get("triggers") or []), "scope": row.get("scope") or "database", "example": row.get("example") or "",
                         "title_vec": client.embed(rule_title_text(row["title"])), "desc_vec": client.embed(rule_desc_text(row["desc"], row.get("example") or ""))}
                        for row in changed]
            new.upsert_many(new.entities.Rule, rows)
        if gone:
            new.delete_many(new.entities.Rule, gone)
        carried = {identity(row): row for row in self._owned(new, source_id, None)}
        if carried.keys() != current.keys() or any(
                any(carried[key].get(field) != row.get(field) for field in fields)
                for key, row in current.items()):
            raise Unprocessable("个人知识未完整同步，不能发布", code="personal_carry_incomplete")
        return len(changed) + len(gone)


def _release_user_rule_leases(method):
    """Give every UserRules operation a bounded cache lease scope.

    Several operations call the read-only safety helpers, which in turn call
    ``_active``. Keeping the scope on the instance avoids changing all of those
    helper signatures while still guaranteeing release on every exception path.
    """
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self.lease_scope():
            return method(self, *args, **kwargs)
    return wrapped


def with_user_rule_leases(method):
    """Decorate a helper whose first argument is a UserRules instance."""
    @wraps(method)
    def wrapped(user_rules, *args, **kwargs):
        with user_rules.lease_scope():
            return method(user_rules, *args, **kwargs)
    return wrapped


for _name in (
    "list", "list_source", "list_system", "list_knowledge", "_rule_vectors", "save", "update", "_remove",
    "_apply_safety", "backfill_origins", "sync", "list_descriptions", "list_source_descriptions",
    "save_description", "delete_description", "carry",
):
    setattr(UserRules, _name, _release_user_rule_leases(getattr(UserRules, _name)))
