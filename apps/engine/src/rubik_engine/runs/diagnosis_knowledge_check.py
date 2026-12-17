"""Explicit, read-only comparisons of delivered knowledge and current own rules.

The web server supplies the acting owner's current personal selection. Both that
selection and its text are bound again to the saved run and current rule store;
the model can report conflicting statements but cannot authorize a write.
"""
from __future__ import annotations

import copy
import asyncio
import time

from rubiksql_hb.tools.knowledge import description_target, rule_owner

from ..errors import ValidationError
from ..ids import new_id
from ..knowledge.safety import _compare
from ..knowledge.profile_requests import retry_delay
from ..knowledge.user_rules import _description_tag, _require_owner, with_user_rule_leases
from ..llm.request_facts import request_fact_scope
from ..storage.db import loads, now_iso


IDENTITY_FIELDS = ("source_id", "kind", "title", "ref", "table", "column", "content")


def _identity(item):
    return tuple(item.get(key) for key in IDENTITY_FIELDS)


def _comparison_item(item):
    # The saved tool envelope may contain many other rows. Compare this row's
    # delivered original text, not the surrounding rendered response.
    return {**{key: copy.deepcopy(item.get(key)) for key in
               (*IDENTITY_FIELDS, "id", "source", "added_at", "personal")}, "desc": item["content"]}


@with_user_rule_leases
def _current_personal(user_rules, item, owner):
    """Read only the referenced rule/description, never enumerate the corpus."""
    _, ws, _ = user_rules._active(item["source_id"])
    identity = item.get("identity") or {}
    target = identity.get("describes")
    if not isinstance(target, dict) and item.get("kind") in {"description", "table", "column"} and item.get("table"):
        target = {"kind": "column" if item.get("column") else "table",
                  "table": item["table"], "column": item.get("column") or None}
    where = {"db_id": {"$eq": item["source_id"]}}
    if isinstance(target, dict):
        target = {"kind": target.get("kind"), "table": target.get("table"), "column": target.get("column") or None}
        where["tags"] = {"$contains": _description_tag(target)}
    else:
        title = identity.get("title") or item.get("ref") or item.get("title")
        if not isinstance(title, str) or not title:
            return False
        where["title"] = {"$eq": title}
    rows = ws.rows(ws.entities.Rule, where, select=["title", "desc", "tags"])
    for row in rows:
        if rule_owner(row.get("tags")) != owner or row.get("desc") != item["content"]:
            continue
        current_target = description_target(row.get("tags") or [])
        if isinstance(target, dict):
            if current_target == target:
                return True
        elif current_target:
            # get_rules projects a personal description as a Rule with an
            # explicit ``describes: "column table.column"`` field. Match that
            # stable projection exactly; do not infer its target from prose.
            name = current_target["table"] + ("." + current_target["column"] if current_target["kind"] == "column" else "")
            if identity.get("describes") == current_target["kind"] + " " + name:
                return True
        elif not identity.get("describes"):
            return True
    return False


async def _checked_compare(models, source_id, existing, proposed, model, requests):
    """Observe the existing checker's actual transport without changing its wire."""
    if not getattr(model, "id", None):
        raise ValidationError("对话模型配置缺少模型标识")
    record = {"id": new_id(), "purpose": "diagnosis_knowledge_check", "model_id": model.id,
              "requested_model": getattr(model, "model", None), "model": getattr(model, "model", None),
              "model_reported": False, "sent_at": now_iso(), "completed": False,
              "physical_requests": [], "error": None}
    requests.append(record)
    start = time.perf_counter()

    def observe(kind, data):
        if kind != "fact.model_request":
            return
        physical = record["physical_requests"]
        previous = next((entry for entry in physical if entry.get("id") == data.get("id")), None)
        if previous is None:
            physical.append(copy.deepcopy(data))
        else:
            previous.update(copy.deepcopy(data))
        for key in ("model", "model_reported", "http_status", "request_id", "input_tokens", "output_tokens"):
            if key in data:
                record[key] = data[key]

    try:
        with request_fact_scope(observe):
            # A source-specific or failed answering model must not override the
            # configured diagnostic default. The checker retains its saved spec,
            # including thinking, timeout and wire, and has no model fallback.
            result = await _compare(models, {"id": source_id}, existing, proposed, chat_model_id=model.id)
        record["completed"] = True
        return result
    except BaseException as exc:
        record["error"] = type(exc).__name__
        raise
    finally:
        record.update(ended_at=now_iso(), elapsed_seconds=time.perf_counter() - start)


def _prepare_check(services, run_id, body):
    from ..diagnosis_agent import bind_scope

    runs = services.runs
    scope = bind_scope(runs, body.get("scope"), run_id)
    owner = _require_owner(scope.get("owner_key"))
    row = runs.db.one("SELECT scope_json FROM runs WHERE id=?", (run_id,))
    original = loads(row["scope_json"], {})
    if original.get("owner") != owner:
        raise ValidationError("只能检查本人回答引用的个人知识", code="diagnosis_knowledge_owner_mismatch")
    selected = body.get("personal_items")
    if not isinstance(selected, list) or not selected:
        raise ValidationError("请选择仍属于本人的已引用知识", code="diagnosis_knowledge_personal_required")
    # Facts come only from the canonical delivered record; browser facts and
    # planned retrievals never participate.
    delivered = []
    for item in runs.diagnosis(run_id).get("knowledge") or []:
        if (isinstance(item, dict) and item.get("source_id") in scope["source_ids"]
                and isinstance(item.get("content"), str) and item["content"]):
            if not any(_identity(previous) == _identity(item) for previous in delivered):
                delivered.append(copy.deepcopy(item))
    personal = []
    for submitted in selected:
        if not isinstance(submitted, dict) or submitted.get("owner_key") != owner:
            raise ValidationError("个人知识归属不匹配", code="diagnosis_knowledge_owner_mismatch")
        item = next((entry for entry in delivered if _identity(entry) == _identity(submitted)), None)
        if item is None or item.get("personal") is not True:
            raise ValidationError("知识身份或正文与该回答已交付记录不匹配", code="diagnosis_knowledge_not_delivered")
        if not _current_personal(services.user_rules, item, owner):
            raise ValidationError("个人知识已更改、删除或不属于当前账号，请刷新后检查", code="diagnosis_knowledge_stale")
        if not any(_identity(entry) == _identity(item) for entry in personal):
            personal.append(item)

    return scope, owner, delivered, personal


async def check(services, run_id, body):
    """Return an evidence record; only successful checker output is ``checked``."""
    from ..concurrency.pools import save_in_pool
    scope, owner, delivered, personal = await save_in_pool(_prepare_check, services, run_id, body)
    runs = services.runs
    requests, conflicts, checks = [], [], []
    data = {"status": "unchecked", "conflicts": conflicts, "checked_at": now_iso(), "scope": scope,
            "checks": checks,
            "meaning": "只比较原回答当时实际引用的原文是否在同一适用情况下互相矛盾；不判定哪条为真，也不表示当前知识库全部一致。"}
    for index, item in enumerate(personal):
        # Each unordered pair has at least one current own item. Historical
        # personal text can be the other side, but does not become editable.
        remaining = personal[index + 1:]
        existing = [entry for entry in delivered if entry["source_id"] == item["source_id"]
                    and not any(_identity(entry) == _identity(own) for own in personal)]
        existing += [entry for entry in remaining if entry["source_id"] == item["source_id"]]
        if existing:
            checks.append({"source_id": item["source_id"], "existing": [_comparison_item(entry) for entry in existing],
                           "proposed": [{**_comparison_item(item), "owner_key": owner}], "status": "not_checked",
                           "pairs": [{"existing_index": n, "proposed_index": 0, "status": "not_checked"}
                                     for n in range(len(existing))]})
    try:
        model = await save_in_pool(runs.models.default_chat)
        if model is None:
            raise RuntimeError("尚未配置默认对话模型")
        for entry in checks:
            entry["status"] = "unchecked"
            for pair in entry["pairs"]:
                pair["status"] = "unchecked"
            request_offset = len(requests)
            try:
                from .loop import MODEL_RETRIES, MODEL_RETRY_MAX_WAIT_S
                for attempt in range(MODEL_RETRIES + 1):
                    try:
                        result = await _checked_compare(runs.models, entry["source_id"], entry["existing"], entry["proposed"], model, requests)
                        break
                    except Exception as exc:
                        delay = retry_delay(exc, attempt + 1)
                        if delay is None or attempt >= MODEL_RETRIES or getattr(exc, "fallback_exhausted", False):
                            raise
                        await asyncio.sleep(min(delay, MODEL_RETRY_MAX_WAIT_S))
            except Exception as exc:
                from ..llm.public_errors import model_error_message
                entry["error"] = model_error_message(exc, unknown_message="知识检查未完成")
                raise
            finally:
                attempts = requests[request_offset:]
                entry["model_request_id"] = attempts[-1]["id"] if attempts else None
                entry["model_request_ids"] = [attempt["id"] for attempt in attempts]
            conflicts.extend(result)
            entry["status"] = "checked"
            for pair in entry["pairs"]:
                pair["status"] = "checked"
        data["status"] = "checked"
    except Exception as exc:
        # Keep completed comparisons visible, but the global unchecked status
        # prevents partial output authorizing actions. No exception text leaks.
        from ..llm.public_errors import model_error_message
        reason = model_error_message(exc, unknown_message="")
        data["error"] = "知识检查未完成" + ("：" + reason if reason else "")
        data["retryable"] = retry_delay(exc, 1) is not None and not getattr(exc, "fallback_exhausted", False)
    data["checked_at"] = now_iso()
    evidence = {"id": "contradiction-1", "label": "已引用知识口径检查", "kind": "contradiction",
                "step": None, "data": data, "numbers": []}
    return {"evidence": evidence, "model_requests": requests}
