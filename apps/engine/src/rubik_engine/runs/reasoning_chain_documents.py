"""Document evidence delivered by tools in this run, independent of model wording."""
from __future__ import annotations

import json
import re

from .number_provenance import PAGE_PREFIX, _decode


_TOOLS = {"search_documents": "search", "read_document": "read"}
_DECODER = json.JSONDecoder()


def _delivered_items(detail):
    page, header = _decode(detail)
    if isinstance(page, dict):
        items = page.get("items") or page.get("chunks") or []
        return items if isinstance(items, list) else [], header, page
    # Old process cards may be clipped partway through their JSON. Recover only
    # complete records in the saved items array, never reconstruct a passage.
    if not header or not isinstance(detail, str) or not detail.startswith(PAGE_PREFIX):
        return [], header, {}
    body = detail.partition("\n")[2]
    match = re.search(r'"items"\s*:\s*\[', body)
    if not match:
        return [], header, {}
    items, position = [], match.end()
    while position < len(body):
        position += len(body[position:]) - len(body[position:].lstrip())
        try:
            item, position = _DECODER.raw_decode(body, position)
        except ValueError:
            break
        if not isinstance(item, dict):
            break
        items.append(item)
        position += len(body[position:]) - len(body[position:].lstrip())
        if body[position:position + 1] != ",":
            break
        position += 1
    return items, header, {}


def _passage(item):
    doc_id = item.get("doc_id") or item.get("document_id")
    chunk_id = item.get("chunk_id") or item.get("id")
    if not isinstance(doc_id, str) or not isinstance(chunk_id, str):
        return None
    title = item.get("display_title") or item.get("title")
    text = item.get("text") or item.get("text_preview") or ""
    first = item.get("page_start") or item.get("page_number") or item.get("page")
    last = item.get("page_end") or first
    return {
        "doc_id": doc_id, "chunk_id": chunk_id,
        "source_id": item.get("source_id"), "collection_id": item.get("collection_id"),
        "title": title if isinstance(title, str) else "",
        "page_start": first if type(first) is int and first > 0 else None,
        "page_end": last if type(last) is int and last > 0 else None,
        "text": text if isinstance(text, str) else "",
        "complete": isinstance(item.get("text"), str) or item.get("text_complete") is True,
    }


def recorded_document_steps(events):
    """Pair recorded calls/results and link citations by document and chunk ID."""
    calls, snapshots, steps = {}, {}, []
    latest_answer = {}
    citations = []
    for event in events:
        kind = event.get("type") or event.get("kind")
        payload = event.get("payload") or {}
        call_id = payload.get("call_id")
        if kind in {"done", "answer.updated"}:
            if isinstance(payload.get("answer_markdown"), str):
                latest_answer = payload
            if isinstance(payload.get("citations"), list):
                citations = payload["citations"]
        if not isinstance(call_id, str):
            continue
        if kind == "tool.call":
            calls[call_id] = payload
            continue
        if kind != "tool.result" or payload.get("ok") is not True:
            continue
        call = calls.get(call_id, {})
        name = call.get("name")
        if name not in {*_TOOLS, "read_tool_result"}:
            continue
        items, header, page = _delivered_items(payload.get("document_detail", payload.get("detail")))
        args = call.get("args") or {}
        snapshot = header.get("result_id") or args.get("result_id")
        if name == "read_tool_result":
            step = snapshots.get(snapshot)
            if not step:
                continue
        else:
            step = {"id": f"document:{event['seq']}", "kind": _TOOLS[name],
                    "query": args.get("query") if isinstance(args.get("query"), str) else "", "passages": []}
            steps.append(step)
            if isinstance(snapshot, str):
                snapshots[snapshot] = step
        previous = {(p["doc_id"], p["chunk_id"]): p for p in step["passages"]}
        for item in items:
            if not isinstance(item, dict) or not (passage := _passage(item)):
                continue
            identity = passage["doc_id"], passage["chunk_id"]
            old = previous.get(identity)
            if old is None:
                step["passages"].append(passage)
                previous[identity] = passage
            elif passage["complete"] and not old["complete"]:
                old.update(passage)
        # A separately paged field is only attached when its row identity is
        # already known. Raw slices are never presented as a complete reading.
        field = page.get("field")
        fragment = page.get("fragment")
        if (isinstance(field, str) and re.fullmatch(r"/items/\d+", field)
                and isinstance(fragment, str) and not page.get("text_offset") and page.get("complete")):
            item, _ = _decode(fragment)
            if isinstance(item, dict) and (passage := _passage(item)):
                identity = passage["doc_id"], passage["chunk_id"]
                if identity not in previous:
                    step["passages"].append(passage)

    marks = {int(n) for n in re.findall(r"\[(\d{1,8})\]", latest_answer.get("answer_markdown", ""))}
    by_passage = {}
    for citation in citations:
        if not isinstance(citation, dict) or citation.get("accessible") is not True:
            continue
        number = citation.get("number")
        identity = citation.get("doc_id"), citation.get("chunk_id")
        if type(number) is int and number in marks and all(isinstance(part, str) for part in identity):
            by_passage.setdefault(identity, []).append(number)
    prior_searches = {}
    for step in steps:
        parents = set()
        for passage in step["passages"]:
            identity = passage["doc_id"], passage["chunk_id"]
            passage["citations"] = sorted(set(by_passage.get(identity, [])))
            if step["kind"] == "search":
                prior_searches.setdefault(identity, []).append(step["id"])
            else:
                parents.update(prior_searches.get(identity, []))
        step["parents"] = sorted(parents)
    return steps


def read_document_steps(db, run_id):
    """Recover the tool evidence for snapshots written before document provenance."""
    exists = db.one("SELECT 1 FROM run_events WHERE run_id=? AND type='tool.call' "
                    "AND json_extract(payload_json,'$.name') IN ('search_documents','read_document') LIMIT 1",
                    (run_id,))
    if exists is None:
        return []
    rows = db.query("SELECT seq,type,payload_json FROM run_events WHERE run_id=? "
                    "AND type IN ('tool.call','tool.result','done','answer.updated') ORDER BY seq", (run_id,))
    return recorded_document_steps({"seq": row["seq"], "type": row["type"], "payload": json.loads(row["payload_json"])}
                                   for row in rows)
