"""Compare replacement endpoints with a few real vectors from current knowledge."""

from __future__ import annotations

import math

from ..errors import ValidationError


def rebuild_required(detail: str) -> ValidationError:
    return ValidationError(f"不能直接替换检索服务：{detail}。请保存为新配置，确认重建全部知识库后再应用。")


def cosine_matches(left, right, dimension: int) -> bool:
    try:
        if len(left) != dimension or len(right) != dimension:
            return False
        left, right = [float(x) for x in left], [float(x) for x in right]
        if any(not math.isfinite(x) for x in (*left, *right)):
            return False
        norm = math.sqrt(sum(x * x for x in left)) * math.sqrt(sum(x * x for x in right))
        cosine = sum(a * b for a, b in zip(left, right, strict=True)) / norm if norm else float("nan")
        return math.isfinite(cosine) and cosine >= 0.99
    except (TypeError, ValueError, OverflowError):
        return False


def saved_samples(db, workspaces, primary: dict) -> list[tuple[str, list[float]]]:
    """Read at most three Column.desc_vec values under a workspace lease.

    Input text must use the same compiler as saved column vectors. No synthetic
    probe cache and no contact with the old endpoint can establish this evidence.
    """
    from ..knowledge.public_compile import vector_input

    samples = []
    versions = db.query(
        "SELECT s.id, s.active_version FROM sources s JOIN knowledge_versions k "
        "ON k.source_id = s.id AND k.version = s.active_version "
        "WHERE k.embedding_model_id = ? ORDER BY s.id", (primary["id"],),
    )
    for source in versions:
        source_id, version = source["id"], source["active_version"]
        opened = False
        try:
            ws, meta = workspaces.open(source_id, version, expected_dimension=int(primary["dimension"]), lease=True)
            opened = True
            if (meta.embedding_model_id != primary["id"] or meta.model != primary["model"]
                    or meta.dimension != int(primary["dimension"])):
                raise rebuild_required("现有知识库的模型信息不一致")
            rows = ws.rows(ws.entities.Column, {"db_id": {"$eq": source_id}},
                           select=["table_name", "name", "desc", "profile_desc", "datatype_orig", "knowledge_metadata", "desc_vec"],
                           limit=3 - len(samples))
            for row in rows:
                text, vector = vector_input(row), row.get("desc_vec")
                if not text or not cosine_matches(vector, vector, int(primary["dimension"])):
                    raise rebuild_required("现有知识库缺少可比较的有效字段向量")
                samples.append((text, list(vector)))
        except ValidationError:
            raise
        except Exception as exc:
            # Workspace and provider exception details can contain private data.
            raise rebuild_required("无法读取现有知识库的字段向量") from exc
        finally:
            if opened:
                workspaces.release(source_id, version)
        if len(samples) == 3:
            break
    if not samples:
        raise rebuild_required("没有当前模型生成的已保存字段向量可供比较")
    return samples


def primary_unavailable(exc: BaseException) -> bool:
    """Only genuine provider/transport outages enable the saved-vector path."""
    from .fallback import request_failure

    current, seen = exc, set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = getattr(current, "status_code", None)
        if isinstance(status, int):
            return status == 429 or status >= 500
        if getattr(current, "kind", None) in {"dimension", "invalid_numbers", "not_vector", "invalid_index"}:
            return False
        current = current.__cause__ or current.__context__
    return request_failure(exc)
