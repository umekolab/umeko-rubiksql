"""Deletion guards for resources still needed by unfinished or resumable jobs."""

from ..errors import Conflict
from ..knowledge.checkpoint import BuildCheckpoint
from .recovery import resume_metadata


def _dependent_jobs(db):
    for row in db.query(
        "SELECT * FROM jobs WHERE kind IN ('source_build','embedding_rebuild','public_knowledge') "
        "AND (status IN ('queued','running','pausing','paused','cancelling') "
        "OR (status='failed' AND retained_until IS NOT NULL)) ORDER BY created_at"
    ):
        if row["status"] != "failed" or resume_metadata(db, row)["resumable"]:
            yield row


def _refuse(job, resource: str) -> None:
    label = {"embedding_rebuild": "检索模型整体重建", "source_build": "数据源构建", "public_knowledge": "公共说明更新"}[job["kind"]]
    action = "等待完成或取消" if job["kind"] == "public_knowledge" else "继续或取消"
    raise Conflict(f"{label}任务（{job['id']}）仍依赖这个{resource}，请先{action}该任务，待任务结束后再删除", code="job_dependency")


def assert_embedding_deletable(db, model_id: str) -> None:
    """The candidate is not active yet, but its rebuild still needs its config."""
    for job in _dependent_jobs(db):
        if job["kind"] == "embedding_rebuild" and job["target_id"] == model_id:
            _refuse(job, "检索模型")


def assert_source_deletable(db, source_id: str, *, has_knowledge: bool, purge: bool = False) -> None:
    """Use the rebuild's frozen list; before capture it selects current knowledge."""
    for job in _dependent_jobs(db):
        if job["kind"] in ("source_build", "public_knowledge"):
            if not purge and job["target_id"] == source_id:
                _refuse(job, "数据源")
        elif job["kind"] == "embedding_rebuild":
            sources = BuildCheckpoint(db, job["id"], "rebuild").get("sources")
            if (sources is None and has_knowledge) or (sources is not None and any(source["id"] == source_id for source in sources)):
                if purge:
                    raise Conflict("检索模型整体重建正在使用该数据源", code="source_in_use")
                _refuse(job, "数据源")
