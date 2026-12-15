"""Re-embed a published knowledge workspace without opening the source database."""

from dataclasses import replace
import json
import shutil

from ..hb.chroma_persist import persist_small_collections
from ..hb.entities import rule_desc_text, rule_title_text
from ..hb.workspace import open_workspace
from ..storage.db import now_iso
from .generation import engine_build
from .meta import KnowledgeMeta
from .public_compile import MANIFEST, clone_product, vector_input
from .versions import workspace_id


def reembed_workspace(builder):
    inp = builder.inp
    check = builder._check
    check()
    directory = builder.directory
    if inp.checkpoint and inp.checkpoint.get("reembedded"):
        return KnowledgeMeta.load(directory)
    resuming = inp.checkpoint is not None and directory.is_dir()
    if directory.exists() and not resuming:
        shutil.rmtree(directory)
    checkpoint = inp.checkpoint.child("reembedding") if inp.checkpoint else None
    with inp.embedding_snapshot() as (source, previous, rule_lock):
        directory.mkdir(parents=True, exist_ok=True)
        target = open_workspace(directory, workspace_id(inp.source_id, inp.version), builder.entities)
        try:
            vector_fields = {
                source.entities.Column: (("desc_vec", vector_input),),
                source.entities.EnumValue: (("value_vec", lambda row: row.get("value") or ""),),
                source.entities.Example: (("question_vec", lambda row: row["question"]),),
                source.entities.Synonym: (("synonym_vec", lambda row: row["synonym"]),),
                source.entities.Rule: (
                    ("title_vec", lambda row: rule_title_text(row["title"])),
                    ("desc_vec", lambda row: rule_desc_text(row["desc"], row.get("example") or "")),
                ),
            }

            def transform(entity, rows):
                for field, text in vector_fields.get(entity, ()):
                    for offset in range(0, len(rows), 32):
                        check()
                        batch = rows[offset:offset + 32]
                        inputs = list(dict.fromkeys(text(row) for row in batch))
                        # Keep completed requests before checking for a user pause.
                        # Replaying the candidate uses saved vectors for completed batches.
                        key = json.dumps([entity.schema().entity_id, field, inputs], ensure_ascii=False)
                        values = (checkpoint.compute(key, lambda: inp.embed_snapshot(inputs))
                                  if checkpoint else inp.embed_snapshot(inputs))
                        vectors = dict(zip(inputs, values, strict=True))
                        for row in batch:
                            row[field] = list(vectors[text(row)])

            builder._report("embedding", 0, "正在用新检索模型重算已保存的知识文本")
            clone_product(source, target, rule_lock, check, transform=transform, resuming=resuming)
            if (source.directory / MANIFEST).is_file():
                shutil.copyfile(source.directory / MANIFEST, directory / MANIFEST)
            meta = replace(previous, version=inp.version, built_at=now_iso(), base_version=previous.version,
                           model=inp.embedding_model_name, embedding_model_id=inp.embedding_model_id,
                           dimension=inp.dimension, engine_build=engine_build())
            meta.save(directory)
            persist_small_collections(target)
            target.reconnect_after_publish()
            target.column_index()
            target.build_value_sidecar()
            check()
            if inp.checkpoint:
                inp.checkpoint.set("reembedded", True)
        except BaseException:
            target.release()
            raise
        builder._completed_workspace = target
        return meta
