"""来源引擎：来源规格、表范围、内省与只读 SQL 守卫。

本包不 ``import heavenbase``；对 HB 的全部接触经 :mod:`rubik_engine.hb.database`。
包根只再导出其他包真正使用的契约；守卫、诊断、白名单、脱敏等按模块路径引用。
"""

from ..hb.database import DatabaseHandle, open_database
from .introspect import Schema, introspect, sample_values
from .spec import SourceSpec, SourceSpecError

__all__ = [
    "DatabaseHandle",
    "Schema",
    "SourceSpec",
    "SourceSpecError",
    "introspect",
    "open_database",
    "sample_values",
]
