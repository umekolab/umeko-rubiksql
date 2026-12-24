"""Document owner identities shared by SQL sources and scope containers.

An owner is deliberately data-only. Services resolve access and physical
collections from this identity, so a container never needs a fake catalog
source or a database connection.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

_CONTAINER = re.compile(r"^dc_[0-9a-f]{12,32}$")


@dataclass(frozen=True)
class DocumentOwner:
    id: str
    kind: str

    @property
    def source_id(self) -> str:
        return self.id

    @property
    def is_container(self) -> bool:
        return self.kind == 'scope_container'


@dataclass(frozen=True)
class SQLSourceOwner(DocumentOwner):
    def __init__(self, source_id: str):
        object.__setattr__(self, 'id', source_id)
        object.__setattr__(self, 'kind', 'sql_source')


@dataclass(frozen=True)
class ScopeContainerOwner(DocumentOwner):
    def __init__(self, container_id: str):
        if not _CONTAINER.fullmatch(container_id):
            raise ValueError('invalid document container id')
        object.__setattr__(self, 'id', container_id)
        object.__setattr__(self, 'kind', 'scope_container')


def document_owner(value: str | DocumentOwner) -> DocumentOwner:
    if isinstance(value, DocumentOwner):
        return value
    return ScopeContainerOwner(value) if _CONTAINER.fullmatch(str(value)) else SQLSourceOwner(str(value))
