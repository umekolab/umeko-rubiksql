"""Source-scoped document indexing, retrieval and quoted evidence."""

from .owner import DocumentOwner, SQLSourceOwner, ScopeContainerOwner, document_owner

__all__ = ['DocumentOwner', 'SQLSourceOwner', 'ScopeContainerOwner', 'document_owner']
