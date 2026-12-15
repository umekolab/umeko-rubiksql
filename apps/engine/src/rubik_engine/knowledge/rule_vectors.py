"""Reuse the build vector store and scheduler, preserving each batch's actual model."""
from __future__ import annotations

from ..hb.vector_identity import embedding_identity
from ..llm.fallback import EmbeddingFallbackClient


class _Vector(list):
    def __init__(self, values, identity, text):
        super().__init__(values)
        self.identity, self.text = identity, text


class RuleVectorRequests:
    """Only annotate results; embed_texts still owns batching, retries and fallback."""

    def __init__(self, inp):
        self.inp = inp
        self.callback = inp.embed_many or (lambda texts: [inp.embed(text) for text in texts])
        self.client = getattr(inp.embed_many or inp.embed, "__self__", None)
        self.fallback = isinstance(self.client, EmbeddingFallbackClient)

    @property
    def spec(self):
        return getattr(self.client, "spec", None)

    @property
    def adaptive_limiter(self):
        return getattr(self.client, "adaptive_limiter", None)

    @property
    def batch_limit(self):
        return getattr(self.client, "batch_limit", None)

    def identity(self):
        model_id = self.client._request_model() if self.fallback else self.inp.embedding_model_id
        client = self.client._client(model_id) if self.fallback else self.client
        return embedding_identity(client, model_id=model_id, model=self.inp.embedding_model_name)

    def embed_batch_native(self, texts):
        if self.fallback:
            model_id = self.client._request_model()
            client = self.client._client(model_id)
            config = embedding_identity(client, model_id=model_id, include_wire=False)
            try:
                vectors = client.embed_batch(texts)
            except Exception as exc:
                exc.fallback_model_id = model_id
                raise
        else:
            model_id, client = self.inp.embedding_model_id, self.client
            config = embedding_identity(client, model_id=model_id, model=self.inp.embedding_model_name, include_wire=False)
            vectors = self.callback(texts)
        identity = embedding_identity(client, model_id=model_id, model=self.inp.embedding_model_name)
        if config != embedding_identity(client, model_id=model_id, model=self.inp.embedding_model_name, include_wire=False):
            identity = None
        return [_Vector(vector, identity, text) for vector, text in zip(vectors, texts, strict=True)]

    def advance_after_failure(self, exc):
        return self.client.advance_after_failure(exc) if self.fallback else False

    def embed_many(self, texts):
        return self.embed_batch_native(texts)
