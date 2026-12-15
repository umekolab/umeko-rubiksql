"""Opaque embedding configuration identity; never retain credentials in cache keys."""
from __future__ import annotations

import hashlib
import json


def embedding_identity(client, *, model_id: str = "", model: str = "", include_wire: bool = True) -> str:
    spec = getattr(getattr(client, "_transport", None), "spec", None) or getattr(client, "spec", None)
    if spec is None:
        # Build fixtures and application callbacks supply their explicit model identity.
        config = [model_id, model]
    else:
        wire = getattr(client, "wire", None)
        config = [model_id, getattr(spec, "model", model), getattr(spec, "base_url", ""),
                  getattr(spec, "gateway", ""), getattr(spec, "extra_body", None),
                  getattr(spec, "http_proxy", None), getattr(spec, "api_key", ""),
                  wire.to_json() if wire is not None and include_wire else None,
                  # A mock callback can change without a model name change.
                  id(spec.mock.get("mock_embed")) if getattr(spec, "gateway", "") == "mock" else None]
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
