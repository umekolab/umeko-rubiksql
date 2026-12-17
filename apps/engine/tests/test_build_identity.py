"""Build checkpoint identity tests for live per-source model rebinding."""

from dataclasses import dataclass
import unittest

from rubik_engine.knowledge.build_identity import require_matching_configuration, source_configuration


@dataclass
class _Spec:
    kind: str
    connection: dict
    allowlist: tuple[str, ...] = ()


class _Checkpoint:
    def __init__(self, configuration):
        self.configuration = configuration
        self.saved = None

    def get(self, key, default=None):
        if key == "configuration":
            return self.configuration
        return default

    def set(self, key, value):
        if key == "configuration":
            self.saved = value


class BuildIdentityTests(unittest.TestCase):
    def _identity(self, *, chat_model_id=None, allowlist=()):
        spec = _Spec("sqlite", {"path": "C:/data.sqlite"}, tuple(allowlist))
        return {
            "source": "source",
            "kind": "sqlite",
            "configuration_version": 2,
            "source_spec": source_configuration(spec, {"allowlist": list(allowlist), "chat_model_id": chat_model_id}),
            "embedding": ["embedding", "model", 3],
            "schema": 1,
            "public_revision": 0,
            "public_descriptions": {},
        }

    def test_live_chat_binding_is_not_build_identity(self):
        first = self._identity(chat_model_id="model-a")
        second = self._identity(chat_model_id="model-b")
        self.assertEqual(first, second)
        checkpoint = _Checkpoint(first)
        require_matching_configuration(checkpoint, second)
        self.assertEqual(checkpoint.saved, second)

    def test_other_source_options_still_block_resume(self):
        original = self._identity(chat_model_id="model-a", allowlist=["table_a"])
        changed = self._identity(chat_model_id="model-b", allowlist=["table_b"])
        with self.assertRaisesRegex(ValueError, "旧进度"):
            require_matching_configuration(_Checkpoint(original), changed)

    def test_pre_rc3_checkpoint_with_chat_binding_migrates(self):
        identity = self._identity(chat_model_id="model-a")
        old = self._identity(chat_model_id="model-a")
        old["source_spec"]["options"]["chat_model_id"] = "model-a"
        require_matching_configuration(_Checkpoint(old), identity)


if __name__ == "__main__":
    unittest.main()
