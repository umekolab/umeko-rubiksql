"""Exercise persisted bridge keys without starting any model services."""
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import unittest
from unittest.mock import patch

from cryptography.fernet import Fernet

APPS = Path(__file__).resolve().parents[1] / "apps"
sys.path[:0] = [str(APPS / "umeko-bridge"), str(APPS / "engine" / "src")]

from rubik import Bridge
from rubik_engine.storage.crypto import Secrets


class BridgeKeyMigration(unittest.TestCase):
    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, RUBIK_HOME=home))
        self.path = Path(home) / "bridge.json"

    def initialize(self):
        bridge = Bridge()
        try:
            return bridge.state["secret"]
        finally:
            bridge.close()

    def persisted_key(self):
        return json.loads(self.path.read_text(encoding="utf-8"))["secret"]

    def assert_accepted(self, key):
        self.assertEqual(len(key), 44)
        fernet = Fernet(key.encode("ascii"))
        self.assertEqual(fernet.decrypt(fernet.encrypt(b"sample")), b"sample")
        Secrets(key)

    def legacy_state(self):
        key = secrets.token_urlsafe(32)
        self.assertEqual(len(key), 43)
        state = {"secret": key, "files": {}, "runs": {}, "ports": {}}
        self.path.write_text(json.dumps(state), encoding="utf-8")
        return key

    def test_legacy_key_padded_and_saved(self):
        original = self.legacy_state()
        self.assertEqual(self.initialize(), original + "=")
        saved = self.persisted_key()
        self.assertEqual(saved, original + "=")
        self.assert_accepted(saved)

    def test_second_initialization_preserves_key(self):
        self.legacy_state()
        first = self.initialize()
        self.assertEqual(self.initialize(), first)
        self.assertEqual(self.persisted_key(), first)

    def test_empty_home_generates_fernet_key(self):
        keys = []
        generate = Fernet.generate_key

        def record_generated_key():
            key = generate()
            keys.append(key.decode("ascii"))
            return key

        with patch.object(Fernet, "generate_key", side_effect=record_generated_key):
            current = self.initialize()
        self.assertEqual(keys, [current])
        self.assertEqual(self.persisted_key(), current)
        self.assert_accepted(current)
