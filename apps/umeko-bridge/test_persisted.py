from contextlib import closing
from pathlib import Path
import secrets
import sqlite3
import tempfile
import unittest

from cryptography.fernet import Fernet
from persisted import persisted_embedding


class ColdRestart(unittest.TestCase):
    def test_only_exact_active_endpoint_skips_wake(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()
            secret = Fernet.generate_key()
            token = secrets.token_hex()
            args = (root, secret.decode(), "bge", "http://127.0.0.1:32123/embed/v1", token)
            self.assertIsNone(persisted_embedding(*args))
            with closing(sqlite3.connect(root / "data/engine.db")) as db:
                db.execute("CREATE TABLE embedding_models(api_key_enc, dimension, is_active, model, base_url)")
                db.execute("INSERT INTO embedding_models VALUES (?,768,1,?,?)",
                           (Fernet(secret).encrypt(token.encode()).decode(), *args[2:4]))
                db.commit()
                self.assertEqual(persisted_embedding(*args), 768)
                self.assertIsNone(persisted_embedding(*args[:4], "local"))
                self.assertIsNone(persisted_embedding(*args[:3], args[3] + "/other", token))
                db.execute("UPDATE embedding_models SET is_active=0")
                db.commit()
                self.assertIsNone(persisted_embedding(*args))
