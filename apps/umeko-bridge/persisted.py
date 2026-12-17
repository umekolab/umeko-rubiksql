"""Recognize a previously activated local embedding endpoint without opening HB."""
from contextlib import closing
import hmac
import sqlite3

from cryptography.fernet import Fernet, InvalidToken


def persisted_embedding(root, secret, name, base_url, token):
    database = root / "data" / "engine.db"
    if not database.is_file():
        return None
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute(
                "SELECT api_key_enc, dimension FROM embedding_models "
                "WHERE is_active=1 AND model=? AND base_url=?", (name, base_url)
            ).fetchone()
        if row and row[0] and row[1] > 0:
            stored = Fernet(secret.encode("ascii")).decrypt(row[0].encode("ascii"))
            if hmac.compare_digest(stored, token.encode("ascii")):
                return row[1]
    except (sqlite3.OperationalError, InvalidToken, ValueError):
        # First activation, a schema upgrade or key rotation requires verification.
        return None
    return None
