"""Onboarding drafts are private form snapshots, independent of the source catalog."""

from __future__ import annotations

from sqlite3 import Row
from typing import Any

from ..errors import Conflict, NotFound
from ..sources import kinds
from ..storage import Database, Secrets
from ..storage.db import dumps, loads, now_iso


def _hidden_fields(kind: str) -> set[str]:
    # Keep the source profile's existing presence-only display for the client certificate.
    return {field.key for field in kinds.get(kind).fields if field.secret or field.key == "client_cert_pem"}


class SourceDrafts:
    def __init__(self, db: Database, secrets: Secrets) -> None:
        self.db = db
        self.secrets = secrets

    def _form(self, encrypted: str) -> dict[str, Any]:
        return loads(self.secrets.decrypt(encrypted))

    def _view(self, row: Row) -> dict[str, Any]:
        form = self._form(row["form_encrypted"])
        hidden = _hidden_fields(row["kind"])
        connection = form["connection"]
        return {
            "id": row["id"],
            "kind": row["kind"],
            "connection": {key: value for key, value in connection.items() if key not in hidden},
            "saved": sorted(key for key in hidden if connection.get(key)),
            "extras": form["extras"],
        }

    def _row(self, project_id: str, owner_id: str, draft_id: str) -> Row:
        row = self.db.one("SELECT * FROM source_drafts WHERE project_id = ? AND owner_id = ? AND id = ?",
                          (project_id, owner_id, draft_id))
        if row is None:
            raise NotFound("草稿")
        return row

    def list(self, project_id: str, owner_id: str) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT * FROM source_drafts WHERE project_id = ? AND owner_id = ? ORDER BY updated_at DESC, id",
                             (project_id, owner_id))
        return [{"id": row["id"], "kind": row["kind"], "name": self._form(row["form_encrypted"])["extras"].get("name", "")}
                for row in rows]

    def get(self, project_id: str, owner_id: str, draft_id: str) -> dict[str, Any]:
        return self._view(self._row(project_id, owner_id, draft_id))

    def save(self, project_id: str, owner_id: str, draft_id: str, kind: str,
             connection: dict[str, Any], extras: dict[str, Any]) -> dict[str, Any]:
        definition = kinds.get(kind)
        allowed = {field.key for field in definition.fields} | {dimension.key for dimension in definition.dimensions}
        allowed.update({"allowlist", "upload_id", "krb_keytab_name"})
        connection = {key: value for key, value in connection.items() if key in allowed}
        identity = (project_id, owner_id, draft_id)
        with self.db.tx() as cur:
            if cur.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone() is None:
                raise NotFound("项目")
            current = cur.execute("SELECT kind, form_encrypted FROM source_drafts WHERE project_id = ? AND owner_id = ? AND id = ?", identity).fetchone()
            if current is not None and current["kind"] == kind:
                previous = self._form(current["form_encrypted"])["connection"]
                for key in _hidden_fields(kind):
                    if previous.get(key) and not connection.get(key):
                        connection[key] = previous[key]
            encrypted = self.secrets.encrypt(dumps({"connection": connection, "extras": extras}))
            row = cur.execute(
                """INSERT INTO source_drafts (project_id, owner_id, id, kind, form_encrypted, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(project_id, owner_id, id) DO UPDATE SET
                   kind = excluded.kind, form_encrypted = excluded.form_encrypted, updated_at = excluded.updated_at
                   RETURNING *""", (*identity, kind, encrypted, now_iso()),
            ).fetchone()
        return self._view(row)

    def delete(self, project_id: str, owner_id: str, draft_id: str) -> None:
        self.db.execute("DELETE FROM source_drafts WHERE project_id = ? AND owner_id = ? AND id = ?",
                        (project_id, owner_id, draft_id))

    def restore_credentials(self, project_id: str, owner_id: str, draft_id: str, kind: str,
                            connection: dict[str, Any]) -> dict[str, Any]:
        row = self._row(project_id, owner_id, draft_id)
        if row["kind"] != kind:
            raise Conflict("草稿的数据库类型和页面上的不一致，请刷新页面后再保存。")
        saved = self._form(row["form_encrypted"])["connection"]
        hidden = _hidden_fields(kind)
        return {key: saved[key] if key in hidden and not value and saved.get(key) else value
                for key, value in connection.items()}
