from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return str(uuid.uuid4())


def valid_id(value: str) -> str:
    try:
        return str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid record identifier.") from exc


class Store:
    """Small durable store. Each operation owns its SQLite connection."""

    tables = frozenset({"media", "voices", "jobs", "results", "datasets", "training", "projects"})

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            for name in self.tables:
                db.execute(f"CREATE TABLE IF NOT EXISTS {name} (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, body TEXT NOT NULL)")

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=15)
        try:
            with db:
                db.execute("PRAGMA busy_timeout=15000")
                yield db
        finally:
            db.close()

    def _table(self, table: str) -> str:
        if table not in self.tables:
            raise ValueError("Unknown record type.")
        return table

    def put(self, table: str, body: dict[str, Any]) -> dict[str, Any]:
        table = self._table(table)
        body = dict(body)
        body.setdefault("id", new_id())
        body["id"] = valid_id(body["id"])
        body.setdefault("created_at", utcnow())
        with self.connection() as db:
            db.execute(f"INSERT OR REPLACE INTO {table} VALUES (?, ?, ?)",
                       (body["id"], body["created_at"], json.dumps(body, ensure_ascii=False, allow_nan=False)))
        return body

    def get(self, table: str, identifier: str) -> dict[str, Any]:
        table = self._table(table)
        identifier = valid_id(identifier)
        with self.connection() as db:
            row = db.execute(f"SELECT body FROM {table} WHERE id=?", (identifier,)).fetchone()
        if not row:
            raise KeyError("Record not found.")
        return json.loads(row[0])

    def update(self, table: str, identifier: str, **changes: Any) -> dict[str, Any]:
        table = self._table(table)
        identifier = valid_id(identifier)
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(f"SELECT body FROM {table} WHERE id=?", (identifier,)).fetchone()
            if not row:
                raise KeyError("Record not found.")
            body = json.loads(row[0])
            changes.pop("id", None)
            changes.pop("created_at", None)
            body.update(changes)
            db.execute(f"UPDATE {table} SET body=? WHERE id=?",
                       (json.dumps(body, ensure_ascii=False, allow_nan=False), identifier))
        return body

    def list(self, table: str, limit: int = 200) -> list[dict[str, Any]]:
        table = self._table(table)
        with self.connection() as db:
            rows = db.execute(f"SELECT body FROM {table} ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def delete(self, table: str, identifier: str) -> None:
        table = self._table(table)
        with self.connection() as db:
            db.execute(f"DELETE FROM {table} WHERE id=?", (valid_id(identifier),))
