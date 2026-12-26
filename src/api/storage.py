"""Локальное состояние одной установки NTA. Сырые потоки не сохраняются."""

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from pydantic import BaseModel


class SearchEntry(BaseModel):
    created_at: str
    host_id: str
    top_k: int
    nearest: str | None
    score: float | None


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS dataset (
                  id INTEGER PRIMARY KEY CHECK(id=1), active INTEGER NOT NULL, profiles BLOB
                );
                INSERT OR IGNORE INTO dataset(id,active) VALUES(1,0);
                CREATE TABLE IF NOT EXISTS history (
                  id INTEGER PRIMARY KEY, dataset TEXT NOT NULL,
                  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
                  host_id TEXT NOT NULL, top_k INTEGER NOT NULL, nearest TEXT, score REAL
                );
            """)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def custom(self):
        with self.connect() as db:
            row = db.execute("SELECT active,profiles FROM dataset").fetchone()
            return bool(row["active"]), row["profiles"]

    def select(self, active: bool, profiles: bytes | None = None):
        with self.connect() as db:
            db.execute(
                "UPDATE dataset SET active=?, profiles=coalesce(?,profiles) WHERE id=1",
                (active, profiles),
            )

    def record(self, key, result, top_k):
        best = next(iter(result["most_similar_hosts"]), {})
        with self.connect() as db:
            db.execute(
                "INSERT INTO history(dataset,host_id,top_k,nearest,score) VALUES(?,?,?,?,?)",
                (
                    key,
                    result["query_host"],
                    top_k,
                    best.get("host_id"),
                    best.get("similarity_score"),
                ),
            )
            db.execute(
                "DELETE FROM history WHERE id NOT IN (SELECT id FROM history ORDER BY id DESC LIMIT 500)"
            )

    def history(self, key, limit):
        with self.connect() as db:
            return [
                SearchEntry(**row)
                for row in db.execute(
                    "SELECT created_at,host_id,top_k,nearest,score FROM history WHERE dataset=? ORDER BY id DESC LIMIT ?",
                    (key, limit),
                )
            ]

    def clear(self, key):
        with self.connect() as db:
            return db.execute("DELETE FROM history WHERE dataset=?", (key,)).rowcount
