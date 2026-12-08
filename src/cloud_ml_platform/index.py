"""Incremental SQLite storage for real caller-provided embeddings."""
import json
import sqlite3
from pathlib import Path

from .vectors import normalize, cosine_similarity


class SQLiteIndex:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, text TEXT NOT NULL, vector TEXT NOT NULL, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")

    def _connect(self):
        return sqlite3.connect(self.path)

    def upsert(self, record_id: str, text: str, vector: list[float]) -> bool:
        if not record_id.strip() or not isinstance(text, str):
            raise ValueError("record_id and text are required")
        packed = json.dumps(normalize(vector).tolist(), separators=(",", ":"))
        with self._connect() as db:
            old = db.execute("SELECT text, vector FROM records WHERE id=?", (record_id,)).fetchone()
            if old == (text, packed):
                return False
            db.execute("INSERT INTO records(id,text,vector,updated_at) VALUES(?,?,?,CURRENT_TIMESTAMP) ON CONFLICT(id) DO UPDATE SET text=excluded.text, vector=excluded.vector, updated_at=CURRENT_TIMESTAMP", (record_id, text, packed))
        return True

    def search(self, vector: list[float], limit: int = 10) -> list[tuple[str, str, float]]:
        if limit < 1:
            raise ValueError("limit must be positive")
        query = normalize(vector)
        with self._connect() as db:
            rows = db.execute("SELECT id,text,vector FROM records").fetchall()
        scored = [(rid, text, cosine_similarity(query, json.loads(vec))) for rid, text, vec in rows]
        return sorted(scored, key=lambda row: (-row[2], row[0]))[:limit]
