from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .schemas import MemoryHit, MemoryItem, utc_now


def _tokens(text: str) -> list[str]:
    """Small dependency-free tokenizer for English and Chinese preference text."""

    text = text.lower()
    terms = re.findall(r"[a-z0-9_:-]+", text)
    aliases = {
        "赛博朋克": "cyberpunk",
        "极简": "minimalist",
        "复古": "vintage",
        "写实": "realistic",
        "卡通": "cartoon",
        "紫色": "purple",
        "蓝色": "blue",
        "红色": "red",
        "绿色": "green",
        "黑色": "black",
        "白色": "white",
    }
    terms.extend(value for key, value in aliases.items() if key in text)
    for segment in re.findall(r"[\u4e00-\u9fff]+", text):
        terms.append(segment)
        terms.extend(segment[i:i + 2] for i in range(max(0, len(segment) - 1)))
    return list(dict.fromkeys(term for term in terms if term))


class SQLiteMemoryStore:
    """Structured long-term memory with lightweight lexical retrieval."""

    def __init__(self, db_path: str | Path = ":memory:"):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_schema()

    def _create_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'preference',
                importance REAL NOT NULL DEFAULT 1.0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                expires_at TEXT,
                UNIQUE(user_id, key)
            )
            """
        )
        self.conn.commit()

    def upsert(
        self,
        user_id: str,
        key: str,
        value: str,
        *,
        category: str = "preference",
        importance: float = 1.0,
        expires_at: str | None = None,
    ) -> MemoryItem:
        now = utc_now()
        self.conn.execute(
            """
            INSERT INTO memories
                (user_id, key, value, category, importance, created_at, updated_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, key) DO UPDATE SET
                value=excluded.value,
                category=excluded.category,
                importance=excluded.importance,
                updated_at=excluded.updated_at,
                expires_at=excluded.expires_at
            """,
            (user_id, key, str(value), category, float(importance), now, now, expires_at),
        )
        self.conn.commit()
        return self.get(user_id, key)  # type: ignore[return-value]

    def get(self, user_id: str, key: str) -> MemoryItem | None:
        row = self.conn.execute(
            "SELECT * FROM memories WHERE user_id = ? AND key = ?",
            (user_id, key),
        ).fetchone()
        return self._row_to_item(row) if row else None

    def list_user(self, user_id: str) -> list[MemoryItem]:
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE user_id = ? ORDER BY importance DESC, updated_at DESC",
            (user_id,),
        ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def search(self, user_id: str, query: str, top_k: int = 3) -> list[MemoryHit]:
        query_terms = _tokens(query)
        now = datetime.now(timezone.utc)
        hits: list[MemoryHit] = []
        for item in self.list_user(user_id):
            if item.expires_at:
                try:
                    if datetime.fromisoformat(item.expires_at) <= now:
                        continue
                except ValueError:
                    pass
            haystack = f"{item.key} {item.value}".lower()
            matched = [term for term in query_terms if term in haystack]
            if item.key.lower() in query.lower():
                matched.append(item.key.lower())
            if not matched:
                continue
            score = len(set(matched)) + 0.1 * item.importance
            hits.append(MemoryHit(item=item, score=score, matched_terms=list(dict.fromkeys(matched))))
        hits.sort(key=lambda hit: (-hit.score, hit.item.updated_at))
        if not hits:
            # For a generic creative request, fall back to the user's most
            # important recent preferences instead of dropping personalization.
            hits = [
                MemoryHit(item=item, score=0.01 * item.importance, matched_terms=[])
                for item in self.list_user(user_id)[:top_k]
            ]
        return hits[:top_k]

    def delete(self, user_id: str, key: str) -> None:
        self.conn.execute("DELETE FROM memories WHERE user_id = ? AND key = ?", (user_id, key))
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            memory_id=row["id"],
            user_id=row["user_id"],
            key=row["key"],
            value=row["value"],
            category=row["category"],
            importance=row["importance"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            expires_at=row["expires_at"],
        )
