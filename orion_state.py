"""Local, persistent conversation storage with parameterised SQLite queries."""
from __future__ import annotations
import json
import os
import sqlite3
import time
import uuid
from pathlib import Path
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("ORION_STATE_DB", ROOT / "data" / "conversations.sqlite3"))

class ConversationStore:
    def __init__(self, path=DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, messages TEXT NOT NULL,
                updated REAL NOT NULL)""")

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def new(self):
        ident = uuid.uuid4().hex
        with self._connect() as db:
            db.execute("INSERT INTO chats VALUES (?, ?, ?, ?)", (ident, "New conversation", "[]", time.time()))
        return ident

    def save(self, ident, history):
        clean = [{"role": m["role"], "content": m["content"]} for m in history
                 if m.get("role") in ("assistant", "user") and isinstance(m.get("content"), str)]
        first = next((m["content"] for m in clean if m["role"] == "user"), "New conversation")
        title = " ".join(first.split())[:65] or "New conversation"
        with self._connect() as db:
            db.execute("""UPDATE chats SET messages=?, updated=?,
                title=CASE WHEN title='New conversation' THEN ? ELSE title END WHERE id=?""",
                (json.dumps(clean, ensure_ascii=False), time.time(), title, ident))

    def load(self, ident):
        with self._connect() as db:
            row = db.execute("SELECT messages FROM chats WHERE id=?", (ident,)).fetchone()
        return json.loads(row[0]) if row else []

    def list(self, query=""):
        query = query.strip().casefold()
        with self._connect() as db:
            rows = db.execute("SELECT id,title,messages FROM chats ORDER BY updated DESC").fetchall()
        return [(title, ident) for ident, title, messages in rows if not query or query in (title+" "+messages).casefold()]

    def rename(self, ident, title):
        title = " ".join(title.strip().split())[:80]
        if not title:
            raise ValueError("Enter a title.")
        with self._connect() as db:
            db.execute("UPDATE chats SET title=? WHERE id=?", (title, ident))

    def delete(self, ident):
        with self._connect() as db:
            db.execute("DELETE FROM chats WHERE id=?", (ident,))
