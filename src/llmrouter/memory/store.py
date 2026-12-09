"""SQLite-backed, vendor-neutral session store.

Messages are stored in the canonical format, so a session can move between vendors at any point:
nothing here depends on how any one provider represents a conversation.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Optional

from ..tokens import estimate_tokens
from ..types import Message

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created REAL NOT NULL,
    system_text TEXT NOT NULL DEFAULT '',
    last_model TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    session_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    tokens INTEGER NOT NULL,
    PRIMARY KEY (session_id, idx)
);
CREATE TABLE IF NOT EXISTS summaries (
    session_id TEXT PRIMARY KEY,
    upto_idx INTEGER NOT NULL,
    text TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class StoredMessage:
    idx: int
    role: str
    content: str
    tokens: int

    def to_message(self) -> Message:
        return Message(self.role, self.content)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Summary:
    upto_idx: int  # messages with idx < upto_idx are covered by `text`
    text: str


class SessionStore:
    def __init__(self, path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ----- sessions -----

    def ensure_session(self, sid: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO sessions (id, created) VALUES (?, ?)", (sid, time.time())
            )
            self._conn.commit()

    def system_text(self, sid: str) -> str:
        with self._lock:
            row = self._conn.execute("SELECT system_text FROM sessions WHERE id=?", (sid,)).fetchone()
        return row[0] if row else ""

    def set_system_text(self, sid: str, text: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE sessions SET system_text=? WHERE id=?", (text, sid))
            self._conn.commit()

    def last_model(self, sid: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute("SELECT last_model FROM sessions WHERE id=?", (sid,)).fetchone()
        return row[0] if row and row[0] else None

    def set_last_model(self, sid: str, model_id: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE sessions SET last_model=? WHERE id=?", (model_id, sid))
            self._conn.commit()

    def delete_session(self, sid: str) -> None:
        with self._lock:
            for table in ("messages", "summaries"):
                self._conn.execute(f"DELETE FROM {table} WHERE session_id=?", (sid,))
            self._conn.execute("DELETE FROM sessions WHERE id=?", (sid,))
            self._conn.commit()

    # ----- messages -----

    def messages(self, sid: str) -> list[StoredMessage]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT idx, role, content, tokens FROM messages WHERE session_id=? ORDER BY idx", (sid,)
            ).fetchall()
        return [StoredMessage(*r) for r in rows]

    def append(self, sid: str, messages: list[Message]) -> None:
        if not messages:
            return
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(idx), -1) FROM messages WHERE session_id=?", (sid,)
            ).fetchone()
            nxt = row[0] + 1
            self._conn.executemany(
                "INSERT INTO messages (session_id, idx, role, content, tokens) VALUES (?, ?, ?, ?, ?)",
                [
                    (sid, nxt + i, m.role, m.content, estimate_tokens(m.content) + 4)
                    for i, m in enumerate(messages)
                ],
            )
            self._conn.commit()

    def truncate(self, sid: str, keep: int) -> None:
        """Drop messages with idx >= keep and any summary that covered them."""
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE session_id=? AND idx>=?", (sid, keep))
            self._conn.execute(
                "DELETE FROM summaries WHERE session_id=? AND upto_idx>?", (sid, keep)
            )
            self._conn.commit()

    def sync_full(self, sid: str, incoming: list[Message]) -> int:
        """Reconcile the store with a client that resends its whole history.

        Finds the longest common prefix, drops anything after it (the client edited or regenerated
        history) and appends the rest. Returns how many messages were appended.
        """
        stored = self.messages(sid)
        common = 0
        for have, got in zip(stored, incoming):
            if have.role == got.role and have.content == got.content:
                common += 1
            else:
                break
        if common < len(stored):
            self.truncate(sid, common)
        fresh = incoming[common:]
        self.append(sid, fresh)
        return len(fresh)

    # ----- summaries -----

    def summary(self, sid: str) -> Optional[Summary]:
        with self._lock:
            row = self._conn.execute(
                "SELECT upto_idx, text FROM summaries WHERE session_id=?", (sid,)
            ).fetchone()
        return Summary(*row) if row else None

    def set_summary(self, sid: str, upto_idx: int, text: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO summaries (session_id, upto_idx, text) VALUES (?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET upto_idx=excluded.upto_idx, text=excluded.text",
                (sid, upto_idx, text),
            )
            self._conn.commit()
