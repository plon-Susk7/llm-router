"""SQLite log of every routing decision and its outcome. The benchmark and the stats endpoint read it."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    session_id TEXT,
    purpose TEXT NOT NULL,
    strategy TEXT,
    difficulty REAL,
    chosen_model TEXT,
    served_model TEXT,
    attempts TEXT,
    failovers INTEGER NOT NULL DEFAULT 0,
    seams INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    wasted_prompt_tokens INTEGER NOT NULL DEFAULT 0,
    full_history_tokens INTEGER NOT NULL DEFAULT 0,
    compressed INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0,
    ttft_ms REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    error TEXT
);
"""


@dataclass
class RequestRecord:
    purpose: str
    status: str  # ok | error | cancelled
    session_id: Optional[str] = None
    strategy: Optional[str] = None
    difficulty: Optional[float] = None
    chosen_model: Optional[str] = None
    served_model: Optional[str] = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    failovers: int = 0
    seams: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wasted_prompt_tokens: int = 0
    full_history_tokens: int = 0
    compressed: bool = False
    cost_usd: float = 0.0  # list-price cost, see Config.prices_verified
    latency_ms: float = 0.0
    ttft_ms: float = 0.0
    error: Optional[str] = None
    ts: float = field(default_factory=time.time)


class DecisionLog:
    def __init__(self, path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def record(self, rec: RequestRecord) -> None:
        data = asdict(rec)
        data["attempts"] = json.dumps(data["attempts"])
        data["compressed"] = int(data["compressed"])
        cols = ", ".join(data)
        marks = ", ".join("?" for _ in data)
        with self._lock:
            self._conn.execute(f"INSERT INTO requests ({cols}) VALUES ({marks})", list(data.values()))
            self._conn.commit()

    def rows(self, limit: int = 100, purpose: Optional[str] = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM requests"
        params: list[Any] = []
        if purpose:
            query += " WHERE purpose=?"
            params.append(purpose)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["attempts"] = json.loads(d["attempts"] or "[]")
            out.append(d)
        return out

    def summary(self) -> dict[str, Any]:
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
            agg = self._conn.execute(
                "SELECT SUM(status='ok'), SUM(status!='ok'), SUM(failovers), SUM(seams), SUM(cost_usd), "
                "AVG(latency_ms), SUM(prompt_tokens), SUM(completion_tokens), SUM(full_history_tokens) "
                "FROM requests WHERE purpose='chat'"
            ).fetchone()
            by_model = self._conn.execute(
                "SELECT served_model, COUNT(*) AS n, SUM(cost_usd) AS cost FROM requests "
                "WHERE purpose='chat' AND status='ok' GROUP BY served_model ORDER BY n DESC"
            ).fetchall()
        return {
            "requests_logged": total,
            "chat_ok": agg[0] or 0,
            "chat_failed": agg[1] or 0,
            "failovers": agg[2] or 0,
            "seams": agg[3] or 0,
            "list_price_cost_usd": round(agg[4] or 0.0, 6),
            "avg_latency_ms": round(agg[5] or 0.0, 1),
            "prompt_tokens": agg[6] or 0,
            "completion_tokens": agg[7] or 0,
            "full_history_tokens": agg[8] or 0,
            "by_model": [{"model": r["served_model"], "requests": r["n"], "cost_usd": round(r["cost"] or 0.0, 6)} for r in by_model],
        }
