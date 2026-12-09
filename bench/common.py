"""Shared benchmark plumbing: response cache, request budget, and an evaluation loop."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

from llmrouter.config import Config
from llmrouter.errors import AllProvidersFailed, NoCandidatesError, ProviderError
from llmrouter.gateway import Gateway
from llmrouter.providers.base import Provider
from llmrouter.routing import Router
from llmrouter.types import ChatRequest, Completion, Message, Usage

from .tasks import Task


class BudgetExceeded(Exception):
    """The configured cap on live (non-cached) requests was reached."""


class Budget:
    def __init__(self, max_requests: Optional[int]) -> None:
        self.max_requests = max_requests
        self.used = 0

    def spend(self) -> None:
        if self.max_requests is not None and self.used >= self.max_requests:
            raise BudgetExceeded(f"reached the live request cap of {self.max_requests}")
        self.used += 1


class ResponseCache:
    """SQLite cache keyed by (model, messages, parameters), so reruns cost no free-tier quota."""

    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, text TEXT, prompt_tokens INT, "
            "completion_tokens INT, finish_reason TEXT)"
        )
        self._conn.commit()

    @staticmethod
    def key(provider: str, model: str, messages: list[Message], max_tokens, temperature) -> str:
        blob = json.dumps([provider, model, [(m.role, m.content) for m in messages], max_tokens, temperature])
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, key: str) -> Optional[Completion]:
        row = self._conn.execute(
            "SELECT text, prompt_tokens, completion_tokens, finish_reason FROM responses WHERE key=?", (key,)
        ).fetchone()
        if not row:
            return None
        return Completion(text=row[0], model_id="", provider="", usage=Usage(row[1], row[2]), finish_reason=row[3])

    def put(self, key: str, c: Completion) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?, ?)",
            (key, c.text, c.usage.prompt_tokens, c.usage.completion_tokens, c.finish_reason),
        )
        self._conn.commit()


class CachingProvider(Provider):
    """Wraps a real provider: serves repeats from the cache, paces and caps live calls."""

    def __init__(self, inner: Provider, cache: ResponseCache, budget: Budget, min_interval_s: float = 0.0) -> None:
        super().__init__(inner.cfg)
        self.inner, self.cache, self.budget, self.min_interval_s = inner, cache, budget, min_interval_s
        self._last = 0.0
        self.live_calls = 0
        self.cache_hits = 0

    async def complete(self, model_name, messages, *, max_tokens=None, temperature=None):
        key = self.cache.key(self.name, model_name, messages, max_tokens, temperature)
        hit = self.cache.get(key)
        if hit is not None:
            self.cache_hits += 1
            hit.model_id, hit.provider = model_name, self.name
            return hit
        self.budget.spend()
        wait = self.min_interval_s - (time.monotonic() - self._last)
        if wait > 0:
            await asyncio.sleep(wait)
        self._last = time.monotonic()
        self.live_calls += 1
        result = await self.inner.complete(model_name, messages, max_tokens=max_tokens, temperature=temperature)
        self.cache.put(key, result)
        return result

    def stream(self, model_name, messages, *, max_tokens=None, temperature=None):
        return self.inner.stream(model_name, messages, max_tokens=max_tokens, temperature=temperature)

    async def aclose(self) -> None:
        await self.inner.aclose()


def with_strategy(cfg: Config, strategy: str, bias: float = 0.0, learned_weights: Optional[str] = None) -> Config:
    router = replace(cfg.router, strategy=strategy, bias=bias, sticky=False, learned_weights=learned_weights)
    memory = replace(cfg.memory, db_path=":memory:")
    return replace(cfg, router=router, memory=memory, log_db=":memory:")


async def evaluate(
    cfg: Config,
    providers: dict[str, Provider],
    tasks: list[Task],
    *,
    strategy: str,
    bias: float = 0.0,
    difficulty_fn: Optional[Callable[[str, int], float]] = None,
    sim: bool = False,
    model: Optional[str] = None,
    max_tokens: int = 256,
    label: Optional[str] = None,
) -> list[dict]:
    """Run every task once under one routing strategy and grade the answers."""
    cfg2 = with_strategy(cfg, strategy, bias)
    gw = Gateway(cfg2, providers, router=Router(cfg2, difficulty_fn) if difficulty_fn else None)
    rows: list[dict] = []
    for t in tasks:
        req = ChatRequest([Message("user", t.prompt_text(sim))], model=model or "auto", max_tokens=max_tokens)
        try:
            res = await gw.chat(req)
        except (AllProvidersFailed, ProviderError, NoCandidatesError) as exc:
            # An upstream failure says nothing about the model's ability, so it is recorded as an
            # error and left out of accuracy rather than being counted as a wrong answer.
            rows.append({"strategy": label or strategy, "task": t.id, "level": t.level, "kind": t.kind,
                         "model": "error", "correct": False, "error": str(exc)[:160], "cost_usd": 0.0,
                         "prompt_tokens": 0, "completion_tokens": 0, "difficulty": 0.0, "failovers": 0})
            continue
        rows.append({
            "strategy": label or strategy,
            "task": t.id,
            "level": t.level,
            "kind": t.kind,
            "model": res.completion.model_id,
            "correct": bool(t.check(res.completion.text)),
            "error": None,
            "cost_usd": res.cost_usd,
            "prompt_tokens": res.completion.usage.prompt_tokens,
            "completion_tokens": res.completion.usage.completion_tokens,
            "difficulty": res.decision.difficulty,
            "failovers": res.failovers,
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    """Accuracy and cost over tasks that got an answer; tasks that hit an upstream error are counted apart."""
    valid = [r for r in rows if not r.get("error")]
    n = len(valid)
    correct = sum(r["correct"] for r in valid)
    by_model: dict[str, int] = {}
    for r in valid:
        by_model[r["model"]] = by_model.get(r["model"], 0) + 1
    return {
        "n": n,
        "errors": len(rows) - n,
        "correct": correct,
        "accuracy": correct / n if n else 0.0,
        "cost_per_1k": 1000 * sum(r["cost_usd"] for r in valid) / n if n else 0.0,
        "by_model": by_model,
    }
