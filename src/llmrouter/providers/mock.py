"""A deterministic, fault-injecting mock provider.

It exists for two reasons. Tests need a provider that fails on demand, and the benchmark needs
repeatable runs that do not spend free-tier quota. Results produced with it are SIMULATED and
must never be presented as measurements of real models.

Modes (set with `options.mode` on the provider):
  echo    replies with a fixed string, for plumbing tests.
  recall  answers "What is my X?" from "My X is Y." statements found anywhere in the prompt, so a
          context builder that drops a fact makes the mock answer "I don't know".
  skill   simulates a model of a given skill on tasks carrying a marker
          `<<sim:difficulty=0.6;answer=42>>`: it answers correctly with a probability that falls as
          difficulty rises above the model's skill. Skill is set per model name under `options.skill`.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import random
import re
from collections.abc import AsyncIterator
from typing import Optional

from ..config import ProviderConfig
from ..errors import ErrorKind, ProviderError
from ..tokens import estimate_messages_tokens, estimate_tokens
from ..types import Completion, Message, StreamEvent, Usage
from .base import Provider

_FACT = re.compile(r"\b[Mm]y ([a-z][a-z ]{0,30}?) is ([^.\n?!]+)")
_QUESTION = re.compile(r"[Ww]hat(?:'s| is) my ([a-z][a-z ]{0,30}?)\s*\?")
_SIM = re.compile(r"<<sim:difficulty=([0-9.]+);answer=([^>]*)>>")


class MockProvider(Provider):
    def __init__(self, cfg: ProviderConfig, client=None) -> None:
        super().__init__(cfg, client)
        opts = cfg.options
        self.mode: str = opts.get("mode", "echo")
        self.fail_rate: float = float(opts.get("fail_rate", 0.0))
        self.fail_kinds: list[str] = list(opts.get("fail_kinds", ["rate_limit", "server"]))
        self.midstream_cut_rate: float = float(opts.get("midstream_cut_rate", 0.0))
        self.latency_s: float = float(opts.get("latency_ms", 0.0)) / 1000.0
        self.skills: dict[str, float] = {k: float(v) for k, v in (opts.get("skill") or {}).items()}
        self.seed: int = int(opts.get("seed", 0))
        self._rng = random.Random(self.seed)
        self.calls = 0
        self.down = False
        self._fail_next: list[ErrorKind] = []
        self._cut_next: list[int] = []
        self.seen_prompts: list[list[Message]] = []

    # ----- controls used by tests and the failover benchmark -----

    def fail_next(self, n: int = 1, kind: ErrorKind = ErrorKind.SERVER) -> None:
        self._fail_next.extend([kind] * n)

    def cut_next_stream(self, after_chunks: int = 2) -> None:
        self._cut_next.append(after_chunks)

    # ----- behaviour -----

    def _maybe_fail(self) -> None:
        if self.down:
            raise ProviderError(ErrorKind.SERVER, "mock provider is down", provider=self.name, status=503)
        if self._fail_next:
            kind = self._fail_next.pop(0)
            raise ProviderError(kind, f"injected {kind.value}", provider=self.name, status=_status(kind))
        if self.fail_rate and self._rng.random() < self.fail_rate:
            kind = ErrorKind(self._rng.choice(self.fail_kinds))
            raise ProviderError(kind, f"injected {kind.value}", provider=self.name, status=_status(kind))

    def _reply(self, model_name: str, messages: list[Message]) -> str:
        if self.mode == "recall":
            return self._recall(messages)
        if self.mode == "skill":
            return self._skill(model_name, messages)
        return "mock reply"

    @staticmethod
    def _recall(messages: list[Message]) -> str:
        facts: dict[str, str] = {}
        for m in messages:
            if m.role == "assistant":
                continue
            for key, value in _FACT.findall(m.content):
                facts[key.strip().lower()] = value.strip()
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        q = _QUESTION.search(last_user)
        if not q:
            return "Noted."
        key = q.group(1).strip().lower()
        return f"Your {key} is {facts[key]}." if key in facts else "I don't know."

    def _skill(self, model_name: str, messages: list[Message]) -> str:
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        marker = _SIM.search(last_user)
        if not marker:
            return "mock reply"
        difficulty, answer = float(marker.group(1)), marker.group(2)
        skill = self.skills.get(model_name, 0.5)
        p_correct = 1.0 / (1.0 + math.exp(-8.0 * (skill - difficulty)))
        digest = hashlib.sha256(f"{self.seed}|{model_name}|{last_user}".encode()).digest()
        u = int.from_bytes(digest[:8], "big") / 2**64
        return answer if u < p_correct else "no idea"

    async def _delay(self) -> None:
        if self.latency_s:
            await asyncio.sleep(self.latency_s)

    async def complete(
        self,
        model_name: str,
        messages: list[Message],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Completion:
        self.calls += 1
        self.seen_prompts.append(list(messages))
        await self._delay()
        self._maybe_fail()
        text = self._reply(model_name, messages)
        return Completion(
            text=text,
            model_id=model_name,
            provider=self.name,
            usage=Usage(estimate_messages_tokens(messages), estimate_tokens(text)),
            latency_ms=self.latency_s * 1000,
            ttft_ms=self.latency_s * 1000,
        )

    async def stream(
        self,
        model_name: str,
        messages: list[Message],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        self.seen_prompts.append(list(messages))
        await self._delay()
        self._maybe_fail()
        text = self._reply(model_name, messages)
        pieces = re.findall(r"\S+\s*", text) or [""]
        cut_after: Optional[int] = None
        if self._cut_next:
            cut_after = self._cut_next.pop(0)
        elif self.midstream_cut_rate and len(pieces) > 1 and self._rng.random() < self.midstream_cut_rate:
            cut_after = self._rng.randint(1, len(pieces) - 1)
        for i, piece in enumerate(pieces):
            if cut_after is not None and i >= cut_after:
                raise ProviderError(ErrorKind.CONNECTION, "injected mid-stream cut", provider=self.name)
            yield StreamEvent(delta=piece)
        yield StreamEvent(
            finish_reason="stop",
            usage=Usage(estimate_messages_tokens(messages), estimate_tokens(text)),
        )


def _status(kind: ErrorKind) -> int:
    return {ErrorKind.RATE_LIMIT: 429, ErrorKind.SERVER: 503, ErrorKind.AUTH: 401}.get(kind, 500)
