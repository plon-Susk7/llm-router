"""Failover: circuit breakers and an executor that walks an ordered list of candidate models.

Rules the executor follows:
  * A failure before any output reaches the client is retried on the next candidate silently.
  * A failure after output has started either hands the half-finished answer to the next model to
    continue (`midstream: continue`) or ends the stream with the error (`midstream: error`).
  * A malformed request (HTTP 400-class) is never retried elsewhere: it would fail everywhere.
  * Only model calls are retried. Tool execution is out of scope in version 1 (text only), so a
    retry can never run a side effect twice.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Optional

from .config import Config, ModelSpec
from .errors import AllProvidersFailed, ErrorKind, NoCandidatesError, ProviderError
from .providers.base import Provider
from .tokens import estimate_messages_tokens, estimate_tokens
from .types import AttemptRecord, Completion, Message, StreamEvent, Usage

CONTINUE_PROMPT = (
    "Continue your previous answer from exactly where it stopped. "
    "Do not repeat or restate anything already written."
)

BuildFn = Callable[[ModelSpec], list[Message]]


class CircuitBreaker:
    """closed -> open after N consecutive failures -> half-open after a cooldown (one probe)."""

    def __init__(self, threshold: int, cooldown_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._failures = 0
        self._opened_at: Optional[float] = None
        self._probing = False

    @property
    def state(self) -> str:
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self.cooldown_s:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        state = self.state
        if state == "closed":
            return True
        if state == "half_open" and not self._probing:
            self._probing = True  # exactly one request gets through to test recovery
            return True
        return False

    def release(self) -> None:
        """Give back a half-open probe slot when the probe ended without a verdict (cancelled)."""
        self._probing = False

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._probing = False

    def record_failure(self) -> None:
        self._probing = False
        self._failures += 1
        if self._failures >= self.threshold or self._opened_at is not None:
            self._opened_at = self._clock()


class BreakerBoard:
    """Outages and quota exhaustion fail differently, so they trip different breakers.

    Server, connection, timeout and auth errors are provider-wide, so they trip the provider's
    breaker. A rate limit usually applies to one model's quota, so it trips only that model's.
    """

    def __init__(self, threshold: int, cooldown_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._threshold, self._cooldown, self._clock = threshold, cooldown_s, clock
        self._providers: dict[str, CircuitBreaker] = {}
        self._models: dict[str, CircuitBreaker] = {}

    def _get(self, table: dict[str, CircuitBreaker], key: str) -> CircuitBreaker:
        if key not in table:
            table[key] = CircuitBreaker(self._threshold, self._cooldown, self._clock)
        return table[key]

    def allow(self, spec: ModelSpec) -> bool:
        provider = self._get(self._providers, spec.provider)
        model = self._get(self._models, spec.id)
        if provider.state == "open" or model.state == "open":
            return False
        return provider.allow() and model.allow()

    def release(self, spec: ModelSpec) -> None:
        self._get(self._providers, spec.provider).release()
        self._get(self._models, spec.id).release()

    def record_success(self, spec: ModelSpec) -> None:
        self._get(self._providers, spec.provider).record_success()
        self._get(self._models, spec.id).record_success()

    def record_failure(self, spec: ModelSpec, kind: ErrorKind) -> None:
        if kind == ErrorKind.RATE_LIMIT:
            self._get(self._models, spec.id).record_failure()
            self._get(self._providers, spec.provider).record_success()  # the provider itself is up
        elif kind != ErrorKind.BAD_REQUEST:
            self._get(self._providers, spec.provider).record_failure()
            self._get(self._models, spec.id).record_failure()

    def states(self) -> dict[str, str]:
        out = {f"provider:{k}": b.state for k, b in self._providers.items()}
        out.update({f"model:{k}": b.state for k, b in self._models.items()})
        return out


@dataclass
class ExecResult:
    completion: Completion
    model: ModelSpec
    attempts: list[AttemptRecord]
    wasted_prompt_tokens: int = 0


class FailoverExecutor:
    def __init__(
        self,
        providers: dict[str, Provider],
        config: Config,
        breakers: Optional[BreakerBoard] = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.providers = providers
        self.config = config
        fo = config.failover
        self.breakers = breakers or BreakerBoard(fo.failure_threshold, fo.cooldown_s)
        self._clock = clock

    # ----- helpers -----

    def _usable(self, candidates: list[ModelSpec]) -> list[ModelSpec]:
        usable = [m for m in candidates if m.provider in self.providers]
        if not usable:
            raise NoCandidatesError("no candidate model has an available provider")
        return usable

    def _ordered(self, candidates: list[ModelSpec]):
        """Healthy candidates in order, then open-circuit ones as a last resort.

        An open circuit means "probably down", so it is deprioritised, not forbidden: trying a
        provider that may have recovered beats failing a request while attempts remain. The
        breaker is consulted lazily, so a candidate we never reach never uses up a probe slot.
        """
        skipped: list[ModelSpec] = []
        for spec in candidates:
            if self.breakers.allow(spec):
                yield spec
            else:
                skipped.append(spec)
        yield from skipped

    # ----- non-streaming -----

    async def complete(
        self,
        candidates: list[ModelSpec],
        build: BuildFn,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ExecResult:
        usable = self._usable(candidates)
        attempts: list[AttemptRecord] = []
        limit = self.config.failover.max_attempts
        for spec in self._ordered(usable):
            if len(attempts) >= limit:
                break
            messages = build(spec)
            t0 = self._clock()
            try:
                completion = await self.providers[spec.provider].complete(
                    spec.name, messages, max_tokens=max_tokens, temperature=temperature
                )
            except ProviderError as exc:
                self.breakers.record_failure(spec, exc.kind)
                attempts.append(
                    AttemptRecord(spec.id, False, exc.kind.value, exc.message, False, (self._clock() - t0) * 1000)
                )
                if not exc.failoverable:
                    raise
                continue
            except BaseException:
                self.breakers.release(spec)  # cancelled: no verdict, so do not strand a probe slot
                raise
            self.breakers.record_success(spec)
            attempts.append(AttemptRecord(spec.id, True, latency_ms=(self._clock() - t0) * 1000))
            completion.model_id = spec.id
            if completion.usage.total_tokens == 0:
                completion.usage = Usage(estimate_messages_tokens(messages), estimate_tokens(completion.text))
            return ExecResult(completion, spec, attempts)
        raise AllProvidersFailed(_summarize(attempts), attempts)

    # ----- streaming -----

    def stream(
        self,
        candidates: list[ModelSpec],
        build: BuildFn,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> "StreamRun":
        return StreamRun(self, self._usable(candidates), build, max_tokens, temperature)


@dataclass
class StreamRun:
    """One streamed request. Iterate `events()`; afterwards the attributes describe what happened."""

    executor: FailoverExecutor
    candidates: list[ModelSpec]
    build: BuildFn
    max_tokens: Optional[int]
    temperature: Optional[float]
    attempts: list[AttemptRecord] = field(default_factory=list)
    text: str = ""
    usage: Usage = field(default_factory=Usage)
    model: Optional[ModelSpec] = None
    finish_reason: str = "stop"
    seams: int = 0
    ttft_ms: float = 0.0
    wasted_prompt_tokens: int = 0

    async def events(self) -> AsyncIterator[StreamEvent]:
        ex = self.executor
        limit = ex.config.failover.max_attempts
        midstream_policy = ex.config.failover.midstream
        started = ex._clock()
        for spec in ex._ordered(self.candidates):
            if len(self.attempts) >= limit:
                break
            messages = self.build(spec)
            resuming = bool(self.text)
            if resuming:
                messages = messages + [Message("assistant", self.text), Message("user", CONTINUE_PROMPT)]
            t0 = ex._clock()
            got_here = ""
            usage: Optional[Usage] = None
            finish: Optional[str] = None
            try:
                async for event in ex.providers[spec.provider].stream(
                    spec.name, messages, max_tokens=self.max_tokens, temperature=self.temperature
                ):
                    if event.delta:
                        if not self.text:
                            self.ttft_ms = (ex._clock() - started) * 1000
                        got_here += event.delta
                        self.text += event.delta
                    if event.usage:
                        usage = event.usage
                    if event.finish_reason:
                        finish = event.finish_reason
                    yield event
            except ProviderError as exc:
                ex.breakers.record_failure(spec, exc.kind)
                delivered = bool(self.text)
                self.attempts.append(
                    AttemptRecord(spec.id, False, exc.kind.value, exc.message, delivered, (ex._clock() - t0) * 1000)
                )
                if delivered:
                    self.wasted_prompt_tokens += estimate_messages_tokens(messages)
                if not exc.failoverable or (delivered and midstream_policy == "error"):
                    raise
                if delivered:
                    self.seams += 1
                continue
            except BaseException:
                ex.breakers.release(spec)  # client went away or the task was cancelled: no verdict
                raise
            ex.breakers.record_success(spec)
            self.attempts.append(AttemptRecord(spec.id, True, latency_ms=(ex._clock() - t0) * 1000))
            self.model = spec
            self.finish_reason = finish or "stop"
            self.usage = usage if usage and usage.total_tokens else Usage(
                estimate_messages_tokens(messages), estimate_tokens(got_here)
            )
            if resuming:
                self.seams = max(self.seams, 1)
            return
        raise AllProvidersFailed(_summarize(self.attempts), self.attempts)


def _summarize(attempts: list[AttemptRecord]) -> str:
    if not attempts:
        return "no candidate model could be tried (all circuits are open)"
    return "all candidates failed: " + "; ".join(
        f"{a.model_id} ({a.error_kind}: {a.detail})" for a in attempts if not a.ok
    )
