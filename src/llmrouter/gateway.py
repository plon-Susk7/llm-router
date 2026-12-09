"""The gateway ties everything together for one request.

  ingest history -> route -> build context for the chosen model -> call with failover
  -> store the reply -> update the rolling summary -> log the decision

Every request runs inside a session. A request without a session id gets a throw-away one, so it
still benefits from context compression but leaves nothing behind.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Optional

from .config import Config, ModelSpec
from .decisionlog import DecisionLog, RequestRecord
from .errors import AllProvidersFailed, NoCandidatesError, ProviderError
from .failover import FailoverExecutor, StreamRun
from .memory import ContextBuilder, ExtractiveSummarizer, LLMSummarizer, SessionStore, Summarizer
from .memory.builder import BuiltContext
from .providers import Provider, build_providers
from .routing import LearnedDifficulty, Router, RoutingDecision, heuristic_difficulty
from .types import AttemptRecord, ChatRequest, Completion, Message, StreamEvent, Usage


@dataclass
class GatewayResult:
    completion: Completion
    decision: RoutingDecision
    attempts: list[AttemptRecord]
    cost_usd: float
    failovers: int
    context: Optional[BuiltContext]


class Gateway:
    def __init__(
        self,
        config: Config,
        providers: Optional[dict[str, Provider]] = None,
        store: Optional[SessionStore] = None,
        log: Optional[DecisionLog] = None,
        router: Optional[Router] = None,
        summarizer: Optional[Summarizer] = None,
    ) -> None:
        self.config = config
        self.providers = providers if providers is not None else build_providers(config)
        self.store = store or SessionStore(config.memory.db_path)
        self.log = log or DecisionLog(config.log_db)
        self.builder = ContextBuilder(self.store, config.memory)
        self.executor = FailoverExecutor(self.providers, config)
        self.router = router or Router(config, self._make_difficulty())
        if summarizer is not None:
            self.summarizer = summarizer
        elif config.memory.summarizer == "llm":
            self.summarizer = LLMSummarizer(self._internal_complete)
        else:
            self.summarizer = ExtractiveSummarizer()
        self._locks: dict[str, asyncio.Lock] = {}

    def _make_difficulty(self):
        path = self.config.router.learned_weights
        if self.config.router.strategy == "learned" and path:
            model = LearnedDifficulty.load(path)
            return lambda text, n: model.predict(text)
        return heuristic_difficulty

    async def aclose(self) -> None:
        for p in self.providers.values():
            await p.aclose()

    # ----- public API -----

    async def chat(self, req: ChatRequest) -> GatewayResult:
        sid, ephemeral = self._session_for(req)
        async with self._lock_for(sid):
            started = time.perf_counter()
            decision: Optional[RoutingDecision] = None
            contexts: dict[str, BuiltContext] = {}
            try:
                decision = self._prepare(req, sid, contexts)
                result = await self.executor.complete(
                    decision.candidates,
                    lambda spec: self._context_for(sid, spec, contexts),
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                )
                completion = result.completion
                completion.latency_ms = (time.perf_counter() - started) * 1000
                context = contexts.get(result.model.id)
                await self._after_success(sid, ephemeral, completion.text, result.model, context)
                cost = self._cost(result.model, completion.usage, result.wasted_prompt_tokens)
                failovers = sum(1 for a in result.attempts if not a.ok)
                self._log(
                    req, sid, ephemeral, decision, result.model.id, result.attempts, failovers, 0,
                    completion.usage, result.wasted_prompt_tokens, cost, completion.latency_ms,
                    completion.latency_ms, context, "ok", None,
                )
                return GatewayResult(completion, decision, result.attempts, cost, failovers, context)
            except (AllProvidersFailed, ProviderError, NoCandidatesError) as exc:
                attempts = exc.attempts if isinstance(exc, AllProvidersFailed) else []
                self._log(
                    req, sid, ephemeral, decision, None, attempts, len(attempts), 0, Usage(), 0, 0.0,
                    (time.perf_counter() - started) * 1000, 0.0, None, "error", str(exc),
                )
                raise
            finally:
                if ephemeral:
                    self.store.delete_session(sid)

    def chat_stream(self, req: ChatRequest) -> "GatewayStream":
        return GatewayStream(self, req)

    # ----- internals shared with GatewayStream -----

    def _session_for(self, req: ChatRequest) -> tuple[str, bool]:
        if req.session_id:
            return req.session_id, False
        return f"ephemeral:{uuid.uuid4().hex}", True

    def _lock_for(self, sid: str) -> asyncio.Lock:
        return self._locks.setdefault(sid, asyncio.Lock())

    def _prepare(self, req: ChatRequest, sid: str, contexts: dict[str, BuiltContext]) -> RoutingDecision:
        self._ingest(req, sid)
        base = self.builder.build(sid)
        stored = self.store.messages(sid)
        latest = next((m.content for m in reversed(stored) if m.role == "user"), "")
        return self.router.route(
            req,
            latest_text=latest,
            history_messages=len(stored),
            prompt_tokens=base.prompt_tokens,
            last_model=self.store.last_model(sid),
            available_providers=set(self.providers),
        )

    def _ingest(self, req: ChatRequest, sid: str) -> None:
        self.store.ensure_session(sid)
        system = "\n\n".join(m.content for m in req.messages if m.role == "system")
        rest = [m for m in req.messages if m.role != "system"]
        if req.session_mode == "full":
            if system != self.store.system_text(sid):
                self.store.set_system_text(sid, system)
            self.store.sync_full(sid, rest)
        else:
            if system:
                self.store.set_system_text(sid, system)
            self.store.append(sid, rest)

    def _context_for(self, sid: str, spec: ModelSpec, contexts: dict[str, BuiltContext]) -> list[Message]:
        built = self.builder.build(sid, spec.context_window)
        contexts[spec.id] = built
        return built.messages

    async def _after_success(
        self, sid: str, ephemeral: bool, text: str, model: ModelSpec, context: Optional[BuiltContext]
    ) -> None:
        if ephemeral:
            return
        self.store.append(sid, [Message("assistant", text)])
        self.store.set_last_model(sid, model.id)
        if context is not None and context.compressed:
            await self._refresh_summary(sid, context.recent_start)

    async def _refresh_summary(self, sid: str, upto: int) -> None:
        """Fold turns that have fallen out of the verbatim window into the stored summary."""
        stored = self.store.summary(sid)
        done = stored.upto_idx if stored else 0
        if upto <= done:
            return
        dropped = [m.to_message() for m in self.store.messages(sid)[done:upto]]
        text = await self.summarizer.summarize(
            stored.text if stored else "", dropped, self.config.memory.summary_max_tokens
        )
        self.store.set_summary(sid, upto, text)

    def _cost(self, model: ModelSpec, usage: Usage, wasted_prompt_tokens: int = 0) -> float:
        return model.cost(usage.prompt_tokens + wasted_prompt_tokens, usage.completion_tokens)

    def _log(
        self, req, sid, ephemeral, decision, served, attempts, failovers, seams, usage, wasted, cost,
        latency_ms, ttft_ms, context, status, error,
    ) -> None:
        self.log.record(
            RequestRecord(
                purpose=req.purpose,
                status=status,
                session_id=None if ephemeral else sid,
                strategy=decision.strategy if decision else None,
                difficulty=decision.difficulty if decision else None,
                chosen_model=decision.chosen.id if decision else None,
                served_model=served,
                attempts=[a.__dict__ for a in attempts],
                failovers=failovers,
                seams=seams,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                wasted_prompt_tokens=wasted,
                full_history_tokens=context.full_history_tokens if context else 0,
                compressed=bool(context and context.compressed),
                cost_usd=cost,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                error=error,
            )
        )

    async def _internal_complete(self, messages: list[Message]) -> str:
        """A small call made on the gateway's own behalf (such as writing a summary)."""
        pool = sorted(
            (m for m in self.config.models.values() if m.enabled and m.provider in self.providers),
            key=lambda m: m.blended_price,
        )[:2]
        if not pool:
            raise NoCandidatesError("no model available for an internal call")
        started = time.perf_counter()
        result = await self.executor.complete(pool, lambda spec: messages, max_tokens=self.config.memory.summary_max_tokens)
        self.log.record(
            RequestRecord(
                purpose="summary",
                status="ok",
                served_model=result.model.id,
                prompt_tokens=result.completion.usage.prompt_tokens,
                completion_tokens=result.completion.usage.completion_tokens,
                cost_usd=self._cost(result.model, result.completion.usage),
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        )
        return result.completion.text


class GatewayStream:
    """A streamed request. Iterate `events()`; afterwards `decision`, `run` and `cost_usd` are set."""

    def __init__(self, gateway: Gateway, req: ChatRequest) -> None:
        self.gateway = gateway
        self.req = req
        self.decision: Optional[RoutingDecision] = None
        self.run: Optional[StreamRun] = None
        self.cost_usd = 0.0

    async def events(self) -> AsyncIterator[StreamEvent]:
        gw, req = self.gateway, self.req
        sid, ephemeral = gw._session_for(req)
        async with gw._lock_for(sid):
            started = time.perf_counter()
            contexts: dict[str, BuiltContext] = {}
            status, error = "ok", None
            try:
                self.decision = gw._prepare(req, sid, contexts)
                self.run = gw.executor.stream(
                    self.decision.candidates,
                    lambda spec: gw._context_for(sid, spec, contexts),
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                )
                async for event in self.run.events():
                    yield event
                model = self.run.model
                assert model is not None
                context = contexts.get(model.id)
                await gw._after_success(sid, ephemeral, self.run.text, model, context)
                self.cost_usd = gw._cost(model, self.run.usage, self.run.wasted_prompt_tokens)
            except (AllProvidersFailed, ProviderError, NoCandidatesError) as exc:
                status, error = "error", str(exc)
                raise
            except BaseException:
                status, error = "cancelled", "client disconnected or task cancelled"
                raise
            finally:
                run = self.run
                served = run.model.id if run and run.model else None
                attempts = run.attempts if run else []
                gw._log(
                    req, sid, ephemeral, self.decision, served, attempts,
                    sum(1 for a in attempts if not a.ok), run.seams if run else 0,
                    run.usage if run else Usage(), run.wasted_prompt_tokens if run else 0,
                    self.cost_usd, (time.perf_counter() - started) * 1000, run.ttft_ms if run else 0.0,
                    contexts.get(served) if served else None, status, error,
                )
                if ephemeral:
                    gw.store.delete_session(sid)
