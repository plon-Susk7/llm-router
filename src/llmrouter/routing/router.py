"""The router: filters models, estimates difficulty, and returns an ordered candidate list.

The first candidate is the model the router chose. The rest are the failover order: models at
least as strong as the choice, cheapest first, then weaker ones, strongest first, so a failover
never silently drops to a worse model while a better one is available.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Optional

from ..config import Config, ModelSpec
from ..errors import NoCandidatesError
from ..types import ChatRequest
from .features import heuristic_difficulty

DifficultyFn = Callable[[str, int], float]  # (latest user text, history length) -> 0..1
WINDOW_FILL_LIMIT = 0.8


@dataclass
class RoutingDecision:
    candidates: list[ModelSpec]
    strategy: str
    difficulty: float
    reason: str
    sticky: bool = False
    filtered_out: dict[str, str] = field(default_factory=dict)

    @property
    def chosen(self) -> ModelSpec:
        return self.candidates[0]


class Router:
    def __init__(self, config: Config, difficulty_fn: Optional[DifficultyFn] = None) -> None:
        self.config = config
        self.difficulty_fn: DifficultyFn = difficulty_fn or heuristic_difficulty

    def route(
        self,
        req: ChatRequest,
        *,
        latest_text: str,
        history_messages: int,
        prompt_tokens: int,
        last_model: Optional[str] = None,
        available_providers: Optional[set[str]] = None,
    ) -> RoutingDecision:
        cfg = self.config
        pool: list[ModelSpec] = []
        filtered: dict[str, str] = {}
        for m in cfg.models.values():
            if not m.enabled:
                filtered[m.id] = "disabled"
            elif available_providers is not None and m.provider not in available_providers:
                filtered[m.id] = "provider unavailable (no API key)"
            elif prompt_tokens > m.context_window * WINDOW_FILL_LIMIT:
                filtered[m.id] = "prompt does not fit the context window"
            else:
                pool.append(m)
        if not pool:
            raise NoCandidatesError(f"no model can take this request: {filtered}")

        # A client that names a model gets exactly that model: silently substituting another
        # vendor would change the answer the caller asked for.
        if req.model != "auto":
            pinned = next((m for m in pool if m.id == req.model), None)
            if pinned is None:
                reason = filtered.get(req.model, "unknown model id")
                raise NoCandidatesError(f"model '{req.model}' is not usable: {reason}")
            return RoutingDecision([pinned], "pinned", 0.0, "client requested this model", filtered_out=filtered)

        strategy = cfg.router.strategy
        by_price = sorted(pool, key=lambda m: (m.blended_price, -m.strength))
        by_strength = sorted(pool, key=lambda m: (-m.strength, m.blended_price))

        if strategy == "cheapest":
            return RoutingDecision(by_price, strategy, 0.0, "cheapest model", filtered_out=filtered)
        if strategy == "strongest":
            return RoutingDecision(by_strength, strategy, 1.0, "strongest model", filtered_out=filtered)
        if strategy == "fixed":
            first = next((m for m in pool if m.id == cfg.router.fixed_model), None)
            rest = [m for m in by_price if m is not first]
            ordered = ([first] if first else []) + rest
            return RoutingDecision(ordered, strategy, 0.0, "configured fixed model", filtered_out=filtered)

        difficulty = self.difficulty_fn(latest_text, history_messages)
        need = min(1.0, max(0.0, difficulty + cfg.router.bias))

        sticky = False
        chosen: Optional[ModelSpec] = None
        if cfg.router.sticky and last_model:
            previous = next((m for m in pool if m.id == last_model), None)
            if previous is not None and previous.strength >= need:
                chosen, sticky = previous, True  # still good enough: keep it, and keep any warm cache
        if chosen is None:
            adequate = [m for m in by_price if m.strength >= need]
            chosen = adequate[0] if adequate else by_strength[0]

        stronger = [m for m in by_price if m is not chosen and m.strength >= chosen.strength]
        weaker = [m for m in by_strength if m is not chosen and m.strength < chosen.strength]
        reason = (
            f"difficulty {difficulty:.2f}"
            + (f" (+{cfg.router.bias:.2f} bias)" if cfg.router.bias else "")
            + (f"; kept session model {chosen.id}" if sticky else f"; cheapest model with strength >= {need:.2f}")
        )
        return RoutingDecision([chosen] + stronger + weaker, strategy, difficulty, reason, sticky, filtered)


def calibrate_bias(difficulties: list[float], threshold_strength: float, target_share: float) -> float:
    """Choose a bias so that about `target_share` of requests need a model stronger than the threshold.

    The same idea as threshold calibration in RouteLLM: the operator states how much traffic may
    go to the expensive model and the bias is derived from real traffic, not guessed.
    """
    if not difficulties:
        return 0.0
    if not 0.0 <= target_share <= 1.0:
        raise ValueError("target_share must be between 0 and 1")
    ordered = sorted(difficulties)
    n = len(ordered)
    if target_share >= 1.0:
        cut = ordered[0] - 1e-9  # everything must land above the threshold
    else:
        # the difficulty value that `target_share` of the requests exceed
        cut = ordered[min(n - 1, max(0, round(n * (1.0 - target_share)) - 1))]
    return threshold_strength - cut
