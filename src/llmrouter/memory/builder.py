"""Context builder: turns a stored session into the prompt for whichever model was chosen.

Short sessions pass through untouched. Once a session no longer fits the budget, the prompt is
the system text, a condensed-memory block, and the most recent turns verbatim. The memory block
holds, in priority order: facts the user stated, older turns relevant to the latest question
(BM25), and a rolling summary. Because the store is vendor-neutral, switching vendors is just
calling `build` again with the new model's context window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..config import MemoryConfig
from ..tokens import estimate_tokens
from ..types import Message
from .retrieval import bm25_rank, is_pinned
from .store import SessionStore, StoredMessage
from .summarizer import extractive_lines, fit_tail

CONTEXT_WINDOW_SHARE = 0.6  # never fill more of a model's window than this with the prompt
PINNED_SHARE = 0.4  # at most this share of the memory block goes to stated facts
RETRIEVED_SHARE = 0.4  # and at most this share to retrieved older turns
HEADER = "Earlier in this conversation (condensed to fit the context window):"


@dataclass
class BuiltContext:
    messages: list[Message]
    prompt_tokens: int  # estimate
    full_history_tokens: int  # estimate of what sending everything would have cost
    compressed: bool
    recent_start: int = 0  # position in the stored history where the verbatim window begins
    pinned: int = 0
    retrieved: int = 0
    summary_used: bool = False


class ContextBuilder:
    def __init__(self, store: SessionStore, cfg: MemoryConfig) -> None:
        self.store = store
        self.cfg = cfg

    def budget_for(self, model_window: Optional[int]) -> int:
        if not model_window:
            return self.cfg.max_prompt_tokens
        return min(self.cfg.max_prompt_tokens, int(model_window * CONTEXT_WINDOW_SHARE))

    def build(self, sid: str, model_window: Optional[int] = None) -> BuiltContext:
        stored = self.store.messages(sid)
        system_text = self.store.system_text(sid)
        budget = self.budget_for(model_window)
        sys_tokens = estimate_tokens(system_text) + 4 if system_text else 0
        full_tokens = sys_tokens + sum(m.tokens for m in stored)

        if full_tokens <= budget or len(stored) <= 1:
            return BuiltContext(
                messages=_with_system(system_text, [m.to_message() for m in stored]),
                prompt_tokens=full_tokens,
                full_history_tokens=full_tokens,
                compressed=False,
            )

        available = max(budget - sys_tokens, 100)
        recent_budget = int(available * self.cfg.window_fraction)
        recent: list[StoredMessage] = []
        used = 0
        for m in reversed(stored):
            if recent and used + m.tokens > recent_budget:
                break
            recent.append(m)  # the newest message is always kept, however long
            used += m.tokens
        recent.reverse()
        start = len(stored) - len(recent)
        older = stored[:start]
        mem_budget = max(available - used - estimate_tokens(HEADER) - 8, 0)

        pinned_lines, pinned_pos = self._pinned(older, int(mem_budget * PINNED_SHARE))
        retrieved_lines = self._retrieved(
            older, pinned_pos, recent[-1].content, int(mem_budget * RETRIEVED_SHARE)
        )
        spent = sum(estimate_tokens(line) + 1 for line in pinned_lines + retrieved_lines)
        summary_text = self._summary(sid, older, min(self.cfg.summary_max_tokens, max(mem_budget - spent, 0)))

        block = _render_block(summary_text, pinned_lines, retrieved_lines)
        system_content = f"{system_text}\n\n{block}".strip() if block else system_text
        messages = _with_system(system_content, [m.to_message() for m in recent])
        prompt_tokens = (estimate_tokens(system_content) + 4 if system_content else 0) + used
        return BuiltContext(
            messages=messages,
            prompt_tokens=prompt_tokens,
            full_history_tokens=full_tokens,
            compressed=True,
            recent_start=start,
            pinned=len(pinned_lines),
            retrieved=len(retrieved_lines),
            summary_used=bool(summary_text),
        )

    # ----- memory block parts -----

    @staticmethod
    def _pinned(older: list[StoredMessage], budget: int) -> tuple[list[str], set[int]]:
        lines: list[str] = []
        positions: set[int] = set()
        used = 0
        for pos in range(len(older) - 1, -1, -1):  # newest first, so a corrected fact wins
            m = older[pos]
            if not is_pinned(m.role, m.content):
                continue
            line = f"- {_clip(m.content, 300)}"
            cost = estimate_tokens(line) + 1
            if used + cost > budget:
                break
            lines.append(line)
            positions.add(pos)
            used += cost
        lines.reverse()  # present oldest to newest
        return lines, positions

    def _retrieved(
        self, older: list[StoredMessage], skip: set[int], query: str, budget: int
    ) -> list[str]:
        candidates = [(pos, m) for pos, m in enumerate(older) if pos not in skip]
        if not candidates or budget <= 0:
            return []
        ranked = bm25_rank(query, [m.content for _, m in candidates])
        chosen: list[tuple[int, str]] = []
        used = 0
        for _, i in ranked[: self.cfg.retrieval_k]:
            pos, m = candidates[i]
            line = f"[{m.role}] {_clip(m.content, 400)}"
            cost = estimate_tokens(line) + 1
            if used + cost > budget:
                continue
            chosen.append((pos, line))
            used += cost
        chosen.sort()  # keep the original conversation order
        return [line for _, line in chosen]

    def _summary(self, sid: str, older: list[StoredMessage], budget: int) -> str:
        if budget <= 0 or not older:
            return ""
        stored = self.store.summary(sid)
        covered = min(stored.upto_idx, len(older)) if stored else 0
        parts = [stored.text] if stored and stored.text else []
        gap = [m.to_message() for m in older[covered:]]
        parts += extractive_lines(gap)  # turns the stored summary has not caught up with yet
        return fit_tail("\n".join(parts), budget)


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _render_block(summary: str, pinned: list[str], retrieved: list[str]) -> str:
    sections: list[str] = []
    if summary:
        sections.append("Summary:\n" + summary)
    if pinned:
        sections.append("Facts and preferences the user stated:\n" + "\n".join(pinned))
    if retrieved:
        sections.append("Possibly relevant earlier messages:\n" + "\n".join(retrieved))
    return f"{HEADER}\n" + "\n\n".join(sections) if sections else ""


def _with_system(system_text: str, rest: list[Message]) -> list[Message]:
    return ([Message("system", system_text)] if system_text else []) + rest


async def refresh_summary(store: SessionStore, summarizer, sid: str, upto: int, max_tokens: int) -> None:
    """Fold turns that have fallen out of the verbatim window into the stored rolling summary."""
    stored = store.summary(sid)
    done = stored.upto_idx if stored else 0
    if upto <= done:
        return
    dropped = [m.to_message() for m in store.messages(sid)[done:upto]]
    text = await summarizer.summarize(stored.text if stored else "", dropped, max_tokens)
    store.set_summary(sid, upto, text)


# ----- baselines the benchmark compares against -----

def build_full_history(store: SessionStore, sid: str) -> list[Message]:
    """Send everything, every time. The accuracy ceiling and the token-cost floor to beat."""
    return _with_system(store.system_text(sid), [m.to_message() for m in store.messages(sid)])


def build_truncated(store: SessionStore, sid: str, budget_tokens: int) -> list[Message]:
    """Keep only the newest turns that fit: the naive way to stay inside a context window."""
    stored = store.messages(sid)
    system_text = store.system_text(sid)
    used = estimate_tokens(system_text) + 4 if system_text else 0
    kept: list[StoredMessage] = []
    for m in reversed(stored):
        if kept and used + m.tokens > budget_tokens:
            break
        kept.append(m)
        used += m.tokens
    kept.reverse()
    return _with_system(system_text, [m.to_message() for m in kept])
