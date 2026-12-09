"""Rolling summaries of turns that have fallen out of the verbatim window."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Protocol

from ..tokens import estimate_tokens
from ..types import Message

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class Summarizer(Protocol):
    async def summarize(self, previous: str, dropped: list[Message], max_tokens: int) -> str: ...


def extractive_lines(dropped: list[Message], per_line_chars: int = 160) -> list[str]:
    """One short line per dropped message: its first sentence, trimmed."""
    lines = []
    for m in dropped:
        first = _SENTENCE_END.split(m.content.strip(), maxsplit=1)[0]
        if len(first) > per_line_chars:
            first = first[: per_line_chars - 1].rstrip() + "…"
        who = "User" if m.role == "user" else "Assistant"
        lines.append(f"{who}: {first}")
    return lines


def fit_tail(text: str, max_tokens: int) -> str:
    """Keep the newest lines that fit the budget (older detail is what gets sacrificed first)."""
    if estimate_tokens(text) <= max_tokens:
        return text
    kept: list[str] = []
    used = 0
    for line in reversed(text.splitlines()):
        cost = estimate_tokens(line) + 1
        if used + cost > max_tokens:
            break
        kept.append(line)
        used += cost
    return "\n".join(reversed(kept))


class ExtractiveSummarizer:
    """No model call: cheap, deterministic, and good enough to carry the thread of a chat."""

    async def summarize(self, previous: str, dropped: list[Message], max_tokens: int) -> str:
        lines = ([previous] if previous else []) + extractive_lines(dropped)
        return fit_tail("\n".join(lines), max_tokens)


class LLMSummarizer:
    """Asks a (cheap) model to fold dropped turns into the running summary.

    `complete` takes canonical messages and returns text; the gateway supplies one that goes
    through routing and failover, so summarising never depends on a single vendor either.
    Any failure falls back to the extractive summary, because losing memory is worse than a
    less elegant summary.
    """

    def __init__(self, complete: Callable[[list[Message]], Awaitable[str]]) -> None:
        self._complete = complete
        self._fallback = ExtractiveSummarizer()

    async def summarize(self, previous: str, dropped: list[Message], max_tokens: int) -> str:
        transcript = "\n".join(extractive_lines(dropped, per_line_chars=400))
        prompt = (
            f"Update the running summary of a conversation using the new turns below. Keep names, "
            f"numbers, dates, decisions and the user's stated preferences exactly. Stay under "
            f"{max(50, int(max_tokens * 0.7))} words and output only the summary.\n\n"
            f"Current summary:\n{previous or '(none yet)'}\n\nNew turns:\n{transcript}"
        )
        try:
            text = (await self._complete([Message("user", prompt)])).strip()
        except Exception:  # noqa: BLE001 - summarising must never break the chat
            return await self._fallback.summarize(previous, dropped, max_tokens)
        return fit_tail(text, max_tokens) if text else await self._fallback.summarize(previous, dropped, max_tokens)
