"""Approximate token counting.

Real tokenizers differ per vendor, so the router never relies on an exact count. It uses this
estimate with a safety margin when deciding whether a prompt fits a model's context window, and
it records the usage figures the provider reports for cost accounting.
"""

from __future__ import annotations

from collections.abc import Iterable

from .types import Message

CHARS_PER_TOKEN = 3.5  # slightly pessimistic for English, so estimates err on the safe side
PER_MESSAGE_OVERHEAD = 4


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, round(len(text) / CHARS_PER_TOKEN))


def estimate_message_tokens(message: Message) -> int:
    return estimate_tokens(message.content) + PER_MESSAGE_OVERHEAD


def estimate_messages_tokens(messages: Iterable[Message]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)
