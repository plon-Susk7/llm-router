"""Canonical, vendor-neutral types. Every provider adapter translates to and from these."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

Role = Literal["system", "user", "assistant"]
SessionMode = Literal["full", "append"]


@dataclass(frozen=True)
class Message:
    """One chat message. Version 1 is text only."""

    role: Role
    content: str


@dataclass
class ChatRequest:
    messages: list[Message]
    model: str = "auto"  # "auto" lets the router choose; otherwise a configured model id
    session_id: Optional[str] = None
    # "full": the client resends the whole history every call (standard OpenAI usage).
    # "append": the client sends only new messages and the proxy owns the history.
    session_mode: SessionMode = "full"
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    stream: bool = False
    purpose: str = "chat"  # "chat" or "summary" (internal calls are logged separately)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Completion:
    text: str
    model_id: str
    provider: str
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "stop"
    latency_ms: float = 0.0
    ttft_ms: float = 0.0


@dataclass
class StreamEvent:
    """One piece of a streamed answer. The last event carries a finish_reason."""

    delta: str = ""
    finish_reason: Optional[str] = None
    usage: Optional[Usage] = None


@dataclass
class AttemptRecord:
    """One try against one model, kept so a request's failover path can be reported."""

    model_id: str
    ok: bool
    error_kind: Optional[str] = None
    detail: str = ""
    midstream: bool = False
    latency_ms: float = 0.0
