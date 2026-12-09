"""Provider interface. One adapter per wire format translates canonical messages to and from it."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Optional

import httpx

from ..config import ProviderConfig
from ..errors import ErrorKind, ProviderError
from ..types import Completion, Message, StreamEvent


class Provider(ABC):
    def __init__(self, cfg: ProviderConfig, client: Optional[httpx.AsyncClient] = None) -> None:
        self.cfg = cfg
        self._client = client
        self._owns_client = client is None

    @property
    def name(self) -> str:
        return self.cfg.name

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.cfg.timeout_s)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    @abstractmethod
    async def complete(
        self,
        model_name: str,
        messages: list[Message],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Completion:
        """Return the whole answer, or raise ProviderError."""

    @abstractmethod
    def stream(
        self,
        model_name: str,
        messages: list[Message],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> AsyncIterator[StreamEvent]:
        """Yield StreamEvents. May raise ProviderError before or after the first event."""


def error_from_response(provider: str, status: int, body: str, headers: httpx.Headers) -> ProviderError:
    """Map an HTTP error response to a ProviderError with the right failover behaviour."""
    message = _extract_message(body) or f"HTTP {status}"
    retry_after: Optional[float] = None
    raw = headers.get("retry-after")
    if raw:
        try:
            retry_after = float(raw)
        except ValueError:
            retry_after = None
    if status == 429:
        kind = ErrorKind.RATE_LIMIT
    elif status == 408:
        kind = ErrorKind.TIMEOUT
    elif status in (401, 402, 403):
        # 402 is how OpenRouter reports an exhausted balance: another provider may still work.
        kind = ErrorKind.AUTH
    elif status == 404 or status >= 500:
        # 404 usually means this provider no longer serves the model; another one may.
        kind = ErrorKind.SERVER
    else:
        kind = ErrorKind.BAD_REQUEST
    return ProviderError(kind, message, provider=provider, status=status, retry_after=retry_after)


def _extract_message(body: str) -> str:
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return body[:200].strip()
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict):
        return str(err.get("message") or err)[:300]
    if isinstance(err, str):
        return err[:300]
    return body[:200].strip()


def error_from_exception(provider: str, exc: Exception) -> ProviderError:
    if isinstance(exc, httpx.TimeoutException):
        return ProviderError(ErrorKind.TIMEOUT, f"timed out: {exc.__class__.__name__}", provider=provider)
    if isinstance(exc, (httpx.TransportError, httpx.StreamError)):
        return ProviderError(ErrorKind.CONNECTION, f"connection problem: {exc.__class__.__name__}", provider=provider)
    return ProviderError(ErrorKind.SERVER, f"unexpected error: {exc!r}", provider=provider)
