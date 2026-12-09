"""Error types shared by providers, the failover layer and the HTTP server."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from .types import AttemptRecord


class ErrorKind(str, Enum):
    RATE_LIMIT = "rate_limit"
    SERVER = "server"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    AUTH = "auth"
    BAD_REQUEST = "bad_request"


class ProviderError(Exception):
    """A failed call to one provider. `failoverable` says whether another provider may succeed."""

    def __init__(
        self,
        kind: ErrorKind,
        message: str,
        *,
        provider: str = "",
        status: Optional[int] = None,
        retry_after: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.provider = provider
        self.status = status
        self.retry_after = retry_after

    @property
    def failoverable(self) -> bool:
        # A malformed request will fail on every vendor, so retrying elsewhere only wastes quota.
        return self.kind != ErrorKind.BAD_REQUEST

    def __str__(self) -> str:
        where = f" [{self.provider}]" if self.provider else ""
        code = f" ({self.status})" if self.status else ""
        return f"{self.kind.value}{where}{code}: {self.message}"


class ConfigError(Exception):
    """The configuration file is missing something or contains an invalid value."""


class NoCandidatesError(Exception):
    """No configured model can take this request (filtered out or no API key set)."""


class AllProvidersFailed(Exception):
    """Every candidate failed. `attempts` records what happened on each."""

    def __init__(self, message: str, attempts: list[AttemptRecord]) -> None:
        super().__init__(message)
        self.attempts = attempts
