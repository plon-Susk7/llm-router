"""Provider adapters and a factory that builds them from configuration."""

from __future__ import annotations

from typing import Optional

import httpx

from ..config import Config, ProviderConfig
from .base import Provider
from .gemini import GeminiProvider
from .mock import MockProvider
from .openai_compat import OpenAICompatProvider

__all__ = ["Provider", "MockProvider", "GeminiProvider", "OpenAICompatProvider", "make_provider", "build_providers"]


def make_provider(cfg: ProviderConfig, client: Optional[httpx.AsyncClient] = None) -> Provider:
    if cfg.type == "openai_compat":
        return OpenAICompatProvider(cfg, client)
    if cfg.type == "gemini":
        return GeminiProvider(cfg, client)
    if cfg.type == "mock":
        return MockProvider(cfg, client)
    raise ValueError(f"unknown provider type: {cfg.type}")


def build_providers(config: Config) -> dict[str, Provider]:
    """One provider object per configured provider that has an API key (mock always has one)."""
    return {name: make_provider(p) for name, p in config.providers.items() if p.enabled}
