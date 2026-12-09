"""Configuration: providers, models, memory, failover and routing settings, loaded from YAML."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import yaml

from .errors import ConfigError

ProviderType = Literal["openai_compat", "gemini", "mock"]
_PROVIDER_TYPES = ("openai_compat", "gemini", "mock")
_MIDSTREAM = ("continue", "error")
_STRATEGIES = ("heuristic", "learned", "cheapest", "strongest", "fixed")


@dataclass
class ProviderConfig:
    name: str
    type: ProviderType
    base_url: str = ""
    api_key_env: str = ""
    timeout_s: float = 30.0
    headers: dict[str, str] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)

    def api_key(self) -> Optional[str]:
        if self.type == "mock":
            return "mock"
        if not self.api_key_env:
            return None
        return os.environ.get(self.api_key_env) or None

    @property
    def enabled(self) -> bool:
        return self.api_key() is not None


@dataclass
class ModelSpec:
    id: str  # unique id used by clients and logs, e.g. "groq/llama-3.1-8b-instant"
    provider: str
    name: str  # the model name the provider's API expects
    strength: float  # 0..1, how hard a task the model can be trusted with; calibrate with the benchmark
    context_window: int
    price_in: float  # USD per million input tokens (list price)
    price_out: float  # USD per million output tokens (list price)
    enabled: bool = True

    @property
    def blended_price(self) -> float:
        """USD per million tokens at a 3:1 input:output mix, used only to order models by cost."""
        return (3 * self.price_in + self.price_out) / 4

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1_000_000


@dataclass
class MemoryConfig:
    db_path: str = "llmrouter.db"
    max_prompt_tokens: int = 6000  # cap on the prompt the proxy sends upstream
    window_fraction: float = 0.5  # share of the budget reserved for the verbatim recent turns
    retrieval_k: int = 4  # older turns pulled back in by relevance
    summary_max_tokens: int = 400
    summarizer: Literal["extractive", "llm"] = "extractive"


@dataclass
class FailoverConfig:
    failure_threshold: int = 3  # consecutive failures that open a provider's circuit
    cooldown_s: float = 30.0  # how long an open circuit stays closed to traffic
    max_attempts: int = 3  # models tried per request, including the first
    midstream: Literal["continue", "error"] = "continue"


@dataclass
class RouterConfig:
    strategy: str = "heuristic"
    bias: float = 0.0  # positive shifts routing toward stronger models
    sticky: bool = True  # keep a session on its model unless difficulty or failure forces a move
    fixed_model: Optional[str] = None
    learned_weights: Optional[str] = None  # path to weights trained by `llmrouter train-router`


@dataclass
class Config:
    providers: dict[str, ProviderConfig]
    models: dict[str, ModelSpec]
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    failover: FailoverConfig = field(default_factory=FailoverConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    log_db: str = "llmrouter.db"
    # Prices in the example config are placeholders. Cost figures are only honest once this is true.
    prices_verified: bool = False

    def active_models(self) -> list[ModelSpec]:
        """Models that are enabled and whose provider has an API key available."""
        return [
            m
            for m in self.models.values()
            if m.enabled and self.providers[m.provider].enabled
        ]


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"{where}: missing required field '{key}'")
    return mapping[key]


def _fraction(value: float, where: str) -> float:
    if not 0.0 <= float(value) <= 1.0:
        raise ConfigError(f"{where}: must be between 0 and 1, got {value}")
    return float(value)


def parse_config(raw: dict[str, Any]) -> Config:
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping")

    providers: dict[str, ProviderConfig] = {}
    for name, body in (raw.get("providers") or {}).items():
        body = body or {}
        ptype = _require(body, "type", f"providers.{name}")
        if ptype not in _PROVIDER_TYPES:
            raise ConfigError(f"providers.{name}: type must be one of {_PROVIDER_TYPES}, got '{ptype}'")
        if ptype != "mock" and not body.get("base_url"):
            raise ConfigError(f"providers.{name}: base_url is required for type '{ptype}'")
        providers[name] = ProviderConfig(
            name=name,
            type=ptype,
            base_url=str(body.get("base_url", "")).rstrip("/"),
            api_key_env=str(body.get("api_key_env", "")),
            timeout_s=float(body.get("timeout_s", 30.0)),
            headers=dict(body.get("headers") or {}),
            options=dict(body.get("options") or {}),
        )
    if not providers:
        raise ConfigError("config must define at least one provider")

    models: dict[str, ModelSpec] = {}
    for item in raw.get("models") or []:
        mid = _require(item, "id", "models[]")
        where = f"models.{mid}"
        provider = _require(item, "provider", where)
        if provider not in providers:
            raise ConfigError(f"{where}: unknown provider '{provider}'")
        if mid in models:
            raise ConfigError(f"{where}: duplicate model id")
        window = int(_require(item, "context_window", where))
        if window <= 0:
            raise ConfigError(f"{where}: context_window must be positive")
        price_in = float(item.get("price_in", 0.0))
        price_out = float(item.get("price_out", 0.0))
        if price_in < 0 or price_out < 0:
            raise ConfigError(f"{where}: prices cannot be negative")
        models[mid] = ModelSpec(
            id=mid,
            provider=provider,
            name=str(item.get("name", mid.split("/", 1)[-1])),
            strength=_fraction(_require(item, "strength", where), f"{where}.strength"),
            context_window=window,
            price_in=price_in,
            price_out=price_out,
            enabled=bool(item.get("enabled", True)),
        )
    if not models:
        raise ConfigError("config must define at least one model")

    mem_raw = raw.get("memory") or {}
    memory = MemoryConfig(
        db_path=str(mem_raw.get("db_path", raw.get("log_db", "llmrouter.db"))),
        max_prompt_tokens=int(mem_raw.get("max_prompt_tokens", 6000)),
        window_fraction=_fraction(mem_raw.get("window_fraction", 0.5), "memory.window_fraction"),
        retrieval_k=int(mem_raw.get("retrieval_k", 4)),
        summary_max_tokens=int(mem_raw.get("summary_max_tokens", 400)),
        summarizer=mem_raw.get("summarizer", "extractive"),
    )
    if memory.summarizer not in ("extractive", "llm"):
        raise ConfigError("memory.summarizer must be 'extractive' or 'llm'")
    if memory.max_prompt_tokens < 200:
        raise ConfigError("memory.max_prompt_tokens must be at least 200")

    fo_raw = raw.get("failover") or {}
    failover = FailoverConfig(
        failure_threshold=int(fo_raw.get("failure_threshold", 3)),
        cooldown_s=float(fo_raw.get("cooldown_s", 30.0)),
        max_attempts=int(fo_raw.get("max_attempts", 3)),
        midstream=fo_raw.get("midstream", "continue"),
    )
    if failover.midstream not in _MIDSTREAM:
        raise ConfigError(f"failover.midstream must be one of {_MIDSTREAM}")
    if failover.max_attempts < 1:
        raise ConfigError("failover.max_attempts must be at least 1")

    rt_raw = raw.get("router") or {}
    router = RouterConfig(
        strategy=rt_raw.get("strategy", "heuristic"),
        bias=float(rt_raw.get("bias", 0.0)),
        sticky=bool(rt_raw.get("sticky", True)),
        fixed_model=rt_raw.get("fixed_model"),
        learned_weights=rt_raw.get("learned_weights"),
    )
    if router.strategy not in _STRATEGIES:
        raise ConfigError(f"router.strategy must be one of {_STRATEGIES}")
    if router.strategy == "fixed" and router.fixed_model not in models:
        raise ConfigError("router.strategy 'fixed' needs router.fixed_model set to a configured model id")

    return Config(
        providers=providers,
        models=models,
        memory=memory,
        failover=failover,
        router=router,
        log_db=str(raw.get("log_db", "llmrouter.db")),
        prices_verified=bool(raw.get("prices_verified", False)),
    )


def load_config(path: str | Path) -> Config:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"config file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return parse_config(raw)
