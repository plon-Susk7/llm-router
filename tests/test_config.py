from pathlib import Path

import pytest

from llmrouter.config import load_config, parse_config
from llmrouter.errors import ConfigError
from llmrouter.tokens import estimate_tokens

ROOT = Path(__file__).resolve().parent.parent


def minimal(**overrides):
    raw = {
        "providers": {"m": {"type": "mock"}},
        "models": [
            {"id": "m/a", "provider": "m", "strength": 0.3, "context_window": 1000,
             "price_in": 1.0, "price_out": 2.0},
        ],
    }
    raw.update(overrides)
    return raw


def test_example_config_loads():
    cfg = load_config(ROOT / "config.example.yaml")
    assert "groq/llama-3.1-8b-instant" in cfg.models
    assert cfg.prices_verified is False  # placeholders must never be presented as verified


def test_cost_uses_per_million_prices():
    cfg = parse_config(minimal())
    spec = cfg.models["m/a"]
    assert spec.cost(1_000_000, 500_000) == pytest.approx(2.0)


def test_provider_without_key_is_inactive(monkeypatch):
    monkeypatch.delenv("SOME_KEY", raising=False)
    raw = minimal()
    raw["providers"]["real"] = {"type": "openai_compat", "base_url": "http://x", "api_key_env": "SOME_KEY"}
    raw["models"].append({"id": "real/b", "provider": "real", "strength": 0.5, "context_window": 1000})
    cfg = parse_config(raw)
    assert [m.id for m in cfg.active_models()] == ["m/a"]
    monkeypatch.setenv("SOME_KEY", "x")
    assert {m.id for m in cfg.active_models()} == {"m/a", "real/b"}


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: r["models"][0].update(provider="nope"), "unknown provider"),
        (lambda r: r["models"][0].update(strength=1.5), "between 0 and 1"),
        (lambda r: r["models"][0].update(context_window=0), "context_window"),
        (lambda r: r["models"][0].update(price_in=-1), "negative"),
        (lambda r: r["models"].append(dict(r["models"][0])), "duplicate"),
        (lambda r: r["providers"]["m"].update(type="weird"), "type must be one of"),
        (lambda r: r.update(router={"strategy": "fixed"}), "fixed_model"),
        (lambda r: r.update(failover={"midstream": "restart"}), "midstream"),
    ],
)
def test_invalid_config_is_rejected(mutate, message):
    raw = minimal()
    mutate(raw)
    with pytest.raises(ConfigError, match=message):
        parse_config(raw)


def test_missing_file():
    with pytest.raises(ConfigError, match="not found"):
        load_config(ROOT / "nope.yaml")


def test_token_estimate_is_monotonic_and_nonzero():
    assert estimate_tokens("") == 0
    assert estimate_tokens("a") == 1
    assert estimate_tokens("a" * 700) > estimate_tokens("a" * 70)
