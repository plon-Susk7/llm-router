import pytest

from llmrouter.config import parse_config
from llmrouter.errors import NoCandidatesError
from llmrouter.routing import LearnedDifficulty, Router, calibrate_bias, explain, heuristic_difficulty
from llmrouter.routing.learned import accuracy
from llmrouter.types import ChatRequest, Message


def cfg(router=None):
    raw = {
        "providers": {"p": {"type": "mock"}, "q": {"type": "openai_compat", "base_url": "http://x", "api_key_env": "NOPE_KEY"}},
        "models": [
            {"id": "p/small", "provider": "p", "strength": 0.3, "context_window": 8000, "price_in": 0.1, "price_out": 0.1},
            {"id": "p/mid", "provider": "p", "strength": 0.6, "context_window": 8000, "price_in": 0.5, "price_out": 0.5},
            {"id": "p/big", "provider": "p", "strength": 0.9, "context_window": 8000, "price_in": 3.0, "price_out": 3.0},
            {"id": "q/other", "provider": "q", "strength": 0.5, "context_window": 8000, "price_in": 0.2, "price_out": 0.2},
            {"id": "p/tiny-window", "provider": "p", "strength": 0.99, "context_window": 100, "price_in": 9.0, "price_out": 9.0},
        ],
        "router": router or {},
    }
    return parse_config(raw)


def route(router, text="hello", **kw):
    req = ChatRequest([Message("user", text)], model=kw.pop("model", "auto"))
    return router.route(
        req, latest_text=text, history_messages=1, prompt_tokens=kw.pop("prompt_tokens", 500),  # too long for the tiny-window model
        available_providers=kw.pop("available", {"p"}), **kw,
    )


def difficulty_of(value):
    return lambda text, n: value


def test_easy_prompt_goes_to_the_cheapest_adequate_model():
    r = Router(cfg(), difficulty_of(0.2))
    d = route(r)
    assert d.chosen.id == "p/small"


def test_harder_prompt_needs_a_stronger_model():
    r = Router(cfg(), difficulty_of(0.55))
    assert route(r).chosen.id == "p/mid"
    r = Router(cfg(), difficulty_of(0.8))
    assert route(r).chosen.id == "p/big"


def test_nothing_strong_enough_falls_back_to_the_strongest_available():
    r = Router(cfg(), difficulty_of(1.0))
    assert route(r).chosen.id == "p/big"  # tiny-window is filtered out, so big is the strongest left


def test_failover_order_is_stronger_first_then_weaker():
    r = Router(cfg(), difficulty_of(0.55))
    d = route(r)
    assert [m.id for m in d.candidates] == ["p/mid", "p/big", "p/small"]


def test_models_are_filtered_by_context_window_and_missing_provider():
    r = Router(cfg(), difficulty_of(0.2))
    d = route(r, prompt_tokens=500)
    assert "p/tiny-window" not in [m.id for m in d.candidates]
    assert d.filtered_out["p/tiny-window"].startswith("prompt does not fit")
    assert d.filtered_out["q/other"].startswith("provider unavailable")
    d2 = route(r, available={"p", "q"})
    assert "q/other" in [m.id for m in d2.candidates]


def test_pinned_model_is_exact_and_has_no_substitutes():
    r = Router(cfg(), difficulty_of(0.9))
    d = route(r, model="p/small")
    assert [m.id for m in d.candidates] == ["p/small"] and d.strategy == "pinned"
    with pytest.raises(NoCandidatesError, match="unknown model id"):
        route(r, model="p/nope")
    with pytest.raises(NoCandidatesError, match="provider unavailable"):
        route(r, model="q/other")


def test_strategies_cheapest_strongest_fixed():
    assert route(Router(cfg({"strategy": "cheapest"}))).chosen.id == "p/small"
    assert route(Router(cfg({"strategy": "strongest"}))).chosen.id == "p/big"
    fixed = route(Router(cfg({"strategy": "fixed", "fixed_model": "p/mid"})))
    assert fixed.chosen.id == "p/mid" and len(fixed.candidates) == 3


def test_bias_shifts_toward_stronger_models():
    base = route(Router(cfg({"bias": 0.0}), difficulty_of(0.25)))
    biased = route(Router(cfg({"bias": 0.2}), difficulty_of(0.25)))
    assert base.chosen.id == "p/small" and biased.chosen.id == "p/mid"


def test_sticky_session_keeps_an_adequate_model_but_moves_when_it_is_not():
    r = Router(cfg({"sticky": True}), difficulty_of(0.2))
    assert route(r, last_model="p/mid").chosen.id == "p/mid"          # adequate, so stay (keeps caches warm)
    assert route(r, last_model="p/mid").sticky is True
    hard = Router(cfg({"sticky": True}), difficulty_of(0.8))
    assert route(hard, last_model="p/mid").chosen.id == "p/big"        # no longer adequate, so move
    off = Router(cfg({"sticky": False}), difficulty_of(0.2))
    assert route(off, last_model="p/mid").chosen.id == "p/small"


def test_calibrate_bias_hits_the_target_share():
    diffs = [i / 100 for i in range(100)]
    for share in (0.1, 0.25, 0.5, 0.9):
        bias = calibrate_bias(diffs, threshold_strength=0.5, target_share=share)
        above = sum(1 for d in diffs if d + bias > 0.5) / len(diffs)
        assert above == pytest.approx(share, abs=0.02)
    assert calibrate_bias(diffs, 0.5, 0.0) + max(diffs) <= 0.5
    assert all(d + calibrate_bias(diffs, 0.5, 1.0) > 0.5 for d in diffs)


# ---------- difficulty heuristic ----------

def test_heuristic_orders_easy_below_hard_and_is_explainable():
    easy = heuristic_difficulty("hi")
    hard = heuristic_difficulty(
        "Explain step by step why this algorithm's complexity is O(n log n), then implement it. "
        "It must use at least two passes.\n```python\ndef f(x):\n    return x\n```"
    )
    assert easy < 0.15 < hard
    parts = explain("Prove that the sum of two even numbers is even.")
    assert "reasoning" in parts and parts["base"] == 0.15
    assert 0.0 <= heuristic_difficulty("x " * 5000) <= 1.0


# ---------- learned router ----------

def test_learned_difficulty_learns_a_simple_pattern_and_round_trips(tmp_path):
    hard = [f"Explain and prove the theorem about graph coloring number {i} with a rigorous derivation" for i in range(40)]
    easy = [f"What is the capital of country number {i}?" for i in range(40)]
    train = [(t, 1) for t in hard[:30]] + [(t, 0) for t in easy[:30]]
    test = [(t, 1) for t in hard[30:]] + [(t, 0) for t in easy[30:]]
    model = LearnedDifficulty().fit(train, epochs=20, seed=1)
    assert accuracy(model, test) >= 0.9
    path = tmp_path / "w.json"
    model.save(path)
    loaded = LearnedDifficulty.load(path)
    assert loaded.predict(hard[0]) == pytest.approx(model.predict(hard[0]), abs=1e-5)
    assert model.predict(hard[0]) > 0.5 > model.predict(easy[0])


def test_learned_difficulty_is_deterministic_for_a_seed():
    data = [("hard problem " + str(i), i % 2) for i in range(20)]
    a = LearnedDifficulty().fit(data, epochs=5, seed=7)
    b = LearnedDifficulty().fit(data, epochs=5, seed=7)
    assert a.predict("hard problem 3") == b.predict("hard problem 3")
