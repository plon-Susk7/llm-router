import pytest

from llmrouter.config import parse_config
from llmrouter.errors import AllProvidersFailed, ErrorKind, NoCandidatesError, ProviderError
from llmrouter.failover import CONTINUE_PROMPT, BreakerBoard, CircuitBreaker, FailoverExecutor
from llmrouter.providers import MockProvider
from llmrouter.types import Message


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(failover=None, mode="echo"):
    raw = {
        "providers": {
            "p1": {"type": "mock", "options": {"mode": mode}},
            "p2": {"type": "mock", "options": {"mode": mode}},
        },
        "models": [
            {"id": "p1/a", "provider": "p1", "name": "a", "strength": 0.3, "context_window": 8000},
            {"id": "p1/b", "provider": "p1", "name": "b", "strength": 0.5, "context_window": 8000},
            {"id": "p2/c", "provider": "p2", "name": "c", "strength": 0.7, "context_window": 8000},
        ],
        "failover": failover or {},
    }
    cfg = parse_config(raw)
    providers = {n: MockProvider(p) for n, p in cfg.providers.items()}
    return cfg, providers


def ids(cfg, *names):
    return [cfg.models[n] for n in names]


def build(spec):
    return [Message("user", f"hello {spec.id}")]


# ---------- circuit breaker ----------

def test_breaker_opens_then_half_opens_and_closes_on_success():
    clock = Clock()
    b = CircuitBreaker(threshold=2, cooldown_s=10, clock=clock)
    assert b.allow() and b.state == "closed"
    b.record_failure()
    assert b.allow()  # still below the threshold
    b.record_failure()
    assert b.state == "open" and not b.allow()
    clock.t = 9.9
    assert not b.allow()
    clock.t = 10.0
    assert b.state == "half_open"
    assert b.allow()          # the single probe
    assert not b.allow()      # nobody else gets through while it is in flight
    b.record_success()
    assert b.state == "closed" and b.allow()


def test_breaker_reopens_when_the_probe_fails():
    clock = Clock()
    b = CircuitBreaker(threshold=1, cooldown_s=5, clock=clock)
    b.record_failure()
    clock.t = 5
    assert b.allow()
    b.record_failure()
    assert b.state == "open"
    clock.t = 9.9
    assert b.state == "open"  # the cooldown restarted at the failed probe
    clock.t = 10.0
    assert b.state == "half_open"


def test_rate_limit_trips_the_model_not_the_provider():
    cfg, _ = make()
    board = BreakerBoard(threshold=1, cooldown_s=30, clock=Clock())
    a, b = cfg.models["p1/a"], cfg.models["p1/b"]
    board.record_failure(a, ErrorKind.RATE_LIMIT)
    assert not board.allow(a)
    assert board.allow(b)  # same provider, different model quota

    board.record_failure(b, ErrorKind.SERVER)
    assert not board.allow(cfg.models["p1/b"])
    assert not board.allow(cfg.models["p1/a"])  # a server error takes the whole provider out


def test_bad_request_does_not_trip_breakers():
    cfg, _ = make()
    board = BreakerBoard(threshold=1, cooldown_s=30, clock=Clock())
    board.record_failure(cfg.models["p1/a"], ErrorKind.BAD_REQUEST)
    assert board.allow(cfg.models["p1/a"])


# ---------- non-streaming ----------

async def test_first_candidate_success_is_used_directly():
    cfg, providers = make()
    ex = FailoverExecutor(providers, cfg)
    res = await ex.complete(ids(cfg, "p1/a", "p2/c"), build)
    assert res.model.id == "p1/a" and res.completion.model_id == "p1/a"
    assert [a.ok for a in res.attempts] == [True]
    assert providers["p2"].calls == 0


async def test_failure_falls_over_to_the_next_provider_and_records_the_path():
    cfg, providers = make()
    providers["p1"].fail_next(1, ErrorKind.RATE_LIMIT)
    ex = FailoverExecutor(providers, cfg)
    res = await ex.complete(ids(cfg, "p1/a", "p2/c"), build)
    assert res.model.id == "p2/c"
    assert [(a.model_id, a.ok, a.error_kind) for a in res.attempts] == [
        ("p1/a", False, "rate_limit"), ("p2/c", True, None)
    ]
    # the fallback model got a prompt built for it, not the failed model's prompt
    assert providers["p2"].seen_prompts[0][0].content == "hello p2/c"


async def test_bad_request_is_not_retried_elsewhere():
    cfg, providers = make()
    providers["p1"].fail_next(1, ErrorKind.BAD_REQUEST)
    ex = FailoverExecutor(providers, cfg)
    with pytest.raises(ProviderError) as info:
        await ex.complete(ids(cfg, "p1/a", "p2/c"), build)
    assert info.value.kind == ErrorKind.BAD_REQUEST
    assert providers["p2"].calls == 0


async def test_all_candidates_failing_reports_every_attempt():
    cfg, providers = make()
    providers["p1"].down = providers["p2"].down = True
    ex = FailoverExecutor(providers, cfg)
    with pytest.raises(AllProvidersFailed) as info:
        await ex.complete(ids(cfg, "p1/a", "p2/c"), build)
    assert len(info.value.attempts) == 2 and not any(a.ok for a in info.value.attempts)


async def test_max_attempts_caps_the_walk():
    cfg, providers = make(failover={"max_attempts": 2})
    providers["p1"].down = True
    ex = FailoverExecutor(providers, cfg)
    with pytest.raises(AllProvidersFailed) as info:
        await ex.complete(ids(cfg, "p1/a", "p1/b", "p2/c"), build)
    assert len(info.value.attempts) == 2
    assert providers["p2"].calls == 0


async def test_open_circuit_skips_a_dead_provider_without_calling_it():
    cfg, providers = make(failover={"failure_threshold": 2, "cooldown_s": 60})
    providers["p1"].down = True
    ex = FailoverExecutor(providers, cfg)
    for _ in range(2):
        await ex.complete(ids(cfg, "p1/a", "p2/c"), build)
    calls_before = providers["p1"].calls
    res = await ex.complete(ids(cfg, "p1/a", "p2/c"), build)
    assert providers["p1"].calls == calls_before  # circuit open: not even tried
    assert [a.model_id for a in res.attempts] == ["p2/c"]


async def test_when_every_circuit_is_open_it_still_tries():
    cfg, providers = make(failover={"failure_threshold": 1, "cooldown_s": 60})
    ex = FailoverExecutor(providers, cfg)
    providers["p1"].down = True
    with pytest.raises(AllProvidersFailed):
        await ex.complete(ids(cfg, "p1/a"), build)
    providers["p1"].down = False  # it recovered, but the breaker has not noticed yet
    res = await ex.complete(ids(cfg, "p1/a"), build)
    assert res.completion.text == "mock reply"


async def test_open_circuit_is_a_last_resort_not_a_ban():
    cfg, providers = make(failover={"failure_threshold": 1, "cooldown_s": 60})
    ex = FailoverExecutor(providers, cfg)
    providers["p1"].down = providers["p2"].down = True
    with pytest.raises(AllProvidersFailed):
        await ex.complete(ids(cfg, "p2/c", "p1/a"), build)  # both circuits are now open
    providers["p1"].down = False  # p1 recovers, but its circuit has not closed yet
    res = await ex.complete(ids(cfg, "p2/c", "p1/a"), build)
    assert res.model.id == "p1/a"  # tried after p2 failed, because attempts remained


async def test_cancelled_stream_does_not_strand_the_half_open_probe():
    cfg, providers = make()
    clock = Clock()
    board = BreakerBoard(threshold=1, cooldown_s=5, clock=clock)
    ex = FailoverExecutor(providers, cfg, board)
    spec = cfg.models["p1/a"]
    board.record_failure(spec, ErrorKind.SERVER)
    clock.t = 5  # half-open: exactly one probe may pass
    gen = ex.stream([spec], build).events()
    await gen.__anext__()  # the probe is in flight
    await gen.aclose()  # the client disconnects before a verdict
    assert board.allow(spec)  # the probe slot was given back


async def test_missing_provider_raises_no_candidates():
    cfg, providers = make()
    ex = FailoverExecutor({}, cfg)
    with pytest.raises(NoCandidatesError):
        await ex.complete(ids(cfg, "p1/a"), build)


async def test_usage_is_estimated_when_a_provider_reports_none():
    cfg, providers = make()
    ex = FailoverExecutor(providers, cfg)
    res = await ex.complete(ids(cfg, "p1/a"), build)
    assert res.completion.usage.total_tokens > 0


# ---------- streaming ----------

async def collect(run):
    return [e async for e in run.events()]


async def test_failure_before_the_first_token_is_invisible_to_the_client():
    cfg, providers = make()
    providers["p1"].fail_next(1, ErrorKind.SERVER)
    ex = FailoverExecutor(providers, cfg)
    run = ex.stream(ids(cfg, "p1/a", "p2/c"), build)
    events = await collect(run)
    assert "".join(e.delta for e in events) == "mock reply"
    assert run.seams == 0 and run.model.id == "p2/c"
    assert [a.ok for a in run.attempts] == [False, True]


async def test_midstream_cut_continues_on_the_next_provider():
    cfg, providers = make(mode="recall")
    # "Your lucky number is 42." streams as several pieces; cut after two of them
    providers["p1"].cut_next_stream(after_chunks=2)
    ex = FailoverExecutor(providers, cfg)

    def b(spec):
        return [Message("user", "My lucky number is 42."), Message("user", "What is my lucky number?")]

    run = ex.stream(ids(cfg, "p1/a", "p2/c"), b)
    events = await collect(run)
    delivered = "".join(e.delta for e in events)
    assert delivered.startswith("Your lucky")  # what the first provider managed to send
    assert run.seams == 1 and run.model.id == "p2/c"
    assert run.attempts[0].midstream and not run.attempts[0].ok
    # the fallback was handed the partial answer and told to continue it
    handed = providers["p2"].seen_prompts[0]
    assert handed[-2] == Message("assistant", "Your lucky ")
    assert handed[-1] == Message("user", CONTINUE_PROMPT)
    assert run.text == delivered


async def test_midstream_error_policy_surfaces_the_failure():
    cfg, providers = make(failover={"midstream": "error"}, mode="recall")
    providers["p1"].cut_next_stream(after_chunks=1)
    ex = FailoverExecutor(providers, cfg)

    def b(spec):
        return [Message("user", "My lucky number is 42."), Message("user", "What is my lucky number?")]

    run = ex.stream(ids(cfg, "p1/a", "p2/c"), b)
    got = []
    with pytest.raises(ProviderError):
        async for e in run.events():
            got.append(e.delta)
    assert got and providers["p2"].calls == 0


async def test_stream_bad_request_is_not_retried():
    cfg, providers = make()
    providers["p1"].fail_next(1, ErrorKind.BAD_REQUEST)
    ex = FailoverExecutor(providers, cfg)
    with pytest.raises(ProviderError):
        await collect(ex.stream(ids(cfg, "p1/a", "p2/c"), build))
    assert providers["p2"].calls == 0


async def test_stream_all_fail():
    cfg, providers = make()
    providers["p1"].down = providers["p2"].down = True
    ex = FailoverExecutor(providers, cfg)
    with pytest.raises(AllProvidersFailed):
        await collect(ex.stream(ids(cfg, "p1/a", "p2/c"), build))
