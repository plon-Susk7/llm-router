"""Failover benchmark: how often a request still succeeds when providers misbehave.

Fault injection needs control over the provider, so this benchmark always uses mock providers.
The code under test (circuit breakers, ordered fallback, mid-stream continuation) is the real
implementation; only the providers are fake. Results describe the failover logic, not any vendor.

    python -m bench.run_failover --requests 1000

Strategies:
  no failover     the primary provider only, one attempt
  plain retry     the primary provider up to three times (what a naive client does)
  failover chain  primary, then two other providers, with circuit breakers
Scenarios vary which provider fails and how. Streaming scenarios cut the stream mid-answer and
compare ending the stream with an error against continuing on another provider.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from llmrouter.config import parse_config
from llmrouter.errors import AllProvidersFailed, ProviderError
from llmrouter.failover import BreakerBoard, FailoverExecutor
from llmrouter.providers import MockProvider
from llmrouter.types import Message

from .report import banner, md_table, wilson

ASK = [Message("user", "My lucky number is 42."), Message("user", "What is my lucky number?")]

SCENARIOS = {
    "primary rate-limits 30%": {"A": {"fail_rate": 0.3, "fail_kinds": ["rate_limit"]}},
    "primary flaky 30%, backup 10%": {"A": {"fail_rate": 0.3, "fail_kinds": ["server", "timeout"]},
                                      "B": {"fail_rate": 0.1, "fail_kinds": ["server"]}},
    "primary down for good": {"A": {"down": True}},
    "every provider 30% flaky": {k: {"fail_rate": 0.3, "fail_kinds": ["server", "rate_limit"]} for k in "ABC"},
}
STREAM_SCENARIO = {"A": {"midstream_cut_rate": 0.3}}


class VirtualClock:
    """Breaker cooldowns run on simulated time: one request arrives per simulated second.

    Without this the whole benchmark finishes in well under a second of real time, so a breaker
    that opened would never get to half-open and the results would reflect the clock, not the logic.
    """

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def tick(self) -> None:
        self.t += 1.0


def build(strategy: str, faults: dict, seed: int, midstream: str = "continue"):
    providers_raw = {k: {"type": "mock", "options": {"mode": "recall", "seed": seed + i,
                                                     **{kk: vv for kk, vv in faults.get(k, {}).items() if kk != "down"}}}
                     for i, k in enumerate("ABC")}
    models = [{"id": f"{k}/m", "provider": k, "name": "m", "strength": 0.5, "context_window": 8000,
               "price_in": 1, "price_out": 1} for k in "ABC"]
    failover = {"max_attempts": 1 if strategy == "no failover" else 3, "midstream": midstream,
                "failure_threshold": 10**9 if strategy == "plain retry" else 3, "cooldown_s": 30}
    cfg = parse_config({"providers": providers_raw, "models": models, "failover": failover})
    providers = {k: MockProvider(cfg.providers[k]) for k in "ABC"}
    for k, f in faults.items():
        providers[k].down = bool(f.get("down"))
    clock = VirtualClock()
    ex = FailoverExecutor(providers, cfg, BreakerBoard(failover["failure_threshold"], 30, clock=clock))
    m = cfg.models
    candidates = {"no failover": [m["A/m"]], "plain retry": [m["A/m"]] * 3,
                  "failover chain": [m["A/m"], m["B/m"], m["C/m"]]}[strategy]
    return ex, providers, candidates, clock


async def run_nonstream(strategy: str, faults: dict, n: int, seed: int) -> dict:
    ex, providers, candidates, clock = build(strategy, faults, seed)
    ok, attempts = 0, []
    for _ in range(n):
        clock.tick()
        try:
            res = await ex.complete(candidates, lambda spec: ASK)
            ok += res.completion.text == "Your lucky number is 42."
            attempts.append(len(res.attempts))
        except (AllProvidersFailed, ProviderError) as exc:
            attempts.append(len(getattr(exc, "attempts", [])) or 1)
    return {"ok": ok, "n": n, "attempts": attempts, "calls": sum(p.calls for p in providers.values())}


async def run_stream(midstream: str, n: int, seed: int) -> dict:
    ex, providers, candidates, clock = build("failover chain", STREAM_SCENARIO, seed, midstream)
    ok, seams = 0, 0
    for _ in range(n):
        clock.tick()
        run = ex.stream(candidates, lambda spec: ASK)
        try:
            async for _ in run.events():
                pass
        except (AllProvidersFailed, ProviderError):
            continue
        ok += 1
        seams += run.seams
    return {"ok": ok, "n": n, "seams": seams}


async def main_async(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, raw = [], {}
    for scenario, faults in SCENARIOS.items():
        for strategy in ("no failover", "plain retry", "failover chain"):
            r = await run_nonstream(strategy, faults, args.requests, args.seed)
            lo, hi = wilson(r["ok"], r["n"])
            att = r["attempts"]
            rows.append([scenario, strategy, f"{r['ok'] / r['n']:.3f} ({lo:.2f}-{hi:.2f})",
                         f"{sum(att) / len(att):.2f}", max(att), r["calls"]])
            raw[f"{scenario} / {strategy}"] = {k: v for k, v in r.items() if k != "attempts"}
    stream_rows = []
    for policy, label in (("error", "end the stream with an error"), ("continue", "continue on another provider")):
        r = await run_stream(policy, args.requests, args.seed)
        lo, hi = wilson(r["ok"], r["n"])
        stream_rows.append([label, f"{r['ok'] / r['n']:.3f} ({lo:.2f}-{hi:.2f})", r["seams"]])
        raw[f"stream / {policy}"] = r
    lines = ["# Failover benchmark", "", banner(True, True),
             "> Fault-injected mock providers: this measures the failover logic, not any real vendor.", "",
             f"{args.requests} requests per cell, seed {args.seed}, one request per simulated second, "
             f"circuit breakers open after 3 consecutive failures for 30 simulated seconds.", "",
             md_table(["scenario", "strategy", "success rate (95% CI)", "mean attempts", "max attempts",
                       "provider calls"], rows), "",
             "A failed attempt costs one provider round trip, so attempts per request stand in for added latency.", "",
             "## Streaming: primary cuts the stream mid-answer 30% of the time", "",
             md_table(["policy", "streams completed (95% CI)", "continued mid-answer (seams)"], stream_rows), ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--requests", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="bench/results/failover")
    return asyncio.run(main_async(p.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
