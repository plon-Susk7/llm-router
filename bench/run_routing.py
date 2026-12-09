"""Routing benchmark: cost versus accuracy for each routing strategy.

    python -m bench.run_routing --sim                       # simulated, no network
    python -m bench.run_routing --config config.yaml        # live: needs API keys; uses free-tier quota

Strategies compared on a held-out test set of generated tasks:
  strongest   every task goes to the strongest model (the accuracy ceiling, the cost ceiling)
  cheapest    every task goes to the cheapest model
  heuristic   difficulty heuristic, swept over a bias parameter
  learned     logistic regression trained on the cheapest model's results on a separate train set
With --per-model every model is also run alone on the test set, which shows how to calibrate
the `strength` values in the config and gives an oracle (cheapest correct model per task).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

from llmrouter.cli import load_dotenv
from llmrouter.config import load_config
from llmrouter.providers import build_providers
from llmrouter.routing import LearnedDifficulty, heuristic_difficulty

from .common import Budget, BudgetExceeded, CachingProvider, ResponseCache, evaluate, summarize
from .report import banner, cost_accuracy_chart, md_table, wilson
from .tasks import LEVELS, generate, split

_SIM_MARKER = re.compile(r"\s*<<sim:[^>]*>>")
BIASES = [-0.2, -0.1, 0.0, 0.1, 0.2, 0.3]


def strip_sim(text: str) -> str:
    """The router must never see the simulation's hidden answer key."""
    return _SIM_MARKER.sub("", text)


def heuristic_fn(text: str, n: int) -> float:
    return heuristic_difficulty(strip_sim(text), n)


def fmt_row(label: str, s: dict) -> list:
    lo, hi = wilson(s["correct"], s["n"])
    mix = ", ".join(f"{m.split('/')[-1]} {c}" for m, c in sorted(s["by_model"].items()))
    return [label, f"{s['accuracy']:.3f} ({lo:.2f}-{hi:.2f})", s["n"], s["errors"], f"{s['cost_per_1k']:.4f}", mix]


async def run(args: argparse.Namespace) -> int:
    cfg = load_config("bench/sim_config.yaml" if args.sim else args.config)
    providers = build_providers(cfg)
    budget = Budget(args.max_requests)
    if not args.sim:
        cache = ResponseCache(args.cache)
        providers = {n: CachingProvider(p, cache, budget, args.min_interval) for n, p in providers.items()}
        if not cfg.active_models():
            print("no usable models: set API keys (see .env.example) or use --sim", file=sys.stderr)
            return 1
    tasks = generate(args.n_per_level, args.seed)
    train, test = split(tasks, 0.5, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    summaries: list[tuple[str, dict, float | None]] = []
    series: dict[str, list[tuple[float, float]]] = {}
    ev = dict(sim=args.sim, max_tokens=args.max_tokens)
    partial = False

    async def go(label: str, rows_fn) -> list[dict]:
        rows = await rows_fn
        all_rows.extend(rows)
        s = summarize(rows)
        summaries.append((label, s, None))
        series.setdefault(label.split(" ")[0], []).append((s["cost_per_1k"], s["accuracy"]))
        print(f"{label:<28} acc {s['accuracy']:.3f}  cost/1k ${s['cost_per_1k']:.4f}")
        return rows

    try:
        await go("strongest", evaluate(cfg, providers, test, strategy="strongest", difficulty_fn=heuristic_fn, **ev))
        cheap_test = await go("cheapest", evaluate(cfg, providers, test, strategy="cheapest", difficulty_fn=heuristic_fn, **ev))
        for bias in BIASES:
            await go(f"heuristic bias={bias:+.1f}", evaluate(
                cfg, providers, test, strategy="heuristic", bias=bias, difficulty_fn=heuristic_fn,
                label=f"heuristic bias={bias:+.1f}", **ev))

        # learned router: labels come from the cheapest model on the TRAIN tasks only
        cheap_train = await evaluate(cfg, providers, train, strategy="cheapest", difficulty_fn=heuristic_fn, **ev)
        by_id = {r["task"]: r for r in cheap_train}
        examples = [(strip_sim(t.prompt_text(args.sim)), int(not by_id[t.id]["correct"])) for t in train]
        learned = LearnedDifficulty().fit(examples, epochs=40, seed=args.seed)
        learned.save(out / "router_weights.json")
        learned_fn = lambda text, n: learned.predict(strip_sim(text))  # noqa: E731
        for bias in BIASES:
            await go(f"learned bias={bias:+.1f}", evaluate(
                cfg, providers, test, strategy="learned", bias=bias, difficulty_fn=learned_fn,
                label=f"learned bias={bias:+.1f}", **ev))

        per_model: dict[str, list[dict]] = {}
        if args.per_model:
            for m in cfg.active_models():
                per_model[m.id] = await go(f"only {m.id}", evaluate(
                    cfg, providers, test, strategy="fixed", model=m.id, difficulty_fn=heuristic_fn,
                    label=f"only {m.id}", **ev))
    except BudgetExceeded as exc:
        partial = True
        print(f"stopped early: {exc}. Partial results are saved; rerun to continue (cached calls are free).",
              file=sys.stderr)
        per_model = {}

    # ----- write results -----
    with (out / "results.jsonl").open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r) + "\n")
    base = {l: s for l, s, _ in summaries}
    lines = [f"# Routing benchmark ({len(test)} test tasks, {len(train)} train tasks, seed {args.seed})", "",
             banner(args.sim, cfg.prices_verified), ""]
    if partial:
        lines += ["> **PARTIAL RUN**: stopped at the live request cap; later rows are missing.", ""]
    rows = [fmt_row(l, s) for l, s, _ in summaries]
    lines += [md_table(["strategy", "accuracy (95% CI)", "answered", "upstream errors", "list-price cost per 1k tasks (USD)", "model mix"], rows), ""]

    if "strongest" in base:
        top = base["strongest"]
        floor = top["accuracy"] - 0.02
        ok = [(l, s) for l, s in base.items() if l.startswith(("heuristic", "learned")) and s["accuracy"] >= floor]
        if ok and top["cost_per_1k"] > 0:
            label, best = min(ok, key=lambda x: x[1]["cost_per_1k"])
            saving = 1 - best["cost_per_1k"] / top["cost_per_1k"]
            lines += [f"Cheapest routed setting within 2 points of always-strongest: **{label}**, "
                      f"{saving:.0%} lower list-price cost at accuracy {best['accuracy']:.3f} "
                      f"versus {top['accuracy']:.3f}.", ""]
        else:
            lines += ["No routed setting came within 2 points of always-strongest accuracy.", ""]

    lines += [f"With {len(test)} test tasks each accuracy has a 95% interval about "
              f"+/-{1.96 * 0.5 / max(len(test), 1) ** 0.5:.2f} wide at worst, so gaps smaller than that are not "
              f"evidence of a real difference. Use more tasks before drawing conclusions.", ""]

    by_level = []
    for label in ("strongest", "cheapest"):
        sub = [r for r in all_rows if r["strategy"] == label]
        for level in LEVELS:
            lv = [r for r in sub if r["level"] == level]
            by_level.append([label, level, f"{sum(r['correct'] for r in lv)}/{len(lv)}"])
    lines += ["## Accuracy by difficulty level", "", md_table(["strategy", "level", "correct"], by_level), ""]

    if per_model:
        pm_rows = []
        for mid, rows_m in per_model.items():
            cells = [mid]
            for level in LEVELS:
                lv = [r for r in rows_m if r["level"] == level]
                cells.append(f"{sum(r['correct'] for r in lv)}/{len(lv)}")
            cells.append(f"{summarize(rows_m)['cost_per_1k']:.4f}")
            pm_rows.append(cells)
        lines += ["## Each model alone (use this to calibrate `strength` in the config)", "",
                  md_table(["model", *LEVELS, "cost per 1k"], pm_rows), ""]
        prices = {m.id: m for m in cfg.models.values()}
        oracle_cost, oracle_ok = 0.0, 0
        for t in test:
            solved = [(prices[mid].blended_price, mid) for mid, rows_m in per_model.items()
                      if next(r for r in rows_m if r["task"] == t.id)["correct"]]
            oracle_ok += bool(solved)
            pick = min(solved)[1] if solved else min(per_model, key=lambda k: prices[k].blended_price)
            oracle_cost += next(r for r in per_model[pick] if r["task"] == t.id)["cost_usd"]
        lines += [f"Oracle (cheapest correct model per task): accuracy {oracle_ok / len(test):.3f}, "
                  f"cost per 1k ${1000 * oracle_cost / len(test):.4f}. No router can beat this.", ""]

    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({
        "sim": args.sim, "seed": args.seed, "n_per_level": args.n_per_level,
        "prices_verified": cfg.prices_verified, "partial": partial,
        "live_requests": budget.used,
    }, indent=2), encoding="utf-8")
    chart = cost_accuracy_chart(out / "cost_vs_accuracy.png", series, "Cost versus accuracy by routing strategy", args.sim)
    print(f"\nwrote {out / 'summary.md'}" + (f" and {chart.name}" if chart else " (install matplotlib for the chart)"))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--sim", action="store_true", help="use bench/sim_config.yaml with the mock provider")
    p.add_argument("--n-per-level", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="bench/results/routing")
    p.add_argument("--cache", default="bench/cache/responses.db")
    p.add_argument("--max-requests", type=int, default=None, help="cap on live (uncached) requests")
    p.add_argument("--min-interval", type=float, default=2.0, help="seconds between live requests")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--per-model", action="store_true", help="also run each model alone (adds requests)")
    args = p.parse_args(argv)
    load_dotenv()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
