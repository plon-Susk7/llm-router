"""Memory benchmark: does compressed context keep earlier facts that the user later asks about?

Each synthetic conversation plants a few facts early, runs many filler turns, then asks about
each fact. The same stored conversation is turned into a prompt three ways, all given the same
token budget except the first:
  full history   everything, every time (the accuracy ceiling and the token-cost floor to beat)
  truncated      only the newest turns that fit the budget (the naive way to fit a context window)
  memory         this project's context builder (stated facts, retrieval, rolling summary, recent turns)

    python -m bench.run_memory --sim                       # recall mock: tests the builder, not a model
    python -m bench.run_memory --config config.yaml --model groq/llama-3.1-8b-instant --style natural

Styles: "recall" facts are phrased "My X is Y." (pinned by the builder, and the only style the
simulated model can read). "natural" facts are phrased as ordinary sentences, so they are NOT
pinned and the builder must recover them by retrieval or summary, which is the harder, more
realistic case. A vendor switch needs no special handling here: memory is vendor-neutral, and
the outage-switch test in tests/test_gateway.py covers that path end to end.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

from llmrouter.cli import load_dotenv
from llmrouter.config import MemoryConfig, load_config, parse_config
from llmrouter.memory import (
    ContextBuilder,
    ExtractiveSummarizer,
    SessionStore,
    build_full_history,
    build_truncated,
    refresh_summary,
)
from llmrouter.providers import MockProvider, build_providers
from llmrouter.tokens import estimate_messages_tokens
from llmrouter.types import Message

from .common import Budget, BudgetExceeded, CachingProvider, ResponseCache
from .report import banner, md_table, wilson

COLORS = ["teal", "crimson", "amber", "violet", "olive", "indigo", "coral"]
CITIES = ["Lisbon", "Osaka", "Nairobi", "Quito", "Tallinn", "Hanoi", "Valparaiso"]
PETS = ["Biscuit", "Orion", "Pepper", "Juniper", "Waffles", "Nimbus", "Clover"]
CODENAMES = ["Falcon", "Granite", "Willow", "Cobalt", "Saffron", "Harbor", "Ember"]
TOPICS = ["gardening", "photography", "budget travel", "home brewing", "chess openings", "birdwatching",
          "bread baking", "mountain biking", "watercolour painting", "podcast editing"]


def fact_pool(style: str, rng: random.Random) -> list[tuple[str, str, str]]:
    """(statement, question, expected value) triples."""
    color, city, pet, code = rng.choice(COLORS), rng.choice(CITIES), rng.choice(PETS), rng.choice(CODENAMES)
    num = str(rng.randint(100, 999))
    if style == "recall":
        return [
            (f"My favorite color is {color}.", "What is my favorite color?", color),
            (f"My home city is {city}.", "What is my home city?", city),
            (f"My pet name is {pet}.", "What is my pet name?", pet),
            (f"My project codename is {code}.", "What is my project codename?", code),
            (f"My locker number is {num}.", "What is my locker number?", num),
        ]
    return [
        (f"By the way, I was born in {city}.", "Which city was I born in?", city),
        (f"We named the dog {pet} after a cartoon.", "What did we name the dog?", pet),
        (f"The launch is codenamed {code} internally.", "What is the internal codename of the launch?", code),
        (f"I always paint my office walls {color}.", "What colour are my office walls?", color),
        (f"My gym locker is number {num} on the left.", "What is my gym locker number?", num),
    ]


def conversation(rng: random.Random, turns: int, facts: list[tuple[str, str, str]]) -> list[Message]:
    plant_at = sorted(rng.sample(range(1, max(2, turns // 3)), min(len(facts), max(2, turns // 3) - 1)))
    msgs: list[Message] = []
    queue = list(facts)
    for t in range(turns):
        topic, n = rng.choice(TOPICS), rng.randint(3, 6)
        if t in plant_at and queue:
            user = queue.pop(0)[0]
            reply = "Thanks for telling me. I will keep that in mind."
        else:
            user = (f"Can you suggest {n} ideas for a relaxed weekend of {topic}, and mention one thing "
                    f"beginners often get wrong? Keep it practical, topic {t}.")
            reply = (f"Sure. For {topic} here are a few options. "
                     + "Start small, keep notes, and review what worked afterwards. " * 3)
        msgs.append(Message("user", user))
        msgs.append(Message("assistant", reply))
    return msgs


async def answer(provider, model_name: str, prompt: list[Message]) -> str:
    return (await provider.complete(model_name, prompt, max_tokens=60, temperature=0)).text


async def run(args: argparse.Namespace) -> int:
    if args.sim:
        cfg = parse_config({"providers": {"sim": {"type": "mock", "options": {"mode": "recall"}}},
                            "models": [{"id": "sim/m", "provider": "sim", "name": "m", "strength": 0.5,
                                        "context_window": 100000}]})
        provider, model_name = MockProvider(cfg.providers["sim"]), "m"
        if args.style != "recall":
            print("the simulated model only understands --style recall", file=sys.stderr)
            return 1
    else:
        cfg = load_config(args.config)
        spec = cfg.models.get(args.model or "")
        if spec is None:
            print(f"--model must be one of: {', '.join(cfg.models)}", file=sys.stderr)
            return 1
        providers = build_providers(cfg)
        if spec.provider not in providers:
            print(f"provider '{spec.provider}' has no API key set", file=sys.stderr)
            return 1
        budget = Budget(args.max_requests)
        provider = CachingProvider(providers[spec.provider], ResponseCache(args.cache), budget, args.min_interval)
        model_name = spec.name

    mem_cfg = MemoryConfig(max_prompt_tokens=args.budget)
    summarizer = ExtractiveSummarizer()
    rng = random.Random(args.seed)
    stats = {s: {"ok": 0, "n": 0, "q_tokens": 0, "all_tokens": 0} for s in ("full history", "truncated", "memory")}
    partial = False
    try:
        for c in range(args.convos):
            facts = fact_pool(args.style, rng)[: args.facts]
            msgs = conversation(rng, args.turns, facts)
            store = SessionStore()
            sid = f"c{c}"
            store.ensure_session(sid)
            store.set_system_text(sid, "You are a helpful assistant.")
            builder = ContextBuilder(store, mem_cfg)
            for i in range(0, len(msgs), 2):  # replay turn by turn, counting what each strategy would send
                store.append(sid, [msgs[i]])
                full = build_full_history(store, sid)
                trunc = build_truncated(store, sid, args.budget)
                built = builder.build(sid)
                stats["full history"]["all_tokens"] += estimate_messages_tokens(full)
                stats["truncated"]["all_tokens"] += estimate_messages_tokens(trunc)
                stats["memory"]["all_tokens"] += built.prompt_tokens
                store.append(sid, [msgs[i + 1]])
                if built.compressed:
                    await refresh_summary(store, summarizer, sid, built.recent_start, mem_cfg.summary_max_tokens)
            base = len(store.messages(sid))
            for _, question, expected in facts:
                store.append(sid, [Message("user", question)])
                prompts = {
                    "full history": build_full_history(store, sid),
                    "truncated": build_truncated(store, sid, args.budget),
                    "memory": builder.build(sid).messages,
                }
                for name, prompt in prompts.items():
                    reply = await answer(provider, model_name, prompt)
                    stats[name]["ok"] += expected.lower() in reply.lower()
                    stats[name]["n"] += 1
                    stats[name]["q_tokens"] += estimate_messages_tokens(prompt)
                store.truncate(sid, base)
    except BudgetExceeded as exc:
        partial = True
        print(f"stopped early: {exc}", file=sys.stderr)

    rows = []
    full_all = stats["full history"]["all_tokens"] or 1
    for name, s in stats.items():
        if not s["n"]:
            continue
        lo, hi = wilson(s["ok"], s["n"])
        rows.append([name, f"{s['ok'] / s['n']:.3f} ({lo:.2f}-{hi:.2f})", s["n"],
                     f"{s['q_tokens'] / s['n']:.0f}", f"{s['all_tokens']:,}", f"{s['all_tokens'] / full_all:.0%}"])
    lines = ["# Memory benchmark", "", banner(args.sim, True), ""]
    if args.sim:
        lines += ["> The simulated model reads facts from its prompt by pattern, so this only checks that the "
                  "context builder keeps the facts. It is not a measurement of any real model.", ""]
    if partial:
        lines += ["> **PARTIAL RUN**: stopped at the live request cap.", ""]
    lines += [f"{args.convos} conversations x {args.turns} turns, {args.facts} facts each, style `{args.style}`, "
              f"prompt budget {args.budget} tokens, seed {args.seed}.", "",
              md_table(["strategy", "answers correct (95% CI)", "questions", "prompt tokens at question time",
                        "total prompt tokens over all turns", "vs full history"], rows), ""]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--model", help="model id from the config to answer the questions (live runs)")
    p.add_argument("--sim", action="store_true")
    p.add_argument("--style", choices=["recall", "natural"], default="recall")
    p.add_argument("--convos", type=int, default=10)
    p.add_argument("--turns", type=int, default=50)
    p.add_argument("--facts", type=int, default=5)
    p.add_argument("--budget", type=int, default=1200, help="prompt token budget for truncated and memory")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="bench/results/memory")
    p.add_argument("--cache", default="bench/cache/responses.db")
    p.add_argument("--max-requests", type=int, default=None)
    p.add_argument("--min-interval", type=float, default=2.0)
    args = p.parse_args(argv)
    load_dotenv()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
