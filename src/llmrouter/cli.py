"""Command line: serve the proxy, check the configuration, read stats, train the learned router."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import ConfigError, load_config


def load_dotenv(path: str = ".env") -> None:
    """Minimal .env reader so the project needs no extra dependency. Existing variables win."""
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    print(f"config: {args.config}")
    for p in cfg.providers.values():
        state = "ready" if p.enabled else f"missing {p.api_key_env}"
        print(f"  provider {p.name:<12} {p.type:<14} {state}")
    print("models:")
    for m in cfg.models.values():
        usable = m.enabled and cfg.providers[m.provider].enabled
        print(f"  {m.id:<32} strength {m.strength:.2f}  ${m.price_in}/{m.price_out} per 1M in/out  "
              f"{'usable' if usable else 'unavailable'}")
    if not cfg.prices_verified:
        print("\nWARNING: prices_verified is false. Cost figures use placeholder prices and must not be quoted.")
    if not cfg.active_models():
        print("\nERROR: no usable models. Set at least one provider API key (see .env.example).")
        return 1
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server import create_app

    cfg = load_config(args.config)
    if not cfg.active_models():
        print("No usable models: set an API key for at least one provider (see .env.example).", file=sys.stderr)
        return 1
    if not cfg.prices_verified:
        print("note: prices_verified is false, so reported costs use placeholder prices.", file=sys.stderr)
    app = create_app(config=cfg)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    from .decisionlog import DecisionLog

    cfg = load_config(args.config)
    print(json.dumps(DecisionLog(cfg.log_db).summary(), indent=2))
    return 0


def cmd_train_router(args: argparse.Namespace) -> int:
    from .routing.learned import LearnedDifficulty, accuracy

    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    examples = [(r["prompt"], int(r["label"])) for r in rows]  # label 1 = the cheap model failed
    if len(examples) < 20:
        print("need at least 20 labelled examples", file=sys.stderr)
        return 1
    split = int(len(examples) * (1 - args.holdout))
    train, test = examples[:split], examples[split:]
    model = LearnedDifficulty().fit(train, epochs=args.epochs, seed=args.seed)
    model.save(args.out)
    print(f"trained on {len(train)} examples; held-out accuracy {accuracy(model, test):.3f} on {len(test)}")
    print(f"weights written to {args.out}; set router.strategy: learned and router.learned_weights: {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llmrouter", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def with_config(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default=os.environ.get("LLMROUTER_CONFIG", "config.yaml"))

    p = sub.add_parser("serve", help="run the OpenAI-compatible proxy")
    with_config(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("check", help="show which providers and models are usable")
    with_config(p)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("stats", help="print a summary of logged requests")
    with_config(p)
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("train-router", help="train the learned difficulty model from graded runs")
    p.add_argument("--data", required=True, help="JSONL with prompt and label (1 = cheap model failed)")
    p.add_argument("--out", default="router_weights.json")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--holdout", type=float, default=0.2)
    p.set_defaults(func=cmd_train_router)

    args = parser.parse_args(argv)
    load_dotenv()
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
