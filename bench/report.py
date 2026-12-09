"""Small helpers for statistics, tables and charts shared by the benchmark scripts."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. Honest about small samples."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def banner(sim: bool, prices_verified: bool) -> str:
    lines = []
    if sim:
        lines.append("> **SIMULATED RESULTS.** These runs use a mock provider with a declared skill model. "
                     "They test the benchmark pipeline. They say nothing about real models and must not be quoted as measurements.")
    if not prices_verified:
        lines.append("> **UNVERIFIED PRICES.** Costs use placeholder prices from the example config. "
                     "Set real list prices and `prices_verified: true` before quoting any cost.")
    return "\n".join(lines)


def cost_accuracy_chart(path: Path, series: dict[str, list[tuple[float, float]]], title: str, sim: bool) -> Optional[Path]:
    """Cost (x) versus accuracy (y). Returns None when matplotlib is not installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, points in series.items():
        xs, ys = zip(*points)
        if len(points) > 1:
            ax.plot(xs, ys, marker="o", label=name)
        else:
            ax.scatter(xs, ys, s=70, label=name, zorder=3)
    ax.set_xlabel("list-price cost per 1,000 tasks (USD)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title + ("  [SIMULATED]" if sim else ""))
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
