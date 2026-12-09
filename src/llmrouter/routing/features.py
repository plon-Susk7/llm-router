"""A transparent difficulty heuristic: how hard does this prompt look, from 0 (trivial) to 1.

It is a baseline, not a claim. The benchmark compares it against always-strongest,
always-cheapest and the learned router, and the weights below are meant to be argued with.
"""

from __future__ import annotations

import re

from ..tokens import estimate_tokens

_CODE = re.compile(r"```|\bdef \w+\(|\bclass \w+|\bfunction\b|\bSELECT\b.+\bFROM\b|=>|\bimport \w+|#include|</\w+>", re.I | re.S)
_REASONING = re.compile(
    r"\b(prove|derive|step[- ]by[- ]step|why|explain|compare|contrast|analy[sz]e|optimi[sz]e|debug|"
    r"design|trade-?offs?|evaluate|justify|refactor|implement|algorithm|complexity|architecture)\b",
    re.I,
)
_CONSTRAINT = re.compile(r"\b(exactly|at least|at most|no more than|must|only if|without using|unless)\b", re.I)
_STEPS = re.compile(r"(?:^|\n)\s*(?:\d+[.)]|[-*])\s+|\bthen\b|\bafter that\b|\bfinally\b", re.I)
_MATH = re.compile(r"[0-9]\s*[-+*/^=<>]\s*[0-9]|\b(sum|product|integral|derivative|probability|equation|solve)\b", re.I)


def explain(text: str, history_messages: int = 0) -> dict[str, float]:
    """The contribution of each signal, so a routing decision can be audited."""
    tokens = estimate_tokens(text)
    parts: dict[str, float] = {"base": 0.15}
    parts["length"] = min(tokens / 600.0, 1.0) * 0.25
    if _CODE.search(text):
        parts["code"] = 0.20
    n_reason = len(_REASONING.findall(text))
    if n_reason:
        parts["reasoning"] = min(n_reason * 0.08, 0.25)
    if _MATH.search(text):
        parts["math"] = 0.10
    n_steps = len(_STEPS.findall(text))
    if n_steps:
        parts["multi_step"] = min(n_steps * 0.05, 0.15)
    n_constraints = len(_CONSTRAINT.findall(text))
    if n_constraints:
        parts["constraints"] = min(n_constraints * 0.05, 0.10)
    if history_messages > 10:
        parts["long_chat"] = 0.05
    if tokens < 8 and n_reason == 0 and "code" not in parts:
        parts["short_simple"] = -0.10
    return parts


def heuristic_difficulty(text: str, history_messages: int = 0) -> float:
    return min(1.0, max(0.0, sum(explain(text, history_messages).values())))
