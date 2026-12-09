"""A small learned difficulty model: logistic regression over hashed words and a few numeric features.

Label: 1 if the cheap model failed the task, 0 if it succeeded. The output is P(hard), used as the
difficulty score. Pure Python on purpose, so the project has no heavy ML dependency and the
training run is reproducible from a seed. Train it on graded benchmark runs, then evaluate on
tasks it has not seen.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Optional

from ..tokens import estimate_tokens
from .features import _CODE, _CONSTRAINT, _MATH, _REASONING
from .features import heuristic_difficulty
from ..memory.retrieval import tokenize

DIM = 2048
_NUMERIC = 6


def featurize(text: str) -> dict[int, float]:
    """Sparse feature vector: hashed unigrams and bigrams plus a handful of numeric signals."""
    feats: dict[int, float] = {}
    words = tokenize(text)
    for w in words:
        idx = _hash(w)
        feats[idx] = feats.get(idx, 0.0) + 1.0
    for a, b in zip(words, words[1:]):
        idx = _hash(a + " " + b)
        feats[idx] = feats.get(idx, 0.0) + 1.0
    norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
    feats = {i: v / norm for i, v in feats.items()}
    tokens = estimate_tokens(text)
    numeric = [
        min(tokens / 600.0, 1.0),
        1.0 if _CODE.search(text) else 0.0,
        min(len(_REASONING.findall(text)) / 3.0, 1.0),
        1.0 if _MATH.search(text) else 0.0,
        min(len(_CONSTRAINT.findall(text)) / 3.0, 1.0),
        heuristic_difficulty(text),
    ]
    for j, v in enumerate(numeric):
        feats[DIM + j] = v
    return feats


def _hash(token: str) -> int:
    h = 2166136261  # FNV-1a, stable across Python runs (unlike the built-in hash)
    for ch in token.encode("utf-8"):
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h % DIM


class LearnedDifficulty:
    def __init__(self, weights: Optional[dict[int, float]] = None, bias: float = 0.0) -> None:
        self.weights: dict[int, float] = weights or {}
        self.bias = bias

    def predict(self, text: str) -> float:
        z = self.bias + sum(self.weights.get(i, 0.0) * v for i, v in featurize(text).items())
        return 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))

    def fit(
        self,
        examples: list[tuple[str, int]],
        epochs: int = 30,
        lr: float = 0.5,
        l2: float = 1e-4,
        seed: int = 0,
    ) -> "LearnedDifficulty":
        rng = random.Random(seed)
        data = [(featurize(t), y) for t, y in examples]
        # Start the bias at the base rate so the first epochs are not spent learning it.
        positive = sum(y for _, y in data)
        if data and 0 < positive < len(data):
            self.bias = math.log(positive / (len(data) - positive))
        for epoch in range(epochs):
            rng.shuffle(data)
            step = lr / (1.0 + 0.1 * epoch)
            for feats, y in data:
                z = self.bias + sum(self.weights.get(i, 0.0) * v for i, v in feats.items())
                p = 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))
                err = p - y
                for i, v in feats.items():
                    w = self.weights.get(i, 0.0)
                    self.weights[i] = w - step * (err * v + l2 * w)
                self.bias -= step * err
        return self

    def save(self, path: str | Path) -> None:
        payload = {"dim": DIM, "bias": self.bias, "weights": {str(i): w for i, w in self.weights.items() if abs(w) > 1e-6}}
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LearnedDifficulty":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("dim") != DIM:
            raise ValueError("weights were trained with a different feature size")
        return cls({int(i): w for i, w in data["weights"].items()}, float(data["bias"]))


def accuracy(model: LearnedDifficulty, examples: list[tuple[str, int]]) -> float:
    if not examples:
        return 0.0
    hits = sum((model.predict(t) >= 0.5) == bool(y) for t, y in examples)
    return hits / len(examples)
