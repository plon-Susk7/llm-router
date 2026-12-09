"""Lexical retrieval and fact pinning.

Version 1 deliberately avoids an embedding API: free tiers are small and an embedding call per
turn would spend the same quota the chat model needs. BM25 over a session's own older turns is
good enough to bring back the message that mentions "the Berlin deadline" when the user asks
about it, and it is deterministic, which keeps tests and benchmarks repeatable.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_WORD = re.compile(r"[a-z0-9']+")
_STOP = frozenset(
    "a an and are as at be but by for from had has have i if in is it its me my of on or our so "
    "that the their them then there they this to us was we were what when where which who will with you your".split()
)

# A user turn matching one of these states something the user expects to be remembered.
_PIN = re.compile(
    r"\b(remember|my [a-z][a-z ]{0,30} is|i am|i'm|i prefer|i like|i need|i want|call me|"
    r"always|never|please don't|do not|deadline|budget|name is|constraint|must)\b",
    re.IGNORECASE,
)


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1]


def is_pinned(role: str, content: str) -> bool:
    """User turns that state a fact, preference or constraint are never dropped by compression."""
    return role == "user" and bool(_PIN.search(content))


def bm25_rank(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[tuple[float, int]]:
    """Return (score, doc_index) for every doc with a positive score, best first."""
    q_terms = set(tokenize(query))
    if not q_terms or not docs:
        return []
    tokenized = [tokenize(d) for d in docs]
    avg_len = sum(len(t) for t in tokenized) / len(tokenized) or 1.0
    df: Counter[str] = Counter()
    for toks in tokenized:
        for term in set(toks) & q_terms:
            df[term] += 1
    n = len(docs)
    scored: list[tuple[float, int]] = []
    for i, toks in enumerate(tokenized):
        tf = Counter(toks)
        score = 0.0
        for term in q_terms:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            freq = tf[term]
            score += idf * freq * (k1 + 1) / (freq + k1 * (1 - b + b * len(toks) / avg_len))
        if score > 0:
            scored.append((score, i))
    scored.sort(key=lambda s: (-s[0], s[1]))
    return scored
