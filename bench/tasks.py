"""Procedurally generated tasks with programmatic checks, so no LLM judge is needed.

Three difficulty levels, each with several task kinds. Every task has a known answer computed
by plain Python, and a checker that extracts the model's final answer. Difficulty is by
construction (more steps, more distractors, more deduction), which makes the levels a fair
proxy for "how hard is this prompt", but they are synthetic: say so when reporting results.
"""

from __future__ import annotations

import itertools
import random
import re
from dataclasses import dataclass
from datetime import date, timedelta

INSTRUCTION = "Reply with only the final answer on a single line in the form ANSWER: <answer>."
WORDS = ["planet", "garden", "market", "window", "silver", "bridge", "forest", "rocket", "pencil", "button",
         "castle", "river", "island", "mirror", "candle", "harbor", "violin", "meadow", "lantern", "compass"]
PHRASES = ["the quick brown fox jumps over", "a stitch in time saves nine", "every cloud has a silver lining",
           "better late than never again", "curiosity killed the cat", "actions speak louder than words"]
NAMES = ["Ana", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun"]
ORDINALS = {2: "second", 3: "third", 4: "fourth"}
LEVELS = ("easy", "medium", "hard")
_SIM_RANGE = {"easy": (0.05, 0.30), "medium": (0.35, 0.60), "hard": (0.65, 0.95)}


@dataclass(frozen=True)
class Task:
    id: str
    level: str
    kind: str
    question: str
    answer: str
    nominal_difficulty: float  # used only by the simulated provider

    def prompt_text(self, sim: bool = False) -> str:
        text = f"{self.question}\n{INSTRUCTION}"
        if sim:
            text += f" <<sim:difficulty={self.nominal_difficulty:.3f};answer={self.answer}>>"
        return text

    def check(self, reply: str) -> bool:
        return answers_match(extract_answer(reply), self.answer)


def extract_answer(reply: str) -> str:
    found = re.findall(r"ANSWER:\s*(.+)", reply, flags=re.IGNORECASE)
    if found:
        return found[-1].strip()
    lines = [ln for ln in reply.strip().splitlines() if ln.strip()]
    return lines[-1].strip() if lines else ""


def _normalize(text: str) -> str:
    return text.strip().strip(".").strip("'\"`*").strip().lower()


def answers_match(got: str, expected: str) -> bool:
    a, b = _normalize(got), _normalize(expected)
    if a == b:
        return True
    try:
        return abs(float(a.replace(",", "")) - float(b.replace(",", ""))) < 1e-9
    except ValueError:
        return False


# ----- generators: each returns (question, answer) -----

def _add(rng: random.Random):
    a, b = rng.randint(10, 99), rng.randint(10, 99)
    return f"What is {a} + {b}?", str(a + b)


def _reverse(rng: random.Random):
    w = rng.choice(WORDS)
    return f"Reverse the word '{w}' letter by letter.", w[::-1]


def _next_term(rng: random.Random):
    start, step = rng.randint(1, 20), rng.randint(2, 9)
    seq = [start + step * i for i in range(5)]
    return f"What number comes next in the sequence {', '.join(map(str, seq))}, ...?", str(start + step * 5)


def _change(rng: random.Random):
    p, n, q, m = rng.randint(2, 9), rng.randint(3, 9), rng.randint(3, 12), rng.randint(2, 6)
    total = n * p + m * q
    bill = total + rng.randint(5, 30)
    return (f"Sam buys {n} pens at ${p} each and {m} notebooks at ${q} each, and pays with a ${bill} bill. "
            f"How many dollars of change does Sam get?"), str(bill - total)


def _median(rng: random.Random):
    nums = rng.sample(range(10, 100), 7)
    return f"What is the median of these numbers: {', '.join(map(str, nums))}?", str(sorted(nums)[3])


def _vowels(rng: random.Random):
    phrase = " ".join(rng.sample(WORDS, 5))
    return f"How many vowels (a, e, i, o, u) are in the phrase '{phrase}'?", str(sum(c in "aeiou" for c in phrase))


def _chain(rng: random.Random):
    a, b, c, d, e, f = (rng.randint(2, 15) for _ in range(6))
    return (f"Evaluate ({a} + {b}) * {c} - {d} * {e} + {f}, following the usual order of operations."), \
        str((a + b) * c - d * e + f)


def _order(rng: random.Random):
    people = rng.sample(NAMES, 5)  # people[0] is tallest
    clues = [f"{people[i]} is taller than {people[i + 1]}." for i in range(4)]
    rng.shuffle(clues)
    k = rng.choice([2, 3, 4])
    return (f"Five friends differ in height. Clues: {' '.join(clues)} "
            f"Who is the {ORDINALS[k]} tallest?"), people[k - 1]


_STEPS = {
    "reverse it": lambda s: s[::-1],
    "make it uppercase": lambda s: s.upper(),
    "remove every vowel": lambda s: re.sub(r"[aeiouAEIOU]", "", s),
    "drop its first letter": lambda s: s[1:],
    "write it twice in a row": lambda s: s + s,
    "sort its letters alphabetically": lambda s: "".join(sorted(s)),
    "replace every letter e with x": lambda s: s.replace("e", "x").replace("E", "X"),
}


def _compose(rng: random.Random):
    w = rng.choice(WORDS)
    chosen = rng.sample(list(_STEPS), 3)
    result = w
    for step in chosen:
        result = _STEPS[step](result)
    listed = ", then ".join(chosen)
    return f"Start with the word '{w}'. Apply these steps in order: {listed}. What is the final string?", result


def _bigmul(rng: random.Random):
    a, b = rng.randint(10_000, 99_999), rng.randint(1_000, 9_999)
    return f"Compute {a} * {b}.", str(a * b)


def _consistent(order: tuple[str, ...], clues: list[tuple[str, str]]) -> bool:
    pos = {name: i for i, name in enumerate(order)}
    return all(pos[a] < pos[b] for a, b in clues)  # earlier in `order` means taller


def _logic6(rng: random.Random):
    """Six people, clues between non-adjacent pairs too; clues are added until exactly one order fits."""
    people = rng.sample(NAMES, 6)  # people[0] is tallest
    pairs = list(itertools.combinations(range(6), 2))
    rng.shuffle(pairs)
    clues: list[tuple[str, str]] = []
    for i, j in pairs:
        clues.append((people[i], people[j]))
        solutions = sum(_consistent(p, clues) for p in itertools.permutations(people))
        if solutions == 1:
            break
    text = " ".join(f"{a} is taller than {b}." for a, b in clues)
    k = rng.choice([2, 3, 4, 5])
    ordinal = {2: "second", 3: "third", 4: "fourth", 5: "fifth"}[k]
    return f"Six friends differ in height, and no two are equally tall. Clues: {text} Who is the {ordinal} tallest?", people[k - 1]


def _date_math(rng: random.Random):
    start = date(2020, 1, 1) + timedelta(days=rng.randint(0, 2500))
    n = rng.randint(200, 900)
    target = start + timedelta(days=n)
    return (f"What day of the week is it {n} days after {start.isoformat()}? "
            f"Answer with the weekday name in English."), target.strftime("%A")


def _modexp(rng: random.Random):
    base, exp, mod = rng.randint(3, 19), rng.randint(40, 200), rng.choice([97, 101, 211, 257, 1009])
    return f"What is {base}^{exp} mod {mod}?", str(pow(base, exp, mod))


def _compose5(rng: random.Random):
    w = rng.choice(WORDS)
    chosen = rng.sample(list(_STEPS), 5)
    result = w
    for step in chosen:
        result = _STEPS[step](result)
    listed = ", then ".join(chosen)
    return f"Start with the word '{w}'. Apply these steps in order: {listed}. What is the final string?", result


GENERATORS = {
    "easy": [_add, _reverse, _next_term],
    "medium": [_change, _median, _vowels, _chain, _order, _compose],
    "hard": [_bigmul, _logic6, _date_math, _modexp, _compose5],
}


def generate(n_per_level: int, seed: int = 0) -> list[Task]:
    """Deterministic for a given (n_per_level, seed). Questions are unique within a level."""
    rng = random.Random(seed)
    tasks: list[Task] = []
    for level in LEVELS:
        seen: set[str] = set()
        low, high = _SIM_RANGE[level]
        i = 0
        attempts = 0
        while i < n_per_level:
            attempts += 1
            if attempts > 200 * max(n_per_level, 1):
                raise ValueError(f"cannot generate {n_per_level} unique '{level}' tasks; lower n_per_level")
            gen = GENERATORS[level][i % len(GENERATORS[level])]
            question, answer = gen(rng)
            if question in seen:
                continue
            seen.add(question)
            tasks.append(Task(f"{level}-{i:03d}", level, gen.__name__.lstrip("_"), question, answer,
                              round(rng.uniform(low, high), 3)))
            i += 1
    rng.shuffle(tasks)
    return tasks


def split(tasks: list[Task], train_fraction: float = 0.5, seed: int = 0) -> tuple[list[Task], list[Task]]:
    """Split by task, stratified by level, so no task is in both sets."""
    rng = random.Random(seed)
    train: list[Task] = []
    test: list[Task] = []
    for level in LEVELS:
        pool = [t for t in tasks if t.level == level]
        rng.shuffle(pool)
        cut = int(len(pool) * train_fraction)
        train += pool[:cut]
        test += pool[cut:]
    return train, test
