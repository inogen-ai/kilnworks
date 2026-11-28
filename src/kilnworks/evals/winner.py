"""Decide which retrieval strategy wins an eval comparison."""

import math
from collections.abc import Sequence

from pydantic import BaseModel


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(centre - half, 0.0), min(centre + half, 1.0))


def paired_margin(leader: Sequence[bool], other: Sequence[bool], z: float = 1.96) -> float:
    if len(leader) != len(other):
        raise ValueError("correct lists must have the same length")
    n = len(leader)
    if n == 0:
        return 0.0
    b = sum(1 for x, y in zip(leader, other) if x and not y)
    c = sum(1 for x, y in zip(leader, other) if y and not x)
    return z * math.sqrt(max(b + c - (b - c) ** 2 / n, 0)) / n


class Candidate(BaseModel):
    name: str
    correct: list[bool]
    cost_per_question: float | None
    median_seconds: float


class Decision(BaseModel):
    winner: str | None
    tied: list[str]
    clear: bool
    reason: str  # "quality" | "baseline" | "cost" | "speed" | "none"
    excluded: dict[str, str]


def _accuracy(c: Candidate) -> float:
    return sum(c.correct) / len(c.correct) if c.correct else 0.0


def choose_winner(
    candidates: Sequence[Candidate],
    max_cost_per_question: float | None = None,
    baseline: str = "vector",
) -> Decision:
    if len({len(c.correct) for c in candidates}) > 1:
        raise ValueError("all candidates must have the same number of questions")

    excluded: dict[str, str] = {}
    kept: list[Candidate] = []
    for c in candidates:
        cost = c.cost_per_question
        if max_cost_per_question is not None and cost is not None and cost > max_cost_per_question:
            excluded[c.name] = f"over budget: ${cost:.4f} per question"
        else:
            kept.append(c)
    if not kept:
        return Decision(winner=None, tied=[], clear=False, reason="none", excluded=excluded)

    leader = kept[0]
    for c in kept[1:]:
        if _accuracy(c) > _accuracy(leader):
            leader = c
    tied = [
        c
        for c in kept
        if c is leader
        or _accuracy(leader) - _accuracy(c) <= paired_margin(leader.correct, c.correct)
    ]
    names = [c.name for c in tied]
    if len(tied) == 1:
        return Decision(
            winner=leader.name, tied=names, clear=True, reason="quality", excluded=excluded
        )

    def decide(winner: str, reason: str) -> Decision:
        return Decision(winner=winner, tied=names, clear=False, reason=reason, excluded=excluded)

    if baseline in names:
        return decide(baseline, "baseline")
    priced = [c for c in tied if c.cost_per_question is not None]
    unpriced = len(priced) < len(tied)
    if len({c.cost_per_question for c in priced}) > 1 or (priced and unpriced):
        cheapest = min(priced, key=lambda c: (c.cost_per_question, c.median_seconds))
        return decide(cheapest.name, "cost")
    return decide(min(tied, key=lambda c: c.median_seconds).name, "speed")
