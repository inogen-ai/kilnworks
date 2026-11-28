import itertools
import math

import pytest

from kilnworks.evals.winner import (
    Candidate,
    Decision,
    choose_winner,
    paired_margin,
    wilson_interval,
)

LEADER = [True] * 30 + [False] * 10  # 30/40
OTHER = [True] * 24 + [False] * 6 + [True] * 4 + [False] * 6  # 28/40, b=6 c=4


def _c(name, n_correct=None, cost=None, seconds=1.0, correct=None):
    if correct is None:
        correct = [True] * n_correct + [False] * (40 - n_correct)
    return Candidate(name=name, correct=correct, cost_per_question=cost, median_seconds=seconds)


def test_wilson_interval_known_value():
    lo, hi = wilson_interval(30, 40)
    assert lo == pytest.approx(0.598, abs=0.005)
    assert hi == pytest.approx(0.858, abs=0.005)


def test_wilson_interval_empty():
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_paired_margin_known_values():
    assert paired_margin(LEADER, OTHER) == pytest.approx(1.96 * math.sqrt(9.9) / 40)


def test_paired_margin_empty_and_mismatch():
    assert paired_margin([], []) == 0.0
    with pytest.raises(ValueError):
        paired_margin([True], [True, False])


def test_clear_winner():
    d = choose_winner([_c("vector", 20), _c("hybrid", 40)])
    assert (d.winner, d.clear, d.reason, d.tied) == ("hybrid", True, "quality", ["hybrid"])


def test_tie_including_baseline_goes_to_baseline():
    d = choose_winner(
        [_c("hybrid", correct=LEADER, cost=0.001), _c("vector", correct=OTHER, cost=0.01)]
    )
    assert (d.winner, d.clear, d.reason) == ("vector", False, "baseline")
    assert d.tied == ["hybrid", "vector"]


def test_tie_without_baseline_goes_to_cheapest():
    d = choose_winner(
        [
            _c("a", correct=LEADER, cost=0.03),
            _c("b", correct=OTHER, cost=0.02),
            _c("c", correct=OTHER, cost=0.01),
        ]
    )
    assert (d.winner, d.clear, d.reason) == ("c", False, "cost")


def test_tie_with_equal_cost_goes_to_fastest():
    d = choose_winner(
        [
            _c("a", correct=LEADER, cost=0.01, seconds=2.0),
            _c("b", correct=OTHER, cost=0.01, seconds=1.0),
        ]
    )
    assert (d.winner, d.clear, d.reason) == ("b", False, "speed")


def test_unpriced_candidate_cannot_win_on_cost():
    d = choose_winner([_c("a", correct=LEADER, cost=None), _c("b", correct=OTHER, cost=0.01)])
    assert (d.winner, d.reason) == ("b", "cost")


def test_all_tied_unpriced_goes_to_fastest():
    d = choose_winner(
        [
            _c("a", correct=LEADER, seconds=3.0),
            _c("b", correct=OTHER, seconds=1.5),
        ]
    )
    assert (d.winner, d.clear, d.reason) == ("b", False, "speed")


def test_over_budget_candidate_is_excluded_with_reason():
    d = choose_winner(
        [_c("a", 40, cost=0.5), _c("b", correct=OTHER, cost=0.01), _c("c", 10)],
        max_cost_per_question=0.1,
    )
    assert d.excluded == {"a": "over budget: $0.5000 per question"}
    assert d.winner == "b"
    assert "a" not in d.tied


def test_everyone_over_budget_gives_no_winner():
    d = choose_winner([_c("a", 40, cost=0.5), _c("b", 30, cost=0.2)], max_cost_per_question=0.1)
    assert d == Decision(
        winner=None,
        tied=[],
        clear=False,
        reason="none",
        excluded={
            "a": "over budget: $0.5000 per question",
            "b": "over budget: $0.2000 per question",
        },
    )


def test_identical_results_are_tied():
    d = choose_winner([_c("a", 30, seconds=2.0), _c("b", 30, seconds=1.0)])
    assert d.tied == ["a", "b"]
    assert (d.winner, d.clear, d.reason) == ("b", False, "speed")


def test_no_candidates():
    d = choose_winner([])
    assert (d.winner, d.tied, d.clear, d.reason) == (None, [], False, "none")


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        choose_winner([_c("a", 10), _c("b", correct=[True] * 5)])


def test_cost_tie_break_between_equally_cheap_goes_to_the_faster():
    d = choose_winner(
        [
            _c("a", correct=LEADER, cost=0.01, seconds=3.0),
            _c("b", correct=OTHER, cost=0.01, seconds=1.0),
            _c("c", correct=OTHER, cost=0.02, seconds=0.5),
        ]
    )
    assert (d.winner, d.clear, d.reason) == ("b", False, "cost")


def test_unpriced_candidate_is_not_excluded_by_the_budget():
    d = choose_winner([_c("a", 20, cost=0.01), _c("b", 40, cost=None)], max_cost_per_question=0)
    assert "b" not in d.excluded
    assert (d.winner, d.reason) == ("b", "quality")
    assert d.excluded == {"a": "over budget: $0.0100 per question"}


def test_baseline_over_budget_cannot_win_a_tie():
    d = choose_winner(
        [_c("vector", correct=LEADER, cost=1.0), _c("hybrid", correct=OTHER, cost=0.1)],
        max_cost_per_question=0.5,
    )
    assert "vector" in d.excluded
    assert d.winner == "hybrid"


def test_baseline_not_in_the_tie_falls_to_cost():
    d = choose_winner(
        [
            _c("vector", 10, cost=0.001),
            _c("a", correct=LEADER, cost=0.03),
            _c("b", correct=OTHER, cost=0.02),
        ]
    )
    assert "vector" not in d.tied
    assert (d.winner, d.reason) == ("b", "cost")


def test_tie_goes_to_a_custom_baseline():
    d = choose_winner(
        [_c("vector", correct=LEADER, cost=0.001), _c("hybrid", correct=OTHER, cost=0.01)],
        baseline="hybrid",
    )
    assert (d.winner, d.reason) == ("hybrid", "baseline")


@pytest.mark.parametrize(
    "candidates",
    [
        [_c("a", 10), _c("b", 25), _c("c", 40), _c("d", 5)],
        [
            _c("a", correct=LEADER, cost=0.03),
            _c("b", correct=OTHER, cost=0.02, seconds=2.0),
            _c("c", correct=OTHER, cost=0.02, seconds=1.0),
            _c("d", 5, cost=0.001),
        ],
    ],
    ids=["clear-winner", "cost-tie-break"],
)
def test_input_order_does_not_change_the_winner(candidates):
    winners = {choose_winner(list(order)).winner for order in itertools.permutations(candidates)}
    assert len(winners) == 1
