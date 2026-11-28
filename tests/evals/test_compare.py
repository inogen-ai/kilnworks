from collections.abc import Sequence
from uuid import uuid4

import pytest

from kilnworks.adapters.strategies.fake import FakeBlankStrategy, FakeEchoStrategy
from kilnworks.core.errors import DatasetNotReady, ProviderError, UnknownStrategy
from kilnworks.core.strategies import (
    Availability,
    CostEstimate,
    Evidence,
    IndexReport,
    SourceItem,
    StrategyAnswer,
    StrategyIndexError,
    StrategyManager,
    StrategyRegistry,
    StrategyTraits,
    TokenUsage,
)
from kilnworks.costmeter.prices import PriceTable
from kilnworks.evals.compare import Comparator, Skipped
from kilnworks.evals.dataset import EvalCase
from kilnworks.evals.judge import SubstringJudge, Verdict
from kilnworks.evals.report import render_table
from tests.support import InMemoryDatasets

TEXTS = {
    "alpha": "alpha glaze fires at cone ten",
    "beta": "beta clay shrinks twelve percent",
    "gamma": "gamma kiln needs three phase power",
    "delta": "delta slip is mixed overnight",
}
QUESTIONS = {
    "alpha": ("how does alpha glaze fire", "cone ten"),
    "beta": ("how much does beta clay shrink", "twelve percent"),
    "gamma": ("what does gamma kiln need", "three phase"),
    "delta": ("when is delta slip made", "mixed overnight"),
}
SMALL_SET = "Only 4 questions: results are indicative only."
SELF_JUDGED = (
    "The answering model graded its own answers; set KILNWORKS_JUDGE_PROVIDER and "
    "KILNWORKS_JUDGE_MODEL for an independent judge."
)


class ScriptedStrategy:
    """Answers each question from `answers`; records index/drop/answer calls."""

    def __init__(
        self,
        name: str,
        answers: dict[str, str],
        usage: Sequence[TokenUsage] = (),
        enforces_acl: bool = True,
        available: bool = True,
        reason: str = "",
        index_usage: Sequence[TokenUsage] = (),
        estimate: CostEstimate | None = None,
        fail_on: str | None = None,
        index_error: StrategyIndexError | None = None,
    ):
        self.name = name
        self.traits = StrategyTraits(enforces_acl=enforces_acl)
        self._answers = answers
        self._usage = list(usage)
        self._available = available
        self._reason = reason
        self._index_usage = list(index_usage)
        self._estimate = estimate or CostEstimate()
        self._fail_on = fail_on
        self._index_error = index_error
        self.index_calls = 0
        self.drop_calls = 0
        self.added: list[list[str]] = []
        self.principals: list[list[str]] = []

    def availability(self) -> Availability:
        return Availability(ok=self._available, reason=self._reason)

    def estimate(self, items, limit=8) -> CostEstimate:
        return self._estimate

    def index(self, dataset, items) -> IndexReport:
        self.index_calls += 1
        if self._index_error is not None:
            raise self._index_error
        return IndexReport(documents=len(items), chunks=len(items), usage=self._index_usage)

    def add(self, dataset, items) -> IndexReport:
        self.added.append([item.title for item in items])
        return IndexReport(documents=len(items), usage=self._index_usage)

    def remove(self, dataset, document_ids) -> None:
        return None

    def drop(self, dataset) -> None:
        self.drop_calls += 1

    def answer(self, dataset, question, principals, limit=8, source_ids=None):
        self.principals.append(list(principals))
        if question == self._fail_on:
            raise ProviderError("scripted", "boom")
        text = self._answers.get(question, "I don't know.")
        evidence = [
            Evidence(document_id=uuid4(), source_uri=f"file://{t}", title=t, text=TEXTS[t])
            for t in TEXTS
            if text in TEXTS[t]
        ]
        return StrategyAnswer(text=text, evidence=evidence, usage=self._usage)


class RecordingCost:
    def __init__(self):
        self.events = []

    def record_cost(self, kind, model, input_tokens, output_tokens, context, user_id=None):
        self.events.append((kind, model, input_tokens, output_tokens, context, user_id))


class UsageJudge(SubstringJudge):
    """SubstringJudge that reports a fixed usage for every verdict."""

    def __init__(self, self_judged: bool = False):
        self.self_judged = self_judged
        self.evidence: list[str] = []

    def correct(self, question, expected, answer):
        verdict = super().correct(question, expected, answer)
        usage = TokenUsage(kind="chat", model="j", input_tokens=10, output_tokens=1)
        return Verdict(passed=verdict.passed, usage=usage)

    def faithful(self, evidence_text, answer):
        self.evidence.append(evidence_text)
        usage = TokenUsage(kind="chat", model="j", input_tokens=20, output_tokens=2)
        return Verdict(passed=True, usage=usage)


def _datasets(tags: dict[str, list[str]] | None = None, items: bool = True) -> InMemoryDatasets:
    datasets = InMemoryDatasets()
    if items:
        for title, text in TEXTS.items():
            datasets.add_item(
                "default",
                SourceItem(
                    document_id=uuid4(),
                    source_uri=f"file://{title}",
                    title=title,
                    text=text,
                    acl_tags=(tags or {}).get(title, ["staff"]),
                ),
            )
    return datasets


def _cases(types: dict[str, str] | None = None) -> list[EvalCase]:
    return [
        EvalCase(
            question=question,
            expected_sources=[title],
            expected_answer=expected,
            question_type=(types or {}).get(title, "lookup"),
        )
        for title, (question, expected) in QUESTIONS.items()
    ]


def _right() -> dict[str, str]:
    return {question: TEXTS[title] for title, (question, _) in QUESTIONS.items()}


def _comparator(datasets, strategies, judge=None, prices=None, cost=None) -> Comparator:
    registry = StrategyRegistry(strategies)
    return Comparator(
        StrategyManager(registry, datasets),
        registry,
        datasets,
        judge or SubstringJudge(),
        prices or PriceTable({}),
        cost,
    )


def test_best_strategy_wins_and_scores_are_computed():
    datasets = _datasets()
    comparator = _comparator(datasets, [FakeBlankStrategy(), FakeEchoStrategy(datasets)])
    comparison = comparator.run("default", _cases())
    by_name = {r.strategy: r for r in comparison.results}
    assert [r.strategy for r in comparison.results] == ["fake-blank", "fake-echo"]
    assert comparison.decision.winner == "fake-echo"
    assert by_name["fake-echo"].correctness == 1.0 and by_name["fake-blank"].correctness == 0.0
    assert by_name["fake-echo"].source_hit_rate == 1.0
    assert by_name["fake-blank"].source_hit_rate == 0.0
    assert by_name["fake-echo"].faithfulness == 1.0
    assert by_name["fake-echo"].correctness_interval[1] == 1.0
    assert comparison.dataset == "default" and comparison.cases == 4
    assert comparison.applied is False
    assert len(by_name["fake-echo"].questions) == 4
    assert all(q.correct for q in by_name["fake-echo"].questions)


def test_by_type_breakdown():
    datasets = _datasets()
    types = {"alpha": "lookup", "beta": "lookup", "gamma": "multi_hop", "delta": "multi_hop"}
    answers = {QUESTIONS[t][0]: TEXTS[t] for t in ("alpha", "beta")}
    comparator = _comparator(datasets, [ScriptedStrategy("a", answers)])
    [result] = comparator.run("default", _cases(types)).results
    assert result.by_type == {"lookup": 1.0, "multi_hop": 0.0}
    assert [q.question_type for q in result.questions] == [
        "lookup",
        "lookup",
        "multi_hop",
        "multi_hop",
    ]


def test_unavailable_strategy_is_skipped_with_reason():
    datasets = _datasets()
    off = ScriptedStrategy("off", {}, available=False, reason="needs the 'gpu' extra")
    on = ScriptedStrategy("on", _right())
    comparison = _comparator(datasets, [off, on]).run("default", _cases())
    assert comparison.skipped == [Skipped(strategy="off", reason="needs the 'gpu' extra")]
    assert [r.strategy for r in comparison.results] == ["on"]
    assert off.index_calls == 0


def test_unknown_strategy_is_an_error():
    datasets = _datasets()
    with pytest.raises(UnknownStrategy):
        _comparator(datasets, [ScriptedStrategy("a", {})]).run("default", _cases(), ["nope"])


def test_no_runnable_strategy_is_an_error():
    datasets = _datasets()
    strategies = [
        ScriptedStrategy("a", {}, available=False, reason="no key"),
        ScriptedStrategy("b", {}, available=False, reason="no gpu"),
    ]
    with pytest.raises(ValueError) as exc_info:
        _comparator(datasets, strategies).run("default", _cases())
    assert str(exc_info.value) == "no strategy can run on this dataset: a: no key; b: no gpu"


def test_missing_expected_answer_is_an_error():
    datasets = _datasets()
    comparator = _comparator(datasets, [ScriptedStrategy("a", {})])
    cases = _cases()
    cases[1].expected_answer = ""
    cases[2].expected_answer = "  "
    with pytest.raises(ValueError) as exc_info:
        comparator.run("default", cases)
    assert str(exc_info.value) == (
        "2 question(s) have no expected_answer; compare needs a reference answer for every question"
    )
    with pytest.raises(ValueError, match="^no questions$"):
        comparator.run("default", [])


def test_empty_dataset_is_an_error():
    datasets = _datasets(items=False)
    vector = ScriptedStrategy("vector", {})
    with pytest.raises(DatasetNotReady, match="^dataset 'default' has no documents$"):
        _comparator(datasets, [vector]).run("default", _cases())
    assert vector.principals == []


def test_built_indexes_are_dropped_and_active_is_untouched_without_apply():
    datasets = _datasets()
    a, b = ScriptedStrategy("a", {}), ScriptedStrategy("b", _right())
    lines: list[str] = []
    comparison = _comparator(datasets, [a, b]).run("default", _cases(), progress=lines.append)
    assert comparison.decision.winner == "b" and comparison.applied is False
    assert (a.index_calls, a.drop_calls, b.index_calls, b.drop_calls) == (1, 1, 1, 1)
    dataset = datasets.get("default")
    assert dataset.active_strategy == "vector" and dataset.maintained_strategies == ["vector"]
    assert lines == [
        "Indexing a...",
        "Asking 4 questions with a...",
        "Indexing b...",
        "Asking 4 questions with b...",
    ]


def test_maintained_strategy_is_neither_rebuilt_nor_dropped():
    datasets = _datasets()
    vector, b = ScriptedStrategy("vector", _right()), ScriptedStrategy("b", {})
    comparison = _comparator(datasets, [vector, b]).run("default", _cases())
    assert (vector.index_calls, vector.drop_calls) == (0, 0)
    assert (b.index_calls, b.drop_calls) == (1, 1)
    result = comparison.results[0]
    assert result.index == IndexReport() and result.index_cost == 0.0


def test_apply_activates_winner_and_keeps_its_index():
    datasets = _datasets()
    vector, b = ScriptedStrategy("vector", {}), ScriptedStrategy("b", _right())
    comparison = _comparator(datasets, [vector, b]).run("default", _cases(), apply=True)
    assert comparison.applied is True
    dataset = datasets.get("default")
    assert dataset.active_strategy == "b" and dataset.maintained_strategies == ["b"]
    assert b.drop_calls == 0
    assert vector.drop_calls == 1


def test_apply_blocked_by_permission_rule_adds_warning():
    datasets = _datasets(tags={"alpha": ["admin"]})
    vector = ScriptedStrategy("vector", {})
    b = ScriptedStrategy("b", _right(), enforces_acl=False)
    comparison = _comparator(datasets, [vector, b]).run("default", _cases(), apply=True)
    blocker = (
        "'b' cannot enforce per-document permissions and this dataset's documents carry "
        "2 different sets of access tags"
    )
    assert comparison.decision.winner == "b" and comparison.applied is False
    assert comparison.results[1].deploy_blocker == blocker
    assert comparison.results[0].deploy_blocker is None
    assert comparison.warnings[-1] == f"Winner b was not applied: {blocker}"
    assert datasets.get("default").active_strategy == "vector"
    assert b.drop_calls == 1 and vector.drop_calls == 0


def test_apply_without_a_winner_applies_nothing():
    datasets = _datasets()
    usage = [TokenUsage(kind="chat", model="m", input_tokens=1_000_000)]
    a = ScriptedStrategy("a", _right(), usage=usage)
    comparison = _comparator(datasets, [a], prices=PriceTable({"m": (1.0, 0.0)})).run(
        "default", _cases(), apply=True, max_cost_per_question=0.5
    )
    assert comparison.decision.winner is None and comparison.applied is False
    assert not any(w.startswith("Winner") for w in comparison.warnings)
    assert a.drop_calls == 1


def test_failure_midway_drops_built_indexes_and_leaves_active_unchanged():
    datasets = _datasets()
    a = ScriptedStrategy("a", _right())
    b = ScriptedStrategy("b", _right(), fail_on=QUESTIONS["gamma"][0])
    with pytest.raises(ProviderError):
        _comparator(datasets, [a, b]).run("default", _cases(), apply=True)
    assert a.drop_calls == 1 and b.drop_calls == 1
    assert datasets.get("default").active_strategy == "vector"


def test_failed_drop_during_cleanup_does_not_mask_the_error():
    class BadDrop(ScriptedStrategy):
        def drop(self, dataset):
            super().drop(dataset)
            raise RuntimeError("drop failed")

    datasets = _datasets()
    a = BadDrop("a", _right())
    b = ScriptedStrategy("b", _right(), fail_on=QUESTIONS["alpha"][0])
    with pytest.raises(ProviderError):
        _comparator(datasets, [a, b]).run("default", _cases())
    assert a.drop_calls == 1 and b.drop_calls == 1


def test_index_error_usage_is_recorded_then_raised():
    datasets = _datasets()
    cost = RecordingCost()
    usage = [TokenUsage(kind="chat", model="m", input_tokens=5, output_tokens=3)]
    a = ScriptedStrategy("a", {}, index_error=StrategyIndexError("half done", usage))
    with pytest.raises(StrategyIndexError):
        _comparator(datasets, [a], cost=cost).run("default", _cases())
    assert cost.events == [("chat", "m", 5, 3, "eval", None)]
    assert a.drop_calls == 1


def test_costs_use_the_price_table_and_unpriced_adds_warning():
    datasets = _datasets()
    prices = PriceTable({"m": (1.0, 2.0), "j": (100.0, 100.0)})
    a = ScriptedStrategy(
        "a",
        _right(),
        usage=[TokenUsage(kind="chat", model="m", input_tokens=1000, output_tokens=500)],
        index_usage=[TokenUsage(kind="embedding", model="m", input_tokens=2000)],
    )
    b = ScriptedStrategy("b", {}, usage=[TokenUsage(kind="chat", model="mystery", input_tokens=10)])
    comparison = _comparator(datasets, [a, b], judge=UsageJudge(), prices=prices).run(
        "default", _cases(), max_cost_per_question=0.001
    )
    ra, rb = comparison.results
    assert ra.cost_per_question == pytest.approx(0.002)  # judge usage is not charged
    assert ra.index_cost == pytest.approx(0.002)
    assert rb.cost_per_question is None and rb.index_cost == 0.0
    assert comparison.decision.excluded == {"a": "over budget: $0.0020 per question"}
    assert comparison.warnings == [
        SMALL_SET,
        "b used a model with no known price: its cost is shown as unpriced and was not "
        "budget-checked.",
    ]


def test_usage_is_recorded_with_eval_context():
    datasets = _datasets()
    cost = RecordingCost()
    judge = UsageJudge()
    a = ScriptedStrategy(
        "a",
        _right(),
        usage=[
            TokenUsage(kind="chat", model="m", input_tokens=7, output_tokens=3),
            TokenUsage(kind="embedding", model="e", input_tokens=0, output_tokens=0),
        ],
        index_usage=[TokenUsage(kind="embedding", model="e", input_tokens=50)],
    )
    _comparator(datasets, [a], judge=judge, cost=cost).run("default", _cases())
    assert cost.events[0] == ("embedding", "e", 50, 0, "eval", None)
    rest = cost.events[1:]
    assert rest.count(("chat", "m", 7, 3, "eval", None)) == 4
    assert rest.count(("chat", "j", 10, 1, "eval", None)) == 4
    assert rest.count(("chat", "j", 20, 2, "eval", None)) == 4
    assert len(rest) == 12  # the zero-token entry is skipped
    assert judge.evidence[0] == f"[1] (alpha) {TEXTS['alpha']}"


def test_default_principals_cover_every_tag_in_the_dataset():
    datasets = _datasets(tags={"alpha": ["staff", "admin"], "beta": ["public"]})
    a = ScriptedStrategy("a", _right())
    _comparator(datasets, [a]).run("default", _cases())
    assert a.principals[0] == ["admin", "public", "staff"]
    b = ScriptedStrategy("b", _right())
    _comparator(datasets, [b]).run("default", _cases(), principals=["x"])
    assert b.principals[0] == ["x"]


def test_small_set_and_self_judged_warnings_in_order():
    datasets = _datasets(tags={"alpha": ["admin"]})
    vector = ScriptedStrategy("vector", {})
    b = ScriptedStrategy(
        "b",
        _right(),
        enforces_acl=False,
        usage=[TokenUsage(kind="chat", model="mystery", input_tokens=1)],
    )
    comparison = _comparator(datasets, [vector, b], judge=UsageJudge(self_judged=True)).run(
        "default", _cases(), apply=True
    )
    assert comparison.warnings == [
        SMALL_SET,
        SELF_JUDGED,
        "b used a model with no known price: its cost is shown as unpriced and was not "
        "budget-checked.",
        "Winner b was not applied: 'b' cannot enforce per-document permissions and this "
        "dataset's documents carry 2 different sets of access tags",
    ]


def test_preview_lists_runnable_skipped_and_estimate():
    datasets = _datasets()
    estimate = CostEstimate(
        index=[TokenUsage(kind="embedding", model="m", input_tokens=1000)],
        per_question=[TokenUsage(kind="chat", model="m", input_tokens=100)],
    )
    vector = ScriptedStrategy("vector", {}, estimate=estimate)
    b = ScriptedStrategy("b", {}, estimate=estimate)
    c = ScriptedStrategy("c", {}, available=False, reason="no key")
    comparator = _comparator(datasets, [vector, b, c], prices=PriceTable({"m": (1.0, 0.0)}))
    preview = comparator.preview("default", n_questions=10)
    assert preview.runnable == ["vector", "b"]
    assert preview.skipped == [Skipped(strategy="c", reason="no key")]
    assert preview.documents == 4
    # vector is maintained: no index cost; b: index 0.001 + 10 * 0.0001 each
    assert preview.estimated_cost == pytest.approx(0.003)
    assert comparator.preview("default", ["b"], n_questions=1).estimated_cost == pytest.approx(
        0.0011
    )
    assert _comparator(datasets, [vector, b]).preview("default").estimated_cost is None
    nothing = _comparator(datasets, [c]).preview("default")
    assert nothing.runnable == [] and nothing.estimated_cost == 0.0
    with pytest.raises(UnknownStrategy):
        comparator.preview("default", ["nope"])


def test_apply_that_fails_dropping_the_old_index_keeps_the_new_one():
    class BadDrop(ScriptedStrategy):
        def drop(self, dataset):
            super().drop(dataset)
            raise RuntimeError("drop failed")

    datasets = _datasets()
    vector, b = BadDrop("vector", {}), ScriptedStrategy("b", _right())
    with pytest.raises(RuntimeError, match="drop failed"):
        _comparator(datasets, [vector, b]).run("default", _cases(), apply=True)
    assert datasets.get("default").active_strategy == "b"
    assert b.drop_calls == 0


def _late_item() -> SourceItem:
    return SourceItem(
        document_id=uuid4(), source_uri="file://late", title="late",
        text="late arrival", acl_tags=["staff"],
    )


def test_apply_adds_documents_ingested_during_the_run_and_records_the_spend():
    class IngestDuringRun(ScriptedStrategy):
        def answer(self, dataset, question, principals, limit=8, source_ids=None):
            if not self.principals:
                datasets.add_item("default", _late_item())
            return super().answer(dataset, question, principals, limit, source_ids)

    datasets = _datasets()
    cost = RecordingCost()
    usage = [TokenUsage(kind="embedding", model="e", input_tokens=7)]
    vector = ScriptedStrategy("vector", {})
    b = IngestDuringRun("b", _right(), index_usage=usage)
    comparison = _comparator(datasets, [vector, b], cost=cost).run(
        "default", _cases(), apply=True
    )
    assert comparison.applied is True
    assert b.added == [["late"]]
    assert cost.events.count(("embedding", "e", 7, 0, "eval", None)) == 2  # build + reconcile
    assert datasets.get("default").active_strategy == "b"


def test_reconcile_index_error_usage_is_recorded_and_nothing_is_switched():
    class FailingAdd(ScriptedStrategy):
        def answer(self, dataset, question, principals, limit=8, source_ids=None):
            if not self.principals:
                datasets.add_item("default", _late_item())
            return super().answer(dataset, question, principals, limit, source_ids)

        def add(self, dataset, items):
            spent = [TokenUsage(kind="embedding", model="e", input_tokens=3)]
            raise StrategyIndexError("provider went away", spent)

    datasets = _datasets()
    cost = RecordingCost()
    vector = ScriptedStrategy("vector", {})
    b = FailingAdd("b", _right())
    with pytest.raises(StrategyIndexError):
        _comparator(datasets, [vector, b], cost=cost).run("default", _cases(), apply=True)
    assert ("embedding", "e", 3, 0, "eval", None) in cost.events
    assert datasets.get("default").active_strategy == "vector"
    assert b.drop_calls == 1 and vector.drop_calls == 0


def _on_hybrid(datasets: InMemoryDatasets) -> None:
    datasets.set_strategies(datasets.get("default").id, "hybrid", ["hybrid"])


def test_a_tie_goes_to_the_active_strategy_and_apply_changes_nothing():
    datasets = _datasets()
    _on_hybrid(datasets)
    vector, hybrid = ScriptedStrategy("vector", _right()), ScriptedStrategy("hybrid", _right())
    comparison = _comparator(datasets, [vector, hybrid]).run("default", _cases(), apply=True)
    assert (comparison.decision.winner, comparison.decision.reason) == ("hybrid", "baseline")
    assert comparison.applied is True
    assert (hybrid.index_calls, hybrid.drop_calls, hybrid.added) == (0, 0, [])
    assert (vector.index_calls, vector.drop_calls) == (1, 1)
    dataset = datasets.get("default")
    assert (dataset.active_strategy, dataset.maintained_strategies) == ("hybrid", ["hybrid"])
    assert "picked hybrid: no change needed" in render_table(comparison)


def _pre_upgrade(datasets: InMemoryDatasets, missing: int) -> None:
    datasets.missing[datasets.get("default").id] = missing


@pytest.mark.parametrize("with_text", [False, True])
def test_pre_upgrade_documents_are_refused_before_any_strategy_runs(with_text):
    datasets = _datasets(items=with_text)
    _pre_upgrade(datasets, 3)
    vector, b = ScriptedStrategy("vector", _right()), ScriptedStrategy("b", _right())
    comparator = _comparator(datasets, [vector, b])
    message = r"^3 document\(s\) in dataset 'default' were ingested before datasets existed"
    with pytest.raises(DatasetNotReady, match=message):
        comparator.preview("default", n_questions=4)
    with pytest.raises(DatasetNotReady, match=message):
        comparator.run("default", _cases())
    assert vector.principals == [] and b.principals == []
    assert b.index_calls == 0


def test_preview_refuses_an_empty_dataset():
    datasets = _datasets(items=False)
    with pytest.raises(DatasetNotReady, match="^dataset 'default' has no documents$"):
        _comparator(datasets, [ScriptedStrategy("vector", {})]).preview("default")
