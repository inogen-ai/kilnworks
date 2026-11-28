"""Compare RAG strategies on one dataset with the same questions and a judge."""

import logging
import statistics
import time
from collections.abc import Callable, Iterable, Sequence

from pydantic import BaseModel

from kilnworks.core.ports import CostRecorder, DatasetStore
from kilnworks.core.strategies import (
    Dataset,
    Evidence,
    IndexReport,
    StrategyIndexError,
    StrategyManager,
    StrategyRegistry,
    TokenUsage,
)
from kilnworks.costmeter.prices import PriceTable
from kilnworks.evals.dataset import EvalCase
from kilnworks.evals.judge import Judge
from kilnworks.evals.winner import Candidate, Decision, choose_winner, wilson_interval

logger = logging.getLogger(__name__)

SMALL_SET_THRESHOLD = 30


class QuestionResult(BaseModel):
    question: str
    question_type: str
    answer_text: str
    correct: bool
    source_hit: bool
    faithful: bool
    seconds: float
    usage: list[TokenUsage]


class StrategyResult(BaseModel):
    strategy: str
    index: IndexReport
    questions: list[QuestionResult]
    correctness: float
    correctness_interval: tuple[float, float]
    source_hit_rate: float
    faithfulness: float
    median_seconds: float
    cost_per_question: float | None
    index_cost: float | None
    by_type: dict[str, float]  # question_type -> correctness
    deploy_blocker: str | None


class Skipped(BaseModel):
    strategy: str
    reason: str


class Preview(BaseModel):
    runnable: list[str]
    skipped: list[Skipped]
    documents: int
    estimated_cost: float | None  # index + questions, summed over runnable; None if unpriced


class Comparison(BaseModel):
    dataset: str
    cases: int
    results: list[StrategyResult]
    skipped: list[Skipped]
    decision: Decision
    applied: bool
    warnings: list[str]


def render_evidence(evidence: Sequence[Evidence]) -> str:
    return "\n\n".join(f"[{i}] ({e.title}) {e.text}" for i, e in enumerate(evidence, start=1))


def check_cases(cases: Sequence[EvalCase]) -> None:
    """Raise ValueError unless every question has a reference answer to judge against."""
    if not cases:
        raise ValueError("no questions")
    missing = sum(1 for case in cases if not case.expected_answer.strip())
    if missing:
        raise ValueError(
            f"{missing} question(s) have no expected_answer; compare needs a reference "
            "answer for every question"
        )


def no_runnable_message(skipped: Sequence[Skipped]) -> str:
    return "no strategy can run on this dataset: " + "; ".join(
        f"{s.strategy}: {s.reason}" for s in skipped
    )


def _rate(flags: Iterable[bool]) -> float:
    flags = list(flags)
    return sum(flags) / len(flags) if flags else 0.0


class Comparator:
    def __init__(
        self,
        manager: StrategyManager,
        registry: StrategyRegistry,
        datasets: DatasetStore,
        judge: Judge,
        prices: PriceTable,
        cost: CostRecorder | None = None,
    ):
        self._manager = manager
        self._registry = registry
        self._datasets = datasets
        self._judge = judge
        self._prices = prices
        self._cost = cost

    def _split(
        self, dataset: Dataset, strategies: Sequence[str] | None
    ) -> tuple[list[str], list[Skipped]]:
        names = list(strategies) if strategies is not None else self._registry.names()
        runnable: list[str] = []
        skipped: list[Skipped] = []
        for name in names:
            reason = self._manager.skip_reason(dataset, name)  # UnknownStrategy for bad names
            if reason:
                skipped.append(Skipped(strategy=name, reason=reason))
            else:
                runnable.append(name)
        return runnable, skipped

    def preview(
        self,
        dataset: str,
        strategies: Sequence[str] | None = None,
        n_questions: int = 0,
        limit: int = 8,
    ) -> Preview:
        ds = self._datasets.get(dataset)
        self._manager.check_ready(ds)
        runnable, skipped = self._split(ds, strategies)
        items = self._datasets.items(ds.id)
        estimated: float | None = 0.0
        for name in runnable:
            estimate = self._registry.get(name).estimate(items, limit)
            index = 0.0 if name in ds.maintained_strategies else self._prices.total(estimate.index)
            per_question = self._prices.total(estimate.per_question)
            if estimated is None or index is None or per_question is None:
                estimated = None
            else:
                estimated += index + n_questions * per_question
        return Preview(
            runnable=runnable, skipped=skipped, documents=len(items), estimated_cost=estimated
        )

    def run(
        self,
        dataset: str,
        cases: Sequence[EvalCase],
        strategies: Sequence[str] | None = None,
        limit: int = 8,
        principals: Sequence[str] | None = None,
        max_cost_per_question: float | None = None,
        apply: bool = False,
        progress: Callable[[str], None] | None = None,
    ) -> Comparison:
        check_cases(cases)
        ds = self._datasets.get(dataset)
        self._manager.check_ready(ds)
        runnable, skipped = self._split(ds, strategies)
        if not runnable:
            raise ValueError(no_runnable_message(skipped))
        if principals is None:
            tags: set[str] = set()
            for signature in self._datasets.acl_signatures(ds.id):
                tags.update(signature)
            principals = sorted(tags)
        say = progress or (lambda line: None)

        built: list[str] = []
        applied_winner: str | None = None
        try:
            results = [
                self._evaluate(ds, name, cases, principals, limit, built, say) for name in runnable
            ]
            decision = choose_winner(
                [
                    Candidate(
                        name=r.strategy,
                        correct=[q.correct for q in r.questions],
                        cost_per_question=r.cost_per_question,
                        median_seconds=r.median_seconds,
                    )
                    for r in results
                ],
                max_cost_per_question=max_cost_per_question,
                baseline=ds.active_strategy,
            )
            warnings = self._warnings(len(cases), results)
            winner = next((r for r in results if r.strategy == decision.winner), None)
            if apply and winner is not None:
                if winner.deploy_blocker is None:
                    try:
                        # Brings the index up to date with documents ingested meanwhile.
                        switched = self._manager.activate(ds, winner.strategy, already_built=True)
                    except StrategyIndexError as exc:
                        self._record(exc.usage)
                        raise
                    if switched is not None:
                        self._record(switched.usage)
                    applied_winner = winner.strategy
                else:
                    warnings.append(
                        f"Winner {winner.strategy} was not applied: {winner.deploy_blocker}"
                    )
        finally:
            for name in built:
                # activate() updates ds once the switch is stored, even if it then fails
                # dropping the old index; never drop the index the dataset now serves from.
                if name == ds.active_strategy:
                    continue
                try:
                    self._registry.get(name).drop(ds)
                except Exception:
                    logger.warning("could not drop the eval index of %r", name, exc_info=True)

        return Comparison(
            dataset=ds.name,
            cases=len(cases),
            results=results,
            skipped=skipped,
            decision=decision,
            applied=applied_winner is not None,
            warnings=warnings,
        )

    def _evaluate(
        self,
        ds: Dataset,
        name: str,
        cases: Sequence[EvalCase],
        principals: Sequence[str],
        limit: int,
        built: list[str],
        say: Callable[[str], None],
    ) -> StrategyResult:
        strategy = self._registry.get(name)
        index = IndexReport()
        if name not in ds.maintained_strategies:
            say(f"Indexing {name}...")
            built.append(name)  # before building, so a partial index is dropped too
            try:
                index = self._manager.build(ds, name)
            except StrategyIndexError as exc:
                self._record(exc.usage)
                raise
            self._record(index.usage)

        say(f"Asking {len(cases)} questions with {name}...")
        questions: list[QuestionResult] = []
        for case in cases:
            started = time.perf_counter()
            answer = strategy.answer(ds, case.question, principals, limit)
            seconds = time.perf_counter() - started
            self._record(answer.usage)
            correct = self._judge.correct(case.question, case.expected_answer, answer.text)
            faithful = self._judge.faithful(render_evidence(answer.evidence), answer.text)
            self._record(v.usage for v in (correct, faithful) if v.usage is not None)
            questions.append(
                QuestionResult(
                    question=case.question,
                    question_type=case.question_type,
                    answer_text=answer.text,
                    correct=correct.passed,
                    source_hit=bool(
                        {e.title for e in answer.evidence} & set(case.expected_sources)
                    ),
                    faithful=faithful.passed,
                    seconds=seconds,
                    usage=answer.usage,
                )
            )

        costs = [self._prices.total(q.usage) for q in questions]
        cost_per_question = None if any(c is None for c in costs) else statistics.mean(costs)
        n_correct = sum(q.correct for q in questions)
        by_type: dict[str, float] = {}
        for question_type in dict.fromkeys(q.question_type for q in questions):
            by_type[question_type] = _rate(
                q.correct for q in questions if q.question_type == question_type
            )
        return StrategyResult(
            strategy=name,
            index=index,
            questions=questions,
            correctness=n_correct / len(questions),
            correctness_interval=wilson_interval(n_correct, len(questions)),
            source_hit_rate=_rate(q.source_hit for q in questions),
            faithfulness=_rate(q.faithful for q in questions),
            median_seconds=statistics.median(q.seconds for q in questions),
            cost_per_question=cost_per_question,
            index_cost=self._prices.total(index.usage),
            by_type=by_type,
            deploy_blocker=self._manager.deploy_blocker(ds, name),
        )

    def _warnings(self, n_cases: int, results: Sequence[StrategyResult]) -> list[str]:
        warnings: list[str] = []
        if n_cases < SMALL_SET_THRESHOLD:
            warnings.append(f"Only {n_cases} questions: results are indicative only.")
        if self._judge.self_judged:
            warnings.append(
                "The answering model graded its own answers; set KILNWORKS_JUDGE_PROVIDER "
                "and KILNWORKS_JUDGE_MODEL for an independent judge."
            )
        for r in results:
            if r.cost_per_question is None or r.index_cost is None:
                warnings.append(
                    f"{r.strategy} used a model with no known price: its cost is shown as "
                    "unpriced and was not budget-checked."
                )
        return warnings

    def _record(self, usages: Iterable[TokenUsage]) -> None:
        if self._cost is None:
            return
        for usage in usages:
            if usage.input_tokens == 0 and usage.output_tokens == 0:
                continue
            self._cost.record_cost(
                usage.kind, usage.model, usage.input_tokens, usage.output_tokens, "eval"
            )
