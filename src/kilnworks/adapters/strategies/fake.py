from collections.abc import Sequence
from uuid import UUID

from kilnworks.core.ports import DatasetStore
from kilnworks.core.strategies import (
    Availability,
    CostEstimate,
    Dataset,
    Evidence,
    IndexReport,
    SourceItem,
    StrategyAnswer,
    StrategyTraits,
)


class _NoIndexStrategy:
    """Shared no-op indexing for the fake strategies."""

    def availability(self) -> Availability:
        return Availability(ok=True)

    def estimate(self, items: Sequence[SourceItem], limit: int = 8) -> CostEstimate:
        return CostEstimate()

    def index(self, dataset: Dataset, items: Sequence[SourceItem]) -> IndexReport:
        return IndexReport()

    def add(self, dataset: Dataset, items: Sequence[SourceItem]) -> IndexReport:
        return IndexReport()

    def remove(self, dataset: Dataset, document_ids: Sequence[UUID]) -> None:
        return None

    def drop(self, dataset: Dataset) -> None:
        return None


class FakeEchoStrategy(_NoIndexStrategy):
    """Answers with the full text of the document sharing the most words with the question."""

    name = "fake-echo"
    traits = StrategyTraits(enforces_acl=False)

    def __init__(self, datasets: DatasetStore):
        self._datasets = datasets

    def answer(
        self,
        dataset: Dataset,
        question: str,
        principals: Sequence[str],
        limit: int = 8,
        source_ids: Sequence[UUID] | None = None,
    ) -> StrategyAnswer:
        items = self._datasets.items(dataset.id)
        if not items:
            return StrategyAnswer(text="")
        words = set(question.lower().split())
        # max() keeps the first of equal scores; items arrive ordered by title.
        best = max(items, key=lambda item: len(words & set(item.text.lower().split())))
        evidence = Evidence(
            document_id=best.document_id,
            source_uri=best.source_uri,
            title=best.title,
            text=best.text,
        )
        return StrategyAnswer(text=best.text, evidence=[evidence])


class FakeBlankStrategy(_NoIndexStrategy):
    name = "fake-blank"
    traits = StrategyTraits(enforces_acl=True)

    def answer(
        self,
        dataset: Dataset,
        question: str,
        principals: Sequence[str],
        limit: int = 8,
        source_ids: Sequence[UUID] | None = None,
    ) -> StrategyAnswer:
        return StrategyAnswer(text="I don't know.")
