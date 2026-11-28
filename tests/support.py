# `from __future__ import annotations` is load-bearing here: this module defines a class
# with a method named `list`, which shadows the builtin inside the class body, so a later
# `-> list[...]` annotation fails at import on Python 3.12/3.13 unless annotations are lazy.
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from uuid import UUID, uuid4

from kilnworks.adapters.llm.fake import FakeLLM
from kilnworks.core.errors import UnknownDataset
from kilnworks.core.models import RetrievedChunk
from kilnworks.core.query import QueryService, evidence_from
from kilnworks.core.strategies import (
    DATASET_NAME_RE,
    DEFAULT_DATASET,
    DEFAULT_DATASET_ID,
    Availability,
    CostEstimate,
    Dataset,
    IndexReport,
    SourceItem,
    StrategyAnswer,
    StrategyRegistry,
    StrategyTraits,
    TokenUsage,
)


class InMemoryDatasets:
    """DatasetStore over dicts, pre-seeded with the `default` dataset."""

    def __init__(self) -> None:
        default = Dataset(id=DEFAULT_DATASET_ID, name=DEFAULT_DATASET)
        self._by_name: dict[str, Dataset] = {DEFAULT_DATASET: default}
        self._items: dict[UUID, list[SourceItem]] = {DEFAULT_DATASET_ID: []}
        self.missing: dict[UUID, int] = {}

    def create(self, name: str) -> Dataset:
        if not DATASET_NAME_RE.match(name):
            raise ValueError(f"invalid dataset name {name!r}")
        if name in self._by_name:
            raise ValueError(f"dataset {name!r} already exists")
        dataset = Dataset(id=uuid4(), name=name)
        self._by_name[name] = dataset
        self._items[dataset.id] = []
        return dataset

    def get(self, name: str) -> Dataset:
        try:
            return self._by_name[name]
        except KeyError:
            raise UnknownDataset(f"unknown dataset {name!r}") from None

    def list(self) -> list[Dataset]:
        return list(self._by_name.values())

    def set_strategies(self, dataset_id: UUID, active: str, maintained: Sequence[str]) -> None:
        for dataset in self._by_name.values():
            if dataset.id == dataset_id:
                dataset.active_strategy = active
                dataset.maintained_strategies = list(maintained)
                return

    def items(self, dataset_id: UUID) -> list[SourceItem]:
        return sorted(self._items.get(dataset_id, []), key=lambda item: item.title)

    def missing_content(self, dataset_id: UUID) -> int:
        return self.missing.get(dataset_id, 0)

    def count_documents(self, dataset_id: UUID) -> int:
        return len(self._items.get(dataset_id, [])) + self.missing.get(dataset_id, 0)

    def acl_signatures(self, dataset_id: UUID) -> set[tuple[str, ...]]:
        return {tuple(sorted(item.acl_tags)) for item in self._items.get(dataset_id, [])}

    @contextmanager
    def lock(self, dataset_id: UUID) -> Iterator[None]:
        yield

    def add_item(self, dataset_name: str, item: SourceItem) -> None:
        self._items[self.get(dataset_name).id].append(item)


class StubRetriever:
    """A `RagStrategy` with `retrieve`: returns fixed results, records each call's
    `(principals, limit, source_ids)` in `.calls`."""

    def __init__(
        self,
        results: Sequence[RetrievedChunk],
        name: str = "vector",
        enforces_acl: bool = True,
        usage: Sequence[TokenUsage] = (),
    ):
        self.name = name
        self.traits = StrategyTraits(
            enforces_acl=enforces_acl,
            supports_source_filter=True,
            supports_streaming=True,
            supports_connectors=True,
        )
        self._results = list(results)
        self._usage = list(usage)
        self.calls: list[tuple] = []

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

    def retrieve(self, dataset, question, principals, limit=8, source_ids=None):
        self.calls.append((principals, limit, source_ids))
        return list(self._results), list(self._usage)

    def answer(self, dataset, question, principals, limit=8, source_ids=None):
        results, usage = self.retrieve(dataset, question, principals, limit, source_ids)
        return StrategyAnswer(text="", evidence=evidence_from(results), usage=usage)


def make_query_service(
    results: Sequence[RetrievedChunk] = (),
    llm=None,
    datasets: InMemoryDatasets | None = None,
    **kwargs,
) -> QueryService:
    """A QueryService over the `default` dataset whose active `vector` strategy is a
    `StubRetriever(results)`; reach it with `service._strategies.get("vector")`."""
    return QueryService(
        datasets if datasets is not None else InMemoryDatasets(),
        StrategyRegistry([StubRetriever(results)]),
        llm if llm is not None else FakeLLM(),
        **kwargs,
    )
