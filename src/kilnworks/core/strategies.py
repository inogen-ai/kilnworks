import hashlib
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol
from uuid import UUID

from pydantic import BaseModel

from kilnworks.core.errors import DatasetNotReady, StrategyNotDeployable, UnknownStrategy
from kilnworks.core.models import Citation, RetrievedChunk

if TYPE_CHECKING:
    from kilnworks.core.ports import DatasetStore

logger = logging.getLogger(__name__)

DEFAULT_DATASET = "default"
DEFAULT_DATASET_ID = UUID("00000000-0000-0000-0000-000000000001")
DATASET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")


class Dataset(BaseModel):
    id: UUID
    name: str
    active_strategy: str = "vector"
    maintained_strategies: list[str] = ["vector"]


class TokenUsage(BaseModel):
    kind: str  # "chat" | "embedding"
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class StrategyIndexError(Exception):
    """A strategy's indexing failed after it had already spent `usage`."""

    def __init__(self, message: str, usage: Sequence[TokenUsage] = ()):
        super().__init__(message)
        self.usage: list[TokenUsage] = list(usage)


class SourceItem(BaseModel):
    document_id: UUID
    source_uri: str
    title: str
    text: str
    acl_tags: list[str]
    original_path: str | None = None


@dataclass(frozen=True)
class StrategyTraits:
    enforces_acl: bool
    extra: str | None = None
    needs_gpu: bool = False
    needs_vision: bool = False
    needs_originals: bool = False
    llm_calls_at_index: bool = False
    supports_source_filter: bool = False
    supports_streaming: bool = False
    supports_connectors: bool = False


class Availability(BaseModel):
    ok: bool = True
    reason: str = ""


class CostEstimate(BaseModel):
    index: list[TokenUsage] = []
    per_question: list[TokenUsage] = []


class IndexReport(BaseModel):
    documents: int = 0
    chunks: int = 0
    usage: list[TokenUsage] = []
    seconds: float = 0.0


class Evidence(BaseModel):
    document_id: UUID
    source_uri: str
    title: str
    text: str
    locator: str | None = None


class StrategyAnswer(BaseModel):
    text: str
    evidence: list[Evidence] = []
    citations: list[Citation] = []
    usage: list[TokenUsage] = []
    model: str = ""


class RagStrategy(Protocol):
    name: str
    traits: StrategyTraits

    def availability(self) -> Availability: ...

    def estimate(self, items: Sequence[SourceItem], limit: int = 8) -> CostEstimate: ...

    # drop, then add all
    def index(self, dataset: Dataset, items: Sequence[SourceItem]) -> IndexReport: ...

    # replaces these documents' entries
    def add(self, dataset: Dataset, items: Sequence[SourceItem]) -> IndexReport: ...

    def remove(self, dataset: Dataset, document_ids: Sequence[UUID]) -> None: ...

    def answer(
        self,
        dataset: Dataset,
        question: str,
        principals: Sequence[str],
        limit: int = 8,
        source_ids: Sequence[UUID] | None = None,
    ) -> StrategyAnswer: ...

    def drop(self, dataset: Dataset) -> None: ...


class ChunkRetriever(Protocol):
    """Optional capability; QueryService uses it for streaming and connectors."""

    def retrieve(
        self,
        dataset: Dataset,
        question: str,
        principals: Sequence[str],
        limit: int = 8,
        source_ids: Sequence[UUID] | None = None,
    ) -> tuple[list[RetrievedChunk], list[TokenUsage]]: ...


class StrategyRegistry:
    def __init__(self, strategies: Sequence[RagStrategy]):
        self._by_name: dict[str, RagStrategy] = {}
        for strategy in strategies:
            if strategy.name in self._by_name:
                raise ValueError(f"duplicate strategy name {strategy.name!r}")
            self._by_name[strategy.name] = strategy

    def get(self, name: str) -> RagStrategy:
        try:
            return self._by_name[name]
        except KeyError:
            raise UnknownStrategy(
                f"unknown strategy {name!r}; available: {', '.join(self._by_name)}"
            ) from None

    def names(self) -> list[str]:
        return list(self._by_name)


class StrategyManager:
    """Builds a strategy's index for a dataset and switches the dataset to it."""

    def __init__(self, registry: StrategyRegistry, datasets: "DatasetStore"):
        self._registry = registry
        self._datasets = datasets
        # (dataset id, strategy) -> fingerprints of the documents its last build indexed
        self._snapshots: dict[tuple[UUID, str], dict[UUID, str]] = {}

    def skip_reason(self, dataset: Dataset, name: str) -> str | None:
        strategy = self._registry.get(name)
        availability = strategy.availability()
        if not availability.ok:
            return availability.reason
        if strategy.traits.needs_originals:
            missing = sum(
                1
                for item in self._datasets.items(dataset.id)
                if item.original_path is None or not Path(item.original_path).is_file()
            )
            if missing:
                return f"{missing} document(s) have no original file; re-ingest them"
        return None

    def deploy_blocker(self, dataset: Dataset, name: str) -> str | None:
        strategy = self._registry.get(name)
        if strategy.traits.enforces_acl:
            return None
        signatures = self._datasets.acl_signatures(dataset.id)
        if len(signatures) > 1:
            return (
                f"{name!r} cannot enforce per-document permissions and this dataset's "
                f"documents carry {len(signatures)} different sets of access tags"
            )
        return None

    def check(self, dataset: Dataset, name: str) -> None:
        """Raise StrategyNotDeployable / DatasetNotReady if `name` cannot be made active
        now. Readiness is only required when the strategy has to be built."""
        reason = self.skip_reason(dataset, name) or self.deploy_blocker(dataset, name)
        if reason:
            raise StrategyNotDeployable(reason)
        if name not in dataset.maintained_strategies:
            self.check_ready(dataset)

    def check_ready(self, dataset: Dataset) -> None:
        missing = self._datasets.missing_content(dataset.id)
        if missing > 0:
            raise DatasetNotReady(
                f"{missing} document(s) in dataset {dataset.name!r} were ingested before "
                "datasets existed and have no stored text; re-ingest them first"
            )
        if not self._datasets.items(dataset.id):
            raise DatasetNotReady(f"dataset {dataset.name!r} has no documents")

    def build(self, dataset: Dataset, name: str) -> IndexReport:
        strategy = self._registry.get(name)
        self.check_ready(dataset)
        items = self._datasets.items(dataset.id)
        report = strategy.index(dataset, items)
        self._snapshots[(dataset.id, name)] = _fingerprints(items)
        return report

    def activate(
        self, dataset: Dataset, name: str, already_built: bool = False
    ) -> IndexReport | None:
        """Switch `dataset` to `name`, building its index unless `already_built`. Inside
        the dataset lock the new index is first brought up to date with documents that
        were ingested, changed or removed since it was built."""
        self.check(dataset, name)
        previous = list(dataset.maintained_strategies)
        strategy = self._registry.get(name)
        report: IndexReport | None = None
        try:
            if not already_built and name not in previous:
                report = self.build(dataset, name)
            with self._datasets.lock(dataset.id):
                if name not in previous:
                    report = _combine(report, self._reconcile(dataset, strategy))
                self._datasets.set_strategies(dataset.id, name, [name])
        except Exception as exc:
            if isinstance(exc, StrategyIndexError) and report is not None:
                exc.usage[:0] = report.usage  # the build's spend must reach the ledger too
            if not already_built and name not in previous:
                try:
                    strategy.drop(dataset)
                except Exception:
                    logger.warning("could not drop partial index of %r", name, exc_info=True)
            raise
        dataset.active_strategy = name
        dataset.maintained_strategies = [name]
        for old in previous:
            if old != name:
                self._registry.get(old).drop(dataset)
        return report

    def _reconcile(self, dataset: Dataset, strategy: RagStrategy) -> IndexReport | None:
        """Called with the dataset locked: apply changes since `build` to the index."""
        snapshot = self._snapshots.pop((dataset.id, strategy.name), None)
        items = self._datasets.items(dataset.id)
        if snapshot is None:
            return strategy.index(dataset, items)
        current = _fingerprints(items)
        changed = [
            item for item in items if snapshot.get(item.document_id) != current[item.document_id]
        ]
        gone = [document_id for document_id in snapshot if document_id not in current]
        report: IndexReport | None = None
        if changed:
            report = strategy.add(dataset, changed)
        if gone:
            strategy.remove(dataset, gone)
        return report


def _fingerprints(items: Sequence[SourceItem]) -> dict[UUID, str]:
    """What an index built from `items` depends on, per document: its text and tags."""
    return {
        item.document_id: hashlib.sha256(
            json.dumps([item.text, sorted(item.acl_tags)]).encode()
        ).hexdigest()
        for item in items
    }


def _combine(first: IndexReport | None, second: IndexReport | None) -> IndexReport | None:
    if first is None or second is None:
        return first or second
    return IndexReport(
        documents=first.documents,
        chunks=first.chunks,
        usage=[*first.usage, *second.usage],
        seconds=first.seconds + second.seconds,
    )
