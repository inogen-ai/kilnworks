import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel

from kilnworks.core.errors import UnknownStrategy
from kilnworks.core.models import Citation, RetrievedChunk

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
