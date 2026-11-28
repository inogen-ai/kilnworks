# `from __future__ import annotations` is load-bearing here: this module defines a class
# with a method named `list`, which shadows the builtin inside the class body, so a later
# `-> list[...]` annotation fails at import on Python 3.12/3.13 unless annotations are lazy.
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from kilnworks.core.models import (
    Chunk,
    Completion,
    ConnectorResult,
    Document,
    EmbeddingBatch,
    RetrievedChunk,
    SourceFailure,
)
from kilnworks.core.strategies import DEFAULT_DATASET_ID, Dataset, SourceItem


class Embedder(Protocol):
    dimension: int
    model_name: str

    def embed(self, texts: Sequence[str]) -> EmbeddingBatch: ...


class DocumentSource(Protocol):
    def documents(self) -> Iterator[Document | SourceFailure]: ...


class DocumentStore(Protocol):
    def upsert_document(self, doc: Document, dataset_id: UUID = DEFAULT_DATASET_ID) -> UUID: ...

    def merge_document_metadata(self, document_id: UUID, extra: dict[str, object]) -> None: ...

    def mark_document(self, document_id: UUID, status: str, error: str | None = None) -> None: ...

    def transaction(self) -> AbstractContextManager: ...

    def record_ingest_failure(
        self, source_uri: str, error: str, dataset_id: UUID = DEFAULT_DATASET_ID
    ) -> None: ...

    def delete_document(self, document_id: UUID, principals: Sequence[str]) -> bool: ...


class VectorIndex(Protocol):
    def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        strategy: str = "vector",
        contexts: Sequence[str] | None = None,
    ) -> None: ...

    def search(
        self,
        embedding: Sequence[float],
        principals: Sequence[str],
        limit: int = 8,
        source_ids: Sequence[UUID] | None = None,
        dataset_id: UUID = DEFAULT_DATASET_ID,
        strategy: str = "vector",
    ) -> list[RetrievedChunk]: ...

    def keyword_search(
        self,
        query: str,
        principals: Sequence[str],
        limit: int = 8,
        source_ids: Sequence[UUID] | None = None,
        dataset_id: UUID = DEFAULT_DATASET_ID,
        strategy: str = "hybrid",
    ) -> list[RetrievedChunk]: ...

    def delete_chunks(
        self, dataset_id: UUID, strategy: str, document_ids: Sequence[UUID] | None = None
    ) -> None: ...

    def delete_document_chunks(self, document_id: UUID) -> None: ...


class LLMProvider(Protocol):
    def complete(self, system: str, user: str) -> Completion: ...

    def stream(self, system: str, user: str) -> Iterator[str | Completion]: ...


class VisionExtractor(Protocol):
    def describe(self, image: bytes, mime: str, name: str) -> Completion: ...


class Transcriber(Protocol):
    def transcribe(self, media: bytes, mime: str, name: str) -> Completion: ...


DEFAULT_MAX_MEDIA_BYTES = 104_857_600


@dataclass
class MediaExtractor:
    """Injection seam for image/audio/video extraction, threaded from wiring through
    the sources into `parse_file`. `vision`/`transcription` are None until a real
    provider is configured (M6 Tasks 3/4) or `KILNWORKS_FAKE_PROVIDERS` supplies fakes;
    `parse_file` turns an absent provider into an actionable `MediaProviderRequired`."""

    vision: VisionExtractor | None = None
    transcription: Transcriber | None = None
    max_bytes: int = DEFAULT_MAX_MEDIA_BYTES


class Connector(Protocol):
    name: str

    def search(self, query: str, limit: int) -> list[ConnectorResult]: ...

    def status(self) -> str: ...


class ConnectorRegistry(Protocol):
    def allowed_for(self, principals: Sequence[str]) -> list[Connector]: ...


class CostRecorder(Protocol):
    def record_cost(
        self,
        kind: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        context: str,
        user_id: str | None = None,
    ) -> None: ...


class DatasetStore(Protocol):
    def create(self, name: str) -> Dataset: ...  # ValueError on bad or duplicate name

    def get(self, name: str) -> Dataset: ...  # raises UnknownDataset

    def list(self) -> list[Dataset]: ...

    def set_strategies(self, dataset_id: UUID, active: str, maintained: Sequence[str]) -> None: ...

    def items(self, dataset_id: UUID) -> list[SourceItem]: ...  # ready, has content, by title

    def missing_content(self, dataset_id: UUID) -> int: ...  # ready documents whose content IS NULL

    def count_documents(self, dataset_id: UUID) -> int: ...  # every status

    def acl_signatures(self, dataset_id: UUID) -> set[tuple[str, ...]]: ...  # sorted tag tuples

    # Serialises ingestion into a dataset with switching its strategy; held for the block.
    def lock(self, dataset_id: UUID) -> AbstractContextManager[None]: ...
