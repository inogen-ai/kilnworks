import math
import time
from collections.abc import Sequence
from uuid import UUID, uuid4

from kilnworks.adapters.pgvector_store import PgVectorStore
from kilnworks.core.chunking import HeadingAwareChunker
from kilnworks.core.models import Chunk, RetrievedChunk
from kilnworks.core.ports import Embedder, LLMProvider
from kilnworks.core.query import (
    NO_ANSWER_TEXT,
    SYSTEM_PROMPT,
    build_user_prompt,
    evidence_from,
    parse_citations,
)
from kilnworks.core.strategies import (
    Availability,
    CostEstimate,
    Dataset,
    IndexReport,
    SourceItem,
    StrategyAnswer,
    StrategyIndexError,
    StrategyTraits,
    TokenUsage,
)


def _tokens(text: str) -> int:
    return math.ceil(len(text.split()) * 1.3)


class ChunkStrategy:
    """Chunk, embed, vector-search, answer: the `vector` strategy and the base for variants."""

    name = "vector"
    traits = StrategyTraits(
        enforces_acl=True,
        supports_source_filter=True,
        supports_streaming=True,
        supports_connectors=True,
    )

    def __init__(
        self,
        store: PgVectorStore,
        chunker: HeadingAwareChunker,
        embedder: Embedder,
        llm: LLMProvider,
        system_prompt: str = SYSTEM_PROMPT,
        no_answer_text: str = NO_ANSWER_TEXT,
        chat_model: str = "",
    ):
        self._store = store
        self._chunker = chunker
        self._embedder = embedder
        self._llm = llm
        self._system_prompt = system_prompt
        self._no_answer_text = no_answer_text
        self._chat_model = chat_model

    def availability(self) -> Availability:
        return Availability(ok=True)

    def estimate(self, items: Sequence[SourceItem], limit: int = 8) -> CostEstimate:
        return CostEstimate(
            index=[
                TokenUsage(
                    kind="embedding",
                    model=self._embedder.model_name,
                    input_tokens=sum(_tokens(item.text) for item in items),
                )
            ],
            per_question=[
                TokenUsage(
                    kind="chat",
                    model=self._chat_model,
                    input_tokens=limit * 400 + 200,
                    output_tokens=200,
                )
            ],
        )

    def index(self, dataset: Dataset, items: Sequence[SourceItem]) -> IndexReport:
        self.drop(dataset)
        return self.add(dataset, items)

    def add(self, dataset: Dataset, items: Sequence[SourceItem]) -> IndexReport:
        started = time.monotonic()
        self._store.delete_chunks(dataset.id, self.name, [item.document_id for item in items])
        chunk_count = 0
        embedded_tokens = 0
        usage: list[TokenUsage] = []

        def spent() -> list[TokenUsage]:
            embedding = TokenUsage(
                kind="embedding", model=self._embedder.model_name, input_tokens=embedded_tokens
            )
            return [*usage, embedding]

        try:
            for item in items:
                spans = self._chunker.chunk(item.text)
                if not spans:
                    continue
                contexts, context_usage = self._contexts(item, spans)
                usage.extend(context_usage)
                texts = [
                    f"{context}\n\n{span.text}" if context else span.text
                    for span, context in zip(spans, contexts or [""] * len(spans), strict=True)
                ]
                batch = self._embedder.embed(texts)
                embedded_tokens += batch.total_tokens
                chunks = [
                    Chunk(
                        id=uuid4(),
                        document_id=item.document_id,
                        ordinal=ordinal,
                        text=span.text,
                        heading_path=list(span.heading_path),
                        acl_tags=item.acl_tags,
                        page=span.page,
                    )
                    for ordinal, span in enumerate(spans)
                ]
                self._store.upsert_chunks(
                    chunks, batch.vectors, strategy=self.name, contexts=contexts
                )
                chunk_count += len(chunks)
        except Exception as exc:
            if isinstance(exc, StrategyIndexError):
                usage.extend(exc.usage)
            if not usage and embedded_tokens == 0:
                raise
            # Tokens already spent must still reach the ledger.
            spent_usage = [u for u in spent() if u.input_tokens or u.output_tokens]
            raise StrategyIndexError(str(exc), usage=spent_usage) from exc
        return IndexReport(
            documents=len(items),
            chunks=chunk_count,
            usage=spent(),
            seconds=time.monotonic() - started,
        )

    def remove(self, dataset: Dataset, document_ids: Sequence[UUID]) -> None:
        self._store.delete_chunks(dataset.id, self.name, list(document_ids))

    def drop(self, dataset: Dataset) -> None:
        self._store.delete_chunks(dataset.id, self.name)

    def retrieve(
        self,
        dataset: Dataset,
        question: str,
        principals: Sequence[str],
        limit: int = 8,
        source_ids: Sequence[UUID] | None = None,
    ) -> tuple[list[RetrievedChunk], list[TokenUsage]]:
        batch = self._embedder.embed([question])
        usage = [
            TokenUsage(
                kind="embedding",
                model=self._embedder.model_name,
                input_tokens=batch.total_tokens,
            )
        ]
        results, search_usage = self._search(
            dataset, question, batch.vectors[0], principals, limit, source_ids
        )
        return results, usage + search_usage

    def answer(
        self,
        dataset: Dataset,
        question: str,
        principals: Sequence[str],
        limit: int = 8,
        source_ids: Sequence[UUID] | None = None,
    ) -> StrategyAnswer:
        results, usage = self.retrieve(dataset, question, principals, limit, source_ids)
        if not results:
            return StrategyAnswer(text=self._no_answer_text, usage=usage)
        completion = self._llm.complete(
            self._system_prompt,
            build_user_prompt(question, results),
        )
        usage.append(
            TokenUsage(
                kind="chat",
                model=completion.model,
                input_tokens=completion.input_tokens,
                output_tokens=completion.output_tokens,
            )
        )
        return StrategyAnswer(
            text=completion.text,
            evidence=evidence_from(results),
            citations=parse_citations(completion.text, results),
            usage=usage,
            model=completion.model,
        )

    # Hooks for subclasses.

    def _contexts(
        self, item: SourceItem, spans: Sequence
    ) -> tuple[list[str] | None, list[TokenUsage]]:
        return None, []

    def _search(
        self,
        dataset: Dataset,
        question: str,
        vector: Sequence[float],
        principals: Sequence[str],
        limit: int,
        source_ids: Sequence[UUID] | None,
    ) -> tuple[list[RetrievedChunk], list[TokenUsage]]:
        results = self._store.search(
            vector,
            principals,
            limit,
            source_ids=source_ids,
            dataset_id=dataset.id,
            strategy=self.name,
        )
        return results, []
