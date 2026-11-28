import re
from collections.abc import Sequence
from uuid import UUID

from kilnworks.adapters.strategies.chunked import ChunkStrategy
from kilnworks.core.errors import ProviderError
from kilnworks.core.models import RetrievedChunk
from kilnworks.core.strategies import CostEstimate, Dataset, SourceItem, TokenUsage

RERANK_SYSTEM = "You rank passages by how well they answer a question."
RERANK_INSTRUCTION = (
    "Reply with the passage numbers, most relevant first, separated by commas. Numbers only."
)
PASSAGE_CHARS = 600


def rrf(rankings: Sequence[Sequence[UUID]], k: int = 60) -> list[UUID]:
    """Reciprocal rank fusion: ids ordered by summed 1 / (k + rank); ties keep first-seen order."""
    scores: dict[UUID, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda chunk_id: -scores[chunk_id])


def parse_rerank(reply: str, count: int) -> list[int] | None:
    """Passage numbers in reply order, without duplicates or out-of-range values."""
    seen: list[int] = []
    for match in re.findall(r"\d+", reply):
        number = int(match)
        if 1 <= number <= count and number not in seen:
            seen.append(number)
    return seen or None


class HybridStrategy(ChunkStrategy):
    """Keyword plus vector search, fused with RRF, reranked by one LLM call."""

    name = "hybrid"

    def estimate(self, items: Sequence[SourceItem], limit: int = 8) -> CostEstimate:
        base = super().estimate(items, limit)
        rerank = TokenUsage(
            kind="chat",
            model=self._chat_model,
            input_tokens=2 * limit * 200 + 100,
            output_tokens=50,
        )
        return CostEstimate(index=base.index, per_question=[*base.per_question, rerank])

    def _search(
        self,
        dataset: Dataset,
        question: str,
        vector: Sequence[float],
        principals: Sequence[str],
        limit: int,
        source_ids: Sequence[UUID] | None,
    ) -> tuple[list[RetrievedChunk], list[TokenUsage]]:
        pool = max(20, 4 * limit)
        by_vector = self._store.search(
            vector, principals, pool, source_ids=source_ids,
            dataset_id=dataset.id, strategy=self.name,
        )
        by_keyword = self._store.keyword_search(
            question, principals, pool, source_ids=source_ids,
            dataset_id=dataset.id, strategy=self.name,
        )
        by_id = {chunk.id: chunk for chunk in [*by_vector, *by_keyword]}
        order = rrf([[c.id for c in by_vector], [c.id for c in by_keyword]])
        candidates = [by_id[chunk_id] for chunk_id in order[: 2 * limit]]
        if len(candidates) < 2:
            return candidates[:limit], []

        user = "\n\n".join(
            [
                f"Question: {question}",
                *(
                    f"[{number}] {chunk.text[:PASSAGE_CHARS]}"
                    for number, chunk in enumerate(candidates, start=1)
                ),
                RERANK_INSTRUCTION,
            ]
        )
        try:
            completion = self._llm.complete(RERANK_SYSTEM, user)
        except ProviderError:
            return candidates[:limit], []
        usage = [
            TokenUsage(
                kind="chat",
                model=completion.model,
                input_tokens=completion.input_tokens,
                output_tokens=completion.output_tokens,
            )
        ]
        picked = parse_rerank(completion.text, len(candidates))
        if picked is None:
            return candidates[:limit], usage
        rest = [n for n in range(1, len(candidates) + 1) if n not in picked]
        return [candidates[n - 1] for n in [*picked, *rest]][:limit], usage
