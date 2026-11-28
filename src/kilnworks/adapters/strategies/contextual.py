import math
from collections.abc import Sequence

from kilnworks.adapters.strategies.chunked import ChunkStrategy, _tokens
from kilnworks.core.errors import ProviderError
from kilnworks.core.strategies import (
    CostEstimate,
    SourceItem,
    StrategyIndexError,
    StrategyTraits,
    TokenUsage,
)

CONTEXT_SYSTEM = (
    "You write one or two sentences that situate a passage within its document, "
    "to improve search. Reply with the sentences only."
)
DOCUMENT_WORDS = 6000
CONTEXT_CHARS = 500


class ContextualStrategy(ChunkStrategy):
    """Embeds each chunk together with an LLM-written note situating it in its document."""

    name = "contextual"
    traits = StrategyTraits(
        enforces_acl=True,
        supports_source_filter=True,
        supports_streaming=True,
        supports_connectors=True,
        llm_calls_at_index=True,
    )

    def estimate(self, items: Sequence[SourceItem], limit: int = 8) -> CostEstimate:
        base = super().estimate(items, limit)
        input_tokens = 0
        output_tokens = 0
        for item in items:
            doc_tokens = _tokens(item.text)
            chunks = max(1, math.ceil(doc_tokens / 400))
            input_tokens += chunks * (min(doc_tokens, 7800) + 300)
            output_tokens += chunks * 80
        context = TokenUsage(
            kind="chat",
            model=self._chat_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        return CostEstimate(index=[*base.index, context], per_question=base.per_question)

    def _contexts(
        self, item: SourceItem, spans: Sequence
    ) -> tuple[list[str] | None, list[TokenUsage]]:
        document = " ".join(item.text.split()[:DOCUMENT_WORDS])
        contexts: list[str] = []
        usage: list[TokenUsage] = []
        try:
            for span in spans:
                user = (
                    f"Document title: {item.title}\n\nDocument:\n{document}"
                    f"\n\nPassage:\n{span.text}"
                )
                try:
                    completion = self._llm.complete(CONTEXT_SYSTEM, user)
                except ProviderError:
                    contexts.append("")
                    continue
                usage.append(
                    TokenUsage(
                        kind="chat",
                        model=completion.model,
                        input_tokens=completion.input_tokens,
                        output_tokens=completion.output_tokens,
                    )
                )
                contexts.append(completion.text.strip()[:CONTEXT_CHARS])
        except Exception as exc:
            # Calls that succeeded were paid for; let the caller ledger them.
            raise StrategyIndexError(str(exc), usage=usage) from exc
        return contexts, usage
