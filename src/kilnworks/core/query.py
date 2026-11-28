import concurrent.futures
import logging
import re
from collections.abc import Iterator, Sequence
from uuid import UUID, uuid4

from kilnworks.core.errors import ProviderError
from kilnworks.core.models import (
    Answer,
    Citation,
    Completion,
    RetrievedChunk,
)
from kilnworks.core.ports import ConnectorRegistry, CostRecorder, DatasetStore, LLMProvider
from kilnworks.core.strategies import (
    DEFAULT_DATASET,
    Dataset,
    Evidence,
    RagStrategy,
    StrategyRegistry,
    TokenUsage,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a knowledge assistant. Answer using ONLY the provided context blocks. "
    "Cite sources inline as [n], where n is a context block number. Every factual claim "
    "must carry a citation. If the context does not contain the answer, say so plainly."
)

NO_ANSWER_TEXT = "I couldn't find anything relevant in the knowledge base for that question."

# Matches a transcript timestamp line as rendered by `adapters/media/transcript.py`
# ("[MM:SS] text" or "[HH:MM:SS] text"). Anchored to the start of a line (re.MULTILINE)
# so a stray "[12:34]"-shaped bracket mid-sentence in an ordinary document doesn't
# false-match -- transcription always places the timestamp at the start of its line.
_TIMESTAMP_RE = re.compile(r"(?m)^\[(\d{1,2}:\d{2}(?::\d{2})?)\]")

# Hard cap on how many federated (connector) context blocks a single query can append,
# regardless of how many connectors are selected or how many results each returns.
# Without this, N selected connectors each returning connector_result_limit results
# could inflate the LLM context (and cost) unbounded as more connectors are added.
DEFAULT_CONNECTOR_CONTEXT_CAP = 20


def _normalize_heading(text: str) -> str:
    return re.sub(r"[\s\-_]+", "", text).lower()


def _label(result: RetrievedChunk) -> str:
    if not result.heading_path:
        return result.title
    heading_path = result.heading_path
    if _normalize_heading(heading_path[0]) == _normalize_heading(result.title):
        # The first heading (typically an H1) is just a restatement of the document
        # title -- e.g. title "kiln-basics" + H1 "Kiln Basics". Rendering both is
        # redundant, so drop the leading element from the *label* only; the raw
        # `Citation.heading_path` (built separately in `parse_citations`) is untouched.
        heading_path = heading_path[1:]
    if not heading_path:
        return result.title
    return f"{result.title} › {' › '.join(heading_path)}"


def format_context(results: Sequence[RetrievedChunk]) -> str:
    blocks = [f"[{i + 1}] ({_label(r)}) {r.text}" for i, r in enumerate(results)]
    return "\n\n".join(blocks)


def build_user_prompt(question: str, results: Sequence[RetrievedChunk]) -> str:
    return f"Context:\n\n{format_context(results)}\n\nQuestion: {question}"


def _locator_for(result: RetrievedChunk) -> str | None:
    """The citation's locator: a PDF page number (`p. 3`) when the chunk carries one,
    otherwise a leading transcript timestamp (`02:15`), otherwise None. Page takes
    precedence — a paginated chunk is never a transcript line."""
    if result.page is not None:
        return f"p. {result.page}"
    timestamp = _TIMESTAMP_RE.search(result.text)
    return timestamp.group(1) if timestamp else None


def parse_citations(text: str, results: Sequence[RetrievedChunk]) -> list[Citation]:
    citations: list[Citation] = []
    seen: set[int] = set()
    for match in re.finditer(r"\[(\d+)\]", text):
        n = int(match.group(1))
        if n in seen or not 1 <= n <= len(results):
            continue
        seen.add(n)
        result = results[n - 1]
        citations.append(
            Citation(
                index=n,
                chunk_id=result.id,
                source_uri=result.source_uri,
                title=result.title,
                heading_path=result.heading_path,
                locator=_locator_for(result),
            )
        )
    return citations


def effective_system_prompt(system_prompt: str, answer_language: str) -> str:
    if not answer_language:
        return system_prompt
    return (
        f"{system_prompt} Always write your answer in {answer_language}, "
        "regardless of the language of the question or the sources."
    )


def evidence_from(results: Sequence[RetrievedChunk]) -> list[Evidence]:
    return [
        Evidence(
            document_id=r.document_id,
            source_uri=r.source_uri,
            title=r.title,
            text=r.text,
            locator=_locator_for(r),
        )
        for r in results
    ]


class QueryService:
    """Answers questions against a dataset through the dataset's active strategy.

    Strategies that implement `retrieve` (chunk retrievers) keep the full query flow --
    connector results, the LLM call, citations and streaming happen here. Strategies
    that only implement `answer` produce the whole answer themselves.
    """

    def __init__(
        self,
        datasets: DatasetStore,
        strategies: StrategyRegistry,
        llm: LLMProvider,
        cost: CostRecorder | None = None,
        connector_registry: ConnectorRegistry | None = None,
        connector_timeout: float = 8.0,
        connector_result_limit: int = 5,
        connector_context_cap: int = DEFAULT_CONNECTOR_CONTEXT_CAP,
        system_prompt: str | None = None,
        no_answer_text: str | None = None,
        answer_language: str | None = None,
    ):
        self._datasets = datasets
        self._strategies = strategies
        self._llm = llm
        self._cost = cost
        self._connector_registry = connector_registry
        self._connector_timeout = connector_timeout
        self._connector_result_limit = connector_result_limit
        self._connector_context_cap = connector_context_cap
        self._system_prompt = system_prompt or SYSTEM_PROMPT
        self._no_answer_text = no_answer_text or NO_ANSWER_TEXT
        self._answer_language = answer_language or ""

    def _route(self, dataset: str) -> tuple[Dataset, RagStrategy]:
        resolved = self._datasets.get(dataset)  # UnknownDataset propagates
        return resolved, self._strategies.get(resolved.active_strategy)

    def _permitted(
        self, dataset: Dataset, strategy: RagStrategy, principals: Sequence[str]
    ) -> bool:
        """A strategy that does not enforce ACLs may only serve a dataset whose items all
        share one ACL signature, and only to a caller holding one of its tags."""
        if strategy.traits.enforces_acl:
            return True
        signatures = self._datasets.acl_signatures(dataset.id)
        if len(signatures) != 1:
            return False
        (signature,) = signatures
        return bool(set(principals) & set(signature))

    def _record_usage(self, usage: Sequence[TokenUsage], user_id: str | None) -> None:
        if not self._cost:
            return
        for u in usage:
            self._cost.record_cost(
                u.kind, u.model, u.input_tokens, u.output_tokens, "query", user_id=user_id,
            )

    def _record_chat(self, completion: Completion, user_id: str | None) -> None:
        if self._cost:
            self._cost.record_cost(
                "chat", completion.model, completion.input_tokens,
                completion.output_tokens, "query", user_id=user_id,
            )

    def _no_answer(self) -> Answer:
        return Answer(text=self._no_answer_text, citations=[])

    def _federated_results(
        self,
        question: str,
        principals: Sequence[str],
        connectors: Sequence[str],
    ) -> list[RetrievedChunk]:
        # Select purely by "selected name is allowed for these principals" -- no
        # status() pre-check here. A status() probe would spawn each connector's
        # server a second time (once to check status, once to search) and, being
        # sequential, isn't bounded by the parallel as_completed deadline below. A
        # down/stalled connector's search() now raises or times out and is caught
        # by the graceful-degradation handling further down instead.
        allowed = {c.name: c for c in self._connector_registry.allowed_for(principals)}
        chosen = [allowed[name] for name in connectors if name in allowed]
        if not chosen:
            return []

        federated: list[RetrievedChunk] = []
        skipped: list[str] = []
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(chosen)))
        try:
            futures = {
                executor.submit(c.search, question, self._connector_result_limit): c
                for c in chosen
            }
            try:
                deadline = self._connector_timeout
                for future in concurrent.futures.as_completed(futures, timeout=deadline):
                    connector = futures[future]
                    try:
                        connector_results = future.result()
                    except Exception:
                        skipped.append(connector.name)
                        logger.warning(
                            "connector %r failed; skipping", connector.name, exc_info=True
                        )
                        continue
                    for r in connector_results:
                        federated.append(
                            RetrievedChunk(
                                id=uuid4(),
                                document_id=uuid4(),
                                ordinal=0,
                                text=r.text,
                                heading_path=[],
                                acl_tags=[],
                                source_uri=(r.link or r.connector),
                                title=f"{r.connector}: {r.title}",
                                score=0.0,
                            )
                        )
            except concurrent.futures.TimeoutError:
                # Any futures not yet done have blown the shared deadline; skip them
                # without waiting for their threads to finish.
                for future, connector in futures.items():
                    if not future.done():
                        skipped.append(connector.name)
                        logger.warning("connector %r timed out; skipping", connector.name)
        finally:
            # Don't block retrieve() on connector threads that are still running past
            # the shared deadline (or forever, for a hung connector); let them run to
            # completion in the background and get reaped/GC'd once they finish.
            executor.shutdown(wait=False, cancel_futures=True)
        # Cap total federated blocks regardless of how many connectors were selected
        # or how many results each returned -- bounds LLM context size/cost.
        return federated[: self._connector_context_cap]

    def _retrieve_from(
        self,
        dataset: Dataset,
        strategy: RagStrategy,
        question: str,
        principals: Sequence[str],
        limit: int,
        user_id: str | None,
        source_ids: Sequence[UUID] | None,
        connectors: Sequence[str] | None,
    ) -> list[RetrievedChunk]:
        results, usage = strategy.retrieve(dataset, question, principals, limit, source_ids)
        self._record_usage(usage, user_id)
        if self._connector_registry is not None and connectors:
            results = list(results) + self._federated_results(question, principals, connectors)
        return results

    def _answer_from(
        self,
        dataset: Dataset,
        strategy: RagStrategy,
        question: str,
        principals: Sequence[str],
        limit: int,
        user_id: str | None,
        source_ids: Sequence[UUID] | None,
        connectors: Sequence[str] | None,
    ) -> Answer:
        """The whole answer from a strategy that has no `retrieve`."""
        notes: list[str] = []
        if source_ids and not strategy.traits.supports_source_filter:
            notes.append(
                f"source filter ignored: strategy {strategy.name!r} does not support it"
            )
            source_ids = None
        if connectors and not strategy.traits.supports_connectors:
            notes.append(f"connectors ignored: strategy {strategy.name!r} does not support them")
        result = strategy.answer(dataset, question, principals, limit, source_ids)
        self._record_usage(result.usage, user_id)
        return Answer(
            text=result.text, citations=result.citations, model=result.model, notes=notes
        )

    def retrieve(
        self,
        question: str,
        principals: Sequence[str] = ("public",),
        limit: int = 8,
        user_id: str | None = None,
        source_ids: Sequence[UUID] | None = None,
        connectors: Sequence[str] | None = None,
        dataset: str = DEFAULT_DATASET,
    ) -> list[RetrievedChunk]:
        resolved, strategy = self._route(dataset)
        if not _is_retriever(strategy) or not self._permitted(resolved, strategy, principals):
            return []
        return self._retrieve_from(
            resolved, strategy, question, principals, limit, user_id, source_ids, connectors
        )

    def ask(
        self,
        question: str,
        principals: Sequence[str] = ("public",),
        limit: int = 8,
        user_id: str | None = None,
        source_ids: Sequence[UUID] | None = None,
        connectors: Sequence[str] | None = None,
        dataset: str = DEFAULT_DATASET,
    ) -> Answer:
        resolved, strategy = self._route(dataset)
        if not self._permitted(resolved, strategy, principals):
            return self._no_answer()
        if not _is_retriever(strategy):
            return self._answer_from(
                resolved, strategy, question, principals, limit, user_id, source_ids, connectors
            )
        results = self._retrieve_from(
            resolved, strategy, question, principals, limit, user_id, source_ids, connectors
        )
        if not results:
            return self._no_answer()
        completion = self._llm.complete(
            effective_system_prompt(self._system_prompt, self._answer_language),
            build_user_prompt(question, results),
        )
        self._record_chat(completion, user_id)
        return Answer(
            text=completion.text,
            citations=parse_citations(completion.text, results),
            model=completion.model,
        )

    def ask_stream(
        self,
        question: str,
        principals: Sequence[str] = ("public",),
        limit: int = 8,
        user_id: str | None = None,
        source_ids: Sequence[UUID] | None = None,
        connectors: Sequence[str] | None = None,
        dataset: str = DEFAULT_DATASET,
    ) -> Iterator[str | Answer]:
        resolved, strategy = self._route(dataset)
        if not self._permitted(resolved, strategy, principals):
            yield self._no_answer()
            return
        if not _is_retriever(strategy):
            answer = self._answer_from(
                resolved, strategy, question, principals, limit, user_id, source_ids, connectors
            )
            yield answer.text
            yield answer
            return
        results = self._retrieve_from(
            resolved, strategy, question, principals, limit, user_id, source_ids, connectors
        )
        if not results:
            yield self._no_answer()
            return
        completion: Completion | None = None
        for event in self._llm.stream(
            effective_system_prompt(self._system_prompt, self._answer_language),
            build_user_prompt(question, results),
        ):
            if isinstance(event, Completion):
                completion = event
            else:
                yield event
        if completion is None:  # a misbehaving provider never sent the terminal event
            raise ProviderError("llm", "stream ended without a terminal completion")
        self._record_chat(completion, user_id)
        yield Answer(
            text=completion.text,
            citations=parse_citations(completion.text, results),
            model=completion.model,
        )


def _is_retriever(strategy: RagStrategy) -> bool:
    """Whether the strategy also implements the optional `ChunkRetriever` capability."""
    return callable(getattr(strategy, "retrieve", None))
