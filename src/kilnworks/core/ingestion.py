from collections.abc import Iterable

from kilnworks.core.models import DOC_STATUS_READY, Document, IngestReport, SourceFailure
from kilnworks.core.ports import CostRecorder, DatasetStore, DocumentSource, DocumentStore
from kilnworks.core.strategies import (
    DEFAULT_DATASET,
    Dataset,
    IndexReport,
    RagStrategy,
    SourceItem,
    StrategyIndexError,
    StrategyRegistry,
    TokenUsage,
)


class IngestionService:
    """Stores documents in a dataset and hands indexing to its maintained strategies."""

    def __init__(
        self,
        store: DocumentStore,
        datasets: DatasetStore,
        strategies: StrategyRegistry,
        cost: CostRecorder | None = None,
        max_index_tokens_per_document: int = 0,
    ):
        self._store = store
        self._datasets = datasets
        self._strategies = strategies
        self._cost = cost
        self._max_index_tokens = max_index_tokens_per_document

    def ingest(
        self,
        source: DocumentSource,
        user_id: str | None = None,
        dataset: str = DEFAULT_DATASET,
    ) -> IngestReport:
        target = self._datasets.get(dataset)  # UnknownDataset before the source is read
        report = IngestReport()
        for item in self._safe_documents(source, report):
            if isinstance(item, SourceFailure):
                report.failed.append((item.source_uri, item.error))
                continue
            doc = item
            self._record_extraction_usage(doc, user_id)
            reports: dict[str, IndexReport] = {}
            failed_usage: list[TokenUsage] = []
            try:
                with self._store.transaction(), self._datasets.lock(target.id):
                    # Re-read under the lock (held until this document commits) so a
                    # strategy switch that finished meanwhile is honoured, and a switch
                    # in progress sees this document once it commits.
                    current = self._datasets.get(dataset)
                    maintained = [
                        self._strategies.get(name) for name in current.maintained_strategies
                    ]
                    self._check_acl(current, maintained, doc)
                    self._check_token_cap(maintained, doc)
                    doc_id = self._store.upsert_document(doc, current.id)
                    source_item = _source_item(doc, doc_id)
                    for strategy in maintained:
                        try:
                            reports[strategy.name] = strategy.add(current, [source_item])
                        except StrategyIndexError as exc:
                            failed_usage = exc.usage
                            raise
                    active = reports.get(current.active_strategy)
                    self._store.merge_document_metadata(
                        doc_id, {"chunk_count": active.chunks if active else 0}
                    )
                    self._store.mark_document(doc_id, DOC_STATUS_READY)
                report.succeeded += 1
            except Exception as exc:  # rollback preserved the previous version, if any
                try:
                    self._store.record_ingest_failure(doc.source_uri, str(exc), target.id)
                except Exception:  # noqa: BLE001 - recording must never kill the batch
                    pass
                report.failed.append((doc.source_uri, str(exc)))
            finally:
                # Tokens a strategy reported were spent even if the transaction then
                # rolled back, so they are recorded either way.
                self._record_index_usage(
                    [*reports.values(), IndexReport(usage=failed_usage)], user_id
                )
        return report

    def _record_extraction_usage(self, doc: Document, user_id: str | None) -> None:
        if not self._cost:
            return
        for completion in doc.extraction_usage:
            # Vision/transcription usage was already spent inside the source's
            # parse_file call, before this document ever reached the service; recorded
            # here (the one place with `user_id`) regardless of whether persistence
            # later fails. Extraction is not cached across runs: re-ingesting the same
            # media file re-invokes the provider and bills again (see
            # docs/limitations.md). `completion.context` was tagged by parse_file
            # ("vision" or "transcription") so the two extraction kinds land in the
            # ledger under their own kind/context.
            context = completion.context or "vision"
            self._cost.record_cost(
                context, completion.model,
                completion.input_tokens, completion.output_tokens,
                context, user_id=user_id,
            )

    def _record_index_usage(self, reports: Iterable[IndexReport], user_id: str | None) -> None:
        if not self._cost:
            return
        for index_report in reports:
            for usage in index_report.usage:
                if usage.input_tokens == 0 and usage.output_tokens == 0:
                    continue  # nothing was spent (e.g. a document with no chunkable text)
                self._cost.record_cost(
                    usage.kind, usage.model,
                    usage.input_tokens, usage.output_tokens,
                    "ingest", user_id=user_id,
                )

    def _check_acl(self, dataset: Dataset, maintained: list[RagStrategy], doc: Document) -> None:
        blind = next((s for s in maintained if not s.traits.enforces_acl), None)
        if blind is None:
            return
        signatures = self._datasets.acl_signatures(dataset.id)
        if not signatures or tuple(sorted(set(doc.acl_tags))) in signatures:
            return
        tags = list(sorted(signatures)[0])
        raise ValueError(
            f"dataset {dataset.name!r} uses strategy {blind.name!r}, which cannot enforce "
            f"per-document permissions, so every document must carry the tags {tags}; "
            f"change this document's tags or run: kilnworks dataset use {dataset.name} vector"
        )

    def _check_token_cap(self, maintained: list[RagStrategy], doc: Document) -> None:
        cap = self._max_index_tokens
        if cap <= 0:
            return
        item = _source_item(doc, doc.id)
        for strategy in maintained:
            if not strategy.traits.llm_calls_at_index:
                continue
            needed = sum(
                usage.input_tokens + usage.output_tokens
                for usage in strategy.estimate([item]).index
                if usage.kind == "chat"
            )
            if needed > cap:
                raise ValueError(
                    f"indexing this document with {strategy.name!r} needs about {needed} "
                    f"LLM tokens, over KILNWORKS_MAX_INDEX_TOKENS_PER_DOCUMENT={cap}"
                )

    @staticmethod
    def _safe_documents(source: DocumentSource, report: IngestReport):
        """Pull from the source one item at a time so a read error skips only that document."""
        iterator = source.documents()
        while True:
            try:
                yield next(iterator)
            except StopIteration:
                return
            except Exception as exc:
                report.failed.append(("<unreadable source item>", str(exc)))


def _source_item(doc: Document, document_id) -> SourceItem:
    return SourceItem(
        document_id=document_id,
        source_uri=doc.source_uri,
        title=doc.title,
        text=doc.text,
        acl_tags=doc.acl_tags,
        original_path=doc.original_path,
    )
