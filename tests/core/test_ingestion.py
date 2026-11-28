import threading
from pathlib import Path

import pytest

from kilnworks.adapters.embedders.fake import FakeEmbedder
from kilnworks.adapters.llm.fake import FakeLLM
from kilnworks.adapters.media.fake import FakeTranscriber, FakeVisionExtractor
from kilnworks.adapters.pg_datasets import PgDatasetStore
from kilnworks.adapters.pgvector_store import PgVectorStore
from kilnworks.adapters.sources.localfolder import LocalFolderSource
from kilnworks.adapters.strategies.chunked import ChunkStrategy
from kilnworks.adapters.strategies.fake import FakeEchoStrategy
from kilnworks.core.chunking import HeadingAwareChunker
from kilnworks.core.errors import UnknownDataset
from kilnworks.core.ingestion import IngestionService
from kilnworks.core.models import Document
from kilnworks.core.ports import MediaExtractor
from kilnworks.db.connection import connect
from kilnworks.core.strategies import (
    DEFAULT_DATASET_ID,
    Availability,
    CostEstimate,
    IndexReport,
    StrategyAnswer,
    StrategyRegistry,
    StrategyTraits,
    TokenUsage,
)

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"


class ExplodingEmbedder(FakeEmbedder):
    def embed(self, texts):
        if any("KABOOM" in t for t in texts):
            raise RuntimeError("embedder blew up")
        return super().embed(texts)


class FailingUpsertStore:
    """Delegates to a real store but explodes on a specific document title."""

    def __init__(self, inner, poison_title):
        self._inner = inner
        self._poison_title = poison_title

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def upsert_document(self, doc, dataset_id=DEFAULT_DATASET_ID):
        if doc.title == self._poison_title:
            raise RuntimeError("upsert exploded")
        return self._inner.upsert_document(doc, dataset_id)


class FailingChunksStore:
    """Delegates to a real store but explodes when chunks are written."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def upsert_chunks(self, chunks, embeddings, strategy="vector", contexts=None):
        raise RuntimeError("chunk write exploded")


class FailingMarkStore:
    """Delegates to a real store but explodes when a document is marked ready."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def mark_document(self, document_id, status, error=None):
        raise RuntimeError("mark exploded")


def _vector(conn, embedder=None, store=None):
    return ChunkStrategy(
        store or PgVectorStore(conn), HeadingAwareChunker(), embedder or FakeEmbedder(), FakeLLM()
    )


def _service(conn, strategies=None, **kw):
    kw.setdefault("store", PgVectorStore(conn))
    return IngestionService(
        datasets=PgDatasetStore(conn),
        strategies=StrategyRegistry(strategies or [_vector(conn)]),
        **kw,
    )


def _exploding_service(conn):
    return _service(conn, [_vector(conn, ExplodingEmbedder())])


def _chunk_count(conn, source_uri):
    return conn.execute(
        "SELECT (metadata->>'chunk_count')::int FROM documents WHERE source_uri = %s",
        (source_uri,),
    ).fetchone()[0]


def test_ingests_folder_and_marks_documents_ready(conn, tmp_path):
    (tmp_path / "guide.md").write_text("# Guide\n\nKilns fire at 1300 degrees.")
    report = _service(conn).ingest(LocalFolderSource(tmp_path))
    assert report.succeeded == 1
    assert report.failed == []
    row = conn.execute("SELECT status FROM documents").fetchone()
    assert row[0] == "ready"
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 1


def test_one_bad_document_does_not_fail_the_batch(conn, tmp_path):
    (tmp_path / "good.md").write_text("All fine here.")
    (tmp_path / "bad.md").write_text("KABOOM")
    report = _exploding_service(conn).ingest(LocalFolderSource(tmp_path))
    assert report.succeeded == 1
    assert len(report.failed) == 1
    assert "embedder blew up" in report.failed[0][1]
    statuses = dict(conn.execute("SELECT title, status FROM documents").fetchall())
    assert statuses == {"good": "ready", "bad": "failed"}
    error = conn.execute("SELECT error FROM documents WHERE title = 'bad'").fetchone()[0]
    assert "embedder blew up" in error


def test_document_with_no_chunkable_text_is_ready_with_zero_chunks(conn, tmp_path):
    (tmp_path / "empty.md").write_text("# Title only")
    report = _service(conn).ingest(LocalFolderSource(tmp_path))
    assert report.succeeded == 1
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0


def test_upsert_document_failure_does_not_fail_the_batch(conn, tmp_path):
    (tmp_path / "a-poison.md").write_text("first file")
    (tmp_path / "b-good.md").write_text("second file")
    store = FailingUpsertStore(PgVectorStore(conn), poison_title="a-poison")
    service = _service(conn, store=store)
    report = service.ingest(LocalFolderSource(tmp_path))
    assert report.succeeded == 1
    assert len(report.failed) == 1
    assert "upsert exploded" in report.failed[0][1]
    statuses = dict(conn.execute("SELECT title, status FROM documents").fetchall())
    assert statuses == {"a-poison": "failed", "b-good": "ready"}


class RecordingCost:
    def __init__(self):
        self.events = []

    def record_cost(self, kind, model, input_tokens, output_tokens, context, user_id=None):
        self.events.append((kind, model, input_tokens, output_tokens, context, user_id))


def test_ingest_records_embedding_cost_per_document(conn, tmp_path):
    (tmp_path / "a.md").write_text("alpha doc")
    (tmp_path / "b.md").write_text("beta doc")
    cost = RecordingCost()
    service = _service(conn, cost=cost)
    service.ingest(LocalFolderSource(tmp_path))
    assert len(cost.events) == 2
    assert all(event[0] == "embedding" and event[4] == "ingest" for event in cost.events)


def test_ingest_records_vision_cost_attributed_to_user(conn, tmp_path):
    dest = tmp_path / "photo.png"
    dest.write_bytes((FIXTURES_DIR / "sample.png").read_bytes())
    media = MediaExtractor(vision=FakeVisionExtractor(reply="a kiln photo"))
    cost = RecordingCost()
    service = _service(conn, cost=cost)
    report = service.ingest(LocalFolderSource(tmp_path, media=media), user_id="user-42")
    assert report.succeeded == 1
    vision_events = [e for e in cost.events if e[0] == "vision"]
    assert len(vision_events) == 1
    kind, model, input_tokens, output_tokens, context, user_id = vision_events[0]
    assert model == "fake"
    assert input_tokens == 1 and output_tokens >= 1
    assert context == "vision"
    assert user_id == "user-42"


def test_ingest_records_transcription_cost_attributed_to_user(conn, tmp_path):
    """M6 Task 4: transcription usage must land under context "transcription", not
    the "vision" context Task 3 hard-coded for every extraction_usage entry."""
    dest = tmp_path / "clip.wav"
    dest.write_bytes((FIXTURES_DIR / "sample.wav").read_bytes())
    media = MediaExtractor(transcription=FakeTranscriber(reply="a kiln recording"))
    cost = RecordingCost()
    service = _service(conn, cost=cost)
    report = service.ingest(LocalFolderSource(tmp_path, media=media), user_id="user-42")
    assert report.succeeded == 1
    transcription_events = [e for e in cost.events if e[0] == "transcription"]
    assert len(transcription_events) == 1
    kind, model, input_tokens, output_tokens, context, user_id = transcription_events[0]
    assert model == "fake"
    assert context == "transcription"
    assert user_id == "user-42"
    # and it must NOT have been mislabeled "vision"
    assert [e for e in cost.events if e[0] == "vision"] == []


def test_ingest_text_only_document_records_no_vision_cost(conn, tmp_path):
    (tmp_path / "notes.md").write_text("plain text, no media")
    cost = RecordingCost()
    service = _service(conn, cost=cost)
    service.ingest(LocalFolderSource(tmp_path), user_id="user-1")
    assert [e[0] for e in cost.events] == ["embedding"]  # no "vision" event


def test_source_failures_land_in_report_and_batch_continues(conn, tmp_path):
    (tmp_path / "a-bad.pdf").write_bytes(b"%PDF-not really")
    (tmp_path / "b-good.md").write_text("good content")
    report = _service(conn).ingest(LocalFolderSource(tmp_path))
    assert report.succeeded == 1
    assert len(report.failed) == 1
    assert report.failed[0][0].endswith("a-bad.pdf")


def test_failed_reingest_preserves_previous_ready_version(conn, tmp_path):
    (tmp_path / "doc.md").write_text("version one content")
    service = _service(conn)
    assert service.ingest(LocalFolderSource(tmp_path)).succeeded == 1

    (tmp_path / "doc.md").write_text("KABOOM version two")
    report = _exploding_service(conn).ingest(LocalFolderSource(tmp_path))
    assert report.succeeded == 0 and len(report.failed) == 1

    status, error = conn.execute("SELECT status, error FROM documents").fetchone()
    assert status == "ready"                      # old version still live
    assert "embedder blew up" in error            # failure recorded
    chunk_text = conn.execute("SELECT text FROM chunks").fetchone()[0]
    assert chunk_text == "version one content"    # old chunks intact


def test_store_failure_mid_transaction_rolls_back_to_previous_version(conn, tmp_path):
    (tmp_path / "doc.md").write_text("version one content")
    service = _service(conn)
    assert service.ingest(LocalFolderSource(tmp_path)).succeeded == 1

    (tmp_path / "doc.md").write_text("version two content")
    store = FailingChunksStore(PgVectorStore(conn))
    failing = _service(conn, [_vector(conn, store=store)])
    report = failing.ingest(LocalFolderSource(tmp_path))
    assert report.succeeded == 0 and len(report.failed) == 1
    chunk_text = conn.execute("SELECT text FROM chunks").fetchone()[0]
    assert chunk_text == "version one content"    # rollback kept v1 chunks
    assert conn.execute("SELECT status FROM documents").fetchone()[0] == "ready"


def test_brand_new_document_failure_creates_failed_row(conn, tmp_path):
    (tmp_path / "fresh.md").write_text("KABOOM")
    report = _exploding_service(conn).ingest(LocalFolderSource(tmp_path))
    assert report.succeeded == 0
    row = conn.execute("SELECT status, error FROM documents").fetchone()
    assert row[0] == "failed" and "embedder blew up" in row[1]


def test_embedding_cost_recorded_even_when_persistence_fails(conn, tmp_path):
    (tmp_path / "doc.md").write_text("content that gets embedded")
    cost = RecordingCost()
    failing_strategy = _vector(conn, store=FailingChunksStore(PgVectorStore(conn)))
    service = _service(conn, [failing_strategy], cost=cost)
    report = service.ingest(LocalFolderSource(tmp_path))
    assert report.succeeded == 0 and len(report.failed) == 1
    assert [event[0] for event in cost.events] == ["embedding"]  # spend still recorded


def test_index_cost_recorded_when_marking_ready_fails(conn, tmp_path):
    (tmp_path / "doc.md").write_text("content that gets embedded")
    cost = RecordingCost()
    # The strategy embeds and returns its report; persistence then fails afterwards.
    service = _service(conn, store=FailingMarkStore(PgVectorStore(conn)), cost=cost)
    report = service.ingest(LocalFolderSource(tmp_path))
    assert report.succeeded == 0 and len(report.failed) == 1
    assert "mark exploded" in report.failed[0][1]
    assert [event[0] for event in cost.events] == ["embedding"]


def test_strategy_failure_after_embedding_keeps_previous_version_and_records_spend(
    conn, tmp_path
):
    (tmp_path / "doc.md").write_text("version one content")
    assert _service(conn).ingest(LocalFolderSource(tmp_path)).succeeded == 1

    (tmp_path / "doc.md").write_text("version two content")
    cost = RecordingCost()
    failing_strategy = _vector(conn, store=FailingChunksStore(PgVectorStore(conn)))
    report = _service(conn, [failing_strategy], cost=cost).ingest(LocalFolderSource(tmp_path))
    assert report.succeeded == 0
    assert report.failed[0][1] == "chunk write exploded"  # the original error's text
    status, content, error = conn.execute(
        "SELECT status, content, error FROM documents"
    ).fetchone()
    assert (status, content, error) == ("ready", "version one content", "chunk write exploded")
    assert conn.execute("SELECT text FROM chunks").fetchall() == [("version one content",)]
    assert [(e[0], e[4]) for e in cost.events] == [("embedding", "ingest")]
    assert cost.events[0][2] > 0


class ExplodingFailureRecorder:
    """Delegates to a real store but explodes when recording failures."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def record_ingest_failure(self, source_uri, error, dataset_id=DEFAULT_DATASET_ID):
        raise RuntimeError("failure recorder is down")


def test_failure_recording_failure_does_not_abort_the_batch(conn, tmp_path):
    (tmp_path / "a-bad.md").write_text("KABOOM one")
    (tmp_path / "b-good.md").write_text("healthy doc")
    service = _service(
        conn,
        [_vector(conn, ExplodingEmbedder())],
        store=ExplodingFailureRecorder(PgVectorStore(conn)),
    )
    report = service.ingest(LocalFolderSource(tmp_path))
    assert report.succeeded == 1                      # healthy doc still lands
    assert len(report.failed) == 1
    assert "embedder blew up" in report.failed[0][1]  # original error, not recorder error


class ListSource:
    def __init__(self, docs):
        self._docs = docs
        self.iterated = False

    def documents(self):
        self.iterated = True
        yield from self._docs


class SpyStrategy:
    """Records what ingestion hands it; optionally explodes on `add`."""

    name = "spy"

    def __init__(self, traits=None, estimate=None, fail=False):
        self.traits = traits or StrategyTraits(enforces_acl=True)
        self._estimate = estimate or CostEstimate()
        self._fail = fail
        self.added = []

    def availability(self):
        return Availability(ok=True)

    def estimate(self, items, limit=8):
        return self._estimate

    def index(self, dataset, items):
        return self.add(dataset, items)

    def add(self, dataset, items):
        self.added.append((dataset, list(items)))
        if self._fail:
            raise RuntimeError("spy exploded")
        return IndexReport(documents=len(items), chunks=99)

    def remove(self, dataset, document_ids):
        return None

    def answer(self, dataset, question, principals, limit=8, source_ids=None):
        return StrategyAnswer(text="")

    def drop(self, dataset):
        return None


def _doc(uri="file:///a.md", text="alpha content here", tags=("public",)):
    return Document(source_uri=uri, title=uri.rsplit("/", 1)[-1], text=text, acl_tags=list(tags))


def test_ingest_into_named_dataset_only(conn):
    reports = PgDatasetStore(conn).create("reports")
    report = _service(conn).ingest(ListSource([_doc()]), dataset="reports")
    assert report.succeeded == 1
    rows = conn.execute("SELECT dataset_id FROM documents").fetchall()
    assert rows == [(reports.id,)]
    default_count = conn.execute(
        "SELECT count(*) FROM documents WHERE dataset_id = %s", (DEFAULT_DATASET_ID,)
    ).fetchone()[0]
    assert default_count == 0


def test_ingest_unknown_dataset_raises_before_reading_source(conn):
    source = ListSource([_doc()])
    with pytest.raises(UnknownDataset):
        _service(conn).ingest(source, dataset="nope")
    assert source.iterated is False


def test_same_folder_into_two_datasets_gives_independent_documents(conn, tmp_path):
    (tmp_path / "guide.md").write_text("Kilns fire at 1300 degrees.")
    reports = PgDatasetStore(conn).create("reports")
    service = _service(conn)
    assert service.ingest(LocalFolderSource(tmp_path)).succeeded == 1
    assert service.ingest(LocalFolderSource(tmp_path), dataset="reports").succeeded == 1
    rows = conn.execute(
        """SELECT d.dataset_id, count(c.id) FROM documents d
           JOIN chunks c ON c.document_id = d.id GROUP BY d.id, d.dataset_id"""
    ).fetchall()
    assert sorted(rows) == sorted([(DEFAULT_DATASET_ID, 1), (reports.id, 1)])


def test_reingest_same_dataset_updates_in_place(conn, tmp_path):
    (tmp_path / "doc.md").write_text("version one content")
    service = _service(conn)
    assert service.ingest(LocalFolderSource(tmp_path)).succeeded == 1
    first_chunk = conn.execute("SELECT id FROM chunks").fetchone()[0]
    (tmp_path / "doc.md").write_text("version two content")
    assert service.ingest(LocalFolderSource(tmp_path)).succeeded == 1
    assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == 1
    chunks = conn.execute("SELECT id, text FROM chunks").fetchall()
    assert len(chunks) == 1
    assert chunks[0][1] == "version two content"
    assert chunks[0][0] != first_chunk


def test_ingest_stores_content_and_original_path(conn, tmp_path):
    (tmp_path / "doc.md").write_text("stored body text")
    assert _service(conn).ingest(LocalFolderSource(tmp_path)).succeeded == 1
    content, original_path = conn.execute(
        "SELECT content, original_path FROM documents"
    ).fetchone()
    assert content == "stored body text"
    assert original_path == str((tmp_path / "doc.md").resolve())


def test_chunk_count_metadata_still_recorded(conn, tmp_path):
    (tmp_path / "doc.md").write_text("# One\n\nfirst part\n\n# Two\n\nsecond part")
    assert _service(conn).ingest(LocalFolderSource(tmp_path)).succeeded == 1
    chunk_count = _chunk_count(conn, (tmp_path / "doc.md").resolve().as_uri())
    assert chunk_count == conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    assert chunk_count >= 1


def test_all_maintained_strategies_receive_the_document(conn):
    datasets = PgDatasetStore(conn)
    reports = datasets.create("reports")
    datasets.set_strategies(reports.id, "vector", ["vector", "spy"])
    spy = SpyStrategy()
    report = _service(conn, [_vector(conn), spy]).ingest(ListSource([_doc()]), dataset="reports")
    assert report.succeeded == 1
    assert len(spy.added) == 1
    dataset, items = spy.added[0]
    assert dataset.id == reports.id
    doc_id = conn.execute("SELECT id FROM documents").fetchone()[0]
    assert [item.document_id for item in items] == [doc_id]
    assert items[0].text == "alpha content here"
    # chunk_count comes from the active strategy (vector), not the spy's 99
    chunk_count = _chunk_count(conn, "file:///a.md")
    assert chunk_count == 1


def _echo_dataset(conn):
    datasets = PgDatasetStore(conn)
    reports = datasets.create("reports")
    datasets.set_strategies(reports.id, "fake-echo", ["fake-echo"])
    return datasets


def test_mixed_tags_rejected_when_a_maintained_strategy_cannot_enforce_acl(conn):
    datasets = _echo_dataset(conn)
    service = _service(conn, [_vector(conn), FakeEchoStrategy(datasets)])
    first = service.ingest(ListSource([_doc("file:///eng.md", tags=["eng"])]), dataset="reports")
    assert first.succeeded == 1
    report = service.ingest(ListSource([_doc("file:///hr.md", tags=["hr"])]), dataset="reports")
    assert report.succeeded == 0
    assert report.failed[0][1] == (
        "dataset 'reports' uses strategy 'fake-echo', which cannot enforce per-document "
        "permissions, so every document must carry the tags ['eng']; change this document's "
        "tags or run: kilnworks dataset use reports vector"
    )
    status = conn.execute(
        "SELECT status FROM documents WHERE source_uri = 'file:///hr.md'"
    ).fetchone()[0]
    assert status == "failed"


def test_first_document_into_non_enforcing_dataset_is_accepted(conn):
    datasets = _echo_dataset(conn)
    service = _service(conn, [_vector(conn), FakeEchoStrategy(datasets)])
    report = service.ingest(ListSource([_doc(tags=["hr"])]), dataset="reports")
    assert report.succeeded == 1 and report.failed == []


def test_token_cap_fails_document_with_message(conn):
    datasets = PgDatasetStore(conn)
    reports = datasets.create("reports")
    datasets.set_strategies(reports.id, "vector", ["vector", "spy"])
    estimate = CostEstimate(
        index=[
            TokenUsage(kind="chat", model="m", input_tokens=4000, output_tokens=1000),
            TokenUsage(kind="embedding", model="e", input_tokens=777),
        ]
    )
    spy = SpyStrategy(
        traits=StrategyTraits(enforces_acl=True, llm_calls_at_index=True), estimate=estimate
    )
    service = _service(conn, [_vector(conn), spy], max_index_tokens_per_document=1000)
    report = service.ingest(ListSource([_doc()]), dataset="reports")
    assert report.succeeded == 0
    assert report.failed[0][1] == (
        "indexing this document with 'spy' needs about 5000 LLM tokens, "
        "over KILNWORKS_MAX_INDEX_TOKENS_PER_DOCUMENT=1000"
    )
    assert spy.added == []
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0


def test_strategy_failure_rolls_back_document_and_previous_version_survives(conn):
    datasets = PgDatasetStore(conn)
    reports = datasets.create("reports")
    datasets.set_strategies(reports.id, "vector", ["vector", "spy"])
    assert _service(conn, [_vector(conn), SpyStrategy()]).ingest(
        ListSource([_doc(text="version one content")]), dataset="reports"
    ).succeeded == 1

    failing = _service(conn, [_vector(conn), SpyStrategy(fail=True)])
    report = failing.ingest(ListSource([_doc(text="version two content")]), dataset="reports")
    assert report.succeeded == 0
    assert "spy exploded" in report.failed[0][1]
    status, content, error = conn.execute(
        "SELECT status, content, error FROM documents"
    ).fetchone()
    assert (status, content) == ("ready", "version one content")
    assert "spy exploded" in error
    assert conn.execute("SELECT text FROM chunks").fetchall() == [("version one content",)]


class SwitchingSource:
    """Switches the dataset's strategies after `ingest` has started, just before the
    document is handed over, the way a `compare --apply` finishing mid-ingest would."""

    def __init__(self, switch, docs):
        self._switch = switch
        self._docs = docs

    def documents(self):
        self._switch()
        yield from self._docs


def test_ingest_uses_the_strategies_current_when_the_document_is_processed(conn):
    datasets = PgDatasetStore(conn)
    reports = datasets.create("reports")
    spy = SpyStrategy()
    source = SwitchingSource(
        lambda: datasets.set_strategies(reports.id, "spy", ["spy"]), [_doc()]
    )
    report = _service(conn, [_vector(conn), spy]).ingest(source, dataset="reports")
    assert report.succeeded == 1
    assert len(spy.added) == 1
    assert spy.added[0][0].active_strategy == "spy"
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
    assert _chunk_count(conn, "file:///a.md") == 99


def test_ingest_acl_check_uses_the_strategies_current_when_the_document_is_processed(conn):
    datasets = PgDatasetStore(conn)
    reports = datasets.create("reports")
    datasets.set_strategies(reports.id, "vector", ["vector", "spy"])
    blind = SpyStrategy(traits=StrategyTraits(enforces_acl=False))
    service = _service(conn, [_vector(conn), blind])
    first = ListSource([_doc(uri="file:///first.md", tags=("a",))])
    assert service.ingest(first, dataset="reports").succeeded == 1
    source = SwitchingSource(
        lambda: datasets.set_strategies(reports.id, "vector", ["vector"]),
        [_doc(uri="file:///second.md", tags=("b",))],
    )
    report = service.ingest(source, dataset="reports")
    assert report.failed == []
    assert report.succeeded == 1


def test_ingest_waits_for_the_dataset_lock(conn, pg_url):
    datasets = PgDatasetStore(conn)
    holder = connect(pg_url)
    done = threading.Event()
    service = _service(conn)

    def run():
        service.ingest(ListSource([_doc()]))
        done.set()

    with PgDatasetStore(holder).lock(DEFAULT_DATASET_ID):
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        assert not done.wait(0.5)
    assert done.wait(10)
    thread.join(5)
    holder.close()
    assert datasets.items(DEFAULT_DATASET_ID)[0].text == "alpha content here"
