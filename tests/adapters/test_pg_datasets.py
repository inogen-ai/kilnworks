import threading

import pytest

from kilnworks.adapters.pg_datasets import PgDatasetStore
from kilnworks.adapters.pgvector_store import PgVectorStore
from kilnworks.core.errors import UnknownDataset
from kilnworks.core.models import Document
from kilnworks.core.strategies import DEFAULT_DATASET_ID
from kilnworks.db.connection import connect


def _ready_doc(vectors, uri, title, text, tags=("public",), dataset_id=DEFAULT_DATASET_ID):
    doc_id = vectors.upsert_document(
        Document(source_uri=uri, title=title, text=text, acl_tags=list(tags)), dataset_id
    )
    vectors.mark_document(doc_id, "ready")
    return doc_id


def test_create_get_list(conn):
    store = PgDatasetStore(conn)
    created = store.create("reports")
    assert created.name == "reports"
    assert created.active_strategy == "vector"
    assert created.maintained_strategies == ["vector"]
    assert store.get("reports") == created
    assert [d.name for d in store.list()] == ["default", "reports"]
    with pytest.raises(UnknownDataset, match="unknown dataset 'nope'"):
        store.get("nope")


def test_create_rejects_bad_and_duplicate_names(conn):
    store = PgDatasetStore(conn)
    with pytest.raises(ValueError, match="invalid dataset name"):
        store.create("Has Space")
    store.create("reports")
    with pytest.raises(ValueError, match="dataset 'reports' already exists"):
        store.create("reports")


def test_items_returns_only_ready_documents_with_content(conn):
    store, vectors = PgDatasetStore(conn), PgVectorStore(conn)
    _ready_doc(vectors, "file:///b.md", "B", "bee text")
    _ready_doc(vectors, "file:///a.md", "A", "ay text")
    pending = vectors.upsert_document(Document(source_uri="file:///p.md", title="P", text="x"))
    assert pending
    other = store.create("other")
    _ready_doc(vectors, "file:///o.md", "O", "other text", dataset_id=other.id)
    items = store.items(DEFAULT_DATASET_ID)
    assert [(i.title, i.text) for i in items] == [("A", "ay text"), ("B", "bee text")]
    assert [i.title for i in store.items(other.id)] == ["O"]


def test_missing_content_counts_pre_upgrade_documents(conn):
    store, vectors = PgDatasetStore(conn), PgVectorStore(conn)
    doc_id = _ready_doc(vectors, "file:///old.md", "Old", "t")
    conn.execute("UPDATE documents SET content = NULL WHERE id = %s", (doc_id,))
    assert store.missing_content(DEFAULT_DATASET_ID) == 1
    assert store.items(DEFAULT_DATASET_ID) == []


def test_acl_signatures(conn):
    store, vectors = PgDatasetStore(conn), PgVectorStore(conn)
    _ready_doc(vectors, "file:///1.md", "1", "t", ["eng"])
    _ready_doc(vectors, "file:///2.md", "2", "t", ["eng"])
    _ready_doc(vectors, "file:///3.md", "3", "t", ["hr", "eng"])
    assert store.acl_signatures(DEFAULT_DATASET_ID) == {("eng",), ("eng", "hr")}


def test_set_strategies(conn):
    store = PgDatasetStore(conn)
    ds = store.create("reports")
    store.set_strategies(ds.id, "hybrid", ["vector", "hybrid"])
    got = store.get("reports")
    assert got.active_strategy == "hybrid"
    assert got.maintained_strategies == ["vector", "hybrid"]


def test_count_documents_counts_every_status_within_the_dataset(conn):
    store, vectors = PgDatasetStore(conn), PgVectorStore(conn)
    _ready_doc(vectors, "file:///r.md", "R", "t")
    vectors.upsert_document(Document(source_uri="file:///p.md", title="P", text="x"))
    vectors.record_ingest_failure("file:///f.md", "boom")
    other = store.create("other")
    _ready_doc(vectors, "file:///o.md", "O", "t", dataset_id=other.id)
    assert store.count_documents(DEFAULT_DATASET_ID) == 3
    assert store.count_documents(other.id) == 1


def _lock_in_thread(pg_url, dataset_id):
    """Start a thread that takes the dataset lock on its own connection; the returned
    event is set once it holds the lock."""
    acquired = threading.Event()
    other = connect(pg_url)

    def take():
        try:
            with PgDatasetStore(other).lock(dataset_id):
                acquired.set()
        finally:
            other.close()

    thread = threading.Thread(target=take, daemon=True)
    thread.start()
    return acquired, thread


def test_lock_blocks_another_connection_until_released(conn, pg_url):
    store = PgDatasetStore(conn)
    with store.lock(DEFAULT_DATASET_ID):
        acquired, thread = _lock_in_thread(pg_url, DEFAULT_DATASET_ID)
        assert not acquired.wait(0.5)
    assert acquired.wait(5)
    thread.join(5)


def test_lock_on_one_dataset_does_not_block_another(conn, pg_url):
    store = PgDatasetStore(conn)
    other = store.create("other")
    with store.lock(DEFAULT_DATASET_ID):
        acquired, thread = _lock_in_thread(pg_url, other.id)
        assert acquired.wait(5)
    thread.join(5)


def test_nested_lock_lasts_until_the_outer_transaction_commits(conn, pg_url):
    store = PgDatasetStore(conn)
    with conn.transaction():
        with store.lock(DEFAULT_DATASET_ID):
            pass
        acquired, thread = _lock_in_thread(pg_url, DEFAULT_DATASET_ID)
        assert not acquired.wait(0.5)
    assert acquired.wait(5)
    thread.join(5)


def test_nested_lock_is_released_when_the_outer_transaction_rolls_back(conn, pg_url):
    store = PgDatasetStore(conn)
    with pytest.raises(RuntimeError):
        with conn.transaction():
            with store.lock(DEFAULT_DATASET_ID):
                store.create("rolled-back")
                raise RuntimeError("boom")
    acquired, thread = _lock_in_thread(pg_url, DEFAULT_DATASET_ID)
    assert acquired.wait(5)
    thread.join(5)
    with pytest.raises(UnknownDataset):
        store.get("rolled-back")
