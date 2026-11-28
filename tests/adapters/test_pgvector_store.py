import math
import random
from uuid import uuid4

from kilnworks.adapters.embedders.fake import FakeEmbedder
from kilnworks.adapters.pg_datasets import PgDatasetStore
from kilnworks.adapters.pgvector_store import PgVectorStore
from kilnworks.core.models import Chunk, Document
from kilnworks.core.strategies import DEFAULT_DATASET_ID


def _seed(store, embedder, text, acl_tags):
    doc = Document(source_uri=f"file:///{uuid4()}.md", title="doc", text=text, acl_tags=acl_tags)
    doc_id = store.upsert_document(doc)
    chunk = Chunk(document_id=doc_id, ordinal=0, text=text, acl_tags=acl_tags)
    store.upsert_chunks([chunk], embedder.embed([text]).vectors)
    store.mark_document(doc_id, "ready")
    return doc_id


def test_search_finds_exact_text_as_top_hit(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    _seed(store, embedder, "the kiln fires at 1300 degrees", ["public"])
    _seed(store, embedder, "unrelated onboarding notes", ["public"])
    hits = store.search(embedder.embed(["the kiln fires at 1300 degrees"]).vectors[0], ["public"])
    assert hits[0].text == "the kiln fires at 1300 degrees"
    assert hits[0].score > hits[-1].score or len(hits) == 1


def test_search_filters_by_acl(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    _seed(store, embedder, "salary bands for 2026", ["hr"])
    public_hits = store.search(embedder.embed(["salary bands for 2026"]).vectors[0], ["public"])
    hr_hits = store.search(embedder.embed(["salary bands for 2026"]).vectors[0], ["hr", "public"])
    assert all(hit.text != "salary bands for 2026" for hit in public_hits)
    assert any(hit.text == "salary bands for 2026" for hit in hr_hits)


def test_reingest_same_source_uri_replaces_chunks(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    doc = Document(source_uri="file:///same.md", title="v1", text="old text")
    first_id = store.upsert_document(doc)
    store.upsert_chunks(
        [Chunk(document_id=first_id, ordinal=0, text="old text")],
        embedder.embed(["old text"]).vectors,
    )
    store.delete_chunks(DEFAULT_DATASET_ID, "vector", [first_id])
    second_id = store.upsert_document(
        Document(source_uri="file:///same.md", title="v2", text="new text")
    )
    assert second_id == first_id
    count = conn.execute("SELECT count(*) FROM chunks WHERE document_id = %s", (first_id,))
    assert count.fetchone()[0] == 0


def test_mark_document_records_status_and_error(conn):
    store = PgVectorStore(conn)
    doc_id = store.upsert_document(Document(source_uri="file:///x.md", title="x", text="t"))
    store.mark_document(doc_id, "failed", error="corrupt file")
    row = conn.execute("SELECT status, error FROM documents WHERE id = %s", (doc_id,)).fetchone()
    assert row == ("failed", "corrupt file")


def test_search_excludes_chunks_of_non_ready_documents(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()

    pending_doc = Document(
        source_uri=f"file:///{uuid4()}.md", title="pending", text="kiln firing schedule pending"
    )
    pending_id = store.upsert_document(pending_doc)
    store.upsert_chunks(
        [Chunk(document_id=pending_id, ordinal=0, text="kiln firing schedule pending")],
        embedder.embed(["kiln firing schedule pending"]).vectors,
    )
    # left as "pending" (the default) -- no mark_document call

    failed_doc = Document(
        source_uri=f"file:///{uuid4()}.md", title="failed", text="kiln firing schedule failed"
    )
    failed_id = store.upsert_document(failed_doc)
    store.upsert_chunks(
        [Chunk(document_id=failed_id, ordinal=0, text="kiln firing schedule failed")],
        embedder.embed(["kiln firing schedule failed"]).vectors,
    )
    store.mark_document(failed_id, "failed", error="boom")

    ready_id = _seed(store, embedder, "kiln firing schedule ready", ["public"])

    hits = store.search(embedder.embed(["kiln firing schedule"]).vectors[0], ["public"], limit=10)
    assert {hit.document_id for hit in hits} == {ready_id}


def test_search_scoped_to_source_ids_returns_only_those_docs(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    x_id = _seed(store, embedder, "kiln firing schedule for doc x", ["public"])
    _seed(store, embedder, "kiln firing schedule for doc y", ["public"])
    hits = store.search(
        embedder.embed(["kiln firing schedule"]).vectors[0],
        ["public"],
        10,
        source_ids=[x_id],
    )
    assert hits
    assert {hit.document_id for hit in hits} == {x_id}


def test_search_scoping_never_widens_acl(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    z_id = _seed(store, embedder, "sales pipeline forecast", ["sales"])
    hits = store.search(
        embedder.embed(["sales pipeline forecast"]).vectors[0],
        ["public"],
        10,
        source_ids=[z_id],
    )
    assert hits == []


def test_search_none_source_ids_is_unchanged(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    doc_id = _seed(store, embedder, "unscoped search behaves as before", ["public"])
    hits = store.search(
        embedder.embed(["unscoped search behaves as before"]).vectors[0], ["public"], 10
    )
    assert any(hit.document_id == doc_id for hit in hits)


def test_chunk_page_round_trips_through_upsert_and_search(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    doc = Document(source_uri=f"file:///{uuid4()}.pdf", title="doc", text="page three body")
    doc_id = store.upsert_document(doc)
    store.upsert_chunks(
        [Chunk(document_id=doc_id, ordinal=0, text="page three body", page=3)],
        embedder.embed(["page three body"]).vectors,
    )
    store.mark_document(doc_id, "ready")
    hit = store.search(embedder.embed(["page three body"]).vectors[0], ["public"])[0]
    assert hit.page == 3


def test_chunk_without_page_round_trips_as_none(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    doc = Document(source_uri=f"file:///{uuid4()}.md", title="doc", text="no page here")
    doc_id = store.upsert_document(doc)
    store.upsert_chunks(
        [Chunk(document_id=doc_id, ordinal=0, text="no page here")],
        embedder.embed(["no page here"]).vectors,
    )
    store.mark_document(doc_id, "ready")
    hit = store.search(embedder.embed(["no page here"]).vectors[0], ["public"])[0]
    assert hit.page is None


def test_search_result_carries_document_metadata(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    _seed(store, embedder, "observability guide", ["public"])
    hit = store.search(embedder.embed(["observability guide"]).vectors[0], ["public"])[0]
    assert hit.source_uri.startswith("file:///")
    assert hit.title == "doc"


def test_delete_document_removes_row_and_returns_true(conn):
    store = PgVectorStore(conn)
    doc_id = store.upsert_document(
        Document(source_uri="file:///delete-me.md", title="d", text="t", acl_tags=["public"])
    )
    assert store.delete_document(doc_id, ["public"]) is True
    row = conn.execute("SELECT id FROM documents WHERE id = %s", (doc_id,)).fetchone()
    assert row is None


def test_delete_document_returns_false_when_principals_dont_match(conn):
    store = PgVectorStore(conn)
    doc_id = store.upsert_document(
        Document(source_uri="file:///keep-me.md", title="d", text="t", acl_tags=["sales"])
    )
    assert store.delete_document(doc_id, ["public"]) is False
    row = conn.execute("SELECT id FROM documents WHERE id = %s", (doc_id,)).fetchone()
    assert row is not None


def test_delete_document_chunks_removes_vectors(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    doc_id = _seed(store, embedder, "chunks to be deleted", ["public"])
    store.delete_document_chunks(doc_id)
    hits = store.search(embedder.embed(["chunks to be deleted"]).vectors[0], ["public"])
    assert all(hit.document_id != doc_id for hit in hits)


def test_record_ingest_failure_covers_all_three_status_branches(conn):
    store = PgVectorStore(conn)

    store.record_ingest_failure("file:///new.md", "parse blew up")
    row = conn.execute(
        "SELECT title, status, error FROM documents WHERE source_uri = 'file:///new.md'"
    ).fetchone()
    assert row == ("new", "failed", "parse blew up")

    store.record_ingest_failure("file:///new.md", "failed again")
    row = conn.execute(
        "SELECT status, error FROM documents WHERE source_uri = 'file:///new.md'"
    ).fetchone()
    assert row == ("failed", "failed again")  # non-ready row: stays/becomes failed

    doc = Document(source_uri="file:///live.md", title="live", text="v1")
    doc_id = store.upsert_document(doc)
    store.mark_document(doc_id, "ready")
    store.record_ingest_failure("file:///live.md", "reingest exploded")
    row = conn.execute(
        "SELECT status, error FROM documents WHERE source_uri = 'file:///live.md'"
    ).fetchone()
    assert row == ("ready", "reingest exploded")  # ready row survives with error noted


def _chunk_into(store, embedder, doc_id, text, dataset_id, strategy, tags=("public",)):
    store.delete_chunks(dataset_id, strategy, [doc_id])
    chunk = Chunk(document_id=doc_id, ordinal=0, text=text, acl_tags=list(tags))
    store.upsert_chunks([chunk], embedder.embed([text]).vectors, strategy=strategy)


def test_same_uri_in_two_datasets_is_two_documents(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    other = PgDatasetStore(conn).create("other")
    doc = Document(source_uri="file:///same.md", title="t", text="same text")
    first = store.upsert_document(doc)
    second = store.upsert_document(doc.model_copy(update={"id": uuid4()}), other.id)
    assert first != second
    for doc_id, ds in ((first, DEFAULT_DATASET_ID), (second, other.id)):
        _chunk_into(store, embedder, doc_id, "same text", ds, "vector")
    assert store.delete_document(first, ["public"])
    remaining = conn.execute("SELECT document_id FROM chunks").fetchall()
    assert remaining == [(second,)]


def test_reupsert_same_dataset_keeps_one_document_and_updates_content(conn):
    store = PgVectorStore(conn)
    first = store.upsert_document(Document(source_uri="file:///r.md", title="v1", text="old"))
    second = store.upsert_document(
        Document(source_uri="file:///r.md", title="v2", text="new"), DEFAULT_DATASET_ID
    )
    assert first == second
    rows = conn.execute("SELECT title, content FROM documents").fetchall()
    assert rows == [("v2", "new")]


def test_search_is_scoped_by_dataset_and_strategy(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    other = PgDatasetStore(conn).create("other")
    text = "the kiln fires at 1300 degrees"
    vec = embedder.embed([text]).vectors[0]
    d1 = _seed_doc(store, "file:///1.md", text, DEFAULT_DATASET_ID)
    d2 = _seed_doc(store, "file:///2.md", text, other.id)
    _chunk_into(store, embedder, d1, text, DEFAULT_DATASET_ID, "vector")
    _chunk_into(store, embedder, d1, text, DEFAULT_DATASET_ID, "hybrid")
    _chunk_into(store, embedder, d2, text, other.id, "vector")
    hits = store.search(vec, ["public"], dataset_id=DEFAULT_DATASET_ID, strategy="vector")
    assert len(hits) == 1
    assert hits[0].document_id == d1


def _seed_doc(store, uri, text, dataset_id=DEFAULT_DATASET_ID):
    doc_id = store.upsert_document(Document(source_uri=uri, title="d", text=text), dataset_id)
    store.mark_document(doc_id, "ready")
    return doc_id


def test_keyword_search_matches_any_term_and_respects_acl(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    text = "celadon fires at cone 10"
    doc_id = _seed_doc(store, "file:///k.md", text)
    store.delete_chunks(DEFAULT_DATASET_ID, "hybrid", [doc_id])
    store.upsert_chunks(
        [Chunk(document_id=doc_id, ordinal=0, text=text, acl_tags=["eng"])],
        embedder.embed([text]).vectors,
        strategy="hybrid",
    )
    hits = store.keyword_search("what cone does celadon need", ["eng"])
    assert len(hits) == 1
    assert hits[0].score > 0
    assert store.keyword_search("what cone does celadon need", ["hr"]) == []


def test_keyword_search_with_only_stopwords_returns_empty(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    doc_id = _seed_doc(store, "file:///s.md", "the of and")
    _chunk_into(store, embedder, doc_id, "the of and", DEFAULT_DATASET_ID, "hybrid")
    assert store.keyword_search("the of and", ["public"]) == []


def test_delete_chunks_for_some_documents_only(conn):
    store, embedder = PgVectorStore(conn), FakeEmbedder()
    a = _seed_doc(store, "file:///a.md", "alpha")
    b = _seed_doc(store, "file:///b.md", "beta")
    for doc_id, text in ((a, "alpha"), (b, "beta")):
        _chunk_into(store, embedder, doc_id, text, DEFAULT_DATASET_ID, "vector")
    store.delete_chunks(DEFAULT_DATASET_ID, "vector", [a])
    assert conn.execute("SELECT document_id FROM chunks").fetchall() == [(b,)]
    store.delete_chunks(DEFAULT_DATASET_ID, "vector")
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0


def _unit_vectors(rng: random.Random, n: int, dims: int = 1536) -> list[list[float]]:
    vectors = []
    for _ in range(n):
        v = [rng.gauss(0.0, 1.0) for _ in range(dims)]
        norm = math.sqrt(sum(x * x for x in v))
        vectors.append([x / norm for x in v])
    return vectors


def test_small_dataset_beside_a_large_one_still_finds_its_chunk(conn):
    """The HNSW index picks candidates across every dataset before the dataset filter
    applies; a small dataset must not come back empty because of a large neighbour."""
    store = PgVectorStore(conn)
    big = PgDatasetStore(conn).create("big")
    rng = random.Random(1234)
    target_vec, *noise = _unit_vectors(rng, 601)
    target_doc = _seed_doc(store, "file:///target.md", "target", DEFAULT_DATASET_ID)
    store.upsert_chunks(
        [Chunk(document_id=target_doc, ordinal=0, text="target", acl_tags=["public"])],
        [target_vec],
    )
    big_doc = _seed_doc(store, "file:///big.md", "noise", big.id)
    store.upsert_chunks(
        [
            Chunk(document_id=big_doc, ordinal=i, text=f"noise {i}", acl_tags=["public"])
            for i in range(len(noise))
        ],
        noise,
    )
    conn.execute("ANALYZE chunks")
    # On a table this size the planner would scan exactly; these settings give it the plan
    # it picks for a large table (the HNSW index, then the filters), without inserting
    # thousands of rows. They only last for this test's connection.
    for setting in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
        conn.execute(f"SET {setting} = off")
    # The query points away from the target, so the index's nearest candidates are all
    # in the big dataset.
    query = [-x for x in target_vec]
    hits = store.search(query, ["public"], limit=8, dataset_id=DEFAULT_DATASET_ID)
    assert [hit.text for hit in hits] == ["target"]
