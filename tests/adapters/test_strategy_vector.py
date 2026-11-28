from kilnworks.adapters.embedders.fake import FakeEmbedder
from kilnworks.adapters.llm.fake import FakeLLM
from kilnworks.adapters.pgvector_store import PgVectorStore
from kilnworks.adapters.strategies.chunked import ChunkStrategy
import pytest
from kilnworks.core.chunking import HeadingAwareChunker
from kilnworks.core.models import Document
from kilnworks.core.query import NO_ANSWER_TEXT
from kilnworks.core.strategies import (
    DEFAULT_DATASET_ID,
    Dataset,
    SourceItem,
    StrategyIndexError,
)

DATASET = Dataset(id=DEFAULT_DATASET_ID, name="default")


def _item(store, title, text, tags=("public",)):
    doc_id = store.upsert_document(
        Document(source_uri=f"file:///{title}.md", title=title, text=text, acl_tags=list(tags))
    )
    store.mark_document(doc_id, "ready")
    return SourceItem(
        document_id=doc_id,
        source_uri=f"file:///{title}.md",
        title=title,
        text=text,
        acl_tags=list(tags),
    )


def _strategy(conn, llm=None):
    store = PgVectorStore(conn)
    llm = llm or FakeLLM()
    return store, llm, ChunkStrategy(store, HeadingAwareChunker(), FakeEmbedder(), llm)


def _chunk_count(conn, doc_id):
    return conn.execute("SELECT count(*) FROM chunks WHERE document_id = %s", (doc_id,)).fetchone()[
        0
    ]


def test_add_then_answer_cites_the_document(conn):
    store, _, strategy = _strategy(conn)
    item = _item(store, "kiln-basics", "Stoneware fires at cone 10.")
    strategy.add(DATASET, [item])
    answer = strategy.answer(DATASET, "What cone does stoneware fire at?", ["public"])
    assert answer.citations[0].title == "kiln-basics"
    assert answer.evidence[0].title == "kiln-basics"
    assert [u.kind for u in answer.usage] == ["embedding", "chat"]
    assert answer.model == "fake"


def test_add_twice_replaces_chunks_not_duplicates(conn):
    store, _, strategy = _strategy(conn)
    item = _item(store, "kiln-basics", "Stoneware fires at cone 10.")
    strategy.add(DATASET, [item])
    first = _chunk_count(conn, item.document_id)
    strategy.add(DATASET, [item])
    assert first >= 1
    assert _chunk_count(conn, item.document_id) == first


def test_index_drops_documents_no_longer_present(conn):
    store, _, strategy = _strategy(conn)
    a = _item(store, "a", "Alpha text.")
    b = _item(store, "b", "Beta text.")
    strategy.add(DATASET, [a, b])
    strategy.index(DATASET, [a])
    assert _chunk_count(conn, a.document_id) >= 1
    assert _chunk_count(conn, b.document_id) == 0


def test_remove_and_drop(conn):
    store, _, strategy = _strategy(conn)
    a = _item(store, "a", "Alpha text.")
    b = _item(store, "b", "Beta text.")
    strategy.add(DATASET, [a, b])
    strategy.remove(DATASET, [a.document_id])
    assert _chunk_count(conn, a.document_id) == 0
    assert _chunk_count(conn, b.document_id) >= 1
    strategy.drop(DATASET)
    assert _chunk_count(conn, b.document_id) == 0


def test_answer_with_no_chunks_returns_no_answer_text_and_no_llm_call(conn):
    _, llm, strategy = _strategy(conn)
    answer = strategy.answer(DATASET, "anything?", ["public"])
    assert answer.text == NO_ANSWER_TEXT
    assert answer.evidence == []
    assert answer.citations == []
    assert llm.calls == []


def test_answer_respects_principals(conn):
    store, llm, strategy = _strategy(conn)
    strategy.add(DATASET, [_item(store, "salaries", "Pay bands.", tags=("hr",))])
    answer = strategy.answer(DATASET, "pay bands?", ["eng"])
    assert answer.text == NO_ANSWER_TEXT
    assert llm.calls == []


def test_report_counts_chunks(conn):
    store, _, strategy = _strategy(conn)
    report = strategy.add(DATASET, [_item(store, "a", "Alpha text.")])
    assert report.documents == 1
    assert report.chunks >= 1
    assert [u.kind for u in report.usage] == ["embedding"]


def test_estimate_scales_with_text_and_limit():
    strategy = ChunkStrategy(None, HeadingAwareChunker(), FakeEmbedder(), FakeLLM())
    item = SourceItem(
        document_id=DEFAULT_DATASET_ID,
        source_uri="u",
        title="t",
        text=" ".join(["word"] * 100),
        acl_tags=["public"],
    )
    small = strategy.estimate([item], limit=2)
    big = strategy.estimate([item, item], limit=8)
    assert small.index[0].kind == "embedding"
    assert small.index[0].input_tokens == 130
    assert big.index[0].input_tokens == 260
    assert small.per_question[0].kind == "chat"
    assert small.per_question[0].input_tokens == 2 * 400 + 200
    assert big.per_question[0].input_tokens == 8 * 400 + 200
    assert big.per_question[0].output_tokens == 200
    assert strategy.availability().ok


def test_estimate_uses_configured_chat_model():
    strategy = ChunkStrategy(
        None, HeadingAwareChunker(), FakeEmbedder(), FakeLLM(), chat_model="gpt-x"
    )
    item = SourceItem(
        document_id=DEFAULT_DATASET_ID, source_uri="u", title="t", text="a b", acl_tags=["public"]
    )
    assert strategy.estimate([item]).per_question[0].model == "gpt-x"


class _Other(ChunkStrategy):
    name = "other"


def test_strategies_and_datasets_are_scoped(conn):
    store, _, vector = _strategy(conn)
    other = _Other(store, HeadingAwareChunker(), FakeEmbedder(), FakeLLM())
    item = _item(store, "kiln-basics", "Stoneware fires at cone 10.")
    vector.index(DATASET, [item])
    other.index(DATASET, [item])
    strategies = {
        row[0]
        for row in conn.execute(
            "SELECT strategy FROM chunks WHERE document_id = %s", (item.document_id,)
        ).fetchall()
    }
    assert strategies == {"vector", "other"}
    for strategy in (vector, other):
        answer = strategy.answer(DATASET, "stoneware cone", ["public"])
        assert answer.evidence[0].document_id == item.document_id

    other.drop(DATASET)
    remaining = {
        row[0]
        for row in conn.execute(
            "SELECT strategy FROM chunks WHERE document_id = %s", (item.document_id,)
        ).fetchall()
    }
    assert remaining == {"vector"}
    assert vector.answer(DATASET, "stoneware cone", ["public"]).evidence

    # A chunk in a second dataset is invisible when answering for the default dataset.
    second_id = conn.execute(
        "INSERT INTO datasets (id, name) VALUES (gen_random_uuid(), 'second') RETURNING id"
    ).fetchone()[0]
    second = Dataset(id=second_id, name="second")
    doc_id = store.upsert_document(
        Document(source_uri="file:///x.md", title="x", text="Raku firing.", acl_tags=["public"]),
        second_id,
    )
    store.mark_document(doc_id, "ready")
    x = SourceItem(
        document_id=doc_id, source_uri="file:///x.md", title="x", text="Raku firing.",
        acl_tags=["public"],
    )
    vector.add(second, [x])
    titles = [e.title for e in vector.answer(DATASET, "raku firing", ["public"]).evidence]
    assert "x" not in titles
    assert [e.title for e in vector.answer(second, "raku firing", ["public"]).evidence] == ["x"]


class _ChunkWriteFails(PgVectorStore):
    def upsert_chunks(self, chunks, embeddings, strategy="vector", contexts=None):
        raise RuntimeError("chunk write exploded")


def test_add_failure_after_embedding_carries_spent_usage(conn):
    store = _ChunkWriteFails(conn)
    embedder = FakeEmbedder()
    strategy = ChunkStrategy(store, HeadingAwareChunker(), embedder, FakeLLM())
    item = _item(store, "doc", "the kiln fires at 1300 degrees")
    with pytest.raises(StrategyIndexError) as caught:
        strategy.add(DATASET, [item])
    expected = embedder.embed(["the kiln fires at 1300 degrees"]).total_tokens
    assert str(caught.value) == "chunk write exploded"
    assert [(u.kind, u.model, u.input_tokens) for u in caught.value.usage] == [
        ("embedding", embedder.model_name, expected)
    ]
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert str(caught.value.__cause__) == "chunk write exploded"
