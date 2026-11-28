import pytest

from kilnworks.adapters.embedders.fake import FakeEmbedder
from kilnworks.adapters.llm.fake import FakeLLM
from kilnworks.adapters.pgvector_store import PgVectorStore
from kilnworks.adapters.strategies.contextual import ContextualStrategy
from kilnworks.core.chunking import HeadingAwareChunker
from kilnworks.core.errors import ProviderError
from kilnworks.core.models import Completion, Document
from kilnworks.core.strategies import (
    DEFAULT_DATASET_ID,
    Dataset,
    SourceItem,
    StrategyIndexError,
)

DATASET = Dataset(id=DEFAULT_DATASET_ID, name="default")
CONTEXT_SYSTEM = (
    "You write one or two sentences that situate a passage within its document, "
    "to improve search. Reply with the sentences only."
)


class ScriptedLLM:
    """Context replies in order (an Exception entry is raised); records calls."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system, user):
        self.calls.append((system, user))
        reply = self.replies.pop(0) if self.replies else "ctx"
        if isinstance(reply, Exception):
            raise reply
        return Completion(text=reply, model="ctx-model", input_tokens=11, output_tokens=4)

    def stream(self, system, user):
        raise NotImplementedError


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


def _strategy(conn, llm):
    store = PgVectorStore(conn)
    return store, ContextualStrategy(store, HeadingAwareChunker(), FakeEmbedder(), llm)


def _two_chunk_text():
    return "# One\n\n" + "alpha " * 30 + "\n\n# Two\n\n" + "beta " * 30


def _rows(conn):
    return conn.execute(
        "SELECT context, text, embedding FROM chunks WHERE strategy = 'contextual' "
        "ORDER BY ordinal"
    ).fetchall()


def test_context_is_stored_and_embedded_with_the_chunk(conn):
    reply = "This passage is from the glaze handbook."
    store, strategy = _strategy(conn, FakeLLM(reply=reply))
    strategy.add(DATASET, [_item(store, "handbook", "Stoneware fires at cone 10.")])
    ((context, text, embedding),) = _rows(conn)
    assert context == reply
    expected = FakeEmbedder()._one(reply + "\n\n" + text)
    assert [round(float(x), 5) for x in embedding.to_list()] == [round(x, 5) for x in expected]


def test_one_llm_call_per_chunk_and_usage_reported(conn):
    llm = ScriptedLLM([])
    store, strategy = _strategy(conn, llm)
    report = strategy.add(DATASET, [_item(store, "two", _two_chunk_text())])
    assert report.chunks == 2
    assert len(llm.calls) == 2
    assert all(system == CONTEXT_SYSTEM for system, _ in llm.calls)
    chat = [u for u in report.usage if u.kind == "chat"]
    assert [(u.model, u.input_tokens, u.output_tokens) for u in chat] == [("ctx-model", 11, 4)] * 2
    assert report.usage[-1].kind == "embedding"
    user = llm.calls[0][1]
    assert user.startswith("Document title: two\n\nDocument:\n# One")
    assert "\n\nPassage:\n" in user


def test_blank_reply_gives_empty_context_and_plain_embedding(conn):
    store, strategy = _strategy(conn, ScriptedLLM(["   ", "Second note."]))
    strategy.add(DATASET, [_item(store, "two", _two_chunk_text())])
    (first, second) = _rows(conn)
    assert first[0] == ""
    assert second[0] == "Second note."
    expected = FakeEmbedder()._one(first[1])
    assert [round(float(x), 5) for x in first[2].to_list()] == [round(x, 5) for x in expected]


def test_provider_error_on_one_chunk_does_not_fail_the_document(conn):
    llm = ScriptedLLM([ProviderError("openai", "boom"), "Second note."])
    store, strategy = _strategy(conn, llm)
    report = strategy.add(DATASET, [_item(store, "two", _two_chunk_text())])
    assert report.chunks == 2
    assert [row[0] for row in _rows(conn)] == ["", "Second note."]
    assert len([u for u in report.usage if u.kind == "chat"]) == 1


def test_unexpected_failure_keeps_usage_of_earlier_context_calls(conn):
    llm = ScriptedLLM(["First note.", RuntimeError("bug")])
    store, strategy = _strategy(conn, llm)
    with pytest.raises(StrategyIndexError) as caught:
        strategy.add(DATASET, [_item(store, "two", _two_chunk_text())])
    assert [(u.kind, u.input_tokens) for u in caught.value.usage] == [("chat", 11)]


def test_reply_is_cut_to_500_characters(conn):
    store, strategy = _strategy(conn, ScriptedLLM(["x" * 900]))
    strategy.add(DATASET, [_item(store, "short", "Stoneware fires at cone 10.")])
    assert len(_rows(conn)[0][0]) == 500


def test_long_document_is_truncated_in_the_prompt(conn):
    llm = ScriptedLLM([])
    store, strategy = _strategy(conn, llm)
    text = " ".join(f"w{i}" for i in range(10000))
    strategy.add(DATASET, [_item(store, "long", text)])
    user = llm.calls[0][1]
    document = user.split("Document:\n", 1)[1].split("\n\nPassage:\n", 1)[0]
    assert document == " ".join(f"w{i}" for i in range(6000))


def test_evidence_text_excludes_the_context(conn):
    store, strategy = _strategy(conn, FakeLLM(reply="SECRET-CONTEXT-NOTE"))
    strategy.add(DATASET, [_item(store, "handbook", "Stoneware fires at cone 10.")])
    answer = strategy.answer(DATASET, "stoneware cone", ["public"])
    assert answer.evidence
    assert all("SECRET-CONTEXT-NOTE" not in e.text for e in answer.evidence)


def test_estimate_includes_chat_tokens_at_index():
    strategy = ContextualStrategy(
        None, HeadingAwareChunker(), FakeEmbedder(), FakeLLM(), chat_model="gpt-x"
    )
    small = SourceItem(
        document_id=DEFAULT_DATASET_ID, source_uri="a", title="a", text="word " * 100,
        acl_tags=[],
    )
    big = small.model_copy(update={"text": "word " * 10000})
    index = strategy.estimate([small, big]).index
    chat = [u for u in index if u.kind == "chat"]
    assert [u.kind for u in index] == ["embedding", "chat"]
    # small: 130 tokens -> 1 chunk; big: 13000 tokens -> 33 chunks
    assert (chat[0].model, chat[0].input_tokens, chat[0].output_tokens) == (
        "gpt-x",
        1 * (130 + 300) + 33 * (7800 + 300),
        34 * 80,
    )
    assert strategy.name == "contextual"
    assert strategy.traits.llm_calls_at_index is True
