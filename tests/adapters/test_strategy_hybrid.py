from uuid import uuid4

from kilnworks.adapters.embedders.fake import FakeEmbedder
from kilnworks.adapters.llm.fake import FakeLLM
from kilnworks.adapters.pgvector_store import PgVectorStore
from kilnworks.adapters.strategies.hybrid import HybridStrategy, parse_rerank, rrf
from kilnworks.core.chunking import HeadingAwareChunker
from kilnworks.core.errors import ProviderError
from kilnworks.core.models import Completion, Document
from kilnworks.core.strategies import DEFAULT_DATASET_ID, Dataset, SourceItem

DATASET = Dataset(id=DEFAULT_DATASET_ID, name="default")
RERANK_SYSTEM = "You rank passages by how well they answer a question."


class ScriptedLLM:
    """Replies to the rerank call and the answer call separately; can fail the rerank."""

    def __init__(self, rerank_reply="", answer_reply="Answer. [1]", rerank_error=None):
        self.rerank_reply = rerank_reply
        self.answer_reply = answer_reply
        self.rerank_error = rerank_error
        self.calls: list[tuple[str, str]] = []

    def complete(self, system, user):
        self.calls.append((system, user))
        if system == RERANK_SYSTEM:
            if self.rerank_error:
                raise self.rerank_error
            reply, model = self.rerank_reply, "rerank-model"
        else:
            reply, model = self.answer_reply, "answer-model"
        return Completion(text=reply, model=model, input_tokens=7, output_tokens=3)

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
    return store, HybridStrategy(store, HeadingAwareChunker(), FakeEmbedder(), llm)


def _three_docs(store, strategy):
    items = [
        _item(store, "one", "Alpha pottery glaze notes."),
        _item(store, "two", "Beta pottery glaze notes."),
        _item(store, "three", "Gamma pottery glaze notes."),
    ]
    strategy.add(DATASET, items)
    return items


def _retrieve_titles(strategy, limit=3):
    results, usage = strategy.retrieve(DATASET, "pottery glaze notes", ["public"], limit)
    return [r.title for r in results], usage


def test_rrf_orders_by_summed_reciprocal_rank():
    a, b, c = uuid4(), uuid4(), uuid4()
    result = rrf([[a, b, c], [b, a]])
    assert set(result[:2]) == {a, b}
    assert result[2] == c
    assert rrf([[a, b], [b, c]])[0] == b


def test_parse_rerank_handles_noise_duplicates_and_range():
    assert parse_rerank("3, 1, 3, 9 and 2", 3) == [3, 1, 2]
    assert parse_rerank("I cannot rank these.", 3) is None


def test_keyword_only_match_is_retrieved(conn):
    llm = ScriptedLLM(rerank_reply="no idea")
    store, strategy = _strategy(conn, llm)
    limit = 5
    pool = 20  # HybridStrategy's candidate pool for limit=5: max(20, 4 * limit)
    items = [
        _item(store, f"d{i}", f"Distractor number {i} about clay bodies.")
        for i in range(6 * pool)  # enough that 27 of them out-rank the target by vector
    ]
    target = _item(store, "target", "The controller part KX-4471 limits the ramp rate.")
    strategy.add(DATASET, [*items, target])
    question = "what is KX-4471"
    # The vector leg alone does not reach the target, so only the keyword leg can find it.
    vector = FakeEmbedder().embed([question]).vectors[0]
    vector_pool = store.search(vector, ["public"], pool, strategy="hybrid")
    assert len(vector_pool) == pool
    assert target.document_id not in {hit.document_id for hit in vector_pool}
    answer = strategy.answer(DATASET, question, ["public"], limit=limit)
    assert target.document_id in {e.document_id for e in answer.evidence}


def test_rerank_reply_reorders_results(conn):
    llm = ScriptedLLM(rerank_reply="2, 1")
    store, strategy = _strategy(conn, llm)
    _three_docs(store, strategy)
    fused_llm = ScriptedLLM(rerank_reply="no idea")
    strategy._llm = fused_llm
    fused, _ = _retrieve_titles(strategy)
    strategy._llm = llm
    reranked, usage = _retrieve_titles(strategy)
    assert reranked[:2] == [fused[1], fused[0]]
    assert reranked[2:] == fused[2:]
    chat = [u for u in usage if u.kind == "chat"]
    assert [(u.model, u.input_tokens, u.output_tokens) for u in chat] == [("rerank-model", 7, 3)]
    rerank_user = llm.calls[0][1]
    assert "pottery glaze notes" in rerank_user
    assert rerank_user.endswith(
        "Reply with the passage numbers, most relevant first, separated by commas. Numbers only."
    )


def test_unparsable_rerank_falls_back_to_fused_order(conn):
    store, strategy = _strategy(conn, ScriptedLLM(rerank_reply="none of them"))
    _three_docs(store, strategy)
    titles, _ = _retrieve_titles(strategy)
    assert titles == [r.title for r in _fused(store, strategy, limit=3)]


def _fused(store, strategy, limit):
    vector = FakeEmbedder().embed(["pottery glaze notes"]).vectors[0]
    vec = store.search(vector, ["public"], 20, strategy="hybrid")
    kw = store.keyword_search("pottery glaze notes", ["public"], 20, strategy="hybrid")
    by_id = {r.id: r for r in [*vec, *kw]}
    order = rrf([[r.id for r in vec], [r.id for r in kw]])
    return [by_id[i] for i in order][:limit]


def test_provider_error_in_rerank_falls_back_to_fused_order(conn):
    llm = ScriptedLLM(rerank_error=ProviderError("openai", "boom"))
    store, strategy = _strategy(conn, llm)
    _three_docs(store, strategy)
    titles, usage = _retrieve_titles(strategy)
    assert titles == [r.title for r in _fused(store, strategy, limit=3)]
    assert [u.kind for u in usage] == ["embedding"]


def test_single_candidate_skips_the_rerank_call(conn):
    llm = ScriptedLLM(rerank_reply="1")
    store, strategy = _strategy(conn, llm)
    strategy.add(DATASET, [_item(store, "only", "Stoneware fires at cone 10.")])
    answer = strategy.answer(DATASET, "stoneware cone", ["public"])
    assert all(system != RERANK_SYSTEM for system, _ in llm.calls)
    assert len(llm.calls) == 1
    assert [u.kind for u in answer.usage] == ["embedding", "chat"]


def test_hybrid_respects_principals_on_both_legs(conn):
    llm = FakeLLM()
    store, strategy = _strategy(conn, llm)
    strategy.add(DATASET, [_item(store, "salaries", "Pay bands KX-4471.", tags=("hr",))])
    results, _ = strategy.retrieve(DATASET, "pay bands KX-4471", ["eng"])
    assert results == []
    assert llm.calls == []
    assert strategy.retrieve(DATASET, "pay bands KX-4471", ["hr"])[0]


def test_estimate_adds_a_rerank_entry():
    strategy = HybridStrategy(
        None, HeadingAwareChunker(), FakeEmbedder(), FakeLLM(), chat_model="gpt-x"
    )
    entries = strategy.estimate([], limit=4).per_question
    assert [(u.kind, u.model, u.input_tokens, u.output_tokens) for u in entries] == [
        ("chat", "gpt-x", 4 * 400 + 200, 200),
        ("chat", "gpt-x", 2 * 4 * 200 + 100, 50),
    ]
    assert strategy.name == "hybrid"
