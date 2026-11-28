import time
from uuid import uuid4

import pytest

from kilnworks.adapters.connectors.fake import FakeConnector
from kilnworks.adapters.llm.fake import FakeLLM
from kilnworks.adapters.strategies.fake import FakeEchoStrategy
from kilnworks.core.errors import ProviderError, UnknownDataset
from kilnworks.core.models import CONNECTOR_STATUS_DOWN, ConnectorResult, RetrievedChunk
from kilnworks.core.query import NO_ANSWER_TEXT, SYSTEM_PROMPT, QueryService, format_context
from kilnworks.core.strategies import (
    SourceItem,
    StrategyAnswer,
    StrategyRegistry,
    StrategyTraits,
    TokenUsage,
)
from tests.support import InMemoryDatasets, StubRetriever, make_query_service


def _hit(text, title="doc", heading_path=None, page=None):
    return RetrievedChunk(
        document_id=uuid4(),
        ordinal=0,
        text=text,
        heading_path=heading_path or [],
        page=page,
        source_uri=f"file:///{title}.md",
        title=title,
        score=0.9,
    )


def test_ask_returns_answer_with_parsed_citations():
    results = [_hit("kilns fire at 1300 degrees"), _hit("other", title="other")]
    llm = FakeLLM(reply="They fire at 1300 degrees [1]. See also [2] and again [1].")
    service = make_query_service(results, llm)
    answer = service.ask("How hot?")
    assert [c.index for c in answer.citations] == [1, 2]
    assert answer.citations[0].title == "doc"
    assert answer.citations[1].title == "other"
    assert answer.model == "fake"


def test_out_of_range_citations_are_ignored():
    service = make_query_service([_hit("a")], FakeLLM(reply="See [1] and [7]."))
    answer = service.ask("q")
    assert [c.index for c in answer.citations] == [1]


def test_empty_retrieval_short_circuits_without_llm_call():
    llm = FakeLLM()
    service = make_query_service([], llm)
    answer = service.ask("q")
    assert answer.text == NO_ANSWER_TEXT
    assert answer.citations == []
    assert llm.calls == []


def test_principals_are_passed_to_search():
    results = [_hit("a")]
    service = make_query_service(results, FakeLLM())
    service.ask("q", principals=("hr", "public"), limit=3)
    assert _retriever(service).calls == [(("hr", "public"), 3, None)]


def test_context_blocks_are_numbered_in_prompt():
    results = [_hit("alpha"), _hit("beta", title="b")]
    llm = FakeLLM()
    make_query_service(results, llm).ask("q")
    _, user_prompt = llm.calls[0]
    assert "[1] (doc) alpha" in user_prompt
    assert "[2] (b) beta" in user_prompt
    assert user_prompt.rstrip().endswith("Question: q")


def test_format_context_includes_heading_path():
    results = [_hit("alpha", title="doc", heading_path=["Firing temperatures"])]
    assert "[1] (doc › Firing temperatures) alpha" in format_context(results)


def test_format_context_dedups_first_heading_matching_title():
    results = [
        _hit("alpha", title="kiln-basics", heading_path=["Kiln Basics", "Firing temperatures"])
    ]
    assert "[1] (kiln-basics › Firing temperatures) alpha" in format_context(results)


def test_format_context_keeps_non_matching_first_heading():
    results = [
        _hit("alpha", title="kiln-basics", heading_path=["Other heading", "Firing temperatures"])
    ]
    assert (
        "[1] (kiln-basics › Other heading › Firing temperatures) alpha" in format_context(results)
    )


def test_label_dedup_does_not_mutate_citation_heading_path():
    results = (
        [
            _hit(
                "kilns fire hot",
                title="kiln-basics",
                heading_path=["Kiln Basics", "Firing temperatures"],
            )
        ]
    )
    llm = FakeLLM(reply="Hot [1].")
    answer = make_query_service(results, llm).ask("q")
    assert answer.citations[0].heading_path == ["Kiln Basics", "Firing temperatures"]


def test_citation_carries_heading_path():
    results = [_hit("kilns fire hot", heading_path=["Firing temperatures"])]
    llm = FakeLLM(reply="Hot [1].")
    answer = make_query_service(results, llm).ask("q")
    assert answer.citations[0].heading_path == ["Firing temperatures"]


def test_citation_locator_from_line_start_timestamp():
    results = [_hit("[02:15] welcome to the call")]
    llm = FakeLLM(reply="Said hi [1].")
    answer = make_query_service(results, llm).ask("q")
    assert answer.citations[0].locator == "02:15"


def test_citation_locator_from_hour_timestamp():
    results = [_hit("[1:02:15] later in the call")]
    llm = FakeLLM(reply="Later [1].")
    answer = make_query_service(results, llm).ask("q")
    assert answer.citations[0].locator == "1:02:15"


def test_citation_locator_none_for_normal_doc():
    results = [_hit("kilns fire at 1300 degrees")]
    llm = FakeLLM(reply="Hot [1].")
    answer = make_query_service(results, llm).ask("q")
    assert answer.citations[0].locator is None


def test_citation_locator_none_for_mid_sentence_bracket():
    results = [_hit("call started, see note [12:34] for details")]
    llm = FakeLLM(reply="See it [1].")
    answer = make_query_service(results, llm).ask("q")
    assert answer.citations[0].locator is None


def test_citation_locator_from_pdf_page():
    results = [_hit("kilns fire at 1300 degrees", page=3)]
    llm = FakeLLM(reply="Hot [1].")
    answer = make_query_service(results, llm).ask("q")
    assert answer.citations[0].locator == "p. 3"


def test_citation_page_takes_precedence_over_timestamp():
    results = [_hit("[02:15] this is on page 7", page=7)]
    llm = FakeLLM(reply="See [1].")
    answer = make_query_service(results, llm).ask("q")
    assert answer.citations[0].locator == "p. 7"


def _retriever(service):
    return service._strategies.get("vector")


def _costed_service(results, cost):
    """A service whose retriever reports the query-embedding usage a real one would."""
    usage = [TokenUsage(kind="embedding", model="fake-embedder", input_tokens=2)]
    return QueryService(
        InMemoryDatasets(),
        StrategyRegistry([StubRetriever(results, usage=usage)]),
        FakeLLM(),
        cost=cost,
    )


class RecordingCost:
    def __init__(self):
        self.events = []

    def record_cost(self, kind, model, input_tokens, output_tokens, context, user_id=None):
        self.events.append((kind, model, input_tokens, output_tokens, context, user_id))


def test_answer_language_appends_clause_to_system_prompt():
    results = [_hit("a")]
    llm = FakeLLM()
    service = make_query_service(results, llm, answer_language="French")
    service.ask("q")
    system_prompt, _ = llm.calls[0]
    assert (
        "Always write your answer in French, regardless of the language of the "
        "question or the sources." in system_prompt
    )


def test_no_answer_language_omits_clause_by_default():
    results = [_hit("a")]
    llm = FakeLLM()
    make_query_service(results, llm).ask("q")
    system_prompt, _ = llm.calls[0]
    assert system_prompt == SYSTEM_PROMPT
    assert "Always write your answer in" not in system_prompt


def test_custom_system_prompt_used_verbatim():
    results = [_hit("a")]
    llm = FakeLLM()
    service = make_query_service(results, llm, system_prompt="Custom prompt.")
    service.ask("q")
    system_prompt, _ = llm.calls[0]
    assert system_prompt == "Custom prompt."


def test_custom_system_prompt_with_answer_language_clause():
    results = [_hit("a")]
    llm = FakeLLM()
    service = make_query_service(
        results, llm, system_prompt="Custom prompt.", answer_language="Spanish"
    )
    service.ask("q")
    system_prompt, _ = llm.calls[0]
    assert system_prompt == (
        "Custom prompt. Always write your answer in Spanish, regardless of the "
        "language of the question or the sources."
    )


def test_custom_no_answer_text_used_for_empty_retrieval():
    llm = FakeLLM()
    service = make_query_service([], llm, no_answer_text="Nada.")
    answer = service.ask("q")
    assert answer.text == "Nada."
    assert answer.citations == []


def test_custom_no_answer_text_used_for_empty_retrieval_stream():
    llm = FakeLLM()
    service = make_query_service([], llm, no_answer_text="Nada.")
    events = list(service.ask_stream("q"))
    assert len(events) == 1
    assert events[0].text == "Nada."


def test_ask_records_embedding_and_chat_costs():
    cost = RecordingCost()
    service = _costed_service([_hit("a")], cost)
    service.ask("how hot does it get")
    kinds = [event[0] for event in cost.events]
    assert kinds == ["embedding", "chat"]
    embedding_event, chat_event = cost.events
    assert embedding_event[1] == "fake-embedder" and embedding_event[2] > 0
    assert chat_event[1] == "fake" and chat_event[3] > 0
    assert all(event[4] == "query" for event in cost.events)
    assert all(event[5] is None for event in cost.events)


def test_empty_retrieval_records_no_chat_cost():
    cost = RecordingCost()
    _costed_service([], cost).ask("q")
    assert [event[0] for event in cost.events] == ["embedding"]


def test_ask_attributes_costs_to_user():
    cost = RecordingCost()
    service = _costed_service([_hit("a")], cost)
    service.ask("q", user_id="user-42")
    assert all(event[5] == "user-42" for event in cost.events)


def test_ask_stream_yields_deltas_then_answer_with_citations():
    results = [_hit("kilns fire hot")]
    service = make_query_service(results, FakeLLM(reply="Very hot [1]"))
    events = list(service.ask_stream("how hot?"))
    *deltas, answer = events
    assert "".join(deltas) == "Very hot [1]"
    assert answer.text == "Very hot [1]"
    assert [c.index for c in answer.citations] == [1]
    assert answer.model == "fake"


def test_ask_stream_empty_retrieval_short_circuits():
    llm = FakeLLM()
    events = list(make_query_service([], llm).ask_stream("q"))
    assert len(events) == 1
    assert events[0].text == NO_ANSWER_TEXT
    assert llm.calls == []


class _RaisingLLM:
    """A provider whose stream yields one delta then blows up mid-iteration."""

    def stream(self, system, user):
        yield "partial "
        raise ProviderError("fake", "connection reset mid-stream")


def test_ask_stream_propagates_provider_error_mid_iteration():
    results = [_hit("a")]
    events = make_query_service(results, _RaisingLLM()).ask_stream("q")
    consumed = [next(events)]
    with pytest.raises(ProviderError):
        next(events)
    assert consumed == ["partial "]


def test_ask_stream_records_costs_with_user():
    cost = RecordingCost()
    service = _costed_service([_hit("a")], cost)
    list(service.ask_stream("q", user_id="user-7"))
    assert [event[0] for event in cost.events] == ["embedding", "chat"]
    assert all(event[5] == "user-7" for event in cost.events)


def test_retrieve_returns_hits_and_records_embedding_cost():
    cost = RecordingCost()
    results = [_hit("kilns are hot")]
    service = _costed_service(results, cost)
    results = service.retrieve("how hot?", principals=("hr",), limit=3, user_id="u-1")
    assert [r.text for r in results] == ["kilns are hot"]
    assert _retriever(service).calls == [(("hr",), 3, None)]
    assert cost.events == [("embedding", "fake-embedder", 2, 0, "query", "u-1")]


def test_retrieve_passes_source_ids_to_index():
    source_a, source_b = uuid4(), uuid4()
    results = [_hit("a")]
    service = make_query_service(results, FakeLLM())
    service.retrieve("q", source_ids=[source_a, source_b])
    assert _retriever(service).calls == [(("public",), 8, [source_a, source_b])]


def test_ask_forwards_source_ids_and_connectors_to_retrieve():
    source_a = uuid4()
    results = [_hit("a")]
    service = make_query_service(results, FakeLLM())
    service.ask("q", source_ids=[source_a], connectors=["slack"])
    assert _retriever(service).calls == [(("public",), 8, [source_a])]


def test_ask_stream_forwards_source_ids_and_connectors_to_retrieve():
    source_a = uuid4()
    results = [_hit("a")]
    service = make_query_service(results, FakeLLM())
    list(service.ask_stream("q", source_ids=[source_a], connectors=["slack"]))
    assert _retriever(service).calls == [(("public",), 8, [source_a])]


class FakeRegistry:
    """Tiny fake for the C3 `connector_registry` interface: `allowed_for(principals)`."""

    def __init__(self, connectors):
        self._connectors = connectors

    def allowed_for(self, principals):
        return list(self._connectors)


def test_connector_results_merged_as_citable_chunks():
    results = [_hit("local passage")]
    connector = FakeConnector(
        name="slack",
        results=[
            ConnectorResult(
                title="Thread 1", text="slack text 1", link="https://s/1", connector="slack"
            ),
            ConnectorResult(title="Thread 2", text="slack text 2", connector="slack"),
        ],
    )
    registry = FakeRegistry([connector])
    llm = FakeLLM(reply="Local [1]. Slack says [2] and [3].")
    service = make_query_service(results, llm, connector_registry=registry)

    results = service.retrieve("q", connectors=["slack"])

    assert [r.title for r in results] == ["doc", "slack: Thread 1", "slack: Thread 2"]
    assert results[1].source_uri == "https://s/1"
    assert results[1].text == "slack text 1"
    assert results[2].source_uri == "slack"  # no link -> falls back to connector name
    # Connector selection is by allow-list membership alone; the query path never
    # spawns a second connector process just to probe status().
    assert connector.status_calls == 0

    answer = service.ask("q", connectors=["slack"])
    assert [c.index for c in answer.citations] == [1, 2, 3]
    assert answer.citations[1].title == "slack: Thread 1"
    assert answer.citations[2].title == "slack: Thread 2"


def test_slow_connector_is_skipped_not_fatal():
    results = [_hit("local passage")]
    slow = FakeConnector(name="slow", delay=1.0, results=[
        ConnectorResult(title="never", text="never", connector="slow"),
    ])
    registry = FakeRegistry([slow])
    service = make_query_service(
        results, FakeLLM(reply="Local [1]."), connector_registry=registry,
        connector_timeout=0.05,
    )

    results = service.retrieve("q", connectors=["slow"])

    assert [r.title for r in results] == ["doc"]
    answer = service.ask("q", connectors=["slow"])
    assert answer.text == "Local [1]."


def test_slow_connector_does_not_block_retrieve_wall_clock():
    """A connector far slower than connector_timeout must not stretch retrieve()'s
    wall-clock time out to the connector's delay. Bounded by a shared deadline of
    ~connector_timeout, not by ThreadPoolExecutor's default wait-for-all-threads
    shutdown behavior.
    """
    results = [_hit("local passage")]
    slow = FakeConnector(name="slow", delay=1.0, results=[
        ConnectorResult(title="never", text="never", connector="slow"),
    ])
    registry = FakeRegistry([slow])
    service = make_query_service(
        results, FakeLLM(reply="Local [1]."), connector_registry=registry,
        connector_timeout=0.1,
    )

    start = time.monotonic()
    results = service.retrieve("q", connectors=["slow"])
    elapsed = time.monotonic() - start

    assert [r.title for r in results] == ["doc"]
    msg = f"retrieve() took {elapsed:.3f}s, expected well under the 1.0s connector delay"
    assert elapsed < 0.5, msg


def test_raising_connector_is_skipped():
    results = [_hit("local passage")]
    ok = FakeConnector(
        name="ok",
        results=[ConnectorResult(title="Good", text="good text", connector="ok")],
    )
    bad = FakeConnector(name="bad", raises=RuntimeError("connector exploded"))
    registry = FakeRegistry([ok, bad])
    service = make_query_service(
        results, FakeLLM(reply="ok"), connector_registry=registry
    )

    results = service.retrieve("q", connectors=["ok", "bad"])

    assert [r.title for r in results] == ["doc", "ok: Good"]
    answer = service.ask("q", connectors=["ok", "bad"])
    assert answer.text == "ok"


def test_connectors_not_selected_is_pure_local():
    results = [_hit("local passage")]
    connector = FakeConnector(
        name="slack",
        results=[ConnectorResult(title="Thread", text="text", connector="slack")],
    )
    registry = FakeRegistry([connector])
    service = make_query_service(results, FakeLLM(), connector_registry=registry)

    results_none = service.retrieve("q", connectors=None)
    results_empty = service.retrieve("q", connectors=[])

    assert [r.title for r in results_none] == ["doc"]
    assert [r.title for r in results_empty] == ["doc"]
    assert connector.calls == []

    # A connector not in the selected names is never queried, even when others are.
    other = FakeConnector(
        name="other",
        results=[ConnectorResult(title="X", text="x", connector="other")],
    )
    registry2 = FakeRegistry([connector, other])
    service2 = make_query_service(results, FakeLLM(), connector_registry=registry2)
    service2.retrieve("q", connectors=["slack"])
    assert other.calls == []


def test_down_connector_excluded_via_failing_search_not_status_precheck():
    """A connector self-reporting DOWN status is no longer pre-filtered by a
    status() gate; it is only excluded when its search() actually fails, via the
    existing graceful-degradation handling. status() must not be called at all on
    the query path (that gate spawned every connector's server twice per query).
    """
    results = [_hit("local passage")]
    down = FakeConnector(
        name="down", status=CONNECTOR_STATUS_DOWN, raises=RuntimeError("connector is down")
    )
    registry = FakeRegistry([down])
    service = make_query_service(results, FakeLLM(reply="ok"), connector_registry=registry)

    results = service.retrieve("q", connectors=["down"])

    assert [r.title for r in results] == ["doc"]
    assert down.calls  # search() was attempted...
    assert down.status_calls == 0  # ...but status() never was


def test_unallowed_connector_name_ignored():
    results = [_hit("local passage")]
    registry = FakeRegistry([])  # allowed_for returns nothing -> "slack" is not allowed
    service = make_query_service(results, FakeLLM(), connector_registry=registry)

    results = service.retrieve("q", connectors=["slack"])

    assert [r.title for r in results] == ["doc"]


def test_federated_results_are_capped_at_connector_context_cap():
    """Even with connectors selected that together return more results than the
    cap, the merged federated additions must be capped -- not grow unbounded with
    the number of selected connectors or connector_result_limit."""
    results = [_hit("local passage")]
    many_results = [
        ConnectorResult(title=f"R{i}", text=f"text {i}", connector="c1") for i in range(10)
    ]
    connector = FakeConnector(name="c1", results=many_results)
    registry = FakeRegistry([connector])
    service = make_query_service(
        results,
        FakeLLM(),
        connector_registry=registry,
        connector_result_limit=10,
        connector_context_cap=3,
    )

    results = service.retrieve("q", connectors=["c1"])

    federated = [r for r in results if r.title.startswith("c1:")]
    assert len(federated) == 3


def _item(text, tags, title="doc"):
    return SourceItem(
        document_id=uuid4(),
        source_uri=f"file:///{title}.md",
        title=title,
        text=text,
        acl_tags=tags,
    )


def _echo_service(*items, cost=None, dataset="default"):
    datasets = InMemoryDatasets()
    if dataset != "default":
        datasets.create(dataset)
    datasets.set_strategies(datasets.get(dataset).id, "fake-echo", ["fake-echo"])
    for item in items:
        datasets.add_item(dataset, item)
    strategies = StrategyRegistry([StubRetriever([_hit("a")]), FakeEchoStrategy(datasets)])
    llm = FakeLLM()
    return QueryService(datasets, strategies, llm, cost=cost), llm


def test_unknown_dataset_raises():
    service = make_query_service([_hit("a")])
    with pytest.raises(UnknownDataset):
        service.ask("q", dataset="nope")
    with pytest.raises(UnknownDataset):
        service.retrieve("q", dataset="nope")
    with pytest.raises(UnknownDataset):
        list(service.ask_stream("q", dataset="nope"))


def test_routes_to_the_datasets_active_strategy():
    datasets = InMemoryDatasets()
    reports = datasets.create("reports")
    datasets.set_strategies(reports.id, "hybrid", ["vector", "hybrid"])
    vector = StubRetriever([_hit("vector passage")], name="vector")
    hybrid = StubRetriever([_hit("hybrid passage")], name="hybrid")
    llm = FakeLLM(reply="Hybrid [1].")
    service = QueryService(datasets, StrategyRegistry([vector, hybrid]), llm)

    answer = service.ask("q", ("hr",), 3, dataset="reports")

    assert hybrid.calls == [(("hr",), 3, None)]
    assert vector.calls == []
    assert answer.text == "Hybrid [1]."
    _, user_prompt = llm.calls[0]
    assert "hybrid passage" in user_prompt


def test_non_enforcing_strategy_blocked_for_caller_without_the_tag():
    service, _ = _echo_service(_item("kilns fire hot", ["eng"]))
    answer = service.ask("how hot do kilns fire", principals=["hr"])
    assert answer.text == NO_ANSWER_TEXT and answer.citations == []


def test_non_enforcing_strategy_blocked_when_dataset_has_mixed_tags():
    service, _ = _echo_service(
        _item("kilns fire hot", ["eng"], title="a"),
        _item("payroll runs monthly", ["eng", "hr"], title="b"),
    )
    answer = service.ask("how hot do kilns fire", principals=["eng", "hr"])
    assert answer.text == NO_ANSWER_TEXT and answer.citations == []
    assert service.retrieve("how hot", principals=["eng", "hr"]) == []
    events = list(service.ask_stream("how hot", principals=["eng", "hr"]))
    assert [e.text for e in events] == [NO_ANSWER_TEXT]


def test_non_enforcing_strategy_answers_for_caller_with_the_tag():
    service, llm = _echo_service(_item("kilns fire hot", ["eng"]), dataset="reports")
    answer = service.ask("how hot do kilns fire", principals=["eng"], dataset="reports")
    assert answer.text == "kilns fire hot"
    assert answer.notes == []
    assert llm.calls == []  # answer-only strategy: QueryService makes no LLM call itself
    assert service.retrieve("how hot", principals=["eng"], dataset="reports") == []


def test_answer_only_strategy_notes_ignored_source_filter_and_connectors():
    service, _ = _echo_service(_item("kilns fire hot", ["eng"]))
    answer = service.ask(
        "how hot do kilns fire", principals=["eng"], source_ids=[uuid4()], connectors=["slack"]
    )
    assert answer.text == "kilns fire hot"
    assert answer.notes == ["source filter ignored: strategy 'fake-echo' does not support it",
                            "connectors ignored: strategy 'fake-echo' does not support them"]


def test_answer_only_strategy_streams_text_once_then_answer():
    service, _ = _echo_service(_item("kilns fire hot", ["eng"]))
    events = list(service.ask_stream("how hot do kilns fire", principals=["eng"]))
    assert len(events) == 2
    assert events[0] == "kilns fire hot"
    assert events[1].text == "kilns fire hot"


class _UsageStrategy:
    """Answer-only strategy that reports what it spent."""

    name = "spender"
    traits = StrategyTraits(enforces_acl=True)

    def answer(self, dataset, question, principals, limit=8, source_ids=None):
        return StrategyAnswer(
            text="spent",
            usage=[
                TokenUsage(kind="embedding", model="emb-1", input_tokens=5),
                TokenUsage(kind="chat", model="chat-1", input_tokens=40, output_tokens=7),
            ],
            model="chat-1",
        )


def test_usage_from_strategy_is_recorded_as_query_cost():
    datasets = InMemoryDatasets()
    datasets.set_strategies(datasets.get("default").id, "spender", ["spender"])
    cost = RecordingCost()
    service = QueryService(datasets, StrategyRegistry([_UsageStrategy()]), FakeLLM(), cost=cost)

    answer = service.ask("q", user_id="u-9")

    assert answer.text == "spent"
    assert answer.model == "chat-1"
    assert cost.events == [
        ("embedding", "emb-1", 5, 0, "query", "u-9"),
        ("chat", "chat-1", 40, 7, "query", "u-9"),
    ]


def _blind_retriever_service(*items):
    """The `default` dataset served by a retriever that cannot enforce ACLs."""
    datasets = InMemoryDatasets()
    datasets.set_strategies(datasets.get("default").id, "blind", ["blind"])
    for item in items:
        datasets.add_item("default", item)
    blind = StubRetriever([_hit("kilns fire hot")], name="blind", enforces_acl=False)
    llm = FakeLLM(reply="Hot [1].")
    return QueryService(datasets, StrategyRegistry([blind]), llm), blind, llm


@pytest.mark.parametrize(
    ("items", "principals"),
    [
        ([_item("kilns fire hot", ["eng"])], ["hr"]),
        (
            [
                _item("kilns fire hot", ["eng"], title="a"),
                _item("payroll runs monthly", ["eng", "hr"], title="b"),
            ],
            ["eng", "hr"],
        ),
    ],
    ids=["caller-lacks-the-tag", "mixed-tag-dataset"],
)
def test_non_enforcing_retriever_is_never_called_when_not_permitted(items, principals):
    service, blind, llm = _blind_retriever_service(*items)
    answer = service.ask("how hot", principals=principals)
    assert answer.text == NO_ANSWER_TEXT and answer.citations == []
    events = list(service.ask_stream("how hot", principals=principals))
    assert [e.text for e in events] == [NO_ANSWER_TEXT]
    assert service.retrieve("how hot", principals=principals) == []
    assert blind.calls == [] and llm.calls == []


def test_non_enforcing_retriever_serves_a_caller_with_the_tag():
    service, blind, _ = _blind_retriever_service(_item("kilns fire hot", ["eng"]))
    assert service.ask("how hot", principals=["eng"]).text == "Hot [1]."
    assert [c.text for c in service.retrieve("how hot", principals=["eng"])] == [
        "kilns fire hot"
    ]
    assert len(blind.calls) == 2
