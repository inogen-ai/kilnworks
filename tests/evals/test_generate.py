import json
from uuid import uuid4

import pytest

from kilnworks.adapters.llm.fake import FakeLLM
from kilnworks.core.errors import ProviderError
from kilnworks.core.models import Completion
from kilnworks.core.strategies import SourceItem
from kilnworks.evals.generate import generate_cases, parse_generated, plan_mix


class ScriptedLLM:
    """Replies from a script in order; an Exception entry is raised for that call."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> Completion:
        self.calls.append((system, user))
        step = self.script[len(self.calls) - 1]
        if isinstance(step, Exception):
            raise step
        return Completion(text=step, model="scripted", input_tokens=10, output_tokens=5)


def _good(n: int) -> str:
    return json.dumps({"question": f"Question {n}?", "expected_answer": f"Answer {n}."})


def _item(title: str, text: str = "alpha beta gamma", uri: str | None = None) -> SourceItem:
    return SourceItem(
        document_id=uuid4(), source_uri=uri or f"{title}.md", title=title, text=text, acl_tags=[]
    )


def _items(count: int) -> list[SourceItem]:
    return [_item(f"doc{i}") for i in range(count)]


def test_plan_mix_40_with_tables():
    assert plan_mix(40, True, 10) == {"lookup": 24, "multi_hop": 6, "summary": 6, "aggregate": 4}


def test_plan_mix_without_tables_or_second_document():
    assert plan_mix(40, False, 1) == {"lookup": 34, "multi_hop": 0, "summary": 6, "aggregate": 0}


def test_parse_generated_tolerates_code_fences_and_prose():
    reply = 'Sure!\n```json\n{"question": "Q?", "expected_answer": "A"}\n```\nHope it helps.'
    assert parse_generated(reply) == {"question": "Q?", "expected_answer": "A"}


@pytest.mark.parametrize(
    "reply",
    [
        "no json here",
        "{not json",
        '{"question": "Q?", "expected_answer": "  "}',
        '{"question": "Q?"}',
        '{"question": 3, "expected_answer": "A"}',
        '["question"]',
    ],
)
def test_parse_generated_rejects_blank_answer_and_non_json(reply):
    assert parse_generated(reply) is None


def test_generate_uses_titles_as_expected_sources():
    items = [*_items(4), _item("sales", uri="sales.csv")]
    llm = ScriptedLLM([_good(i) for i in range(10)])
    cases, usage = generate_cases(items, llm, n=10)
    assert len(cases) == 10 and len(usage) == 10
    titles = {i.title for i in items}
    by_type = {}
    for case in cases:
        by_type.setdefault(case.question_type, []).append(case)
        assert set(case.expected_sources) <= titles
    assert all(len(set(c.expected_sources)) == 2 for c in by_type["multi_hop"])
    assert all(len(c.expected_sources) == 1 for c in by_type["lookup"])
    assert all(c.expected_sources == ["sales"] for c in by_type["aggregate"])
    assert all(c.expected_answer for c in cases)
    assert usage[0].kind == "chat" and usage[0].model == "scripted"


def test_generate_is_deterministic_for_a_seed():
    items = [_item(f"doc{i}", " ".join(f"w{j}" for j in range(4000))) for i in range(5)]
    runs = []
    for shuffled in (items, list(reversed(items))):
        llm = ScriptedLLM([_good(i) for i in range(12)])
        generate_cases(shuffled, llm, n=12, seed=7)
        runs.append(llm.calls)
    assert runs[0] == runs[1]
    other = ScriptedLLM([_good(i) for i in range(12)])
    generate_cases(items, other, n=12, seed=8)
    assert other.calls != runs[0]


def test_long_documents_get_a_1500_word_excerpt_and_short_ones_are_whole():
    long = _item("long", " ".join(f"w{j}" for j in range(4000)))
    short = _item("short", "tiny text here")
    llm = ScriptedLLM([_good(i) for i in range(6)])
    generate_cases([long, short], llm, n=2, seed=1)
    prompts = " ".join(user for _, user in llm.calls)
    assert "tiny text here" in prompts
    long_prompt = next(u for _, u in llm.calls if "Document 1: long" in u)
    body = long_prompt.split("Document 1: long\n", 1)[1].split("\n\n", 1)[0]
    assert len(body.split()) == 1500


def test_every_document_used_before_any_repeats():
    items = _items(12)
    llm = ScriptedLLM([_good(i) for i in range(6)])
    cases, _ = generate_cases(items, llm, n=6, seed=3)  # 7 picks
    picked = [title for c in cases for title in c.expected_sources]
    assert len(picked) == 7 and len(set(picked)) == 7


def test_malformed_replies_are_skipped_not_fatal():
    llm = ScriptedLLM(["junk", _good(1), "{bad", _good(2)])
    cases, usage = generate_cases(_items(3), llm, n=4)
    assert [c.question for c in cases] == ["Question 1?", "Question 2?"]
    assert len(usage) == 4  # unparsable replies still spent tokens


def test_provider_error_on_one_call_is_skipped():
    llm = ScriptedLLM([_good(1), ProviderError("fake", "boom"), _good(2)])
    cases, usage = generate_cases(_items(3), llm, n=3)
    assert len(cases) == 2 and len(usage) == 2


def test_duplicate_questions_are_dropped():
    llm = ScriptedLLM([_good(1), json.dumps({"question": "QUESTION 1?", "expected_answer": "x"})])
    cases, _ = generate_cases(_items(3), llm, n=2)
    assert len(cases) == 1


def test_no_usable_questions_raises():
    with pytest.raises(ValueError, match="the model produced no usable questions"):
        generate_cases(_items(3), FakeLLM(), n=4)
