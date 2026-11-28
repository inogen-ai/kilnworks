import json
from pathlib import Path

import pytest

from kilnworks.evals.dataset import EvalCase, dump_cases, load_cases


def _write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "cases.jsonl"
    path.write_text(content)
    return path


def test_load_cases_parses_valid_jsonl(tmp_path):
    path = _write(
        tmp_path,
        '{"question": "How hot do kilns fire?", "expected_sources": ["firing"]}\n'
        '{"question": "What clay is used?", "expected_sources": ["clay", "materials"]}\n',
    )
    cases = load_cases(path)
    assert cases == [
        EvalCase(question="How hot do kilns fire?", expected_sources=["firing"]),
        EvalCase(question="What clay is used?", expected_sources=["clay", "materials"]),
    ]


def test_load_cases_skips_blank_lines(tmp_path):
    path = _write(
        tmp_path,
        '{"question": "q1", "expected_sources": ["a"]}\n'
        "\n"
        "   \n"
        '{"question": "q2", "expected_sources": ["b"]}\n',
    )
    cases = load_cases(path)
    assert len(cases) == 2
    assert [c.question for c in cases] == ["q1", "q2"]


def test_load_cases_malformed_json_names_line_number(tmp_path):
    path = _write(
        tmp_path,
        '{"question": "q1", "expected_sources": ["a"]}\n'
        "not json at all\n",
    )
    with pytest.raises(ValueError) as exc_info:
        load_cases(path)
    message = str(exc_info.value)
    assert str(path) in message
    assert ":2:" in message


def test_load_cases_invalid_schema_names_line_number(tmp_path):
    path = _write(
        tmp_path,
        '{"question": "q1", "expected_sources": ["a"]}\n'
        '{"question": "", "expected_sources": []}\n',
    )
    with pytest.raises(ValueError) as exc_info:
        load_cases(path)
    message = str(exc_info.value)
    assert str(path) in message
    assert ":2:" in message


def test_load_cases_empty_file_raises(tmp_path):
    path = _write(tmp_path, "")
    with pytest.raises(ValueError, match=r"no eval cases in"):
        load_cases(path)


def test_load_cases_only_blank_lines_raises(tmp_path):
    path = _write(tmp_path, "\n   \n\n")
    with pytest.raises(ValueError, match=r"no eval cases in"):
        load_cases(path)


def test_old_format_cases_still_load(tmp_path):
    path = _write(tmp_path, '{"question": "q1", "expected_sources": ["a"]}\n')
    [case] = load_cases(path)
    assert case.expected_answer == ""
    assert case.question_type == "lookup"
    assert case.locator is None


def test_dump_then_load_round_trips(tmp_path):
    cases = [
        EvalCase(question="q1", expected_sources=["a"]),
        EvalCase(
            question="q2",
            expected_sources=["b", "c"],
            expected_answer="cone 10",
            question_type="multi_hop",
            locator="page 3",
        ),
    ]
    path = tmp_path / "out.jsonl"
    dump_cases(cases, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["question_type"] == "multi_hop"
    assert load_cases(path) == cases


def test_unknown_question_type_is_rejected_with_line_number(tmp_path):
    path = _write(
        tmp_path,
        '{"question": "q1", "expected_sources": ["a"]}\n'
        '{"question": "q2", "expected_sources": ["a"], "question_type": "riddle"}\n',
    )
    with pytest.raises(ValueError) as exc_info:
        load_cases(path)
    message = str(exc_info.value)
    assert f"{path}:2:" in message
    assert "question_type" in message
