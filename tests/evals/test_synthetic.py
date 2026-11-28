import csv
import json
from collections import Counter

import pytest

from evals.synthetic.generate import generate
from evals.synthetic.world import CAUSES, build_world
from kilnworks.adapters.sources.parsers import parse_file
from kilnworks.evals.dataset import load_cases

NAMES = ["markdown", "text", "tables"]


def test_world_is_deterministic():
    assert build_world(7) == build_world(7) and build_world(7) != build_world(8)


def test_world_sizes():
    world = build_world(7)
    assert len(world.glazes) == 12
    assert len(world.kilns) == 4
    assert len(world.members) == 20
    assert len(world.firings) == 60
    assert len(world.orders) == 120
    assert all(f.day.year == 2025 for f in world.firings)
    assert all(o.day.year == 2025 for o in world.orders)
    failed = [f for f in world.firings if f.outcome == "failed"]
    assert len(failed) == 12
    assert {f.failure_cause for f in failed} == set(CAUSES)
    assert len({g.name for g in world.glazes}) == 12
    assert len({m.name for m in world.members}) == 20
    assert all(sum(p for _, p in g.ingredients) == 100 for g in world.glazes)


def test_monthly_revenue_values_are_distinct_four_digit_numbers():
    revenue = build_world(7).monthly_revenue()
    assert sorted(revenue) == list(range(1, 13))
    assert len(set(revenue.values())) == 12
    assert all(1000 <= v <= 9999 for v in revenue.values())


def _snapshot(root):
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix != ".xlsx"
    }


@pytest.mark.parametrize("name", NAMES)
def test_generation_is_byte_identical_for_a_seed(name, tmp_path):
    first = generate(tmp_path / "a", 7, [name])[name]
    second = generate(tmp_path / "b", 7, [name])[name]
    assert _snapshot(first) == _snapshot(second)
    for xlsx in (first / "corpus").glob("*.xlsx"):
        other = second / "corpus" / xlsx.name
        assert parse_file(xlsx).text == parse_file(other).text


def test_generate_overwrites_and_returns_dataset_directories(tmp_path):
    generate(tmp_path, 7, ["markdown"])
    paths = generate(tmp_path, 7, ["markdown"])
    assert paths == {"markdown": tmp_path / "markdown"}


def test_unbuilt_datasets_raise_not_implemented_before_writing(tmp_path):
    with pytest.raises(NotImplementedError):
        generate(tmp_path, 7, ["markdown", "pdf"])
    with pytest.raises(NotImplementedError):
        generate(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", NAMES)
def test_questions_are_well_formed(name, tmp_path):
    root = generate(tmp_path, 7, [name])[name]
    cases = load_cases(root / "questions.jsonl")
    stems = {p.stem for p in (root / "corpus").iterdir()}
    assert len(cases) >= 30
    for case in cases:
        assert case.expected_answer.strip()
        assert set(case.expected_sources) <= stems
        assert not any(s in case.question for s in stems if "-" in s)
        assert ".md" not in case.question and ".txt" not in case.question
    counts = Counter(c.question_type for c in cases)
    assert counts["lookup"] >= 12 and counts["multi_hop"] >= 5 and counts["summary"] >= 3
    multi = [c for c in cases if c.question_type == "multi_hop"]
    assert all(1 <= len(set(c.expected_sources)) <= 2 for c in multi)
    assert sum(len(set(c.expected_sources)) == 2 for c in multi) >= 5
    if name == "tables":
        assert counts["aggregate"] >= 10
    else:
        assert counts["aggregate"] == 0 and counts["visual"] == 0
    for line in (root / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        assert list(json.loads(line)) == ["expected_answer", "expected_sources", "question",
                                          "question_type"]


@pytest.mark.parametrize("name", NAMES)
def test_every_corpus_file_parses_with_kilnworks(name, tmp_path):
    root = generate(tmp_path, 7, [name])[name]
    files = sorted((root / "corpus").iterdir())
    assert files
    for path in files:
        assert parse_file(path).text.strip()


def test_lookup_answers_appear_in_their_source_file(tmp_path):
    root = generate(tmp_path, 7, ["markdown"])["markdown"]
    glazes = build_world(7).glazes
    for case in load_cases(root / "questions.jsonl"):
        if case.question_type != "lookup":
            continue
        (stem,) = case.expected_sources
        text = (root / "corpus" / f"{stem}.md").read_text(encoding="utf-8")
        assert case.expected_answer in text, case.question
        if stem == "glaze-handbook":
            glaze = next(g for g in glazes if g.name in case.question)
            section = text.split(f"## {glaze.name}\n", 1)[1].split("\n## ", 1)[0]
            assert case.expected_answer in section, case.question


def test_aggregate_answer_matches_recomputation(tmp_path):
    root = generate(tmp_path, 7, ["tables"])["tables"]
    with (root / "corpus" / "orders.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    cases = [c for c in load_cases(root / "questions.jsonl") if "total revenue" in c.question]
    assert cases
    for case in cases:
        name = case.question.split(" in ")[-1].split()[0]
        number = ["January", "February", "March", "April", "May", "June", "July", "August",
                  "September", "October", "November", "December"].index(name) + 1
        total = sum(
            int(r["quantity"]) * int(r["unit_price"])
            for r in rows if r["date"].startswith(f"2025-{number:02d}-")
        )
        assert case.expected_answer == f"${total}"


def test_file_stems_are_unique_within_a_dataset(tmp_path):
    for name, root in generate(tmp_path, 7, NAMES).items():
        stems = [p.stem for p in (root / "corpus").iterdir()]
        assert len(stems) == len(set(stems)), name
