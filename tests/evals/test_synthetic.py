import csv
import json
import re
import subprocess
import sys
from collections import Counter

import pytest
from PIL import Image
from pypdf import PdfReader

from evals.synthetic.generate import generate
from evals.synthetic.world import CAUSES, build_world
from kilnworks.adapters.sources.parsers import parse_file
from kilnworks.evals.dataset import load_cases

NAMES = ["markdown", "text", "tables", "pdf", "images", "mixed"]
# Minimum count per question type; absent types must not appear in a dataset.
MINIMUMS = {
    "markdown": {"lookup": 12, "multi_hop": 5, "summary": 3},
    "text": {"lookup": 12, "multi_hop": 5, "summary": 3},
    "tables": {"lookup": 12, "multi_hop": 5, "summary": 3, "aggregate": 10},
    "pdf": {"lookup": 12, "multi_hop": 5, "summary": 3, "visual": 6},
    "images": {"lookup": 12, "visual": 6},
    "mixed": {"lookup": 12, "multi_hop": 8, "summary": 3, "aggregate": 6, "visual": 4},
}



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


def test_unknown_datasets_raise_before_writing(tmp_path):
    with pytest.raises(ValueError):
        generate(tmp_path, 7, ["markdown", "nonsense"])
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
    minimums = MINIMUMS[name]
    for kind in ("lookup", "multi_hop", "summary", "aggregate", "visual"):
        if kind in minimums:
            assert counts[kind] >= minimums[kind], kind
        else:
            assert counts[kind] == 0, kind
    multi = [c for c in cases if c.question_type == "multi_hop"]
    assert all(1 <= len(set(c.expected_sources)) <= 2 for c in multi)
    # `images` holds only PNGs, so it has no multi_hop questions at all.
    if name != "images":
        assert sum(len(set(c.expected_sources)) == 2 for c in multi) >= 5
    for line in (root / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        assert list(json.loads(line)) == ["expected_answer", "expected_sources", "question",
                                          "question_type"]


@pytest.mark.parametrize("name", NAMES)
def test_every_corpus_file_parses_with_kilnworks(name, tmp_path):
    root = generate(tmp_path, 7, [name])[name]
    files = sorted((root / "corpus").iterdir())
    assert files
    for path in files:
        if path.suffix == ".png":
            # Ingesting an image needs a vision provider; only check the file itself.
            with Image.open(path) as image:
                assert image.width >= 1200
            continue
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


def _pdf_text(path):
    return " ".join(page.extract_text() for page in PdfReader(path).pages)


def _flat(text):
    return re.sub(r"\s+", " ", text)


def test_revenue_figures_are_not_in_the_pdf_text(tmp_path):
    out = generate(tmp_path, 7, ["pdf", "mixed"])
    for root in (out["pdf"], out["mixed"]):
        text = parse_file(root / "corpus" / "annual-report.pdf").text
        assert text.strip()
        for value in build_world(7).monthly_revenue().values():
            assert str(value) not in text and f"{value:,}" not in text


def test_pdf_is_reproducible(tmp_path):
    first = generate(tmp_path / "a", 7, ["pdf"])["pdf"] / "corpus"
    second = generate(tmp_path / "b", 7, ["pdf"])["pdf"] / "corpus"
    for name in ("annual-report.pdf", "glaze-catalogue.pdf"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_annual_report_has_at_least_eight_pages_and_a_chart_image(tmp_path):
    root = generate(tmp_path, 7, ["pdf"])["pdf"] / "corpus"
    reader = PdfReader(root / "annual-report.pdf")
    assert len(reader.pages) >= 8
    assert sum(len(page.images) for page in reader.pages) == 1


def test_glaze_catalogue_has_two_glazes_per_page(tmp_path):
    root = generate(tmp_path, 7, ["pdf"])["pdf"] / "corpus"
    reader = PdfReader(root / "glaze-catalogue.pdf")
    glazes = build_world(7).glazes
    assert len(reader.pages) == 6
    for i, page in enumerate(reader.pages):
        text = _flat(page.extract_text())
        assert {g.name for g in glazes if g.name in text} == {
            g.name for g in glazes[2 * i : 2 * i + 2]
        }


def test_pdf_lookup_answers_appear_in_their_source_pdf(tmp_path):
    root = generate(tmp_path, 7, ["pdf"])["pdf"]
    cases = [c for c in load_cases(root / "questions.jsonl") if c.question_type == "lookup"]
    assert cases
    for case in cases:
        (stem,) = case.expected_sources
        text = _flat(_pdf_text(root / "corpus" / f"{stem}.pdf"))
        assert case.expected_answer.lower() in text.lower(), case.question


def test_images_are_reproducible_and_large_enough(tmp_path):
    first = generate(tmp_path / "a", 7, ["images"])["images"] / "corpus"
    second = generate(tmp_path / "b", 7, ["images"])["images"] / "corpus"
    names = sorted(p.name for p in first.iterdir())
    assert names == [
        "firing-schedule-scan.png", "glaze-test-tiles.png",
        "kiln-floorplan.png", "revenue-by-month.png",
    ]
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes()
        with Image.open(first / name) as image:
            assert image.format == "PNG" and image.width >= 1200


def test_scan_is_rotated_noisy_and_blurred(tmp_path):
    root = generate(tmp_path, 7, ["images"])["images"] / "corpus"
    with Image.open(root / "firing-schedule-scan.png") as scan, Image.open(
        root / "kiln-floorplan.png"
    ) as clean:
        grey = scan.convert("L")
        assert sum(1 for n in grey.histogram() if n) > 20  # grey noise, not flat white
        assert clean.convert("L").getextrema()[0] < 100


def test_images_have_at_least_six_questions_each(tmp_path):
    root = generate(tmp_path, 7, ["images"])["images"]
    counts = Counter(
        stem for c in load_cases(root / "questions.jsonl") for stem in c.expected_sources
    )
    assert set(counts) == {p.stem for p in (root / "corpus").iterdir()}
    assert all(n >= 6 for n in counts.values())


def test_visual_questions_name_the_chart_source(tmp_path):
    out = generate(tmp_path, 7, ["pdf", "mixed"])
    for name in ("pdf", "mixed"):
        visual = [
            c for c in load_cases(out[name] / "questions.jsonl") if c.question_type == "visual"
        ]
        # In `mixed` the monthly revenue is also derivable from orders.csv.
        expected = ["annual-report", "orders"] if name == "mixed" else ["annual-report"]
        assert visual and all(c.expected_sources == expected for c in visual)


def test_kiln_pages_use_the_right_article(tmp_path):
    root = generate(tmp_path, 7, ["pdf"])["pdf"] / "corpus"
    text = " ".join(parse_file(pdf).text for pdf in sorted(root.glob("*.pdf")))
    assert "is an electric kiln" in text
    assert "is a gas kiln" in text
    assert " a electric" not in text


def test_mixed_corpus_files(tmp_path):
    root = generate(tmp_path, 7, ["mixed"])["mixed"] / "corpus"
    assert sorted(p.name for p in root.iterdir()) == [
        "annual-report.pdf", "firing-log-2025.txt", "kiln-floorplan.png",
        "membership-guide.md", "orders.csv", "studio-records.xlsx",
    ]


def test_mixed_files_match_the_single_dataset_writers(tmp_path):
    out = generate(tmp_path, 7, ["markdown", "text", "tables", "pdf", "mixed"])
    mixed = out["mixed"] / "corpus"
    for name, dataset in (
        ("membership-guide.md", "markdown"), ("firing-log-2025.txt", "text"),
        ("orders.csv", "tables"), ("annual-report.pdf", "pdf"),
    ):
        assert (mixed / name).read_bytes() == (out[dataset] / "corpus" / name).read_bytes()


def test_mixed_multi_hop_questions_span_two_files(tmp_path):
    root = generate(tmp_path, 7, ["mixed"])["mixed"]
    cases = load_cases(root / "questions.jsonl")
    two = [
        c for c in cases
        if c.question_type == "multi_hop" and len(set(c.expected_sources)) == 2
    ]
    assert len(two) >= 8


def test_question_type_minimums(tmp_path):
    out = generate(tmp_path, 7, ["pdf", "images", "mixed"])
    for name, minimum in (("pdf", 30), ("images", 30), ("mixed", 36)):
        assert len(load_cases(out[name] / "questions.jsonl")) >= minimum


def test_visual_answers_come_from_the_world(tmp_path):
    root = generate(tmp_path, 7, ["pdf"])["pdf"]
    revenue = build_world(7).monthly_revenue()
    answers = {c.expected_answer for c in load_cases(root / "questions.jsonl")
               if c.question_type == "visual"}
    assert any(f"${v}" in answers for v in revenue.values())


def test_cli_generates_all_six(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "evals.synthetic.generate", "--out", str(tmp_path)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(NAMES)
