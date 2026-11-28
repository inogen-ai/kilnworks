from kilnworks.core.strategies import IndexReport
from kilnworks.evals.compare import Comparison, Skipped, StrategyResult
from kilnworks.evals.report import render_markdown, render_table, verdict_line, write_report
from kilnworks.evals.winner import Decision


def result(name, correct=0.85, cost=0.0123, index_cost=0.5, blocker=None):
    return StrategyResult(
        strategy=name,
        index=IndexReport(seconds=1.5),
        questions=[],
        correctness=correct,
        correctness_interval=(0.71, 0.93),
        source_hit_rate=0.9,
        faithfulness=0.8,
        median_seconds=0.256,
        cost_per_question=cost,
        index_cost=index_cost,
        by_type={"lookup": 0.9, "multi_hop": 0.5},
        deploy_blocker=blocker,
    )


def decision(winner="hybrid", tied=(), clear=True, reason="quality", excluded=None):
    return Decision(
        winner=winner, tied=list(tied), clear=clear, reason=reason, excluded=excluded or {}
    )


def comparison(results=None, dec=None, skipped=(), warnings=(), applied=False):
    return Comparison(
        dataset="default",
        cases=3,
        results=results if results is not None else [result("vector"), result("hybrid")],
        skipped=list(skipped),
        decision=dec or decision(),
        applied=applied,
        warnings=list(warnings),
    )


def test_table_marks_winner_and_formats_interval():
    text = render_table(comparison())
    assert "* hybrid" in text and "* vector" not in text
    assert "85% (71–93)" in text
    assert "$0.0123" in text and "0.26" in text and "90%" in text and "80%" in text
    assert text.splitlines()[0].split() == [
        "strategy", "correct", "source", "hit", "faithful", "$/question",
        "median", "s", "index", "$", "index", "s", "deployable",
    ]


def test_deployable_column():
    text = render_table(comparison([result("vector"), result("hybrid", blocker="needs re-ingest")]))
    lines = text.splitlines()
    assert lines[1].endswith("yes") and lines[2].endswith("no")


def test_unpriced_cost_prints_unpriced():
    text = render_table(comparison([result("hybrid", cost=None, index_cost=None)]))
    assert text.splitlines()[1].count("unpriced") == 2


def test_verdict_lines():
    assert verdict_line(comparison()) == "Winner: hybrid"
    tied = decision("vector", ["vector", "hybrid"], False, "baseline")
    assert verdict_line(comparison(dec=tied)) == (
        "No clear quality winner among vector, hybrid; picked vector: no change needed"
    )
    cheap = decision("vector", ["vector", "hybrid"], False, "cost")
    assert verdict_line(comparison(dec=cheap)).endswith("picked vector: cheapest")
    fast = decision("vector", ["vector", "hybrid"], False, "speed")
    assert verdict_line(comparison(dec=fast)).endswith("picked vector: fastest")
    none = decision(None, [], False, "none")
    assert verdict_line(comparison(dec=none)) == "No winner: every strategy was excluded."
    assert verdict_line(comparison(applied=True)) == "Winner: hybrid (applied)"


def test_skipped_excluded_and_warnings_are_listed():
    c = comparison(
        dec=decision(excluded={"vector": "over budget"}),
        skipped=[Skipped(strategy="contextual", reason="needs re-ingest")],
        warnings=["Only 3 questions: results are indicative only."],
    )
    lines = render_table(c).splitlines()
    assert lines[3] == "skipped contextual: needs re-ingest"
    assert lines[4] == "excluded vector: over budget"
    assert lines[5] == "Winner: hybrid"
    assert lines[6] == "warning: Only 3 questions: results are indicative only."


def test_markdown_has_title_table_breakdown_verdict_and_warnings():
    md = render_markdown(comparison(warnings=["careful"]))
    assert md.startswith("# Strategy comparison: default\n")
    assert "3 questions" in md
    assert "| * hybrid | 85% (71–93) |" in md
    assert "| strategy | lookup | multi_hop |" in md
    assert "| hybrid | 90% | 50% |" in md
    assert "Winner: hybrid" in md and "- careful" in md


def test_write_report_round_trips_json(tmp_path):
    c = comparison()
    json_path, md_path = write_report(c, tmp_path / "out")
    assert json_path.name == "report.json" and md_path.name == "report.md"
    assert Comparison.model_validate_json(json_path.read_text()) == c
    assert md_path.read_text().startswith("# Strategy comparison: default")
