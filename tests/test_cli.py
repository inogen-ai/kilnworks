import json
import shutil
import subprocess
import sys
from pathlib import Path

import psycopg
import pytest
from typer.testing import CliRunner

from kilnworks.adapters.llm.fake import FakeLLM
from kilnworks.adapters.strategies.chunked import ChunkStrategy
from kilnworks.adapters.strategies.contextual import ContextualStrategy
from kilnworks.adapters.strategies.fake import FakeEchoStrategy
from kilnworks.adapters.strategies.hybrid import HybridStrategy
import kilnworks.cli as cli_module
from kilnworks.cli import app
from kilnworks.core.strategies import StrategyIndexError, TokenUsage
from kilnworks.db.connection import connect
from kilnworks.evals.compare import Comparison

runner = CliRunner()
REPO_ROOT = Path(__file__).parents[1]


@pytest.fixture(autouse=True)
def _clean_tables(pg_url):
    yield
    from kilnworks.db.connection import connect, init_db

    conn = connect(pg_url)
    init_db(conn)  # ensure tables exist even if a test dropped nothing
    conn.execute("TRUNCATE documents CASCADE")
    conn.execute("DELETE FROM datasets WHERE name <> 'default'")
    conn.execute(
        "UPDATE datasets SET active_strategy = 'vector', "
        "maintained_strategies = '{vector}' WHERE name = 'default'"
    )
    conn.execute("TRUNCATE cost_events")
    conn.execute("TRUNCATE users")
    conn.close()


def test_cli_end_to_end_with_fake_providers(pg_url, tmp_path, monkeypatch):
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", pg_url)
    monkeypatch.setenv("KILNWORKS_FAKE_PROVIDERS", "true")
    (tmp_path / "note.md").write_text("# Onboarding\n\nNew hires get a kiln on day one.")

    assert runner.invoke(app, ["init-db"]).exit_code == 0

    result = runner.invoke(app, ["ingest", str(tmp_path)])
    assert result.exit_code == 0
    assert "Ingested 1 document(s); 0 failed." in result.output

    result = runner.invoke(app, ["ask", "What do new hires get?"])
    assert result.exit_code == 0
    assert "[1]" in result.output          # FakeLLM's canned reply cites block 1
    assert "Sources:" in result.output
    assert "note" in result.output          # citation title


def test_ingest_reports_failures_without_crashing(pg_url, tmp_path, monkeypatch):
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", pg_url)
    monkeypatch.setenv("KILNWORKS_FAKE_PROVIDERS", "true")
    runner.invoke(app, ["init-db"])
    (tmp_path / "bad.md").write_bytes(b"\xff\xfe invalid utf8 \xff")
    result = runner.invoke(app, ["ingest", str(tmp_path)])
    assert result.exit_code == 1
    assert "1 failed" in result.output


def test_ingest_exits_zero_when_some_documents_succeed(pg_url, tmp_path, monkeypatch):
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", pg_url)
    monkeypatch.setenv("KILNWORKS_FAKE_PROVIDERS", "true")
    runner.invoke(app, ["init-db"])
    (tmp_path / "good.md").write_text("# Title\n\nSome good content.")
    (tmp_path / "zzz-bad.md").write_bytes(b"\xff\xfe invalid utf8 \xff")
    result = runner.invoke(app, ["ingest", str(tmp_path)])
    assert result.exit_code == 0
    assert "1 failed" in result.output
    assert "Ingested 1 document(s); 1 failed." in result.output


def test_ingest_nonexistent_path_fails(pg_url, tmp_path, monkeypatch):
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", pg_url)
    monkeypatch.setenv("KILNWORKS_FAKE_PROVIDERS", "true")
    result = runner.invoke(app, ["ingest", str(tmp_path / "does-not-exist")])
    assert result.exit_code != 0


def test_ask_fails_actionably_when_api_key_missing(pg_url, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # ensure no developer .env is read
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", pg_url)
    monkeypatch.delenv("KILNWORKS_FAKE_PROVIDERS", raising=False)
    monkeypatch.setenv("KILNWORKS_OPENAI_API_KEY", "")

    result = runner.invoke(app, ["ask", "What do new hires get?"])

    assert result.exit_code == 1
    assert "KILNWORKS_OPENAI_API_KEY" in result.output


def test_ask_settings_validation_error_is_friendly(pg_url, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # ensure no developer .env is read
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", pg_url)
    monkeypatch.setenv("KILNWORKS_FAKE_PROVIDERS", "notabool")

    result = runner.invoke(app, ["ask", "What do new hires get?"])

    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert result.output.strip()
    assert "fake_providers" in result.output.lower()


def test_missing_schema_prints_init_db_hint(pg_url, tmp_path, monkeypatch):
    from kilnworks.db.connection import connect

    admin_conn = connect(pg_url)
    try:
        admin_conn.execute("CREATE DATABASE schemaless")
    except psycopg.errors.DuplicateDatabase:
        pass
    admin_conn.close()

    schemaless_url = pg_url.rsplit("/", 1)[0] + "/schemaless"
    monkeypatch.chdir(tmp_path)  # ensure no developer .env is read
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", schemaless_url)
    monkeypatch.setenv("KILNWORKS_FAKE_PROVIDERS", "true")

    result = runner.invoke(app, ["ask", "anything"])

    assert result.exit_code == 1
    assert "init-db" in result.output


def test_init_db_rejects_out_of_range_dimensions_before_connecting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # ensure no developer .env is read
    # Unroutable host: if init-db attempted a connection, it would hang/fail differently
    # (a psycopg.OperationalError) rather than exiting with the dimensions message below.
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", "postgresql://kw@10.255.255.1:5432/kw")
    monkeypatch.setenv("KILNWORKS_EMBEDDING_DIMENSIONS", "3072")

    result = runner.invoke(app, ["init-db"])

    assert result.exit_code == 1
    assert "KILNWORKS_EMBEDDING_DIMENSIONS is 3072" in result.output
    assert "at most 2000 dimensions" in result.output


def test_init_db_rejects_non_positive_dimensions_before_connecting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # ensure no developer .env is read
    # Unroutable host: if init-db attempted a connection, it would hang/fail differently
    # (a psycopg.OperationalError) rather than exiting with the dimensions message below.
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", "postgresql://kw@10.255.255.1:5432/kw")
    monkeypatch.setenv("KILNWORKS_EMBEDDING_DIMENSIONS", "0")

    result = runner.invoke(app, ["init-db"])

    assert result.exit_code == 1
    assert "KILNWORKS_EMBEDDING_DIMENSIONS is 0" in result.output
    assert "must be a positive integer" in result.output
    assert "at most 2000 dimensions" not in result.output


def test_db_unreachable_prints_friendly_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # ensure no developer .env is read
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", "postgresql://kw@127.0.0.1:59999/kw")
    monkeypatch.setenv("KILNWORKS_FAKE_PROVIDERS", "true")
    result = runner.invoke(app, ["ask", "anything"])
    assert result.exit_code == 1
    assert "database" in result.output.lower()
    assert "docker compose up -d db" in result.output


def test_create_user_closes_connection(pg_url, tmp_path, monkeypatch):
    import kilnworks.cli as cli_module
    from kilnworks.db.connection import connect as real_connect

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", pg_url)
    runner.invoke(app, ["init-db"])

    captured = {}

    def _spy_connect(url):
        conn = real_connect(url)
        captured["conn"] = conn
        return conn

    monkeypatch.setattr(cli_module, "connect", _spy_connect)
    result = runner.invoke(
        app, ["create-user", "closes@example.com", "--password", "hunter2"]
    )
    assert result.exit_code == 0
    assert captured["conn"].closed


def test_create_user_and_duplicate(pg_url, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", pg_url)
    runner.invoke(app, ["init-db"])
    result = runner.invoke(
        app,
        ["create-user", "mike@example.com", "--password", "hunter2", "--principal", "hr"],
    )
    assert result.exit_code == 0
    assert "mike@example.com" in result.output and "hr" in result.output
    duplicate = runner.invoke(app, ["create-user", "mike@example.com", "--password", "x"])
    assert duplicate.exit_code == 1
    assert "already exists" in duplicate.output


def test_eval_command_meets_thresholds_on_smoke_dataset(pg_url, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", pg_url)
    monkeypatch.setenv("KILNWORKS_FAKE_PROVIDERS", "true")

    assert runner.invoke(app, ["init-db"]).exit_code == 0

    smoke_corpus = REPO_ROOT / "evals" / "smoke-corpus"
    ingest_result = runner.invoke(app, ["ingest", str(smoke_corpus)])
    assert ingest_result.exit_code == 0

    smoke_dataset = REPO_ROOT / "evals" / "smoke.jsonl"
    result = runner.invoke(
        app,
        [
            "eval",
            str(smoke_dataset),
            "--min-hit-rate",
            "1.0",
            "--min-citation-rate",
            "1.0",
            "--min-faithfulness",
            "1.0",
        ],
    )

    assert result.exit_code == 0
    assert "100%" in result.output


def test_eval_command_fails_when_threshold_not_met(pg_url, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", pg_url)
    monkeypatch.setenv("KILNWORKS_FAKE_PROVIDERS", "true")

    assert runner.invoke(app, ["init-db"]).exit_code == 0

    smoke_corpus = REPO_ROOT / "evals" / "smoke-corpus"
    ingest_result = runner.invoke(app, ["ingest", str(smoke_corpus)])
    assert ingest_result.exit_code == 0

    bad_dataset = tmp_path / "bad.jsonl"
    bad_dataset.write_text(
        '{"question": "What color is the sky on Mars?", '
        '"expected_sources": ["nonexistent-source"]}\n'
    )

    result = runner.invoke(app, ["eval", str(bad_dataset), "--min-hit-rate", "1.0"])

    assert result.exit_code == 1
    assert "hit_rate" in result.output


def _fake_env(monkeypatch, pg_url, tmp_path):
    monkeypatch.chdir(tmp_path)  # ensure no developer .env is read
    monkeypatch.setenv("KILNWORKS_DATABASE_URL", pg_url)
    monkeypatch.setenv("KILNWORKS_FAKE_PROVIDERS", "true")
    assert runner.invoke(app, ["init-db"]).exit_code == 0


def test_dataset_create_list_show(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "q3.md").write_text("# Q3\n\nRevenue grew in the third quarter.")

    created = runner.invoke(app, ["dataset", "create", "reports"])
    assert created.exit_code == 0, created.output
    assert "reports" in created.output
    assert runner.invoke(app, ["ingest", str(corpus), "--dataset", "reports"]).exit_code == 0

    listed = runner.invoke(app, ["dataset", "list"])
    assert listed.exit_code == 0
    assert listed.output.splitlines() == [
        "default  strategy=vector  documents=0",
        "reports  strategy=vector  documents=1",
    ]

    shown = runner.invoke(app, ["dataset", "show", "reports"])
    assert shown.exit_code == 0
    assert "reports  strategy=vector  documents=1" in shown.output
    assert "needs re-ingest" not in shown.output

    conn = connect(pg_url)
    conn.execute("UPDATE documents SET content = NULL")
    conn.close()
    shown = runner.invoke(app, ["dataset", "show", "reports"])
    assert "needs re-ingest: 1" in shown.output

    duplicate = runner.invoke(app, ["dataset", "create", "reports"])
    assert duplicate.exit_code == 1
    assert "dataset 'reports' already exists" in duplicate.output
    invalid = runner.invoke(app, ["dataset", "create", "Bad Name"])
    assert invalid.exit_code == 1
    assert "invalid dataset name 'Bad Name'" in invalid.output
    unknown = runner.invoke(app, ["dataset", "show", "nope"])
    assert unknown.exit_code == 1
    assert "unknown dataset 'nope'; create it with: kilnworks dataset create nope" in (
        unknown.output
    )


def test_ingest_into_unknown_dataset_exits_with_hint(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    (tmp_path / "note.md").write_text("# Note\n\nSome text.")
    result = runner.invoke(app, ["ingest", str(tmp_path), "--dataset", "nope"])
    assert (
        "unknown dataset 'nope'; create it with: kilnworks dataset create nope"
        in result.output
        and result.exit_code == 1
    )


def test_ask_unknown_dataset_exits_with_hint(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    result = runner.invoke(app, ["ask", "anything", "--dataset", "nope"])
    assert result.exit_code == 1
    assert "unknown dataset 'nope'; create it with: kilnworks dataset create nope" in (
        result.output
    )


def test_ask_with_dataset_only_sees_that_dataset(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    handbook, reports = tmp_path / "handbook", tmp_path / "reports"
    handbook.mkdir()
    reports.mkdir()
    (handbook / "onboarding.md").write_text("# Onboarding\n\nNew hires get a kiln.")
    (reports / "quarterly.md").write_text("# Quarterly\n\nNew hires grew by ten.")
    assert runner.invoke(app, ["dataset", "create", "reports"]).exit_code == 0
    assert runner.invoke(app, ["ingest", str(handbook)]).exit_code == 0
    assert runner.invoke(app, ["ingest", str(reports), "--dataset", "reports"]).exit_code == 0

    in_reports = runner.invoke(app, ["ask", "What do new hires get?", "--dataset", "reports"])
    assert in_reports.exit_code == 0
    assert "quarterly" in in_reports.output
    assert "onboarding" not in in_reports.output

    in_default = runner.invoke(app, ["ask", "What do new hires get?"])
    assert in_default.exit_code == 0
    assert "onboarding" in in_default.output
    assert "quarterly" not in in_default.output


def test_eval_runs_against_the_named_dataset(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    assert runner.invoke(app, ["dataset", "create", "smoke"]).exit_code == 0
    smoke_corpus = REPO_ROOT / "evals" / "smoke-corpus"
    assert runner.invoke(app, ["ingest", str(smoke_corpus), "--dataset", "smoke"]).exit_code == 0
    smoke_dataset = str(REPO_ROOT / "evals" / "smoke.jsonl")
    gate = ["--limit", "1", "--min-hit-rate", "1.0"]

    in_smoke = runner.invoke(app, ["eval", smoke_dataset, "--dataset", "smoke", *gate])
    assert in_smoke.exit_code == 0, in_smoke.output
    assert "hit_rate 100%" in in_smoke.output

    in_default = runner.invoke(app, ["eval", smoke_dataset, *gate])  # default is empty
    assert in_default.exit_code == 1

    unknown = runner.invoke(app, ["eval", smoke_dataset, "--dataset", "nope"])
    assert unknown.exit_code == 1
    assert "unknown dataset 'nope'; create it with: kilnworks dataset create nope" in (
        unknown.output
    )


def test_dataset_use_switches_strategy(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "q3.md").write_text("# Q3\n\nRevenue grew in the third quarter.")
    assert runner.invoke(app, ["ingest", str(corpus)]).exit_code == 0

    used = runner.invoke(app, ["dataset", "use", "default", "hybrid", "--yes"])
    assert used.exit_code == 0, used.output
    assert "Dataset 'default' now uses 'hybrid'." in used.output
    shown = runner.invoke(app, ["dataset", "show", "default"])
    assert "default  strategy=hybrid  documents=1" in shown.output
    assert "maintained: hybrid" in shown.output
    asked = runner.invoke(app, ["ask", "What grew in the third quarter?"])
    assert asked.exit_code == 0, asked.output
    assert asked.output.strip()


def test_dataset_use_refuses_pre_upgrade_documents_but_ask_still_works(
    pg_url, tmp_path, monkeypatch
):
    _fake_env(monkeypatch, pg_url, tmp_path)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "q3.md").write_text("# Q3\n\nRevenue grew in the third quarter.")
    assert runner.invoke(app, ["ingest", str(corpus)]).exit_code == 0
    conn = connect(pg_url)
    conn.execute("UPDATE documents SET content = NULL")
    conn.close()

    used = runner.invoke(app, ["dataset", "use", "default", "hybrid", "--yes"])
    assert used.exit_code == 1
    assert "were ingested before datasets existed and have no stored text" in used.output
    assert "re-ingest them first" in used.output
    assert "strategy=vector" in runner.invoke(app, ["dataset", "show", "default"]).output
    asked = runner.invoke(app, ["ask", "What grew in the third quarter?"])
    assert asked.exit_code == 0, asked.output
    assert asked.output.strip()


def test_dataset_use_unknown_strategy_lists_available(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    used = runner.invoke(app, ["dataset", "use", "default", "graph", "--yes"])
    assert used.exit_code == 1
    assert "unknown strategy 'graph'; available: vector, hybrid, contextual" in used.output


def test_dataset_use_prints_cost_estimate_for_llm_strategies(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "q3.md").write_text("# Q3\n\nRevenue grew in the third quarter.")
    assert runner.invoke(app, ["ingest", str(corpus)]).exit_code == 0
    used = runner.invoke(app, ["dataset", "use", "default", "contextual", "--yes"])
    assert used.exit_code == 0, used.output
    assert "Estimated indexing cost: $0.00" in used.output
    assert "Every later ingest into 'default' will also pay" in used.output


def _ingest_one(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "q3.md").write_text("# Q3\n\nRevenue grew in the third quarter.")
    assert runner.invoke(app, ["ingest", str(corpus)]).exit_code == 0


def _clear_costs(pg_url):
    conn = connect(pg_url)
    conn.execute("TRUNCATE cost_events")
    conn.close()


def _ingest_costs(pg_url):
    conn = connect(pg_url)
    rows = conn.execute(
        "SELECT kind, input_tokens, output_tokens FROM cost_events WHERE context = 'ingest'"
    ).fetchall()
    conn.close()
    return rows


def test_dataset_use_records_index_usage_in_the_ledger(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    _ingest_one(tmp_path)
    _clear_costs(pg_url)
    used = runner.invoke(app, ["dataset", "use", "default", "contextual", "--yes"])
    assert used.exit_code == 0, used.output
    rows = _ingest_costs(pg_url)
    assert any(kind == "embedding" and inp > 0 for kind, inp, _ in rows)
    assert any(kind == "chat" and inp > 0 and out > 0 for kind, inp, out in rows)


def test_dataset_use_records_usage_of_a_failed_build(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    _ingest_one(tmp_path)
    _clear_costs(pg_url)

    def failing_index(self, dataset, items):
        raise StrategyIndexError(
            "contextual: provider went away",
            usage=[TokenUsage(kind="chat", model="fake", input_tokens=40, output_tokens=7)],
        )

    monkeypatch.setattr(ContextualStrategy, "index", failing_index)
    used = runner.invoke(app, ["dataset", "use", "default", "contextual", "--yes"])
    assert used.exit_code == 1
    assert "provider went away" in used.output
    assert _ingest_costs(pg_url) == [("chat", 40, 7)]
    shown = runner.invoke(app, ["dataset", "show", "default"])
    assert "strategy=vector" in shown.output


def test_dataset_use_refusal_comes_before_the_prompt(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    _ingest_one(tmp_path)
    conn = connect(pg_url)
    conn.execute("UPDATE documents SET content = NULL")
    conn.close()
    used = runner.invoke(app, ["dataset", "use", "default", "contextual"], input="y\n")
    assert used.exit_code == 1
    assert "Proceed?" not in used.output
    assert "Estimated indexing cost" not in used.output
    assert "re-ingest them first" in used.output


def test_dataset_use_declined_prompt_changes_nothing(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    _ingest_one(tmp_path)
    used = runner.invoke(app, ["dataset", "use", "default", "contextual"], input="n\n")
    assert used.exit_code == 0, used.output
    assert "Proceed?" in used.output
    assert "Aborted; nothing changed." in used.output
    assert "strategy=vector" in runner.invoke(app, ["dataset", "show", "default"]).output


SMOKE_QUESTIONS = [
    ("alpha", "How hot does the alpha test kiln get?", "eleven hundred degrees"),
    ("beta", "What does the beta glaze bucket hold?", "forty litres of celadon"),
    ("gamma", "How long does bisqueware wait on the gamma shelf?", "nine days before glazing"),
]


def _compare_env(monkeypatch, pg_url, tmp_path, rows=SMOKE_QUESTIONS):
    _fake_env(monkeypatch, pg_url, tmp_path)
    corpus = tmp_path / "corpus"
    shutil.copytree(REPO_ROOT / "evals" / "smoke-corpus", corpus)
    assert runner.invoke(app, ["ingest", str(corpus)]).exit_code == 0
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        "".join(
            json.dumps({"question": q, "expected_sources": [stem], "expected_answer": a}) + "\n"
            for stem, q, a in rows
        )
    )
    return questions


def _chunk_strategies(pg_url):
    conn = connect(pg_url)
    try:
        return {r[0] for r in conn.execute("SELECT DISTINCT strategy FROM chunks").fetchall()}
    finally:
        conn.close()


def test_compare_end_to_end_picks_fake_echo_and_applies(pg_url, tmp_path, monkeypatch):
    questions = _compare_env(monkeypatch, pg_url, tmp_path)
    report = tmp_path / "out"
    result = runner.invoke(
        app,
        ["compare", "--dataset", "default", "--questions", str(questions), "--yes", "--apply",
         "--report", str(report)],
    )
    assert result.exit_code == 0, result.output
    assert "Will run:" in result.output and "Winner: fake-echo (applied)" in result.output
    assert str(report / "report.json") in result.output
    comparison = Comparison.model_validate_json((report / "report.json").read_text())
    assert comparison.decision.winner == "fake-echo" and comparison.applied is True
    assert (report / "report.md").read_text().startswith("# Strategy comparison: default")
    shown = runner.invoke(app, ["dataset", "show", "default"])
    assert "strategy=fake-echo" in shown.output
    assert not {"hybrid", "contextual"} & _chunk_strategies(pg_url)


def test_compare_without_yes_asks_and_no_runs_nothing(pg_url, tmp_path, monkeypatch):
    questions = _compare_env(monkeypatch, pg_url, tmp_path)
    report = tmp_path / "out"
    result = runner.invoke(
        app, ["compare", "--questions", str(questions), "--report", str(report)], input="n\n"
    )
    assert result.exit_code == 0, result.output
    assert "Proceed?" in result.output
    assert not report.exists()
    assert not {"hybrid", "contextual"} & _chunk_strategies(pg_url)


def test_compare_restricts_to_named_strategies(pg_url, tmp_path, monkeypatch):
    questions = _compare_env(monkeypatch, pg_url, tmp_path)
    report = tmp_path / "out"
    result = runner.invoke(
        app,
        ["compare", "--questions", str(questions), "--yes", "--report", str(report),
         "--strategies", " vector, hybrid,"],
    )
    assert result.exit_code == 0, result.output
    comparison = Comparison.model_validate_json((report / "report.json").read_text())
    assert [r.strategy for r in comparison.results] == ["vector", "hybrid"]
    assert comparison.applied is False


def test_compare_question_file_without_answers_exits_1_in_one_line(
    pg_url, tmp_path, monkeypatch
):
    questions = _compare_env(monkeypatch, pg_url, tmp_path)
    questions.write_text(json.dumps({"question": "q?", "expected_sources": ["alpha"]}) + "\n")
    result = runner.invoke(app, ["compare", "--questions", str(questions), "--yes"])
    assert result.exit_code == 1
    assert "no expected_answer" in result.output
    assert len(result.output.strip().splitlines()) == 1
    assert "Proceed?" not in result.output


def test_compare_on_empty_dataset_exits_1_in_one_line(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        json.dumps({"question": "q?", "expected_sources": ["a"], "expected_answer": "x"}) + "\n"
    )
    result = runner.invoke(app, ["compare", "--questions", str(questions), "--yes"])
    assert result.exit_code == 1
    assert len(result.output.strip().splitlines()) == 1


def test_compare_unknown_strategy_exits_1_listing_available(pg_url, tmp_path, monkeypatch):
    questions = _compare_env(monkeypatch, pg_url, tmp_path)
    result = runner.invoke(
        app, ["compare", "--questions", str(questions), "--yes", "--strategies", "graph"]
    )
    assert result.exit_code == 1
    assert "unknown strategy 'graph'; available: vector, hybrid, contextual" in result.output


def test_compare_apply_with_no_winner_applied_exits_1_after_writing_report(
    pg_url, tmp_path, monkeypatch
):
    questions = _compare_env(monkeypatch, pg_url, tmp_path)
    report = tmp_path / "out"
    result = runner.invoke(
        app,
        ["compare", "--questions", str(questions), "--yes", "--apply", "--report", str(report),
         "--max-cost-per-question", "-1"],
    )
    assert result.exit_code == 1
    assert "No winner: every strategy was excluded." in result.output
    assert (report / "report.json").exists()


def test_python_dash_m_registers_every_command():
    result = subprocess.run(
        [sys.executable, "-m", "kilnworks.cli", "--help"],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    for name in ("compare", "dataset", "ingest", "eval", "evalset"):
        assert name in result.stdout


def test_compare_with_two_strategies_budget_and_principal(pg_url, tmp_path, monkeypatch):
    questions = _compare_env(monkeypatch, pg_url, tmp_path)
    report = tmp_path / "out"
    result = runner.invoke(
        app,
        ["compare", "--questions", str(questions), "--yes", "--report", str(report),
         "--strategies", "vector,fake-echo", "--max-cost-per-question", "1",
         "--principal", "public"],
    )
    assert result.exit_code == 0, result.output
    comparison = Comparison.model_validate_json((report / "report.json").read_text())
    assert [r.strategy for r in comparison.results] == ["vector", "fake-echo"]


def test_evalset_generate_cli_refuses_to_overwrite(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    target = tmp_path / "out.jsonl"
    target.write_text("keep")
    result = runner.invoke(app, ["evalset", "generate", "-o", str(target)])
    assert result.exit_code == 1
    assert f"{target} already exists; use --force to overwrite" in result.output
    assert target.read_text() == "keep"


def test_evalset_generate_rejects_non_positive_n(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    result = runner.invoke(app, ["evalset", "generate", "-n", "0"])
    assert result.exit_code == 1 and "-n must be at least 1" in result.output


def test_evalset_generate_empty_dataset_and_unknown_dataset(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    empty = runner.invoke(app, ["evalset", "generate"])
    assert empty.exit_code == 1 and "dataset 'default' has no documents" in empty.output
    unknown = runner.invoke(app, ["evalset", "generate", "--dataset", "nope"])
    assert unknown.exit_code == 1 and "unknown dataset 'nope'" in unknown.output


def test_evalset_generate_reports_unusable_model_output_and_records_usage(
    pg_url, tmp_path, monkeypatch
):
    questions = _compare_env(monkeypatch, pg_url, tmp_path)
    assert questions.exists()
    out = tmp_path / "gen.jsonl"
    # the fake provider's canned reply is not JSON, so nothing is usable
    result = runner.invoke(app, ["evalset", "generate", "-n", "3", "-o", str(out)])
    assert result.exit_code == 1
    assert "the model produced no usable questions" in result.output
    assert not out.exists()
    conn = connect(pg_url)
    try:
        row = conn.execute(
            "SELECT count(*) FROM cost_events WHERE context = 'eval' AND kind = 'chat'"
        ).fetchone()
    finally:
        conn.close()
    assert row[0] == 3


def test_evalset_generate_writes_reviewable_file_and_reports_shortfall(
    pg_url, tmp_path, monkeypatch
):
    _compare_env(monkeypatch, pg_url, tmp_path)
    original = cli_module._services_or_exit

    def with_scripted_llm():
        services = original()
        services.llm = FakeLLM('{"question": "Same question?", "expected_answer": "An answer."}')
        return services

    monkeypatch.setattr(cli_module, "_services_or_exit", with_scripted_llm)
    out = tmp_path / "gen.jsonl"
    result = runner.invoke(app, ["evalset", "generate", "-n", "4", "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert f"Wrote 1 question(s) to {out}. Review and edit them before running compare." in (
        result.output.replace("\n", " ")
    )
    assert "3 could not be generated." in result.output
    assert len(out.read_text().splitlines()) == 1
    again = runner.invoke(app, ["evalset", "generate", "-n", "4", "-o", str(out), "--force"])
    assert again.exit_code == 0, again.output


def _eval_costs(pg_url):
    conn = connect(pg_url)
    try:
        return conn.execute(
            "SELECT kind, input_tokens, output_tokens FROM cost_events WHERE context = 'eval'"
        ).fetchall()
    finally:
        conn.close()


def _spy_answers(monkeypatch):
    calls: list[str] = []
    for cls in (ChunkStrategy, FakeEchoStrategy):
        original = cls.answer

        def spy(self, *args, _original=original, **kwargs):
            calls.append(self.name)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(cls, "answer", spy)
    return calls


@pytest.mark.parametrize("where", ["", " WHERE title = 'alpha'"])
def test_compare_refuses_pre_upgrade_documents_before_the_prompt(
    pg_url, tmp_path, monkeypatch, where
):
    questions = _compare_env(monkeypatch, pg_url, tmp_path)
    conn = connect(pg_url)
    conn.execute("UPDATE documents SET content = NULL" + where)
    conn.close()
    _clear_costs(pg_url)
    answered = _spy_answers(monkeypatch)
    result = runner.invoke(
        app, ["compare", "--questions", str(questions), "--apply"], input="y\n"
    )
    assert result.exit_code == 1
    assert len(result.output.strip().splitlines()) == 1
    assert "were ingested before datasets existed and have no stored text" in result.output
    assert "re-ingest them first" in result.output
    assert "has no documents" not in result.output
    assert "Proceed?" not in result.output
    assert answered == []
    assert _eval_costs(pg_url) == []
    assert "strategy=vector" in runner.invoke(app, ["dataset", "show", "default"]).output


def test_compare_on_empty_dataset_says_it_has_no_documents(pg_url, tmp_path, monkeypatch):
    _fake_env(monkeypatch, pg_url, tmp_path)
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        json.dumps({"question": "q?", "expected_sources": ["a"], "expected_answer": "x"}) + "\n"
    )
    result = runner.invoke(app, ["compare", "--questions", str(questions), "--yes"])
    assert result.exit_code == 1
    assert result.output.strip() == "dataset 'default' has no documents"


def test_compare_index_failure_after_spending_exits_1_in_one_line(
    pg_url, tmp_path, monkeypatch
):
    questions = _compare_env(monkeypatch, pg_url, tmp_path)
    _clear_costs(pg_url)

    def failing_index(self, dataset, items):
        ChunkStrategy.index(self, dataset, items)  # writes chunks, then the provider fails
        raise StrategyIndexError(
            "hybrid: rate limited",
            usage=[TokenUsage(kind="embedding", model="fake", input_tokens=40)],
        )

    monkeypatch.setattr(HybridStrategy, "index", failing_index)
    result = runner.invoke(
        app,
        ["compare", "--questions", str(questions), "--yes", "--apply",
         "--strategies", "vector,hybrid", "--report", str(tmp_path / "out")],
    )
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert result.output.strip().splitlines()[-1] == "hybrid: rate limited"
    assert "hybrid" not in _chunk_strategies(pg_url)
    assert ("embedding", 40, 0) in _eval_costs(pg_url)
    assert "strategy=vector" in runner.invoke(app, ["dataset", "show", "default"]).output
    assert not (tmp_path / "out").exists()


def test_compare_estimate_says_it_excludes_judging(pg_url, tmp_path, monkeypatch):
    questions = _compare_env(monkeypatch, pg_url, tmp_path)
    result = runner.invoke(
        app, ["compare", "--questions", str(questions), "--strategies", "vector"], input="n\n"
    )
    assert result.exit_code == 0, result.output
    assert "Estimated cost: $0.00 (excluding judging)" in result.output


@pytest.mark.parametrize("kind", ["missing", "file"])
def test_evalset_generate_checks_the_output_location_before_any_model_call(
    pg_url, tmp_path, monkeypatch, kind
):
    _compare_env(monkeypatch, pg_url, tmp_path)
    _clear_costs(pg_url)
    parent = tmp_path / "nowhere"
    if kind == "file":
        parent.write_text("not a directory")
    out = parent / "gen.jsonl"
    result = runner.invoke(app, ["evalset", "generate", "-n", "2", "-o", str(out)])
    assert result.exit_code == 1
    reason = (
        f"directory {parent} does not exist" if kind == "missing"
        else f"{parent} is not a directory"
    )
    assert result.output.strip() == f"cannot write {out}: {reason}"
    assert _eval_costs(pg_url) == []


def test_evalset_generate_write_failure_exits_1_and_keeps_the_usage(
    pg_url, tmp_path, monkeypatch
):
    _compare_env(monkeypatch, pg_url, tmp_path)
    _clear_costs(pg_url)
    original = cli_module._services_or_exit

    def with_scripted_llm():
        services = original()
        services.llm = FakeLLM('{"question": "Same question?", "expected_answer": "An answer."}')
        return services

    def failing_dump(cases, path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(cli_module, "_services_or_exit", with_scripted_llm)
    monkeypatch.setattr(cli_module, "dump_cases", failing_dump)
    out = tmp_path / "gen.jsonl"
    result = runner.invoke(app, ["evalset", "generate", "-n", "2", "-o", str(out)])
    assert result.exit_code == 1
    assert result.output.strip() == f"cannot write {out}: Permission denied"
    assert len(_eval_costs(pg_url)) == 2
