import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NoReturn

import psycopg
import typer

from kilnworks.adapters.pg_datasets import PgDatasetStore
from kilnworks.adapters.sources.localfolder import LocalFolderSource
from kilnworks.core.errors import (
    DatasetNotReady,
    ProviderError,
    UnknownDataset,
    UnknownStrategy,
)
from kilnworks.core.strategies import DEFAULT_DATASET, Dataset, StrategyIndexError, TokenUsage
from kilnworks.db.connection import connect, init_db
from kilnworks.evals.compare import check_cases, no_runnable_message
from kilnworks.evals.dataset import dump_cases, load_cases
from kilnworks.evals.generate import NoUsableQuestions, generate_cases
from kilnworks.evals.report import render_table, write_report
from kilnworks.evals.runner import EvalRunner
from kilnworks.settings import Settings
from kilnworks.wiring import (
    Services,
    build_comparator,
    build_judge,
    build_price_table,
    build_services,
    embedding_dimensions_message,
    embedding_dimensions_out_of_range,
    prepare_database,
)

app = typer.Typer(help="Kilnworks: production-grade RAG knowledge assistant.")
dataset_app = typer.Typer(help="Create and inspect datasets.")
app.add_typer(dataset_app, name="dataset")
evalset_app = typer.Typer(help="Generate question sets for compare.")
app.add_typer(evalset_app, name="evalset")

DATASET_OPTION = typer.Option(DEFAULT_DATASET, "--dataset", help="Dataset name")


def _die(message: str) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(code=1)


def _db_help(exc: Exception) -> str:
    return (
        f"Could not connect to the database: {exc}\n"
        "Is it running? Try: docker compose up -d db"
    )


def _unknown_dataset(name: str) -> NoReturn:
    _die(f"unknown dataset {name!r}; create it with: kilnworks dataset create {name}")


def _services_or_exit() -> Services:
    try:
        settings = Settings()
        return build_services(settings)
    except ValueError as exc:
        _die(str(exc))
    except psycopg.OperationalError as exc:
        _die(_db_help(exc))


@app.command("init-db")
def init_db_command() -> None:
    """Create the database schema (idempotent)."""
    try:
        settings = Settings()
    except ValueError as exc:
        _die(str(exc))
    if embedding_dimensions_out_of_range(settings.embedding_dimensions):
        _die(embedding_dimensions_message(settings.embedding_dimensions))
    try:
        conn = connect(settings.database_url)
    except ValueError as exc:
        _die(str(exc))
    except psycopg.OperationalError as exc:
        _die(_db_help(exc))
    init_db(conn, dimensions=settings.embedding_dimensions)
    typer.echo("Database initialized.")


@app.command("create-user")
def create_user_command(
    email: str,
    password: str = typer.Option(
        ..., "--password", prompt=True, hide_input=True, help="Password for the new user"
    ),
    display_name: str = typer.Option("", "--display-name"),
    principal: list[str] = typer.Option(None, "--principal", help="Repeatable ACL principal"),
) -> None:
    """Create a user account for API access."""
    from kilnworks.auth.users import PgUserStore

    try:
        conn = connect(Settings().database_url)
    except ValueError as exc:
        _die(str(exc))
    except psycopg.OperationalError as exc:
        _die(_db_help(exc))
    try:
        principals = principal or ["public"]
        try:
            user = PgUserStore(conn).create_user(
                email, password, display_name=display_name, principals=principals
            )
        except ValueError as exc:
            _die(str(exc))
    finally:
        conn.close()
    typer.echo(f"Created user {user.email} with principals {user.principals}")


@app.command()
def ingest(
    path: Path = typer.Argument(..., exists=True, file_okay=False, readable=True),
    dataset: str = DATASET_OPTION,
) -> None:
    """Ingest all supported files under PATH — text/Markdown/PDF/DOCX/HTML/CSV/TSV/XLSX
    plus images and audio/video if a vision/transcription provider is configured (see
    README's "Multimodal ingestion" section)."""
    services = _services_or_exit()
    # provider errors surface per-document in report.failed; systemic outage -> exit 1 below
    try:
        report = services.ingestion.ingest(
            LocalFolderSource(path, media=services.media), dataset=dataset
        )
    except UnknownDataset:
        _unknown_dataset(dataset)
    typer.echo(f"Ingested {report.succeeded} document(s); {len(report.failed)} failed.")
    for uri, error in report.failed:
        typer.echo(f"  FAILED {uri}: {error}", err=True)
    if report.succeeded == 0 and report.failed:
        raise typer.Exit(code=1)


@app.command()
def ask(question: str, dataset: str = DATASET_OPTION) -> None:
    """Ask a question of the knowledge base."""
    services = _services_or_exit()
    try:
        answer = services.query.ask(question, dataset=dataset)
    except UnknownDataset:
        _unknown_dataset(dataset)
    except ProviderError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(answer.text)
    if answer.citations:
        typer.echo("\nSources:")
        for citation in answer.citations:
            typer.echo(f"  [{citation.index}] {citation.title} — {citation.source_uri}")


@app.command("eval")
def eval_command(
    file: Path = typer.Argument(..., exists=True, dir_okay=False),
    limit: int = typer.Option(8, "--limit"),
    min_hit_rate: float = typer.Option(0.0, "--min-hit-rate"),
    min_citation_rate: float = typer.Option(0.0, "--min-citation-rate"),
    min_faithfulness: float = typer.Option(0.0, "--min-faithfulness"),
    principal: list[str] = typer.Option(None, "--principal", help="Repeatable ACL principal"),
    dataset: str = DATASET_OPTION,
) -> None:
    """Run a JSONL eval FILE against a dataset and report retrieval hit rate, citation
    rate, faithfulness."""
    services = _services_or_exit()
    principals = principal or ["public"]
    try:
        services.datasets.get(dataset)
    except UnknownDataset:
        _unknown_dataset(dataset)
    try:
        judge = build_judge(Settings())
        cases = load_cases(file)
    except ValueError as exc:
        _die(str(exc))

    try:
        summary = EvalRunner(services.query, judge).run(cases, principals, limit, dataset)
    except ProviderError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    for result in summary.results:
        hit_mark = "✓" if result.hit else "✗"
        cite_mark = "✓" if result.cited else "✗"
        faith_mark = "✓" if result.faithful else "✗"
        typer.echo(
            f"[hit {hit_mark}] [cite {cite_mark}] [faith {faith_mark}] {result.question}"
        )

    typer.echo(
        f"\n{summary.cases} case(s) — "
        f"hit_rate {summary.hit_rate:.0%}, "
        f"citation_rate {summary.citation_rate:.0%}, "
        f"faithfulness {summary.faithfulness_rate:.0%}"
    )

    failures = []
    if summary.hit_rate < min_hit_rate:
        failures.append(f"hit_rate {summary.hit_rate:.0%} < required {min_hit_rate:.0%}")
    if summary.citation_rate < min_citation_rate:
        failures.append(
            f"citation_rate {summary.citation_rate:.0%} < required {min_citation_rate:.0%}"
        )
    if summary.faithfulness_rate < min_faithfulness:
        failures.append(
            f"faithfulness {summary.faithfulness_rate:.0%} < required {min_faithfulness:.0%}"
        )
    if failures:
        _die("\n".join(failures))


@contextmanager
def _dataset_store_or_exit() -> Iterator[PgDatasetStore]:
    """Dataset commands only touch the database, so they need no provider settings."""
    try:
        conn = connect(Settings().database_url)
    except ValueError as exc:
        _die(str(exc))
    except psycopg.OperationalError as exc:
        _die(_db_help(exc))
    try:
        try:
            prepare_database(conn)
        except ValueError as exc:
            _die(str(exc))
        yield PgDatasetStore(conn)
    finally:
        conn.close()


def _dataset_line(store: PgDatasetStore, dataset: Dataset) -> str:
    documents = store.count_documents(dataset.id)
    return f"{dataset.name}  strategy={dataset.active_strategy}  documents={documents}"


@dataset_app.command("list")
def dataset_list() -> None:
    """List datasets with their active strategy and document count."""
    with _dataset_store_or_exit() as store:
        for dataset in store.list():
            typer.echo(_dataset_line(store, dataset))


@dataset_app.command("create")
def dataset_create(name: str) -> None:
    """Create an empty dataset NAME (served by the vector strategy)."""
    with _dataset_store_or_exit() as store:
        try:
            dataset = store.create(name)
        except ValueError as exc:
            _die(str(exc))
        typer.echo(f"Created dataset {dataset.name} (strategy={dataset.active_strategy})")


@dataset_app.command("show")
def dataset_show(name: str) -> None:
    """Show one dataset: active strategy, document count, maintained strategies."""
    with _dataset_store_or_exit() as store:
        try:
            dataset = store.get(name)
        except UnknownDataset:
            _unknown_dataset(name)
        typer.echo(_dataset_line(store, dataset))
        typer.echo(f"maintained: {', '.join(dataset.maintained_strategies)}")
        missing = store.missing_content(dataset.id)
        if missing > 0:
            typer.echo(f"needs re-ingest: {missing}")


def _record_index_usage(services: Services, usages: list[TokenUsage]) -> None:
    for usage in usages:
        if usage.input_tokens == 0 and usage.output_tokens == 0:
            continue
        services.cost.record_cost(
            usage.kind, usage.model, usage.input_tokens, usage.output_tokens, "ingest"
        )


@dataset_app.command("use")
def dataset_use(
    name: str,
    strategy: str,
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
) -> None:
    """Build STRATEGY's index for dataset NAME and make the dataset use it."""
    try:
        settings = Settings()
    except ValueError as exc:
        _die(str(exc))
    services = _services_or_exit()
    try:
        dataset = services.datasets.get(name)
    except UnknownDataset:
        _unknown_dataset(name)
    try:
        chosen = services.strategies.get(strategy)
        services.manager.check(dataset, strategy)
        if chosen.traits.llm_calls_at_index and chosen.name not in dataset.maintained_strategies:
            estimate = chosen.estimate(services.datasets.items(dataset.id))
            total = build_price_table(settings).total(estimate.index)
            cost = f"${total:.2f}" if total is not None else "unpriced"
            typer.echo(f"Estimated indexing cost: {cost}")
            typer.echo(
                f"Every later ingest into {name!r} will also pay this strategy's "
                "per-document indexing cost."
            )
            if not yes and not typer.confirm("Proceed?"):
                typer.echo("Aborted; nothing changed.")
                raise typer.Exit(code=0)
        report = services.manager.activate(dataset, strategy)
    except StrategyIndexError as exc:
        _record_index_usage(services, exc.usage)
        _die(str(exc))
    except (ValueError, ProviderError) as exc:
        _die(str(exc))
    if report is not None:
        _record_index_usage(services, report.usage)
    typer.echo(f"Dataset {name!r} now uses {strategy!r}.")


@app.command()
def serve() -> None:
    """Run the Kilnworks API server."""
    import uvicorn

    from kilnworks.api.app import create_app

    try:
        settings = Settings()
        api = create_app(settings)
    except ValueError as exc:
        _die(str(exc))
    uvicorn.run(api, host=settings.api_host, port=settings.api_port)


@app.command()
def worker(once: bool = typer.Option(False, "--once", help="Drain the queue and exit.")) -> None:
    """Run the background ingestion worker."""
    from kilnworks.worker.loop import run_worker

    try:
        settings = Settings()
        processed = run_worker(settings, once=once)
    except ValueError as exc:
        _die(str(exc))
    except psycopg.OperationalError as exc:
        _die(_db_help(exc))
    if once:
        typer.echo(f"Processed {processed} job(s).")


@app.command("compare")
def compare_command(
    dataset: str = DATASET_OPTION,
    questions: Path = typer.Option(..., "--questions", help="JSONL question file with answers."),
    strategies: str = typer.Option(
        "", "--strategies", help="Comma-separated strategies (default: all)."
    ),
    apply: bool = typer.Option(False, "--apply", help="Switch the dataset to the winner."),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
    max_cost_per_question: float | None = typer.Option(
        None, "--max-cost-per-question", help="Exclude strategies costing more per question."
    ),
    report: Path = typer.Option(Path("compare-report"), "--report", help="Report directory."),
    limit: int = typer.Option(8, "--limit", help="Passages retrieved per question."),
    principal: list[str] | None = typer.Option(
        None, "--principal", help="Principal to ask as (repeatable)."
    ),
) -> None:
    """Compare RAG strategies on a dataset with your own questions."""
    try:
        settings = Settings()
    except ValueError as exc:
        _die(str(exc))
    services = _services_or_exit()
    names = [n.strip() for n in strategies.split(",") if n.strip()] or None
    comparator = build_comparator(settings, services)
    try:
        cases = load_cases(questions)
        check_cases(cases)
        preview = comparator.preview(dataset, names, n_questions=len(cases), limit=limit)
        if not preview.runnable:
            _die(no_runnable_message(preview.skipped))
        typer.echo(f"Will run: {', '.join(preview.runnable)}")
        for skipped in preview.skipped:
            typer.echo(f"Skipping {skipped.strategy}: {skipped.reason}")
        if preview.estimated_cost is None:
            typer.echo("Estimated cost: unknown (unpriced model)")
        else:
            typer.echo(f"Estimated cost: ${preview.estimated_cost:.2f} (excluding judging)")
        typer.echo(f"{len(cases)} questions over {preview.documents} documents")
        if not yes and not typer.confirm("Proceed?"):
            typer.echo("Aborted; nothing changed.")
            raise typer.Exit(code=0)
        comparison = comparator.run(
            dataset,
            cases,
            strategies=names,
            limit=limit,
            principals=principal or None,
            max_cost_per_question=max_cost_per_question,
            apply=apply,
            progress=typer.echo,
        )
    except UnknownDataset:
        _unknown_dataset(dataset)
    except (ValueError, UnknownStrategy, DatasetNotReady, ProviderError) as exc:
        _die(str(exc))
    except StrategyIndexError as exc:  # its usage was already recorded by the comparator
        _die(str(exc))
    typer.echo(render_table(comparison))
    json_path, md_path = write_report(comparison, report)
    typer.echo(f"Wrote {json_path}")
    typer.echo(f"Wrote {md_path}")
    if apply and not comparison.applied:
        _die("--apply was requested but nothing was applied.")


def _record_usage(services: Services, usage: list[TokenUsage]) -> None:
    for u in usage:
        if u.input_tokens or u.output_tokens:
            services.cost.record_cost(u.kind, u.model, u.input_tokens, u.output_tokens, "eval")


def _unwritable_reason(path: Path) -> str | None:
    parent = path.parent
    if not parent.exists():
        return f"directory {parent} does not exist"
    if not parent.is_dir():
        return f"{parent} is not a directory"
    if not os.access(parent, os.W_OK):
        return f"directory {parent} is not writable"
    return None


@evalset_app.command("generate")
def evalset_generate(
    dataset: str = DATASET_OPTION,
    n: int = typer.Option(40, "-n", help="Number of questions to ask the model for."),
    output: Path | None = typer.Option(
        None, "-o", "--output", help="Output file (default: evalset-DATASET.jsonl)."
    ),
    seed: int = typer.Option(0, "--seed", help="Seed for choosing documents and excerpts."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing output file."),
) -> None:
    """Generate questions with reference answers from a dataset's documents."""
    if n < 1:
        _die("-n must be at least 1")
    path = output or Path(f"evalset-{dataset}.jsonl")
    if path.exists() and not force:
        _die(f"{path} already exists; use --force to overwrite")
    unwritable = _unwritable_reason(path)  # before any model call is paid for
    if unwritable:
        _die(f"cannot write {path}: {unwritable}")
    services = _services_or_exit()
    try:
        ds = services.datasets.get(dataset)
        services.manager.check_ready(ds)
        cases, usage = generate_cases(services.datasets.items(ds.id), services.llm, n, seed)
    except UnknownDataset:
        _unknown_dataset(dataset)
    except NoUsableQuestions as exc:
        _record_usage(services, exc.usage)
        _die(str(exc))
    except (ValueError, DatasetNotReady, ProviderError) as exc:
        _die(str(exc))
    _record_usage(services, usage)
    try:
        dump_cases(cases, path)
    except OSError as exc:
        _die(f"cannot write {path}: {exc.strerror or exc}")
    typer.echo(
        f"Wrote {len(cases)} question(s) to {path}. "
        "Review and edit them before running compare."
    )
    if len(cases) < n:
        typer.echo(f"{n - len(cases)} could not be generated.")


if __name__ == "__main__":
    app()
