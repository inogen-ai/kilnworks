"""Render a strategy Comparison as a terminal table and report files."""

from pathlib import Path

from kilnworks.evals.compare import Comparison, StrategyResult

HEADERS = [
    "strategy", "correct", "source hit", "faithful", "$/question",
    "median s", "index $", "index s", "deployable",
]
_WHY = {"baseline": "no change needed", "cost": "cheapest", "speed": "fastest"}


def _pct(x: float) -> str:
    return f"{round(100 * x)}%"


def _dollars(x: float | None) -> str:
    return "unpriced" if x is None else f"${x:.4f}"


def _row(c: Comparison, r: StrategyResult) -> list[str]:
    lo, hi = r.correctness_interval
    name = f"* {r.strategy}" if r.strategy == c.decision.winner else r.strategy
    return [
        name,
        f"{_pct(r.correctness)} ({round(100 * lo)}–{round(100 * hi)})",
        _pct(r.source_hit_rate),
        _pct(r.faithfulness),
        _dollars(r.cost_per_question),
        f"{r.median_seconds:.2f}",
        _dollars(r.index_cost),
        f"{r.index.seconds:.2f}",
        "yes" if r.deploy_blocker is None else "no",
    ]


def verdict_line(c: Comparison) -> str:
    d = c.decision
    if d.winner is None:
        line = "No winner: every strategy was excluded."
    elif d.clear:
        line = f"Winner: {d.winner}"
    else:
        line = (
            f"No clear quality winner among {', '.join(d.tied)}; "
            f"picked {d.winner}: {_WHY.get(d.reason, d.reason)}"
        )
    return line + (" (applied)" if c.applied else "")


def _notes(c: Comparison) -> list[str]:
    lines = [f"skipped {s.strategy}: {s.reason}" for s in c.skipped]
    lines += [f"excluded {name}: {reason}" for name, reason in c.decision.excluded.items()]
    return lines


def render_table(c: Comparison) -> str:
    rows = [HEADERS] + [_row(c, r) for r in c.results]
    widths = [max(len(row[i]) for row in rows) for i in range(len(HEADERS))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows]
    lines += _notes(c)
    lines.append(verdict_line(c))
    lines += [f"warning: {w}" for w in c.warnings]
    return "\n".join(lines)


def render_markdown(c: Comparison) -> str:
    out = [f"# Strategy comparison: {c.dataset}", "", f"{c.cases} questions", ""]
    out.append("| " + " | ".join(HEADERS) + " |")
    out.append("|" + "---|" * len(HEADERS))
    out += ["| " + " | ".join(_row(c, r)) + " |" for r in c.results]
    notes = _notes(c)
    if notes:
        out += [""] + [f"- {n}" for n in notes]
    types = list(dict.fromkeys(t for r in c.results for t in r.by_type))
    if types:
        out += ["", "## Correctness by question type", ""]
        out.append("| strategy | " + " | ".join(types) + " |")
        out.append("|" + "---|" * (len(types) + 1))
        for r in c.results:
            cells = [_pct(r.by_type[t]) if t in r.by_type else "-" for t in types]
            out.append(f"| {r.strategy} | " + " | ".join(cells) + " |")
    out += ["", "## Verdict", "", verdict_line(c)]
    if c.warnings:
        out += ["", "## Warnings", ""] + [f"- {w}" for w in c.warnings]
    return "\n".join(out) + "\n"


def write_report(c: Comparison, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "report.json"
    md_path = directory / "report.md"
    json_path.write_text(c.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(c), encoding="utf-8")
    return json_path, md_path
