"""Generate the synthetic datasets: `python -m evals.synthetic.generate --out DIR`."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from evals.synthetic.questions import questions_for
from evals.synthetic.world import build_world
from evals.synthetic.writers import write_markdown, write_tables, write_text

DATASETS = ("markdown", "text", "tables", "pdf", "images", "mixed")
_WRITERS = {"markdown": write_markdown, "text": write_text, "tables": write_tables}


def generate(out: Path, seed: int = 7, datasets: Sequence[str] = DATASETS) -> dict[str, Path]:
    unknown = [name for name in datasets if name not in DATASETS]
    if unknown:
        raise ValueError(f"unknown dataset(s): {', '.join(unknown)}")
    missing = [name for name in datasets if name not in _WRITERS]
    if missing:
        raise NotImplementedError(f"dataset(s) not implemented yet: {', '.join(missing)}")
    world = build_world(seed)
    paths: dict[str, Path] = {}
    for name in datasets:
        directory = out / name
        _WRITERS[name](world, directory / "corpus")
        lines = [
            json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n"
            for q in questions_for(world, name)
        ]
        (directory / "questions.jsonl").write_bytes("".join(lines).encode("utf-8"))
        paths[name] = directory
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m evals.synthetic.generate")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--only", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args(argv)
    for name, path in generate(args.out, args.seed, args.only).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
