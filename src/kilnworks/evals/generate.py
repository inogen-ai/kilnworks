"""Generate a question set from a dataset's own documents with an LLM."""

import json
import random
from collections.abc import Sequence

from kilnworks.core.errors import ProviderError
from kilnworks.core.ports import LLMProvider
from kilnworks.core.strategies import SourceItem, TokenUsage
from kilnworks.evals.dataset import EvalCase

TABLE_SUFFIXES = (".csv", ".tsv", ".xlsx")
EXCERPT_WORDS = 1500

SYSTEM = (
    "You write evaluation questions for a document search system. "
    "Reply with one JSON object and nothing else."
)

TYPE_INSTRUCTIONS = {
    "lookup": "Ask about one specific fact stated in the document.",
    "multi_hop": "Ask a question that needs a fact from each of the two documents.",
    "aggregate": "Ask a question that needs counting or summing several rows.",
    "summary": "Ask for the main points of the document.",
}


def _is_table(item: SourceItem) -> bool:
    return item.source_uri.lower().endswith(TABLE_SUFFIXES)


def plan_mix(n: int, has_tables: bool, documents: int) -> dict[str, int]:
    multi_hop = round(0.15 * n) if documents >= 2 else 0
    summary = round(0.15 * n)
    aggregate = round(0.10 * n) if has_tables else 0
    return {
        "lookup": n - multi_hop - summary - aggregate,
        "multi_hop": multi_hop,
        "summary": summary,
        "aggregate": aggregate,
    }


def parse_generated(reply: str) -> dict | None:
    start = reply.find("{")
    if start < 0:
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(reply[start:])
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    for key in ("question", "expected_answer"):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            return None
    return data


class NoUsableQuestions(ValueError):
    """Every reply was unusable; `usage` holds the tokens already spent."""

    def __init__(self, usage: list[TokenUsage]):
        super().__init__("the model produced no usable questions")
        self.usage = usage


class _Cycle:
    """Walks a shuffled list so every item is used before any repeats."""

    def __init__(self, items: list[SourceItem], rng: random.Random):
        self._items = items
        self._rng = rng
        self._queue: list[SourceItem] = []

    def next(self) -> SourceItem:
        if not self._queue:
            self._queue = list(self._items)
            self._rng.shuffle(self._queue)
        return self._queue.pop()

    def next_other(self, other: SourceItem) -> SourceItem:
        while True:
            item = self.next()
            if item.document_id != other.document_id:
                return item


def _excerpt(item: SourceItem, rng: random.Random) -> str:
    words = item.text.split()
    offset = rng.randrange(0, max(1, len(words) - EXCERPT_WORDS + 1))
    if len(words) <= EXCERPT_WORDS:
        return item.text
    return " ".join(words[offset : offset + EXCERPT_WORDS])


def _prompt(kind: str, chosen: Sequence[SourceItem], rng: random.Random) -> str:
    parts = [
        f"Document {i}: {item.title}\n{_excerpt(item, rng)}\n"
        for i, item in enumerate(chosen, start=1)
    ]
    return (
        "\n".join(parts)
        + f"\n{TYPE_INSTRUCTIONS[kind]}\n"
        'Reply with {"question": ..., "expected_answer": ...}. Give a short, self-contained '
        "reference answer. The question must not mention \"the document\" or its title."
    )


def generate_cases(
    items: Sequence[SourceItem], llm: LLMProvider, n: int = 40, seed: int = 0
) -> tuple[list[EvalCase], list[TokenUsage]]:
    ordered = sorted(items, key=lambda i: (i.title, i.source_uri))
    tables = [i for i in ordered if _is_table(i)]
    mix = plan_mix(n, bool(tables), len(ordered))
    rng = random.Random(seed)
    everything = _Cycle(ordered, rng)
    table_cycle = _Cycle(tables, rng)
    cases: list[EvalCase] = []
    usage: list[TokenUsage] = []
    seen: set[str] = set()
    for kind, count in mix.items():
        for _ in range(count):
            if kind == "aggregate":
                chosen = [table_cycle.next()]
            elif kind == "multi_hop":
                first = everything.next()
                chosen = [first, everything.next_other(first)]
            else:
                chosen = [everything.next()]
            prompt = _prompt(kind, chosen, rng)
            try:
                completion = llm.complete(SYSTEM, prompt)
            except ProviderError:
                continue
            usage.append(
                TokenUsage(
                    kind="chat",
                    model=completion.model,
                    input_tokens=completion.input_tokens,
                    output_tokens=completion.output_tokens,
                )
            )
            parsed = parse_generated(completion.text)
            if parsed is None:
                continue
            question = parsed["question"].strip()
            key = question.casefold()
            if key in seen:
                continue
            seen.add(key)
            cases.append(
                EvalCase(
                    question=question,
                    expected_answer=parsed["expected_answer"].strip(),
                    expected_sources=[c.title for c in chosen],
                    question_type=kind,
                )
            )
    if not cases:
        raise NoUsableQuestions(usage)
    return cases, usage
