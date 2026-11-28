# Comparing retrieval strategies

Kilnworks can answer questions from a dataset in more than one way. This guide
explains datasets and strategies, and shows how to measure which strategy works best
on your own documents with `kilnworks compare`.

## Datasets

A dataset is a named set of documents that share one retrieval strategy. Every
install has a dataset called `default`, which holds everything you ingested before
datasets existed and uses the `vector` strategy, so questions asked of it behave as
they always did.

Names are lowercase letters, digits, `-` and `_`, up to 63 characters, starting with a
letter or digit. Each question is asked of exactly one dataset (`--dataset NAME` on
`ask`, `eval` and `ingest`; `default` when omitted).

    uv run kilnworks dataset create notes
    uv run kilnworks dataset list
    uv run kilnworks dataset show notes

## Strategies

A strategy decides how a dataset's documents are indexed and how passages are found
for a question.

- `vector`: embeds chunks and finds the ones closest to the question. This is the
  default for every dataset.
- `hybrid`: runs a keyword search (Postgres full-text search with the `english`
  configuration) and a vector search, merges them with reciprocal rank fusion, then
  asks the chat model to rerank the merged passages. It costs one extra model call per
  question.
- `contextual`: before embedding, asks the chat model to write a short note placing
  each chunk in its document, and embeds the note with the chunk. It costs model calls
  at index time, for every document, including documents you ingest later.

## Walkthrough

This uses a real chat and embedding provider; see
[Comparisons need a real model](#comparisons-need-a-real-model).

1. Create a dataset and ingest into it:

       uv run kilnworks dataset create notes
       uv run kilnworks ingest ./my-notes --dataset notes

2. Generate a question set from the documents. The model reads excerpts and writes a
   question and a reference answer for each:

       uv run kilnworks evalset generate --dataset notes -n 40 -o notes-questions.jsonl

3. Open `notes-questions.jsonl` and review it. Delete questions that are wrong,
   ambiguous, or trivial, and fix reference answers that are off. The comparison is
   only as good as this file. You can also write your own file in the same format.

4. Compare. Kilnworks prints which strategies will run and an estimated cost (which
   leaves out judging, see [Cost](#cost)), then asks you to confirm:

       uv run kilnworks compare --dataset notes --questions notes-questions.jsonl

5. Switch the dataset to the strategy you want, either by adding `--apply` to the
   `compare` command (it switches to the winner) or afterwards by hand:

       uv run kilnworks dataset use notes hybrid

   Both build the new index (or, with `--apply`, reuse the one the comparison built),
   then, before switching, bring it up to date with any documents ingested, re-ingested
   or deleted while they ran. Ingestion into the dataset waits for that last step.

Pass `--yes` to skip the confirmation prompts. `--strategies vector,hybrid` limits
which strategies run, `--limit` sets how many passages are retrieved per question
(default 8), `--principal` asks as a given ACL principal (repeatable), and `--report
DIR` sets where the report files go (default `compare-report`).

### Question files

A question file is JSONL, one case per line. `question`, `expected_sources` (document
titles without the extension) and `expected_answer` are what `compare` uses;
`compare` refuses a file where any case has no `expected_answer`. `question_type` is
one of `lookup` (the default), `multi_hop`, `aggregate`, `summary` or `visual`, and
is used only to break correctness down by type in the report.

    {"question": "What temperature range does stoneware fire at?", "expected_answer": "1200 to 1300 degrees", "expected_sources": ["kiln-basics"], "question_type": "lookup"}

`evalset generate` mixes `lookup`, `summary`, `multi_hop` (when the dataset has at
least two documents) and `aggregate` (when it has tables). It does not generate
`visual` questions in this stage. Write those by hand if you need them.

## Reading the result

`compare` prints a table and writes `report.json` and `report.md` to the report
directory.

| Column | Meaning |
|---|---|
| `strategy` | The strategy. A `*` marks the winner. |
| `correct` | Share of questions the judge marked correct, with a 95% interval in brackets. |
| `source hit` | Share of questions where a document in `expected_sources` was among the evidence. |
| `faithful` | Share of answers the judge found grounded in the evidence. |
| `$/question` | Average cost of answering one question: embedding the question, any reranking, and the answer. |
| `median s` | Median seconds to answer one question. |
| `index $` | Cost of building the strategy's index for this dataset. |
| `index s` | Seconds spent building it. |
| `deployable` | `yes` if the strategy can be made active on this dataset (see [The permission rule](#the-permission-rule)). |

A strategy the dataset already maintains has an `index $` of `$0.0000`, because its index
exists already. `report.md` also has a table of correctness by question type.

Below the table come lines for strategies that were skipped (for example, one that
cannot run on this dataset) or excluded (over budget), then the verdict line:

- `Winner: hybrid` means one strategy was clearly best on quality.
- `No clear quality winner among vector, hybrid; picked vector: no change needed`
  means the top strategies could not be told apart. The reason after the colon is
  `no change needed`, `cheapest` or `fastest`.
- `No winner: every strategy was excluded.` means `--max-cost-per-question` ruled all
  of them out.

`(applied)` is added to the verdict when `--apply` switched the dataset.

Lines starting with `warning:` follow. They tell you when the set has fewer than 30
questions (results are indicative only), when the answering model graded its own
answers, and when a strategy used a model with no known price.

## How the winner is chosen

1. If you passed `--max-cost-per-question`, strategies whose cost per question is above
   it are excluded. A strategy with an `unpriced` cost is never excluded, since its
   cost is unknown.
2. The strategy with the highest correctness leads. Any other strategy whose gap to
   the leader is within a 95% paired margin (computed from the questions where exactly
   one of the two was right) is tied with it. If nobody is tied, the leader wins on
   quality.
3. If there is a tie, the strategy the dataset currently uses wins when it is among
   the tied strategies, since keeping it needs no change. Another strategy has to beat
   it to replace it, and on a tie `--apply` leaves the dataset as it is.
4. Otherwise the cheapest priced strategy wins, and of two equally cheap ones the
   faster. When a tied strategy is unpriced and another is priced, the priced one wins.
5. When costs are equal (or all unpriced), the fastest median time wins.

With few questions almost everything ties. If the verdict says there is no clear
winner, add questions before reading anything into the pick.

## Cost

Costs are computed from token counts and a price per million tokens for each model.
Built-in prices are a snapshot, dated in `src/kilnworks/costmeter/prices.py` (the
sources and the date are in the comment above the table), and cover only a few
models. Override or extend them with `KILNWORKS_MODEL_PRICES`, a JSON object of
`[input, output]` USD per million tokens:

    export KILNWORKS_MODEL_PRICES='{"my-model": [0.30, 1.20], "gpt-4o-mini": [0.15, 0.60]}'

A model with no price, built-in or overridden, shows as `unpriced`. Ollama models are
treated as free. When anything a strategy used is unpriced, its cost shows as `unpriced`,
the estimate before you confirm says `unknown`, and a warning says it was not
budget-checked.

What is charged to a strategy: the tokens it spends indexing (`index $`) and the tokens
it spends answering (`$/question`). The judge's calls, and the question generation in
`evalset generate`, are not charged to any strategy. All of them are recorded in the
cost ledger, under the `eval` context (the cost of building an index with `dataset use`
is recorded under `ingest`). The estimate printed before you confirm is labelled
`(excluding judging)`: the judge makes two calls per question per strategy, which are not
in the estimate but are recorded in the cost ledger.

## The judge

The judge marks each answer correct or incorrect against the reference answer, and
faithful or not against the evidence. By default it is the same model that answers.
That works, but a model can be lenient with its own output, and `compare` warns you.
For an independent judge, set both. They apply to `compare` and also to the
faithfulness judge of `kilnworks eval`:

    export KILNWORKS_JUDGE_PROVIDER=anthropic    # openai, anthropic or ollama
    export KILNWORKS_JUDGE_MODEL=claude-opus-4-8

Setting only one is an error. With fake providers these settings have no effect:
`compare` grades by case-insensitive substring match against the reference answer, and
`eval` uses a canned faithfulness reply.

## Limiting indexing cost

`contextual` makes model calls for every document it indexes. Set
`KILNWORKS_MAX_INDEX_TOKENS_PER_DOCUMENT` to reject any document whose indexing would
need more than that many model tokens, while a dataset uses a strategy that calls a
model at index time. `0` (the default) means no limit. The rejected document fails
with a message saying how many tokens it would need; other documents continue.

## The permission rule

Kilnworks keeps documents private by tagging them with access tags and filtering
retrieval by the asking user's tags. Some strategies cannot do that filtering. A
strategy that cannot enforce per-document permissions can only be made active on a
dataset whose documents all have the same access tags. When they differ, the
`deployable` column says `no`, `compare --apply` leaves the dataset alone and exits
with an error, and `dataset use` refuses. Ingesting a document with different tags
into a dataset that already uses such a strategy is refused too.

In this stage `vector`, `hybrid` and `contextual` all enforce permissions, and only
the fake strategies used in CI (`fake-echo`) do not. The rule is there for the
strategies that arrive in later stages.

## Documents from before the upgrade

Building any new index reads each document's stored text, and documents ingested
before datasets existed have none. Re-ingest them before `compare` or `dataset use`:
both stop and say how many documents need it. `kilnworks dataset show NAME` prints
`needs re-ingest: N` for a dataset with such documents. Asking questions of these
documents with `vector` keeps working in the meantime.

Uploaded originals are now kept on disk under `<data_dir>/originals/<dataset>/`, so
that strategies which re-read the original file can use it. Plan disk space for them.

## Synthetic datasets

For testing the comparison itself, the repository can generate six datasets from one
invented pottery-studio world. Every question and answer is computed from the same
facts, so none are written by a model.

    uv run python -m evals.synthetic.generate --out evals/synthetic/out

This writes `evals/synthetic/out/<name>/corpus/` and `.../questions.jsonl` for each
dataset. Use `--only markdown text` to build some of them, and `--seed` to change
the world. Ingest and compare each one the usual way:

    uv run kilnworks dataset create syn-text
    uv run kilnworks ingest evals/synthetic/out/text/corpus --dataset syn-text
    uv run kilnworks compare --dataset syn-text \
      --questions evals/synthetic/out/text/questions.jsonl --report compare-report/text

| Dataset | Files | Built to favour |
|---|---|---|
| `markdown` | `glaze-handbook.md`, `kiln-manual.md`, `membership-guide.md`, `safety-policy.md` | text strategies in general |
| `text` | `firing-log-2025.txt`, `studio-notes.txt`, `incident-reports.txt` | `contextual`, `hybrid` |
| `tables` | `orders.csv`, `inventory.tsv`, `studio-records.xlsx` | a future tables strategy; the `aggregate` questions are the gap it is meant to close |
| `pdf` | `annual-report.pdf`, `glaze-catalogue.pdf` | a future pixel strategy, on the chart questions |
| `images` | four PNGs: a revenue chart, a floor plan, a scanned schedule, glaze test tiles | a future pixel strategy |
| `mixed` | a PDF, a text log, a Markdown guide, a CSV, an XLSX and a floor plan image, with facts that link across files | future graph or agentic strategies |

Things to know before running them:

- They need a real model. See below.
- The `images` dataset, and the floor-plan PNG in `mixed`, only produce text if a
  vision provider is configured at ingest (`KILNWORKS_VISION_PROVIDER`; see Multimodal
  ingestion in the [README](../README.md)). Without one, those files fail to ingest
  and the questions about them cannot be answered. The `pdf` dataset needs no vision
  provider: PDFs are read as text only, so the chart embedded in `annual-report.pdf`
  is not described and its chart questions go unanswered.
- The question files include `visual` questions, whose answer exists only in a chart
  or picture. The three strategies in this stage read text, so expect them to do
  poorly on those. Question sets made by `evalset generate` contain no `visual`
  questions in this stage.
- The expectations in the last column are sanity checks, not assertions. On `text`,
  `contextual` or `hybrid` should tie or beat `vector`; on `tables`, all three should
  score poorly on `aggregate` questions. A surprising result is worth writing up, not
  a failure.

## Comparisons need a real model

With `KILNWORKS_FAKE_PROVIDERS=true` Kilnworks uses canned embeddings and canned
answers. A comparison run that way tells you nothing about which strategy is better.
It only checks that the mechanics work: indexing, skipping, scoring, tie-breaking,
applying and the permission rule. That is what CI does, with
`evals/smoke-compare.jsonl` (see [CONTRIBUTING.md](../CONTRIBUTING.md)). Use a real
chat and embedding provider, and ideally an independent judge, for decisions.
