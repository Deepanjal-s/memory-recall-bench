# memory-recall-bench

[![CI](https://github.com/Deepanjal-s/memory-recall-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Deepanjal-s/memory-recall-bench/actions/workflows/ci.yml) ![license](https://img.shields.io/badge/license-MIT-blue) ![dependencies](https://img.shields.io/badge/dependencies-0-brightgreen)

**Does your chatbot's memory keep the facts it will need?**

Chat-memory layers (sliding windows, flush-to-archive buffers, summarizers, vector stores) decide which old
messages the model sees. When they drop the one message that held the answer, the model can't answer, and nothing
in your test suite notices.

`memory-recall-bench` replays long conversations with known answer-bearing messages through **your** memory
implementation and reports **evidence recall** at each context budget: the share of questions for which the answer
message is still in the context. It runs offline and deterministically, needs no LLM calls, and is fast enough for CI.

```
$ mrb --data longmemeval_dev.json --budgets 2k,8k,64k
50 conversations. Evidence recall (95% CI):

adapter                        2k                8k               64k
fifo                  4% [0%-10%]       8% [2%-16%]     58% [44%-72%]
flush                  0% [0%-0%]       4% [0%-10%]     44% [30%-58%]
recent+bm25         86% [76%-94%]    98% [94%-100%]  100% [100%-100%]
recent+random         4% [0%-10%]       4% [0%-10%]     58% [44%-72%]
```

*(LongMemEval dev split, 50 questions. These numbers match an independent implementation in the
[Kaggle notebook](https://www.kaggle.com/code/deepanjalshukla95/what-does-your-chatbot-forget) exactly for FIFO, flush and BM25.
The two dev runs use different seeds and packing for the random control and report different random scores at 8k.
That split has only `single-session-user` questions, which flatter keyword retrieval; see Limitations.)*

## Offline quickstart (2 minutes)

From the repository root, run either script with Python 3.10 or newer. The scripts use the local source and built-in
synthetic data, so no installation, dataset downloads, or optional dependencies are needed.

```bash
bash examples/quickstart_offline.sh
```

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File examples/quickstart_offline.ps1
```

The scripts run `mrb export`, the [BM25 example ranker](scripts/bm25_rankings.py), `mrb check`, and `mrb report`.
They write `conversations.jsonl`, `rankings.json`, and `retrieval-report.html` in the current directory.

To check your integration, rank the exported conversations with your retriever and use its `rankings.json` for the
check and report commands in the script. The JSON object needs a key for each exported conversation ID. Each value is
a list of message ID strings, best first. An empty list is valid. A nonempty list must contain at least one known
message ID from that conversation. One entry looks like this:

```json
{"syn-0": ["c0:0"]}
```

```text
wrote 5 conversations to conversations.jsonl
ranked 5 conversations
**Retrieval check**: recalled at 4000 tokens, 5 questions: **100.0%**
- floor 80.0%: pass
BM25: all-evidence recall 100.0% at 4000 tokens; 0 misses {}; report written to retrieval-report.html
```

Open `retrieval-report.html` in a browser to inspect the results.

## Results on the full benchmark

Results from memory-recall-bench 0.3.0 on all 479 labelled LongMemEval_s questions (~115k tokens of history each), at a 16k budget:

| | FIFO | llama_index `Memory` | Recent + BM25 |
|---|---|---|---|
| any answer message kept | 26% | 14% | **94%** |
| evidence from *every* answer session kept | 7% | 4% | **82%** |

Keyword retrieval is weakest on **preference** questions (77%) and **multi-session** questions needing several facts
(62% all-evidence). Full tables, per-type breakdown and raw per-question results are in [`results/`](results/).

### Real libraries, same questions

60 questions where keyword retrieval is weakest (all 30 preference questions, 30 random multi-session questions).
Evidence from every answer session kept:

| | 4k budget | 16k budget |
|---|---|---|
| FIFO | 3% | 5% |
| llama_index `Memory` (defaults, no memory blocks) | 0% | 5% |
| `recent+random` (control) | 5% | 12% |
| `recent+bm25` | 38% | 70% |
| mem0 2.2 search over verbatim messages (no LLM) | 57% | 87% |
| [ai-chat-memory](https://github.com/Deepanjal-s/ai-chat-memory) hybrid (BM25 + bge-small, RRF) | **62%** | **90%** |

mem0 and ai-chat-memory both use bge-small, and their difference is not significant at n = 60. This subset is
BM25's hardest. On **all 479 questions**, mem0 keeps all evidence in 89.6% at 16k (BM25 82.3%, hybrid 89.8%) and
60.8% at 4k (level with BM25). See [`results/`](results/README.md#mem0-on-all-479-questions).

Write-up of all findings: [What does your chatbot's memory actually keep?](docs/what-chat-memory-keeps.md) CIs and method: [`results/`](results/README.md#real-libraries-same-60-questions).

### December results on context caps

Shorter contexts scored higher when they kept the same marked evidence, and the adaptive cap scored lower
when it dropped evidence. The comparison across Qwen readers left the effect of changing readers unresolved.
External judges also gave the cap an edge in the original packing run.
A pre-registered replication on LoCoMo, where histories are about 2.5x the budget instead of about 15x, reversed the result: fill beat
cut6 by 4.2 pp and top-5 by 6.8 pp (both Holm p < 0.05).
Shortening the LongMemEval-S histories to about 10k tokens cut the cut6 lead from 6.3 to 1.3 pp without reversing it.
[December results and lab folders](results/README.md#december-results-on-context-caps)

## Install

Not on PyPI yet. From GitHub (Python 3.10+; extras: `llamaindex`, `embeddings`, `mem0`):

```bash
pip install "memory-recall-bench @ git+https://github.com/Deepanjal-s/memory-recall-bench"
```

## Plug in your own memory

Implement three methods. Anything with them is a `MemoryAdapter`:

```python
from memory_recall_bench import Message, load_longmemeval, run, summarize, FIFO, RecentPlusRandom

class MyMemory:
    name = "my-memory"

    def reset(self, budget_tokens: int) -> None:   # new conversation, this context budget
        self.budget, self.store = budget_tokens, []

    def add(self, message: Message) -> None:       # messages arrive in order
        self.store.append(message)

    def context(self, query: str) -> list[str]:    # ids of messages you'd put in the prompt
        ...

convs = load_longmemeval("longmemeval_s.json")
print(summarize(run([MyMemory, FIFO, RecentPlusRandom], convs, budgets=[4000, 16000])))
```

The runner **rejects adapters that exceed the budget** (returning everything would trivially score 100%) and
ids that don't exist.

## Score real libraries

```bash
pip install "memory-recall-bench[llamaindex] @ git+https://github.com/Deepanjal-s/memory-recall-bench"
mrb --data longmemeval_s_cleaned.json --adapters fifo,llamaindex,recent+bm25 --by-kind
```

`llamaindex` wraps the real `llama_index.core.memory.Memory` (default configuration, no memory blocks), with the
benchmark's token counter passed as `tokenizer_fn` so both sides agree on sizes. Message ids are recovered by aligning
`Memory.get()` with the most recent messages and checking that their text matches; they are *not* stored in
`additional_kwargs`, because `Memory` counts those as tokens and that would change what's being measured.

### mem0

```bash
pip install "memory-recall-bench[mem0] @ git+https://github.com/Deepanjal-s/memory-recall-bench" && python -m spacy download en_core_web_sm
mrb --data longmemeval_s_cleaned.json --adapters recent+bm25,mem0 --by-kind
```

`mem0` measures the open-source `mem0.Memory` **retrieval**, not its LLM fact extraction: messages are stored verbatim
with `add(..., infer=False)` (no LLM call), and the archive is ranked by mem0's own `search()`. That is semantic
candidates from the vector store, boosted by mem0's BM25 and entity scores. The default stack runs on-device:
fastembed `BAAI/bge-small-en-v1.5`, local Qdrant and spaCy. Telemetry is switched off. Pass `config=` for a different
mem0 configuration. Indexing costs about 0.2 s per message on a laptop CPU, and each conversation is indexed once
for all budgets.

## Embedding and hybrid retrieval

```python
from memory_recall_bench.embeddings import EmbeddingCache, RecentPlusEmbedding, RecentPlusHybrid, fastembed_encoder

cache = EmbeddingCache(fastembed_encoder("BAAI/bge-small-en-v1.5"), max_chars=512)
qp = "Represent this sentence for searching relevant passages: "   # bge query instruction
results = run([lambda: RecentPlusEmbedding(cache, query_prefix=qp),
               lambda: RecentPlusHybrid(cache, query_prefix=qp)], convs, budgets=[4000, 16000])
cache.save("vectors.npz")   # embed once (e.g. on a GPU), reuse everywhere
```

- The encoder is any `list[str] -> (n, dim)` callable; `sentence_transformers_encoder()` is provided for GPUs.
- `EmbeddingCache` embeds each distinct text once and is shared across budgets and adapters.
- `RecentPlusHybrid` fuses BM25 and embedding rankings with reciprocal rank fusion (k=60).
- Subclass `RankedRetriever` and implement `rank(query, archive)` to benchmark your own retriever with the same
  recent-window and budget logic.

### Query expansion

```python
from memory_recall_bench.expansion import QueryExpansion, load_expansions

exp = load_expansions("expansions.jsonl")   # {"question": ..., "queries": [...]} per line, made by an LLM offline
results = run([lambda: QueryExpansion(RecentPlusHybrid(cache, query_prefix=qp), exp, protect=0.5)], convs, [4000, 16000])
```

`QueryExpansion` wraps any `RankedRetriever`: it ranks the archive for the question and for each sub-query, fuses the
rankings (RRF), and lets the question's own ranking fill the first `protect` share of the archive budget. With
`protect=0.5` on the hybrid: all-evidence 89.8 → 91.6 at 16k, about level at 4k (`results/README.md`).

### Second-stage re-ranking

```python
from memory_recall_bench.rerank import Rerank, cross_encoder_scorer

score = cross_encoder_scorer("BAAI/bge-reranker-v2-m3", device="cuda")   # or any score(query, texts) -> floats
cache = {}                                                               # shared, so each pair is scored once
results = run([lambda: Rerank(RecentPlusHybrid(emb, query_prefix=qp), score, top_n=100, cache=cache)],
              convs, [4000, 16000])
```

`Rerank` wraps any `RankedRetriever` and re-scores only its first `top_n` archive messages; the rest keep the
first-stage order. `fuse=True` blends the two orders with RRF instead of trusting the scorer alone.

> **Measured** (all 479, [results](results/#re-ranking-precision-at-small-budgets-all-479-kaggle-gpu)): on the
> hybrid's top 100, plain replacement raises all-evidence recall at 4k from 63.0% to 71.4% and has higher
> observed recall than `fuse=True` at every tested budget. The 16k recall gain over the hybrid has unadjusted
> p=0.035 and does not survive correction across budgets. Plain replacement at 8k has the highest judged
> answer accuracy in this re-ranking run (64.9%, vs 59.1% for the hybrid at 4k). At 4k, fusion has higher
> observed judged accuracy than replacement (62.8% vs 62.2%).

## Tuning the context cap for your reader

In the [precision-limited packing experiment](results/README.md#precision-limited-packing-fewer-better-hits-answer-better-all-479-kaggle-gpu),
top-5 had higher observed judged accuracy than the full 8k ranking (66.2 vs 62.0). This exploratory
comparison had unadjusted p=0.040 and was not significant after correction for the four comparisons in
the sweep. Use `mrb tune` to
measure that trade-off with your own reader and judge.

`mrb tune contexts` packs with no recent window by default (`--recent-share 0`), matching the setup of the
precision-packing result in `results/README.md`; pass `--recent-share 0.5` to keep a recent window.

```sh
mrb tune contexts --data PATH_TO_LONGMEMEVAL_JSON --adapters recent+bm25 --recent-share 0 --out contexts.jsonl
# Run YOUR_READER on each context and question, then grade using contexts.jsonl.refs.jsonl.
mrb tune score --contexts contexts.jsonl --answers judgments.jsonl
```

The export sweeps `3,5,10,20,all` ranked hits at an 8,000-token budget by default.
Use `--max-hits` and `--budgets` to change the sweep. `all` packs as many ranked hits
as fit under the budget. Adapters without ranked hit caps (`fifo`, `flush`) need
`--max-hits all`; a finite cap for them is rejected because it would not be applied.

Give the reader the context and question from `contexts.jsonl`. The companion
file `contexts.jsonl.refs.jsonl` (`<out>.refs.jsonl`) contains one row per question
with `qid`, `question`, `answer` (the dataset reference answer), and `kind`.
Keep this file on the judge side and look up the reference by `qid` across all arms.
Use the same reader and judge settings for every arm. Write one row per context
in `judgments.jsonl` with the original `qid` and `arm` and a JSON boolean `correct`.
For example, this row uses the first question from the built-in synthetic dataset.

```json
{"qid":"syn-0","arm":"recent+bm25:8000:3","correct":true}
```

Scoring compares paired answers against the largest cap by default. Use
`--baseline` with an arm name to choose another comparator, or `--json` for
machine-readable results. The recommendation picks the smallest cap within one
percentage point of the best observed accuracy by default (`--tolerance`). At the
same cap it prefers the lower budget among eligible arms. The paired sign tests
report unadjusted p-values against the baseline.

Add `--html tuning-report.html` to `mrb tune score` for a self-contained report with a chart of accuracy and all-evidence recall versus mean messages per arm.

## Audit report: why does retrieval miss?

```bash
mrb report --data longmemeval_s.json --rankings rankings.json --name "our search" --out report.html --json report.json
```

The HTML page shows recall at each budget, recall per question type, and up to 25 example misses at the focus
budget (`--focus 4k`). The report JSON contains the full list. Miss diagnostics include
**never retrieved** (no ranked hit or its reply partner contains the missing evidence), **ranked too low**
(considered, but earlier hits used the space it
needed: a precision problem), **skipped by packing** (considered, but its exchange is bigger than the whole
archive budget, or the `--max-hits` cap was already reached), **partner of a recent hit** (packing omits the
archive reply partner of an already-recent ranked hit), and **incomplete** (some needed sessions in, others
out). The diagnosis replays the packer's actual decisions. Fixes are suggested in order of the measured split.
On ai-chat-memory's BM25 search, 153 of 188 misses at 4k were "ranked too low" (counted with the 0.8.0
classifier, which did not yet separate "skipped by packing"), which is what pointed to a re-ranker.

By default half of each budget holds the most recent messages (`--recent-share 0.5`). If your app sends the
live conversation separately, pass `--recent-share 0` (also on `mrb check`) so the whole budget goes to your
ranking. On LongMemEval that lifted all-evidence recall at 4k from 72.9% to 83.1% for the same ranking.
With Qwen3-4B-Instruct-2507 as both reader and judge, the difference in answer accuracy was not statistically
significant (64.3% vs 63.3%), so measure answers before adopting it
([results](results/README.md)).
On the default `mrb` command, `--recent-share` sets the recent-window fraction for built-in adapters such as
`recent+bm25` and `recent+random`.

For small readers that are sensitive to distracting context, try `--max-hits 5 --recent-share 0`
on `mrb run`, `mrb check`, or `mrb report`. The cap applies to ranked hits that fit the token
budget, and their reply partners are included without using additional hit slots. (The experiment truncated
the ranking to its first k ids instead, so a skipped hit was not replaced; contexts can differ slightly.) Compare answer
accuracy on your own data. See [Precision-limited packing](results/README.md#precision-limited-packing-fewer-better-hits-answer-better-all-479-kaggle-gpu).

## Benchmark a system written in another language

> **Real use:** this interface found a ranking bug in a Next.js + PostgreSQL app's search and measured the fix
> (answer kept in a 4k context: 56% → 85% over 479 questions). See [`results/`](results/).


```python
from memory_recall_bench.external import export_conversations, RankedFromFile
export_conversations(convs, "convs.jsonl")     # 1. give your system the conversations
# 2. your system writes {"<conversation id>": ["<message id>", ...best first...]} to rankings.json
run([lambda: RankedFromFile("rankings.json", convs, name="my-app")], convs, budgets=[4000, 16000])
```

The rankings go through the same recent-window, pairing and budget rules as the built-in retrievers, so the
comparison is like-for-like. A missing conversation raises an error rather than silently scoring zero.

## Catch retrieval regressions in CI

A change to chunking, embeddings or ranking can silently drop facts your assistant needs. `mrb check` replays
your system's rankings through the same budget rules and fails when recall falls below a floor or below a
stored baseline. It names the questions that broke, so a red build says *which* facts the change lost.

```bash
mrb export --data longmemeval_s_cleaned.json --limit 60 --out convs.jsonl   # conversations for your system
# your system: rank each conversation's messages for its question -> rankings.json
mrb check --data longmemeval_s_cleaned.json --limit 60 --rankings rankings.json --budget 4k           --write-baseline retrieval-baseline.json                         # once; commit the file
mrb check --data longmemeval_s_cleaned.json --limit 60 --rankings rankings.json --budget 4k           --baseline retrieval-baseline.json --max-drop 0.02 --min-recall 0.8
```

A supplied baseline path must exist unless the same invocation also uses `--write-baseline`.
Comparisons require matching question IDs, budget, metric, `--max-hits`, and `--recent-share`.
Older baselines still load with a warning about missing comparison fields.

As a GitHub Action (downloads and caches LongMemEval_s, writes the report to the job summary):

```yaml
- uses: Deepanjal-s/memory-recall-bench@v0.8.1
  with:
    rankings: rankings.json      # produced by your system in an earlier step
    limit: "60"
    budget: 4k
    baseline: retrieval-baseline.json
    max-drop: "0.02"
    report: "true"               # optional: HTML audit with up to 25 example misses, uploaded as an artifact
```

`scripts/bm25_rankings.py` is a 20-line example of the "your system" step; this repository's CI runs the
Action end to end with it.

## Built-in baselines

| Adapter | Behaviour |
|---|---|
| `fifo` | Most recent messages that fit |
| `flush` | Dependency-free port of llama_index `Memory`'s queue logic. **Verified message-for-message against the real library** in CI (`tests/test_llamaindex.py`). Exception: if the queue the library would keep exceeds the benchmark budget, the benchmark scores the newest messages that fit instead of aborting |
| `flush-10pct` | Same, with the flush size scaled to 10% of the history budget |
| `recent+bm25` | Half the budget for recent messages, half for archived messages ranked by BM25 against the question |
| `recent+random` | **Control** with the same recent-window split and randomly selected archive messages. The comparison with default `recent+bm25` also reflects packing differences because BM25 can bring a hit's reply partner and random packs messages individually. |

## How the measurements are checked

- FIFO has an exact closed form; the tests pin FIFO's exact output, and that test was checked by deliberately breaking FIFO.
- The `flush` baseline must produce exactly the same context as the real llama_index `Memory` (68/68 cases in development; enforced in CI).
- Recall is reported with 95% bootstrap confidence intervals, because small benchmarks are noisy.
- Token counts use a deterministic approximation (characters / 4) by default; pass your own counter to the loader.

## Finding: default flush settings waste half the context

With `token_limit=3644` (what llama_index chat engines use for a 3,900-token model) the history limit is about 2,551
tokens, smaller than the 3000-token default flush, so each flush throws away everything except the latest exchange.
Averaged over 50 LongMemEval conversations, the history is only **55% full**; a budget-scaled flush keeps it **87% full**
(see [llama_index#24117](https://github.com/run-llama/llama_index/issues/24117)). This is a regression test here
(`test_default_flush_size_underfills_small_budgets`).

## Data

Works with any split of [LongMemEval](https://github.com/xiaowu0162/LongMemEval) (Wu et al., 2024, MIT), which marks
answer-bearing turns with `has_answer`. A small synthetic dataset is built in for tests and demos (`mrb` with no `--data`).

## Limitations

- **Recall, not accuracy:** having the answer in context is necessary, not sufficient.
- Questions whose words overlap the answer flatter keyword retrieval; report results per question type.
- The question is known when context is built (true for answering, not for proactive summarization).

## Development

```bash
pip install -e ".[dev,llamaindex,embeddings,mem0]"   # extras are optional; their tests skip without them
pytest
```

## Changelog

- **0.8.1**: offline quickstart; `mrb tune contexts` writes judge references; the audit replays packing
  decisions (new "skipped by packing" cause); fixes for flush over budget, reply pairing roles and input checks.
- **0.8.0**: `mrb tune score --html`; `mrb check` now fails on a missing or incompatible baseline; stricter
  rankings validation; distractor and reader-size results.
- **0.7.0** adds `--recent-share` and `--max-hits` to `mrb run` (also bare `mrb`), `mrb report`, and
  `mrb check`. Use `mrb tune contexts` to export contexts at different hit caps and `mrb tune score` to compare
  externally judged answers. Reply pairing now requires an opposite-role neighbour. The
  [changelog](CHANGELOG.md) covers the new results and lists the corresponding commit IDs.
- **0.6.0**: `mrb report`: one-page HTML retrieval audit (recall by budget and question type, up to 25 example
  misses, fixes ranked by the measured split); the Action
  uploads it as an artifact with `report: "true"`.
- **0.5.0**: `mrb check` / `mrb export` and a GitHub Action that fail CI when retrieval recall regresses;
  `Rerank` (second-stage re-ranking of a retriever's top N, any scorer, cross-encoder helper); `QueryExpansion`
  with a protected prefix; results on query expansion and on answer accuracy vs recall.
- **0.4.0**: `mem0` adapter (mem0's own search over verbatim messages, no LLM); embedding and hybrid retrievers
  (`[embeddings]` extra); `RankedFromFile` / `export_conversations` for systems in other languages; results for
  real libraries on the same 60 questions.
- **0.3.0**: `recalled_all` metric (evidence from every answer session), `--by-kind` and `--all-evidence` CLI options,
  full LongMemEval_s results in `results/`.
- **0.2.0**: real llama_index `Memory` adapter; the `flush` baseline is now an exact port of the library's queue logic
  (0.1.0 used a simplified model that emptied the whole history on each flush, which overstated the under-fill:
  46% → actually 55%).
- **0.1.0**: first release.

MIT licensed.
