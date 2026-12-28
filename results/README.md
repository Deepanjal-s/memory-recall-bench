# Results: LongMemEval_s (cleaned)

- Data: `longmemeval_s_cleaned.json` from [xiaowu0162/longmemeval-cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) (MIT).
  500 questions; the 479 with at least one turn labelled `has_answer` are used (this keeps 9 of the 30 abstention questions; the other 21 have no labelled turn). ~115k tokens of history each.
- Run with memory-recall-bench 0.3.0, approximate token counts (chars/4), budgets 4k / 16k / 64k.
- Raw per-question results: [`longmemeval_s_v0.3.json`](longmemeval_s_v0.3.json) (adapter, budget, question, type, `recalled`, `recalled_all`, tokens used).

**Metrics:** `recalled` means at least one answer-bearing message is in context. `recalled_all` means at least one from **every**
answer session is in context (what a multi-session question actually needs).

## Overall (95% bootstrap CI)

| Adapter | 4k any | 4k all | 16k any | 16k all | 64k any | 64k all |
|---|---|---|---|---|---|---|
| fifo | 5% | 2% | 26% | 7% | 75% | 35% |
| flush (llama_index `Memory` default) | 1% | 0% | 14% | 4% | 58% | 23% |
| recent+random (control) | 5% | 2% | 27% | 7% | 75% | 42% |
| **recent+bm25** | **82%** [79–86] | **61%** [56–65] | **94%** [92–96] | **82%** [79–86] | **99%** | **94%** |

## By question type, 16k budget

| Type | n | fifo any | bm25 any | bm25 all |
|---|---|---|---|---|
| single-session-user | 64 | 17% | 100% | 100% |
| single-session-assistant | 56 | 16% | 100% | 100% |
| knowledge-update | 72 | 43% | 100% | 94% |
| temporal-reasoning | 132 | 21% | 89% | 80% |
| multi-session | 125 | 34% | 95% | **62%** |
| single-session-preference | 30 | 10% | **77%** | 77% |

## What it shows

1. Recency-only memory (FIFO, flush) fails most questions at realistic budgets. The random control is close to
   FIFO at 4k and 16k and has higher all-evidence recall at 64k (42% vs 35%). BM25 has higher recall than both
   across the tested budgets.
2. llama_index's default `Memory` does worse than plain FIFO at every budget, because the 3000-token flush keeps the history underfilled.
3. **Keyword retrieval breaks on two kinds of question:** preferences ("recommend me…" rarely shares words with where the
   preference was stated) and multi-session questions that need *several* facts. These are the next targets
   (embedding retrieval, per-session summaries).

Reproduce: `mrb --data longmemeval_s_cleaned.json --budgets 4k,16k,64k --by-kind [--all-evidence]` (about 3 minutes on a laptop).

## Pilot: embedding retrieval on preference questions (BM25's weakest type)

`single-session-preference`, all 30 questions, `BAAI/bge-small-en-v1.5` on CPU (first 512 characters of each message,
bge query instruction). Script: [`preference_embedding_pilot.py`](preference_embedding_pilot.py); output:
[`preference_embedding_pilot.json`](preference_embedding_pilot.json).

| Adapter | 4k | 16k |
|---|---|---|
| fifo | 7% | 10% |
| recent+bm25 | 47% [30–63] | 77% [60–90] |
| **recent+embed** | **80%** [63–93] | **93%** [83–100] |
| recent+hybrid (BM25 + embedding, RRF) | 67% [50–83] | 93% [83–100] |

Preference questions ("can you recommend…") share meaning but not words with where the preference was stated, so
embeddings fix BM25's weakest case. At the tight 4k budget, fusing in BM25 *hurts* (67% vs 80%): when only a few
messages fit, a weak ranking signal crowds out a strong one. n=30, so intervals are wide; the full run below
confirms the numbers (the preference rows are identical).

## Full run: BM25 vs embeddings vs hybrid (all 479 questions, GPU)

Same embedding setting as the pilot (`bge-small-en-v1.5`, first 512 characters), all 183,194 distinct messages,
embedded on a Kaggle T4 in 7 minutes. Notebook:
[Chat Memory Retrieval on LongMemEval](https://www.kaggle.com/code/deepanjalshukla95/chat-memory-retrieval-on-longmemeval);
per-question output: [`longmemeval_s_embeddings_gpu.csv`](longmemeval_s_embeddings_gpu.csv).

Evidence from **every** answer session kept (95% bootstrap CI):

| Adapter | 4k | 16k | 64k |
|---|---|---|---|
| recent+bm25 | 61% [56–65] | 82% [79–86] | 94% [91–96] |
| recent+embed | 59% [55–63] | 89% [86–92] | 99% [98–100] |
| **recent+hybrid** | **63%** [59–67] | **90%** [87–92] | **99%** [98–100] |

Per question against BM25 (all-evidence): hybrid at 16k fixes 37 and breaks 1; at 4k it fixes 39 and breaks 28.
Embedding alone at 4k fixes 57 but breaks 65, so it is not simply better: it wins on preference questions
(80% vs 47%) and multi-session any-evidence (86% vs 78%), and loses on knowledge-update all-evidence (64% vs 75%),
where the exact words of the updated fact matter.

What it means for an app: if you can afford one retriever, BM25 is the cheap strong baseline; adding embeddings
with rank fusion is the safe upgrade at 16k and above (almost no regressions). The hard cases left are
multi-session at 4k (35–36% all-evidence for every method), which needs something other than ranking single messages, such
as per-session summaries.

## Case study: finding and fixing a ranking bug in a real app

[ai-chat-memory](https://github.com/Deepanjal-s/ai-chat-memory) (Next.js + PostgreSQL) was scored through the
external-rankings interface: its own import pipeline and `search()` ran over every conversation
(`scripts/bench-rankings.ts` in that repo), and the rankings went through the same recent-window and budget rules.

**Finding:** its keyword search ranked with PostgreSQL `ts_rank_cd` plus a flat bonus for matching all terms. That has
no IDF, so it kept the answer in a 4k context far less often than plain BM25.

**Fix:** Postgres still selects candidates; BM25 (with document frequencies from the same filters) orders them.

| 479 questions | 4k any | 4k all | 16k all | 64k all |
|---|---|---|---|---|
| before (`ts_rank_cd`) | 56% | 28% | 65% | 95% |
| **after (BM25 re-rank)** | **85%** | **61%** | **86%** | **97%** |
| reference `recent+bm25` | 82% | 61% | 82% | 94% |

Paired, all-evidence at 4k: **163 questions fixed, 8 broken**. Per-question results:
[`ai_chat_memory_before_after.json`](ai_chat_memory_before_after.json).

### Follow-up: an on-device re-ranker in the same app (all 479)

`mrb report` on the app's BM25 search showed that 153 of its 188 misses at 4k were *ranked too low* (evidence
found but cut by the budget), not *never retrieved*. So the next fix was precision: a small cross-encoder
(`Xenova/ms-marco-MiniLM-L-6-v2`, ~23 MB, ONNX on CPU via transformers.js) re-orders the top 30 hits inside the
app's own `search()` (`RERANKER=local`).

| | any evidence, 4k | all evidence, 2k | all evidence, 4k | all evidence, 8k | all evidence, 16k |
|---|---|---|---|---|---|
| BM25 (before) | 84.6 | 39.0 | 60.8 | 74.3 | 85.6 |
| + re-ranker | **91.0** | **43.4** | **70.1** | **83.7** | **88.9** |
| fixed / broken | 38 / 7 | 35 / 14 | 55 / 10 | 52 / 7 | 18 / 2 |

All differences in the all-evidence row are significant (sign test, p < 0.005). This is about the same gain as the
much larger `bge-reranker-v2-m3` on a GPU (63.0 → 71.4 at 4k, below), from a model that runs on a laptop. The cost
is latency: a median 3.3 s per search on a laptop CPU, so the app ships it switched off. Re-running `mrb report`
on the re-ranked search: misses at 4k fall from 188 to 143, and *ranked too low* from 153 to 111. It is still the
largest cause, so the next lever is re-ranking more than 30 candidates (at a latency cost). Lab repo
`kaggle/longmemeval-full/score_rerank.py`; rankings come from the app's `scripts/bench-rankings.ts --rerank`.

**How many candidates to re-rank.** The same model (original `cross-encoder/ms-marco-MiniLM-L-6-v2` weights, fp32 on
a Kaggle GPU) re-scoring the top N of the app's own BM25 rankings. Rankings stop at 200, so N=200 re-ranks
everything the search returns. At N=30 the GPU copy reproduces the app's q8 run within half a point (70.6 vs 70.1 at
4k), so the port is faithful. Latency is the re-ranker alone on the same laptop CPU (q8, 10 searches each).

| N | all evidence, 2k | 4k | 8k | 16k | vs N=30 at 4k (fixed / broken) | re-ranker latency, median |
|---|---|---|---|---|---|---|
| 30 | 43.4 | 70.6 | 84.1 | 89.1 | | 2.7 s |
| 50 | 44.1 | 71.6 | 85.2 | 90.6 | 6 / 1 (p=0.13) | 4.7 s |
| 100 | 44.3 | **72.0** | **85.8** | 91.2 | 8 / 1 (p=0.04) | 8.6 s |
| 200 | 44.3 | 72.0 | 85.8 | 91.4 | 8 / 1 | 17.6 s |

Diminishing returns: going from 30 to 100 candidates adds 1.4 points at 4k for about 3x the latency, and past 100
nothing changes. So depth is not what holds back the remaining *ranked too low* misses: of the 172 missing evidence
sessions that are in the ranking at all (N=30, 4k), 116 (67%) were already among the 30 candidates, and this small
re-ranker didn't score them high enough. Fusing the two orders doesn't help either: RRF
(k=60) of the BM25 order and the re-ranker order *lowers* all-evidence recall at 4k to 66.2 (N=30; 7 fixed / 28
broken vs plain re-ranking, p=0.0005), and N=50 or 100 doesn't rescue it (66.4). BM25's order is mostly what the
re-ranker is correcting, so mixing it back in undoes the fix.

**Which model.** A bigger re-ranker doesn't help either. Same top 30, six public cross-encoders, all with ONNX
ports the app could load (all-evidence recall; fixed / broken vs MiniLM-L-6 at 4k):

| model | params | 2k | 4k | 8k | 16k | vs L-6 at 4k | GPU time vs L-6 |
|---|---|---|---|---|---|---|---|
| `ms-marco-MiniLM-L-6-v2` (app default) | 23M | 43.4 | **70.6** | 84.1 | 89.1 | | 1x |
| `ms-marco-MiniLM-L-12-v2` | 33M | 42.2 | 69.5 | 83.5 | 89.4 | 7 / 12 | 2.0x |
| `mxbai-rerank-xsmall-v1` | 71M | 44.3 | 67.4 | 83.5 | 88.9 | 19 / 34 (p=0.05) | 1.7x |
| `mxbai-rerank-base-v1` | 184M | 42.6 | 68.1 | 83.5 | 88.9 | 33 / 45 | 3.4x |
| `bge-reranker-base` | 278M | 42.6 | 69.5 | **84.8** | 88.7 | 20 / 25 | 5.3x |
| `bge-reranker-v2-m3` (fp16) | 568M | 43.8 | **70.6** | 83.7 | 88.9 | 18 / 18 | 3.7x |
| *perfect re-ranker (evidence first)* | | *58.5* | *83.9* | *87.1* | *89.1* | | |

The headroom is real: a perfect re-ranker over the same 30 candidates would reach 83.9 at 4k, and every model
stops near 70 regardless of size. The models disagree on *which* questions they fix (bge-v2-m3: 18 / 18 against
L-6), so this looks like a ceiling of query-to-single-message relevance scoring, not of model capacity. A typical
miss: "Where did I complete my Bachelor's degree in Computer Science?", where the evidence is a message that starts
by weighing the cost of a graduate program and mentions the old degree only in passing. Closing the gap likely needs context the message alone doesn't carry (its session, neighbouring
turns), not a bigger generic re-ranker. For the app, the 23M default stays: nothing larger is better, and it is the
fastest.

Two context fixes, same top 30, MiniLM-L-6 unless noted (all-evidence at 4k vs 70.6 truncated to 2,000 chars): scoring
the best 1,200-char window of the whole message (MaxP; a third of candidates are longer than 2,000 chars) 69.7;
prefixing the previous turn 68.1; both 71.2 (16 / 13, n.s.); `bge-reranker-v2-m3` reading up to 6,000 chars 67.2
(14 / 30, p=0.02). So truncation isn't it either.

What does help a little is *whose* message it is. 94% of evidence messages are the user's own turns (842 of 896),
but 63% of the top-30 candidates are assistant replies, which re-rankers trained on web search score highly because
they are long and on-topic. Adding a constant to user turns (unless the question asks what the assistant said:
"you ... said / recommended / ...", 42 questions), with the constant picked on half the questions:

| all evidence | 2k | 4k | 8k | 16k |
|---|---|---|---|---|
| re-rank | 43.4 | 70.6 | 84.1 | 89.1 |
| + user-turn prior (B=3) | 44.5 | **72.9** | 84.1 | 88.3 |
| fixed / broken | 10 / 5 | 16 / 5 (p=0.03) | 6 / 6 | 2 / 6 |

On the held-out half alone: 72.8 → 75.7 at 4k (9 / 2, p=0.07). A small, budget-specific gain. It partly reflects how
LongMemEval labels evidence (on user turns by construction), so treat it as a hint for apps whose questions are about
the user, not a general rule. The gap to the 83.9 ceiling remains open, and it is concentrated: of the 64
questions between re-ranking and the perfect re-ranker at 4k, 27 are temporal-reasoning and 22 multi-session (both
need two or more sessions). Capping each session at K messages after re-ranking, to make room for a second session,
does **not** close it: on plain re-ranking the tuning half picks no cap (K=1 drops 68.3 to 57.1); on the user prior
K=2 costs 5 points at 8k and 16k (3 / 28, p<0.001). This matches the earlier session-diverse packing result. Lab repo
`kaggle/rerank-topn/` (`build_context_kernel.py`, `score_context.py`, `role_prior.py`, `session_cap.py`, summaries). Lab repo `kaggle/rerank-topn/` (`build_models_kernel.py`, `score_models.py`, `oracle.py`, summaries). The app keeps N=30 as the default; `RERANK_TOP_N=50` is a cheap
+1 point. Lab repo `kaggle/rerank-topn/` (kernel builder, scorer, `topn_summary.json`).

**Packing, not ranking.** Many of the remaining temporal misses had every evidence message in the top 5 (e.g. ranks
0 and 3), so the ranking was fine. The context is the problem. Every number on this page uses the bench's standard
packing: half the budget for the most recent messages (`recent_share=0.5`), and each hit brings its reply partner
(`pair=True`). On LongMemEval that recent window rarely holds evidence (5 of 479 questions at 4k, 56 at 16k), and
assistant replies are long, so at 4k only about 2,000 tokens (2 to 4 exchanges) go to retrieved hits. Same ranking (re-rank + user-turn prior),
different packing, all evidence:

| packing | 2k | 4k | 8k | 16k | temporal, 4k |
|---|---|---|---|---|---|
| recent 50%, pairs (standard) | 44.5 | 72.9 | 84.1 | 88.3 | 65.2 |
| recent 25%, pairs | 62.8 | 80.0 | 86.4 | 90.0 | 72.0 |
| **no recent window, pairs** | **68.3** | **83.1** | **87.5** | **91.2** | **76.5** |
| no recent window, hits only (no reply partner) | 83.5 | 84.3 | 85.6 | 88.5 | 83.3 |
| fixed / broken, no window + pairs vs standard | 115 / 1 | 50 / 1 | 16 / 0 | 14 / 0 | |

Dropping the recent window keeps whole exchanges and costs almost nothing: 1 question broken at 4k, none at 8k or 16k.
At 4k it reaches 83.1, about the 83.9 of the evidence-first ordering above under standard packing (that ordering is a reference point, not a strict ceiling: greedy packing can still waste budget on a second message from the same evidence session). Plain `recent+bm25`
shows the same effect (4k: 60.8 → 73.3 with no window; 16k: 82.3 → 87.3), so it isn't specific to the re-ranker.
Hits without their replies score higher still at 2k, but recall can't judge that: the reader then sees only the user's
side of each exchange. Two caveats. First, this is about LongMemEval: in a live chat the current conversation is what
the user is talking about, and an app should keep it (most send it separately from retrieved memory, which is what
`recent_share=0` models). Second, recall isn't accuracy, and here it didn't carry over. Same Qwen3-4B reader and judge as the
answer-accuracy section, all 479 questions (Kaggle kernel `lme-packing-accuracy`):

| packing (pairs kept) | all evidence, 4k | accuracy, 4k | all evidence, 8k | accuracy, 8k |
|---|---|---|---|---|
| recent 50% (standard) | 72.9 | **64.3** | 84.1 | **62.6** |
| no recent window | **83.1** | 63.3 | **87.5** | 62.0 |
| fixed / broken (accuracy) | | 34 / 39 (p=0.64) | | 37 / 40 (p=0.82) |

Ten more points of all-evidence recall at 4k bought no accuracy; temporal questions, whose recall rose most
(65 → 77), went 46.2 → 43.9. When all evidence was present, accuracy was lower without the window (72.6 vs
77.9 at 4k): the freed budget fills with more retrieved messages, as in 4k vs 16k above. So the recent window wasn't the bottleneck for answers, and `--recent-share 0` is a recall setting
to measure with, not a recommended change on its own. Lab repo
`kaggle/rerank-topn/packing.py`, `packing_bm25.py`, summaries; `kaggle/packing-accuracy/`. Fixed after review: the reply partner was the adjacent message in the stream, which at a session boundary (0.8% of LongMemEval pairs) could be the previous session's last message with the same role. Pairs now take only an opposite-role neighbour; the numbers in this section and the BM25 baseline are unchanged to one decimal. Checked again 2026-11-30 after a later review: a pair can still cross a session boundary when a user turn ends one session and an assistant turn opens the next (`Message` has no session field). On LongMemEval_s that happens for 4 of 236,184 messages, none of them a partner that is evidence; BM25 any- and all-evidence recall at 2k/4k/8k, with and without a 5-hit cap, is identical (0 fixed / 0 broken) when such pairs are dropped. System and tool messages are no longer taken as partners.

### Follow-up: embedding unit size

With on-device embeddings (`bge-small-en-v1.5`) fused into the same BM25 search, the gain was smaller than this
benchmark's message-level retriever shows. The app embedded units of up to 4,000 characters, while bge-small reads
only ~512 tokens. Cutting units to 1,500 characters (60 questions: all 30 preference, 30 random multi-session, CPU):

| 60 questions | pref 4k | multi 4k all | pref 16k | multi 16k all |
|---|---|---|---|---|
| app keyword (BM25) | 60% | 30% | 80% | 70% |
| hybrid, 4,000-char units | 77% | 30% | 90% | 73% |
| **hybrid, 1,500-char units** | **83%** | **40%** | **93%** | **87%** |

Paired against 4,000-char units, all-evidence: 7 fixed / 2 broken at 4k, 5 / 0 at 16k. Small n; indicative only.
Summary: [`ai_chat_memory_chunk_size.json`](ai_chat_memory_chunk_size.json).

## mem0 (open-source `Memory`, retrieval only)

The `mem0` adapter stores each message verbatim with `add(..., infer=False)` and ranks with mem0 2.2.1's own
`search()`. That search is vector candidates boosted by BM25 and entity matches. The stack is on-device: fastembed
bge-small, local Qdrant and spaCy, with no LLM. mem0's default mode (LLM fact extraction) is **not** measured here. The
same 60 questions as above (all 30 preference, 30 random multi-session), CPU, about 64 s per question:

| 60 questions | 4k any | 4k all | 16k any | 16k all |
|---|---|---|---|---|
| `recent+bm25` (reference) | 63% | 38% | 88% | 70% |
| ai-chat-memory keyword (BM25) | 73% | 45% | 88% | 75% |
| **mem0, verbatim** | **83%** | **57%** | **95%** | **87%** |
| ai-chat-memory hybrid, 1,500-char units | 85% | 62% | 97% | 90% |

- Against `recent+bm25`, all-evidence: **12 fixed / 1 broken at 4k**, 11 / 1 at 16k. The embedding step helps,
  mostly on preference questions (4k: 47% → 73%).
- Against ai-chat-memory's hybrid it is roughly even: 4 fixed / 7 broken at 4k, 1 / 3 at 16k, all-evidence. With
  n = 60 the difference is not significant.
- Design note: mem0 takes candidates from the vector search only. BM25 re-scores those candidates but cannot add a
  message that matches only by keyword. ai-chat-memory fuses both lists (reciprocal rank fusion), so a keyword-only match
  can still get in.

Summary: [`mem0_subset.json`](mem0_subset.json). Scripts: `rank_mem0.py`, `score_mem0.py` in the lab repo
(`kaggle/longmemeval-full`).

## Real libraries, same 60 questions

The same 60 questions as the mem0 section, all adapters in one run (`score_libraries.py` in the lab repo).
Percent with 95% bootstrap CI:

| | 4k any | 4k all | 16k any | 16k all |
|---|---|---|---|---|
| FIFO | 5 [0-12] | 3 [0-8] | 27 [17-38] | 5 [0-12] |
| llama_index `Memory` 0.14.26 (defaults) | 0 [0-0] | 0 [0-0] | 12 [5-20] | 5 [0-12] |
| `recent+random` (control) | 13 [5-22] | 5 [0-12] | 30 [18-42] | 12 [5-20] |
| `recent+bm25` | 63 [50-75] | 38 [27-50] | 88 [80-95] | 70 [58-82] |
| ai-chat-memory keyword | 73 [62-85] | 45 [33-57] | 88 [80-97] | 75 [63-85] |
| mem0 2.2.1, verbatim | 83 [73-92] | 57 [43-68] | 95 [88-100] | 87 [78-95] |
| ai-chat-memory hybrid | 85 [75-93] | 62 [50-73] | 97 [92-100] | 90 [82-97] |

llama_index `Memory` without memory blocks keeps only recent history, and its flush archives most of it when the
budget is small (llama_index#24117). Its retrieval features (vector memory block) need an embedding model and are
not measured here. Summary: [`libraries_subset.json`](libraries_subset.json).

## mem0 on all 479 questions

The same mem0 setup as above, run on 3 private Kaggle CPU kernels (about 160 questions each). It is compared with the
GPU run's retrievers on the same questions. Evidence from every answer session kept (95% CI for mem0):

| | 4k | 16k | 64k |
|---|---|---|---|
| recent+bm25 | 60.8% | 82.3% | 93.7% |
| recent+embed | 59.1% | 89.1% | 99.2% |
| recent+hybrid (BM25 + embed, RRF) | 63.0% | 89.8% | 99.2% |
| **mem0 2.2.1, verbatim** | 60.8% [56–65] | 89.6% [87–92] | 98.7% [98–100] |

Per question, all-evidence:

| mem0 vs | 4k fixed / broken | 16k fixed / broken |
|---|---|---|
| recent+bm25 | 44 / 44 | **42 / 7** |
| recent+hybrid | 23 / 34 | 14 / 15 |

- At 16k and above, mem0's search is as good as a BM25+embedding hybrid and clearly better than BM25 alone.
- At 4k it is no better than BM25 on all-evidence. It trades wins and losses there, like the pure embedding
  retriever, and is slightly behind the hybrid (23 fixed, 34 broken). The likely cause is the design noted above:
  mem0's candidates come only from the vector search, so keyword-only matches are lost. That is consistent with
  these numbers but not proven by them.
- The 60-question subset suggested a larger gap to BM25 at 4k (57% vs 38%). On all 479 the gap at 4k disappears,
  a reminder that a hand-picked hard subset overstates differences.
- The embedding inputs differ slightly: the GPU run embedded the first 512 characters of each message, while mem0
  embeds the whole message (bge-small truncates at 512 tokens).

Summary: [`mem0_full.json`](mem0_full.json). Scripts: `kaggle/mem0-full/` in the lab repo.

## Negative result: session-diverse packing

Idea: multi-session questions need one message from *each* answer session, so put the best message of each session
first and only then the rest. Tested as a re-ordering of BM25 and of mem0's rankings, on all 479 questions. Paired
all-evidence counts (fixed / broken) against the unmodified ranking:

| Diversify across | BM25 4k | BM25 16k | mem0 4k | mem0 16k |
|---|---|---|---|---|
| every session | 9 / 64 | 3 / 130 | 17 / 88 | 1 / 189 |
| top 5 sessions | 9 / 52 | 0 / 4 | 21 / 75 | 0 / 2 |
| top 3 sessions | 6 / 27 | 0 / 0 | 19 / 42 | 0 / 0 |
| top 2 sessions | 5 / 2 | 0 / 0 | 10 / 10 | 0 / 0 |

It never helps beyond noise, even on multi-session questions alone (every session, BM25 at 16k: 0 fixed, 39
broken). With ~50 sessions per conversation, a slot for each session's best message spends the budget on weak
matches from irrelevant sessions. A missing answer session is usually missing because its best message ranks low,
not because another session's messages crowd it out. Ranking single messages seems to have hit its limit here.
The next candidates change *what* is ranked: session-level summaries, or query expansion per sub-question.

Summaries: `session_diverse_summary_k{all,5,3,2}.json`. Script: `kaggle/mem0-full/session_diverse.py` in the lab repo.

## Negative result: session summaries (60-question pilot)

Idea: summarize each past session once (≤120 words, kept to facts) and use a ranking of the summaries to lift
the right sessions. Summaries: `Qwen/Qwen3-4B-Instruct-2507` on a free Kaggle T4 (2,746 of 2,747 sessions; one
failed to come back). `SessionBoost` (`memory_recall_bench.summaries`) fuses the BM25 message ranking with a BM25
ranking of the summaries (reciprocal rank fusion). 59 questions with every session summarized:

| Ranking | any 4k | any 16k | all-evidence 4k | all-evidence 16k |
|---|---|---|---|---|
| recent+bm25 | 62.7 | 88.1 | 37.3 | 69.5 |
| + sessions, weight 0.5 | 57.6 | 84.7 | 28.8 | 64.4 |
| + sessions, weight 1 | 57.6 | 81.4 | 30.5 | 64.4 |
| + sessions, weight 2 | 59.3 | 79.7 | 30.5 | 61.0 |
| + sessions, only re-order BM25 hits (best of 6) | 61.0 | 89.8 | 33.9 | 72.9 |

The plain wrapper has lower recall than BM25 at every weight. In this 59-question run, the re-ordering
variant shown leads the table on 16k all-evidence recall, with a gain within the noise (±12 points at n=59). The reason is
visible one level down. Rank of the first answer session among ~47:

| Sessions ranked by | top 1 | top 5 | top 10 |
|---|---|---|---|
| BM25 over the summary | 59% | 71% | 76% |
| best BM25 message in the session | 61% | 83% | 95% |

Squeezing a session into 120 words drops exactly the small details these questions ask about, so the summary is a
*worse* pointer to the session than the session's own best message. Removing the summaries' "no names, numbers…"
boilerplate changed nothing. Not tried: embedding the summaries, longer summaries, or a bigger model; given the
gap above, query expansion per sub-question looks like the better next step.

Scripts in the lab repo: `kaggle/session-summaries/` (`gpu/build_kernel.py`, `score_sessions.py`,
`variant_hits.py`, `diag_session_rank.py`).

## Mixed result: LLM query expansion (all 479 questions)

Each question rewritten into 2–4 short search queries (one per event or item it needs) by
`Qwen/Qwen3-4B-Instruct-2507` on a free Kaggle T4. Ranking: reciprocal rank fusion of BM25 on the original question
(weight w0) and BM25 on each sub-query. Paired against plain BM25 (fixed / broken; p = two-sided sign test):

| | any 4k | any 16k | all-evidence 4k | all-evidence 16k |
|---|---|---|---|---|
| recent+bm25 | 82.5 | 94.2 | 60.8 | 82.3 |
| + expansion, w0=2 | 84.1 | 95.0 | 57.6 | 84.8 |
| paired, w0=2 | 32 / 24 | 8 / 4 | 24 / 39 (p≈0.08) | 24 / 12 (p≈0.07) |
| multi-session only, paired | 12 / 9 | 2 / 2 | 4 / 9 | 14 / 5 (p≈0.06) |

With a large budget, sub-queries help multi-session questions find their second answer session (all-evidence
62.4 → 69.6 on multi-session at 16k). With a small budget, the extra matches crowd the window and all-evidence drops.
Neither effect clears p < 0.05, and BM25 + expansion at 16k (84.8) is still below the embedding hybrid (89.8), so
this is not a replacement for embeddings. Untested: expansion on top of the hybrid.

Lab repo `kaggle/query-expansion/`: `build_kernel.py` regenerates the expansions on Kaggle, `score_expansion.py` scores them, `expansion_summary.json` holds the numbers.

### Follow-up: expansion on top of the hybrid (all 479, Kaggle GPU)

Same expansions, now fused with the embedding hybrid (each sub-query ranked by BM25 + bge-small RRF). Paired against
the plain hybrid (fixed / broken, sign test):

| | all-evidence 4k | all-evidence 16k | multi-session all-evidence 16k |
|---|---|---|---|
| recent+hybrid | 63.0 | 89.8 | |
| + expansion, w0=1 | 59.3 (25 / 43, p≈0.04) | 91.2 (17 / 10) | 12 / 3 (p≈0.04) |
| + expansion, w0=2 | 61.0 (22 / 32) | 91.4 (17 / 9) | 13 / 4 (p≈0.05) |

The sign depends on the budget, as with BM25: at 16k the sub-queries recover the second answer session of
multi-session questions; at 4k they spend scarce budget on extra matches. With several comparisons run, the 16k
multi-session gain is suggestive, not proven. Practical reading: expand queries only when the budget is large
(≥16k), or give sub-query hits a share of the budget capped per session. Results:
`kaggle/query-expansion/hybrid_out/hybrid_expansion_results.csv` (lab repo).

### Budget-aware expansion: protect the original ranking (all 479)

The 4k loss comes from sub-query matches displacing the original query's best messages. Fix: let the original
query's ranking fill the first fraction *f* of the archive budget (in tokens), then fill the rest from the fused
(original + sub-queries) ranking. No budget threshold is needed; the protected share scales with the budget.

Step 1, BM25, choosing *f* (local; paired vs recent+bm25, all-evidence):

| | 4k | 16k |
|---|---|---|
| recent+bm25 | 60.8 | 82.3 |
| gate (expand only at ≥16k) | 60.8 (0 / 0) | 83.9 (27 / 19) |
| prefix f=0.25 | 59.3 (12 / 19) | 84.1 (18 / 9) |
| **prefix f=0.5** | **61.2 (8 / 6)** | **84.3 (11 / 1, p≈0.006)** |
| prefix f=0.75 | 61.4 (4 / 1) | 83.5 (7 / 1) |

Step 2, the check: f=0.5 fixed in advance, on the embedding hybrid (Kaggle GPU; paired vs recent+hybrid):

| | any 4k | any 16k | all-evidence 4k | all-evidence 16k | multi-session all-ev 16k |
|---|---|---|---|---|---|
| recent+hybrid | 87.3 | 97.5 | 63.0 | 89.8 | |
| + prefix expansion f=0.5 | 87.9 (6 / 3) | 98.1 (4 / 1) | 62.2 (5 / 9, p≈0.42) | **91.6 (13 / 4, p≈0.05)** | 9 / 1 |

The protected prefix keeps the 16k gain of plain expansion (91.6 vs 91.4) and removes most of the 4k loss
(5 / 9 instead of 25 / 43). With a few variants tried on BM25 first, the hybrid run is the cleaner test, and it
lands at p≈0.05: a consistent improvement, not a large one. Recommendation for chat-memory retrievers that can
afford one small-LLM call per query: expand, but reserve half of the retrieval budget for the original query.
Lab repo `kaggle/query-expansion/`: `score_budget_aware.py` (BM25), `build_hybrid_prefix_kernel.py` (hybrid),
`score_csv.py` (paired scoring of a kernel CSV), `hybrid_prefix_out/hybrid_prefix_results.csv`.

## Answer accuracy: does better recall give better answers? (all 479, Kaggle GPU)

Recall only says the evidence was *in* the context. This run asks whether a reader then answers correctly.
For each question, Qwen3-4B-Instruct-2507 (fp16, greedy, one T4) answers from the context of two retrievers
at 4k and 16k. The same model then judges each answer with the LongMemEval judge prompts (yes/no, with the
per-type rules). A 4B judge is not GPT-4o, so absolute numbers are rough. Reader and judge are the same for
every arm, so the paired differences are the measurement. Identical contexts share one answer (1,714 distinct).

| | recall all-ev 4k | **accuracy 4k** | recall all-ev 16k | **accuracy 16k** |
|---|---|---|---|---|
| recent+hybrid | 63.0 | 59.1 | 89.8 | 58.9 |
| + prefix expansion f=0.5 | 62.2 | 60.8 (21 / 13, p≈0.23) | 91.6 | 58.7 (24 / 25, p=1.0) |

Accuracy split by whether all evidence was in the context:

| | 4k, all evidence | 4k, missing some | 16k, all evidence | 16k, missing some |
|---|---|---|---|---|
| recent+hybrid | 79.1 | 24.9 | 63.5 | 18.4 |
| + prefix expansion | 81.2 | 27.1 | 62.4 | 17.5 |

What it shows:

- **A 27-point recall gain bought no accuracy.** Going from 4k to 16k lifts all-evidence recall from 63.0 to
  89.8. Accuracy stays flat (59.1 → 58.9; 52 fixed / 53 broken).
- **The extra context costs the reader.** On the 302 questions where *both* the 4k and the 16k context hold
  all the evidence, accuracy falls from 79.1 to 70.9 (18 fixed / 43 broken, p≈0.002; prefix expansion:
  81.2 → 68.5, n=298). At 16k the
  reader sees ~65 messages (median) against ~18 at 4k. The extra messages cost about as much as the extra
  evidence gains (a later distractor test, below, found random text hurts this reader too).
- **The +1.8 recall from budget-aware expansion does not show up as accuracy** at either budget (both n.s.).
- Multi-session (36–39%) and temporal reasoning (40–45%) stay low even with all evidence present. For a 4B
  reader those are reasoning failures, not retrieval failures.

Related work: Du et al., "Context Length Alone Hurts LLM Performance Despite Perfect Retrieval" (Findings of
EMNLP 2025) report the same effect on other tasks. This run replicates it for long-term chat memory, on all 479
LongMemEval_s evidence questions with paired tests.

Consequence for this benchmark: recall@budget is necessary but not sufficient. A retriever comparison should
report recall at the budget the reader actually works well at. For a small reader, 4k with a precise ranker
beats 16k with a recall-maximising one. Next candidates are precision at small budgets (a re-ranker on the
top candidates), or the same run with a stronger reader to see whether the 16k penalty is a small-model
effect. Lab repo `kaggle/answer-accuracy/`: `build_kernel.py` (kernel `lme-answer-accuracy`, private),
`score_answers.py`, `answer_accuracy_summary.json`.

## Re-ranking: precision at small budgets (all 479, Kaggle GPU)

A cross-encoder (`BAAI/bge-reranker-v2-m3`) re-scores the hybrid's top 100 messages for each question,
then the usual budget packing runs on the new order (`Rerank(..., top_n=100)`). The "rrf" arm fuses the
re-ranker order with the hybrid order instead of replacing it. Same Qwen3-4B reader and judge as above.

All-evidence recall, paired against recent+hybrid (fixed / broken, sign test):

| budget | recent+hybrid | + rerank | fixed / broken | + rerank rrf | fixed / broken |
|---|---|---|---|---|---|
| 2k | 36.5 | **44.3** | 50 / 13, p<0.001 | 40.9 | 32 / 11, p=0.002 |
| 4k | 63.0 | **71.4** | 58 / 18, p<0.001 | 70.1 | 44 / 10, p<0.001 |
| 8k | 79.5 | **85.8** | 43 / 13, p<0.001 | 83.3 | 23 / 5, p=0.001 |
| 16k | 89.8 | **92.5** | 23 / 10, p=0.035 | 91.4 | 15 / 7, p=0.13 |

Answer accuracy (judged):

| | 4k | 8k | 16k |
|---|---|---|---|
| recent+hybrid | 59.1 | 61.8 | 58.9 |
| + rerank | 62.2 (45 / 30, p=0.11) | **64.9** (39 / 24, p=0.08) | |
| + rerank rrf | 62.8 (38 / 20, p=0.025) | 62.4 | |

What it shows:

- **Re-ranking is the first change that moves recall a lot at small budgets.** +7.8 points at 2k and +8.4
  at 4k; multi-session all-evidence at 4k goes from 36.0 to 46.4. Plain replacement has higher observed all-evidence
  recall than RRF fusion at every tested budget. At 16k, the replacement gain over the hybrid has unadjusted
  p=0.035 and does not survive correction across budgets.
- **Plain replacement at 8k has the highest observed judged answer accuracy in this re-ranking run (64.9).**
  At 4k, fusion has higher observed judged accuracy than replacement (62.8 vs 62.2). The 8k replacement arm
  scores higher than recent+hybrid at 4k (63 fixed / 35 broken, p≈0.006),
  and better than recent+hybrid at 16k (59 / 30, p≈0.003). Single-budget gains over the hybrid are
  +3 points and borderline (p 0.03–0.11).
- **The penalty for extra context is still there.** Accuracy when all evidence is present falls from 76.9 at 4k
  to 71.8 at 8k for the re-ranked contexts. Re-ranking wins by putting the evidence into fewer tokens, not
  by making the reader immune to noise.
- Cost: one cross-encoder pass over 100 messages per question: 47,900 pairs in 705 s on one T4, about
  1.5 s per question (fp16, max length 512).

Consequence: for chat memory with a small reader, spend compute on a re-ranker over a wide candidate set
and give the reader a mid-sized context (8k here), rather than widening the context. Lab repo
`kaggle/reranker/`: `build_kernel.py` (kernel `lme-reranker`, private), `score_recall.py`,
`score_answers.py`, `recall_summary.json`, `answer_accuracy_summary.json`. Public notebook (reproduces these tables
from the saved per-question outputs, CPU): [kaggle.com/code/deepanjalshukla95/more-context-didn-t-help-a-re-ranker-did](https://www.kaggle.com/code/deepanjalshukla95/more-context-didn-t-help-a-re-ranker-did).

## Inconclusive: a "stronger" reader (Qwen3-8B, 4-bit) and a judge audit

To test whether the 16k accuracy penalty is a small-model effect, the same recent+hybrid contexts (4k and
16k, identical to the answer-accuracy run) were answered by Qwen3-8B in NF4 4-bit (thinking off) and
judged by the same Qwen3-4B judge.

- **At 4k the 8B reader is worse, not better:** 54.1% vs 59.1% for Qwen3-4B-Instruct-2507 (31 fixed / 55
  broken, p≈0.013). It does not refuse more often (it refuses somewhat less), but multi-session drops
  from 36.0 to 24.8. So this model can't answer the question it was meant to answer. A newer, larger reader
  in 16-bit (which needs more than a free T4) is the real test.
- **The 16k half failed:** every 16k prompt ran out of GPU memory on the T4 and was recorded as `[OOM]`.
  Those rows are excluded; no 16k number is reported for the 8B.

**Judge audit (prompted by the failed run).** The judge answered "yes" to 204 of the 479 literal `[OOM]`
responses (109 of 132 temporal-reasoning questions), so a junk response string can fool it. Claude re-graded answers against the gold answers and agreed
with 47–48 of 50 randomly sampled verdicts (about 95%) from one 4B run arm (recent+hybrid at 4k,
preference questions excluded): one off-by-one day count wrongly marked wrong, one partial job title wrongly
marked right, one borderline case. On real refusals ("not mentioned"), the judge says yes about 10% of the
time, mostly where the refusal still contains part of the answer. No human audit of the judge has been done. (Corrected 29 Nov 2026: an earlier version said the grading was done by hand by the author.)
Future kernels drop non-answers like `[OOM]` before judging. Lab repo `kaggle/stronger-reader/`:
`build_kernel.py` (kernel `lme-stronger-reader`, private), `score_compare.py`.

## Precision-limited packing: fewer, better hits answer better (all 479, Kaggle GPU)

The packing run above raised recall but not accuracy, and the answer-accuracy run showed extra context hurts a
small reader. So this run caps **how many** ranked hits go into the context instead of filling the budget.
Same ranking for every arm (ai-chat-memory keyword search, top 30 re-ranked by MiniLM-L-6 + user-turn prior
B=3), same Qwen3-4B-Instruct-2507 reader and judge, reply pairs kept. The top-k and full-ranking arms use no recent window and an 8k cap; the control is standard packing at 4k.

| Arm | Mean messages | All-evidence recall | Accuracy | vs full 8k (fixed/broken, sign test) |
|---|---:|---:|---:|---|
| top 5 hits | 8.3 | 77.2 | **66.2** | 53/33, p=0.040 |
| top 10 hits | 15.7 | 84.8 | 65.1 | 45/30, p=0.11 |
| top 20 hits | 26.6 | 87.3 | 63.0 | 20/15, p=0.50 |
| full ranking, 8k (matched comparator) | 29.7 | 87.5 | 62.0 | — |
| control: standard packing, recent_share=0.5, 4k | 17.9 | 72.9 | 64.1 | 51/41, p=0.35 |

- **Accuracy falls as hits are added** (66.2 → 65.1 → 63.0 → 62.0) while recall rises (77.2 → 87.5). Top-5 is
  the arm with the highest observed judged answer accuracy in this fixed-cap sweep.
- The exploratory top-5 comparison against the matched full-8k context (66.2 vs 62.0) had unadjusted
  p=0.040 and was not significant after correction for the four comparisons in this sweep. Against the
  4k control, top-5 had 38 fixed / 28 broken (p=0.27).
- **Where the gain shows up: questions where both contexts already hold the evidence.** On the 370 questions
  where *both* the top-5 and the full-8k contexts hold all evidence, top-5 answers 78.1% vs 72.4% (41 fixed /
  20 broken, p=0.010). Of the 86 questions where the two arms disagree, 61 have all evidence in both contexts;
  only 9 of the 33 top-5 losses are questions where top-5 dropped evidence that the full context kept. This
  is a post-hoc split (conditioned on annotated-evidence recall in both arms), so it breaks down the 53/33
  result rather than adding an independent test. It does not isolate a cause; see the distractor test below. Script: lab `kaggle/precision-packing/mechanism.py`.
- **Per-kind k doesn't pay (checked offline).** Top-5 has the highest or tied highest observed judged accuracy by question kind in
  the fixed-cap sweep except for multi-session, where top-10 scores 47.2 vs 44.0 (11 fixed / 7 broken, p=0.48). Even an oracle that knew
  each question's kind and used top-10 only for multi-session would reach 67.0 vs 66.2. Not pursued.
- **Adaptive cut (kernel `lme-precision-packing-adaptive`, same ranking, reader, judge, 8k cap, no recent
  window).** Instead of a fixed k, keep every hit whose score (re-ranker logit + user prior) is within d of the
  best hit among the re-ranked top 30 (the count is clamped to 1-20; reply partners added as usual). The
  two values d=4 and d=6 were hard-coded in the kernel; no other values were tried. Top-5 in this kernel
  reproduces 66.2 exactly.

  | Arm | Mean / median messages | All-evidence recall | Accuracy | vs top 5 | vs full 8k |
  |---|---:|---:|---:|---|---|
  | cut d=6 | 8.5 / 6 | 75.4 | **68.3** | 35/25, p=0.25 | **61/31, p=0.002** |
  | top 5 | 8.3 / 8 | 77.2 | 66.2 | — | 53/33, p=0.040 |
  | cut d=4 | 6.2 / 4 | 62.8 | 61.4 | 24/47, p=0.009 | 54/57, p=0.85 |
  | top 3 | 5.3 / 6 | 67.0 | 62.4 | 21/39, p=0.027 | 57/55, p=0.92 |

  Cut d=6 has the highest observed judged answer accuracy in the adaptive-cut run. Against the full 8k context it gives p=0.002
  (0.016 after an exploratory Bonferroni correction over the seven arms compared with full 8k: top 3/5/10/20,
  cut 4/6 and the 4k control). At the same mean size as top 5 it spends hits where scores are close and stops early where one hit
  dominates. Against top 5 directly the gain is not significant. Cutting harder (d=4, top 3) loses evidence
  and accuracy. Scored with `score_answers.py out-adaptive --base 'top5 recent=0' --base-budget 8000` (vs top 5)
  and `mechanism.py`-style joins against `out-matched` (vs full 8k).

  **Abstention sensitivity (added 1 Dec 2026).** The 479-question cohort keeps 9 abstention questions. Dropping
  them leaves the 470 answerable questions that CoRA-Bench uses for recall. All five comparisons keep their direction and nominal p < 0.05 classification: top 5 vs full 8k
  66.4 vs 61.7 (53/31, p=0.021), cut d=6 vs full 8k 68.3 vs 61.7 (61/30, p=0.0015); top 3 and cut d=4 vs full 8k and
  cut d=6 vs top 5 stay non-significant. No new model calls; script: lab `kaggle/precision-packing/sensitivity_470.py`.

  **Answer-length cap check (added 30 Nov 2026).** The reader stops at 120 new tokens. A text heuristic (an answer of
  300+ characters with no closing punctuation) flags 5-12 answers per arm as likely cut off and judged wrong
  (7 for full 8k, 5 for cut d=6). Even if every flagged full-8k answer were right, cut d=6 vs full 8k stays
  58/35 (p=0.022; as judged 61/31, p=0.002), and top 5 vs full 8k becomes 51/38 (p=0.20). Token counts were
  not saved, so the cut-off count is an estimate. Separately, 12 saved contexts across these runs render a
  repeated session ID under a single date; all 12 were judged correct.
- **Distractor test: is it the similarity of the extra hits, or just more text?** (kernel
  `lme-precision-distractor`). Three arms keep every top-5 message (all-evidence recall 77.2 in each): top 5;
  top 5 plus up to 20 further ranked hits from sessions without evidence ("near"); top 5 plus as many random haystack
  messages from sessions without evidence and outside the top 30 ("random"). Reply partners are added in all
  arms. The two padded arms are similar in mean length (7,818 and 7,853 estimated tokens; top 5 alone 2,345).

  | Arm | Mean messages | Accuracy | vs top 5 (fixed/broken) |
  |---|---:|---:|---|
  | top 5 | 8.3 | 66.2 | — |
  | top 5 + random | 32.1 | 61.8 | 27/48, p=0.020 |
  | top 5 + near-miss | 29.1 | 59.9 | 22/52, p<0.001 |

  Random padding lowered observed accuracy by 4.4 points and near-miss padding by 6.3 points. The direct
  near-miss vs random comparison is inconclusive (28/37, p=0.32): it neither shows an extra similarity penalty
  nor rules one out. On the 370 questions where top 5 holds all the evidence: near 15/43 vs top 5 (p<0.001),
  random 22/43 (p=0.013), near vs random 24/31 (p=0.42). So unrelated text alone is enough to hurt this
  reader, and the earlier reading that near-misses in particular are what distract it is **not supported** by
  this test. This is consistent with Du et al. (2025) on length; the gain from random documents that Cuconasu
  et al. (2024) report in their RAG setup did not appear here.
- Where to look next (done above): an adaptive cut (stop adding hits when the re-ranker score drops) instead of a fixed k,
  and the per-kind split (multi-session gains at top-10, 47.2 vs 40.8 for the control; preference gains at top-5).
- Caveats: one reader model (4B); the control differs from the earlier packing run's control on 12 of 479
  contexts because of the reply-pair fix in 8c7fac3 (accuracy 64.1 here vs 64.3 there). A rebuilt matched arm
  with the newer worker template (repeated sessions dated by first occurrence) gave the same 62.0.

Public notebook that recomputes these tables from the saved per-question outputs:
https://www.kaggle.com/code/deepanjalshukla95/fewer-better-passages-beat-more-context (data:
https://www.kaggle.com/datasets/deepanjalshukla95/lme-precision-packing-results).

Lab repo `kaggle/precision-packing/`: `build_kernel.py` (kernels `lme-precision-packing` and
`lme-precision-packing-matched` via `--matched`, private), `score_answers.py`, `precision_packing_summary.json`.

## Which cap gives the highest judged accuracy in the reader-size sweep? (0.6B, 1.7B, 4B readers)

Same contexts as the precision-packing runs (8k cap, no recent window), with the reader swapped for
`Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` (thinking disabled). The judge stays Qwen3-4B-Instruct-2507. The 4B
row repeats the results above (reader Qwen3-4B-Instruct-2507, from earlier kernels).

| Reader | top 3 | top 5 | cut d=6 | top 10 | top 20 | full ranking | highest-accuracy arm vs full (fixed/broken) |
|---|---:|---:|---:|---:|---:|---:|---|
| 0.6B | 40.5 | 41.3 | **42.0** | 40.5 | 34.9 | 35.9 | cut 6: 69/40, p=0.007 |
| 1.7B | **54.3** | 53.2 | 51.6 | 50.9 | 48.9 | 48.2 | top 3: 64/35, p=0.005 |
| 4B | 62.4 | 66.2 | **68.3** | 65.1 | 63.0 | 62.0 | cut 6: 61/31, p=0.002 |
| all-evidence recall | 67.0 | 77.2 | 75.4 | 84.8 | 87.3 | 87.5 | |

- **For all three readers a small cap beats packing the full ranking**, by about 6 points for the cap with
  the highest observed judged accuracy for each reader in this sweep (picked after seeing the results,
  so read the p-values as optimistic).
- **No clean scaling rule.** The cap with the highest observed judged accuracy in this sweep is not monotonic in reader size (cut 6, top 3, cut 6). "Smaller
  readers need fewer passages" is not supported by these runs.
- Top 20 and the full ranking are not distinguishable for any reader (within 1 point; p=0.47-0.72; their
  contexts are identical for 125 of 479 questions).
- Caveats: one model family; the small readers are the hybrid Qwen3 checkpoints while the 4B reader is the
  2507 instruct one, so size and checkpoint type are confounded; the judge is 4B throughout. Lab repo `kaggle/reader-size/`.

## December results on context caps

These follow-ups measure judged answer accuracy on 479 evidence-bearing LongMemEval-S questions.
The cap limits which ranked hits can enter the context. Full fill uses the entire ranking as input
and packs what fits in the 8,000-token retrieval budget. Cut6 keeps hits within six adjusted score
points of the best reranked hit, subject to the cap rules in the lab.

### Padding and retained evidence

With the Qwen3-4B reader and judge, top-5 scored 66.2%. Adding random padding after the evidence block
scored 62.2%, and adding it before scored 62.6%. The before-versus-after comparison had Holm-adjusted
p = 0.90. The adjusted p-values versus top-5 were 0.068 for padding after and 0.073 for padding before.
The interleaved padding arm scored 61.8% in a descriptive comparison. The padding changes both the
length and the content of the context.
[Precision-packing lab](https://github.com/Deepanjal-s/My-github-Resolve/tree/main/kaggle/precision-packing)

The lab also grouped questions after the run by whether the cap kept exactly the same marked evidence
turns as full fill. Each row compares judged accuracy on the same questions. The rows for the two caps
can contain different questions.

| Cap | Marked evidence kept by cap | Questions | Cap accuracy | Full-fill accuracy |
|---|---|---:|---:|---:|
| Cut6 | Same turns | 409 | 74.1% | 64.1% |
| Cut6 | Fewer turns | 70 | 34.3% | 50.0% |
| Top-5 | Same turns | 409 | 71.6% | 66.3% |
| Top-5 | Fewer turns | 70 | 34.3% | 37.1% |

### The same contexts with two Qwen readers

Both readers saw identical contexts, and the Qwen3-4B judge graded both sets of answers.

| Packing | Qwen3-4B accuracy | Qwen3-14B NF4 accuracy |
|---|---:|---:|
| Top-2 | 56.2% | 57.0% |
| Top-3 | 62.4% | 63.5% |
| Top-5 | 66.2% | 67.0% |
| Cut6 | 68.3% | 66.8% |
| Full fill | 62.0% | 65.3% |

The prespecified comparison of full fill versus top-5 shifted 2.5 percentage points toward full fill
with the larger reader (paired p = 0.35). The effect of switching readers remains unresolved. The
configurations differ in checkpoint and quantization as well as model size. In the secondary tests,
cut6 beat fill for the 4B reader (Holm-adjusted p = 0.016), and fill beat top-2 for the 14B reader
(Holm-adjusted p = 0.002).
[Cap-vs-reader lab](https://github.com/Deepanjal-s/My-github-Resolve/tree/main/kaggle/cap-vs-reader)

### External judge cross-check

In the original packing run, the external judges' majority vote gave cut6 and top-5 64.3% each,
versus 59.1% for full fill. The paired p-values against fill were 0.0088 for cut6 and 0.008 for top-5,
before adjustment for multiple comparisons. Random padding also lowered the majority score for top-5
to 57.8% (unadjusted p = 0.0003).
[Judge-crosscheck lab](https://github.com/Deepanjal-s/My-github-Resolve/tree/main/kaggle/judge-crosscheck)

For the 14B reader, every judge gave top-5 a higher score than fill. The external majority's paired
comparison had unadjusted p = 0.044. The prespecified test of whether the full-fill versus top-5 gap
shifted between readers remained inconclusive under every judge, including the external majority
(p = 0.49). These are automated judgments.
[Cap-vs-reader lab](https://github.com/Deepanjal-s/My-github-Resolve/tree/main/kaggle/cap-vs-reader)

### Pre-registered replication on LoCoMo (reverses the cap result)

We pre-registered the same five arms on LoCoMo (1,527 questions, 10 conversations, Qwen3-4B reader and judge,
same 8k ceiling) before running it. The cap result did **not** replicate; it reversed. Fill scored 64.4%,
cut6 60.2% (-4.2 pp, 95% history-bootstrap CI [-7.2, -1.6], Holm p = 0.023) and top-5 57.6%
(-6.8 pp, CI [-9.0, -4.8], Holm p = 0.008). Padding top-5 with 20 near or random messages made no
detectable difference (+0.7 and +0.8 pp, Holm p = 0.94).
No LoCoMo history fits the 8k budget either, but they are much shorter: median 20,016 estimated tokens per
question (about 2.5x the budget) against 122,652 on LongMemEval-S (about 15x). On LoCoMo the caps lost
evidence that fill kept: fill delivered every evidence session for 83.7% of questions, cut6 for 66.4%,
top-5 for 62.8%. Our reading: capping helps a small reader only when the history is much longer than
the budget. That was a hypothesis from two benchmarks;
the next section reports two tests of it.
[Second-benchmark lab](https://github.com/Deepanjal-s/My-github-Resolve/tree/main/kaggle/second-benchmark)

### Testing the history-length explanation

Both follow-ups were pre-registered.

**Smaller budget on LoCoMo.** Cutting the budget from 8k to 1k tokens, with the same 1,527 questions, did not
bring the cap benefit back. Cut6 still trailed fill by 3.1 pp (95% CI [-5.1, -1.2]), and the change in the
gap from 8k was inconclusive (+1.0 pp, CI [-0.4, +2.8], one-sided p = 0.14).

**Shorter histories on LongMemEval-S.** We removed whole sessions without evidence until each history was about 10k tokens, then
reran retrieval, reading and judging on the same 479 questions.

| History | Fill | Cut6 | Cut6 - fill |
|---|---|---|---|
| Short (mean 10.4k tokens) | 69.7% | 71.0% | +1.3 pp |
| Original (mean 122k tokens) | 62.0% | 68.3% | +6.3 pp |

The cut6 advantage shrank by 5.0 pp (95% CI [-8.8, -1.0], exact one-sided sign-flip p = 0.0074). On short
histories we found no detectable difference between the two (38 questions favored cut6, 32 fill, p = 0.55).
Most of the change is fill improving (+7.7 pp, against +2.7 pp for cut6).

History length therefore affects how much the cap helps, but it does not explain the LoCoMo reversal by
itself: fill never overtook cut6 here, even with histories shorter than LoCoMo's. Two limits apply. Cut6 was
chosen on the original histories, so its lead there may be optimistic. For 65 questions the evidence
alone exceeded 10k tokens, so their short histories contain only evidence.
[History-length lab](https://github.com/Deepanjal-s/My-github-Resolve/tree/main/kaggle/history-length)

## What does a chat memory have to store? (all 479, 2026-12-24)

Most of a chat history is long AI replies. [threadrecall](https://github.com/Deepanjal-s/threadrecall) therefore stores
the user's messages in full (up to 400 words), an outline of every long reply, and rare words of the rest that only the
search sees. Is that enough to answer later questions, and does something simpler do as well?

Same data, BM25 search, token counts and strict replay as above, without a recent window. The prompt is filled as
threadrecall does it: the best exchange, then the user's messages, then the replies, each from the best match to the
weakest. A shortened message counts as evidence only if at least 80% of the answer's words that were in it are still in
the text for the prompt. Settings were chosen on [120 questions](what_to_store_practice.json); the tables show the other
359. All-evidence recall in %, by prompt size in tokens:

| Stored and searched | In the prompt | Text stored | Answer kept | 500 | 1k | 2k | 4k | 8k |
|---|---|---|---|---|---|---|---|---|
| everything | the same | 100.0% | 100.0 | 66.6 | 77.2 | 85.2 | 90.5 | 92.2 |
| **the rule** | the same, without the rare words | 35.7% | 94.2 | 64.6 | 75.5 | 82.5 | 84.4 | 85.5 |
| **only the user's messages** | the same | 12.5% | 90.5 | 65.5 | 73.0 | 77.2 | 78.0 | 78.8 |
| user's messages, first 25 words of every reply | the same | 20.1% | 92.8 | 63.8 | 73.0 | 78.8 | 80.8 | 81.9 |
| user's messages, first 75 words of every reply | the same | 35.4% | 95.0 | 65.7 | 74.4 | 80.8 | 84.1 | 85.8 |
| user's messages, first 150 words of every reply | the same | 56.3% | 98.6 | 68.5 | 75.5 | 84.1 | 87.7 | 89.7 |
| user's messages, first 300 words of every reply | the same | 86.0% | 99.7 | 66.6 | 76.9 | 84.1 | 89.4 | 91.6 |
| first 83 words of every message | the same | 35.5% | 94.2 | 61.6 | 72.7 | 80.5 | 83.6 | 85.5 |
| everything | replies shortened by the rule | 100.0% | 94.2 | 63.0 | 76.9 | 82.2 | 86.1 | 87.7 |
| everything | only the user's messages | 100.0% | 90.5 | 65.2 | 74.4 | 80.8 | 83.8 | 85.5 |

Paired differences in points with a 95% interval (won / lost, sign test, p if below 0.05):

| The rule minus | 500 | 1k | 2k | 4k | 8k |
|---|---|---|---|---|---|
| everything | -1.9 ± 3.1 (13 / 20) | -1.7 ± 2.8 (10 / 16) | -2.8 ± 3.1 (11 / 21) | -6.1 ± 2.9 (4 / 26, p<0.001) | -6.7 ± 2.9 (3 / 27, p<0.001) |
| only the user's messages | -0.8 ± 2.9 (13 / 16) | +2.5 ± 2.7 (17 / 8) | +5.3 ± 2.8 (23 / 4, p<0.001) | +6.4 ± 2.5 (23 / 0, p<0.001) | +6.7 ± 2.6 (24 / 0, p<0.001) |
| user's messages, first 25 words of every reply | +0.8 ± 3.1 (18 / 15) | +2.5 ± 2.7 (17 / 8) | +3.6 ± 2.4 (16 / 3, p=0.004) | +3.6 ± 2.4 (16 / 3, p=0.004) | +3.6 ± 2.4 (16 / 3, p=0.004) |
| user's messages, first 75 words of every reply (same size) | -1.1 ± 2.9 (12 / 16) | +1.1 ± 2.6 (13 / 9) | +1.7 ± 2.7 (15 / 9) | +0.3 ± 2.5 (11 / 10) | -0.3 ± 2.6 (11 / 12) |
| first 83 words of every message (same size) | +3.1 ± 3.5 (26 / 15) | +2.8 ± 3.3 (23 / 13) | +1.9 ± 3.0 (19 / 12) | +0.8 ± 2.9 (16 / 13) | +0.0 ± 3.2 (17 / 17) |

By kind of question (% for the first group, number of questions for the small second one):

| Stored | About the user (322): 1k | 2k | 4k | 8k | About the AI's words (37): still stored | 1k | 2k | 4k | 8k |
|---|---|---|---|---|---|---|---|---|---|
| everything | 80.4 | 86.6 | 92.2 | 94.1 | 37 | 18 | 27 | 28 | 28 |
| the rule | 80.7 | 88.2 | 90.4 | 91.0 | 16 | 11 | 12 | 12 | 14 |
| only the user's messages | 80.4 | 85.1 | 86.0 | 87.0 | 3 | 3 | 3 | 3 | 3 |
| first 75 words of every reply | 79.2 | 86.0 | 89.8 | 90.7 | 19 | 12 | 13 | 13 | 16 |
| first 150 words of every reply | 78.3 | 87.3 | 91.3 | 92.5 | 32 | 19 | 21 | 21 | 24 |
| first 300 words of every reply | 80.4 | 85.7 | 91.3 | 93.5 | 36 | 17 | 26 | 27 | 28 |

What it shows:

- **What the user wrote is an eighth of the text and holds almost everything that is asked about the user.** For these
  322 questions it is as good as the whole history up to 2,000 tokens, and 6 to 7 points worse from 4,000 tokens on.
  The sessions that are still missing at 8,000 tokens share no word with the question (55 of 55, counted over all 359
  questions). If the full replies are searched too, 94.4% are found at 8k instead of 87.0%.
- **The rule stores 36% of the text and is 2 to 3 points below storing everything up to 2,000 tokens, 6 to 7 points from
  4,000 on.** The small gap is not significant here, but it is with all 479 questions (2.7 points at 1k, p=0.047; 4.8 at
  2k, p=0.001).
- **Compared with only the user's messages, the rule's other 23% of the text bring nothing clear up to 1,000 tokens and
  5 to 7 points from 2,000 on.**
- **A plain cut is as good as the outline.** The user's messages and the first 75 words of every reply need the same
  space, and with this packing no prompt size shows a difference (all p > 0.3, also on the practice questions with p > 0.15). Cutting
  every message after 83 words is not measurably worse either, but it cuts into the evidence: if only messages in
  full count, it finds 66.6% at 1k, the rule 73.3%.
- **All small stores lose the AI's words.** The rule keeps the answer for 16 of 37 such questions. The first 150 words of
  every reply (56% of the text) keep 32, the first 300 words (86%) keep 36.

With whole exchanges in the prompt, as in the other sections, the order of the stores changes:

| Stored and searched | In the prompt | Text stored | Answer kept | 500 | 1k | 2k | 4k | 8k |
|---|---|---|---|---|---|---|---|---|
| everything | the same | 100.0% | 100.0 | 12.0 | 32.0 | 55.2 | 73.5 | 81.1 |
| everything | replies shortened by the rule | 100.0% | 94.2 | 46.8 | 67.7 | 76.0 | 82.7 | 87.7 |
| everything | only the user's messages | 100.0% | 90.5 | 65.2 | 74.4 | 80.8 | 83.8 | 85.5 |
| **the rule** | the same, without the rare words | 35.7% | 94.2 | 48.7 | 67.4 | 75.8 | 83.0 | 85.5 |
| **only the user's messages** | the same | 12.5% | 90.5 | 65.5 | 73.0 | 77.2 | 78.0 | 78.8 |
| user's messages, first 75 words of every reply | the same | 35.4% | 95.0 | 41.8 | 64.6 | 74.4 | 79.7 | 84.4 |

Here one long reply can fill a small prompt, so at 1,000 tokens the rule finds 67% and the full store 32%. This gain
comes from the short prompt and not from storing less: with everything stored and the same short replies in the prompt it
is 68%, with only the user's messages in the prompt 74%. In this packing the user's messages alone beat the rule at 500
tokens (73 questions against 13) and at 1,000 (38 against 18, p=0.010), and the rule is ahead from 4,000 on. It is also
ahead of the cut after 75 words at 500 (42 against 17, p=0.002) and 4,000 tokens (19 against 7, p=0.029). If the newest
messages fill half of the budget, as in most sections above, most numbers are lower and the rule is ahead of the
user's messages only at 8,000 tokens, without significance (the script prints this too).

Limits:

- This counts whether the evidence is in the prompt. No model answered the questions.
- One English dataset, and 90% of its questions are about what the user said. The total depends on that mix: of the
  practice questions 16% ask for the AI's words. Only 37 test questions do, so small differences there mean little.
- "80% of the answer's words" is a rough check. If only messages in full count, the rule is 2 to 3 points lower.
- BM25 search only, four letters per token, and no correction of the p values for the number of comparisons.
- threadrecall gives a long reply that is itself the best match up to half of the prompt and cuts it. Here a message goes
  in as a whole or not at all. It also puts the replies first if a question asks for the AI's words, which these tables
  leave out.
- The rule was simplified after its first results on these 359 questions were known. In the two
  packings shown here that changed the result of at most 4 of them at any prompt size. Both projects have the same author.

The rule is imported from threadrecall and not copied, so that the real code is measured. These numbers belong to its
commit `21300f7`. Its way to join a short answer with a question was repaired after that. The simple stores hold 75 and
83 words because that gives them the rule's size on the practice questions. Results per question: [`what_to_store.jsonl`](what_to_store.jsonl).

```sh
python scripts/what_to_store.py --out results/what_to_store.jsonl      # prints all tables, also the strict count
pip install PATH_TO_THREADRECALL
python scripts/what_to_store.py --part all --out rows.jsonl longmemeval_s_cleaned.json      # measures again, about 15 minutes
```
