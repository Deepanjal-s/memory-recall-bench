# Changelog

## Unreleased

### Added
- `memory_recall_bench.stores`: measure what a chat memory has to store. `apply_store` returns a conversation as a memory with a given store holds it, for example only the user's messages, the first words of every message or threadrecall's storing rule (optional import). `UserFirst` fills the prompt with the user's messages before the replies. `scripts/what_to_store.py` compares ten stores on LongMemEval_s ([results](results/README.md#what-does-a-chat-memory-have-to-store-all-479-2026-12-24)).

### Fixed
- `run()` no longer fails for a conversation without evidence messages.
- `mrb report`: a miss whose evidence is the archive reply partner of a ranked hit already in the recent window is labelled **partner of a recent hit**, not "never retrieved". Labels only; recall unchanged.

## 0.8.1

### Added
- Offline quickstart (`examples/quickstart_offline.sh` / `.ps1`): synthetic export, BM25 ranking, `mrb check`, `mrb report`, no downloads. (`3b5b0d5`)
- `mrb tune contexts` writes judge references (`qid`, `question`, `answer`, `kind`) to `<out>.refs.jsonl`; reader contexts never contain the reference answer. (`2595377`)

### Changed
- Reply pairing only pairs user and assistant turns; system and tool messages can still be retrieved on their own. A pair can still cross a session boundary (4 of 236,184 LongMemEval_s messages; BM25 recall unchanged). (`c8b4275`)
- The retrieval audit replays the packer's decisions and adds a **skipped by packing** cause; "ranked too low" counts from earlier versions can differ on rerun. Recall is unaffected. (`dacc35b`)
- `mrb report` and the LongMemEval loader reject limits below 1; `mrb tune` rejects finite `--max-hits` for adapters that ignore it. (`dacc35b`)

### Fixed
- `flush` returns the newest messages that fit when its queue exceeds the benchmark budget, instead of aborting a strict run. (`dacc35b`)
- A failed `mrb tune contexts` export no longer leaves new contexts next to stale judge references.

## 0.8.0

- Added `mrb tune score --html`, a self-contained tuning report. (`19b8d3b`)
- **Behaviour change:** `mrb check` now fails when the `--baseline` file is missing (unless `--write-baseline` is also given) or was made with different questions or packing settings. Older baselines load with a warning. (`50eb697`)
- Rankings that are not lists of strings, or contain no known message id, are rejected; duplicate context ids are dropped; `--limit` must be positive. (`50eb697`)
- Budget labels such as 999 tokens no longer show as `0k`; the GitHub Action runs the check even if the HTML report or its upload fails. (`6f13534`)
- Added distractor and reader-size results. (`5d0e2ce`, `3d94598`)
- Corrected the judge audit: the 50 answers were re-graded by an AI assistant, not by hand by the author. (`472ea4e`)

## 0.7.0

- Added `--recent-share` to `mrb run` (also bare `mrb`), `mrb check`, and `mrb report` to control how much of the context budget configurable adapters reserve for recent messages. The report suggests trying it when evidence ranks too low. (`82a46da`, `7c318c8`)
- Added `--max-hits` to `mrb run`, `mrb check`, and `mrb report` to cap ranked hits. Reply partners and recent-window messages use no hit slots. (`8877ba8`)
- Added `mrb tune contexts` to export contexts at different hit caps for an external reader. The command defaults to a recent share of zero. (`5a78258`)
- Added `mrb tune score` to compare externally judged answers with paired sign tests and recommend the smallest hit cap within a configurable accuracy tolerance of the best result. (`5a78258`)
- Fixed reply pairing to require an opposite-role neighbour. (`8c7fac3`)
- Expanded the ai-chat-memory case study with an on-device re-ranker, before-and-after audits, and experiments on candidate depth, rank fusion, model choice, user-turn priors, and remaining misses. (`c344a49`, `75bc84c`, `b657c30`, `7abb505`, `aa73c2f`, `e0e10aa`, `a099c9a`)
- Added packing results on how often evidence falls in the recent window and how disabling that window affects recall and answer accuracy. (`25895ce`, `5b3a817`, `0253d6e`)
- Added precision-limited packing results, a post-hoc breakdown by evidence retention, an offline comparison of hit caps by question type, and a public notebook that recomputes the tables. (`5410857`, `14ddd51`, `4f36f3a`, `725a476`)

## 0.6.0

- Added `mrb report` for HTML retrieval audits with per-miss diagnoses and optional upload as a GitHub Action artifact. (`7c478ac`, `29ec11b`)

## 0.5.0

- Added `mrb check`, `mrb export`, and a GitHub Action for retrieval regression checks. (`e7841c7`)
- Added second-stage `Rerank` and protected-prefix `QueryExpansion`. (`a6ac4c7`, `374cca5`)

## 0.4.0

- Added a mem0 adapter for search over verbatim messages and documented installation from GitHub. (`33d8de6`, `4293941`)
