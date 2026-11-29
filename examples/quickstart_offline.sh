#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$repo_root/src"

python -m memory_recall_bench.cli export --limit 5 --out conversations.jsonl
python "$repo_root/scripts/bm25_rankings.py" conversations.jsonl rankings.json
python -m memory_recall_bench.cli check --rankings rankings.json --limit 5 --budget 4k --min-recall 0.8
python -m memory_recall_bench.cli report --rankings rankings.json --limit 5 --focus 4k --name BM25 --out retrieval-report.html
