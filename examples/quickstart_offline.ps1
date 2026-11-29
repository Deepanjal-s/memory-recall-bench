$repoRoot = Split-Path -Parent $PSScriptRoot
$previousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $repoRoot 'src'

    python -m memory_recall_bench.cli export --limit 5 --out conversations.jsonl
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    python (Join-Path $repoRoot 'scripts/bm25_rankings.py') conversations.jsonl rankings.json
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    python -m memory_recall_bench.cli check --rankings rankings.json --limit 5 --budget 4k --min-recall 0.8
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    python -m memory_recall_bench.cli report --rankings rankings.json --limit 5 --focus 4k --name BM25 --out retrieval-report.html
    exit $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $previousPythonPath
}
