import runpy
from pathlib import Path

from memory_recall_bench.cli import main


def test_offline_quickstart(tmp_path, monkeypatch):
    ranker = Path(__file__).resolve().parents[1] / "scripts" / "bm25_rankings.py"
    monkeypatch.chdir(tmp_path)

    assert main(["export", "--limit", "5", "--out", "conversations.jsonl"]) == 0
    monkeypatch.setattr("sys.argv", [str(ranker), "conversations.jsonl", "rankings.json"])
    runpy.run_path(str(ranker), run_name="__main__")
    assert main(["check", "--rankings", "rankings.json", "--limit", "5",
                 "--budget", "4k", "--min-recall", "0.8"]) == 0
    assert main(["report", "--rankings", "rankings.json", "--limit", "5", "--focus", "4k",
                 "--name", "BM25", "--out", "retrieval-report.html"]) == 0
    assert (tmp_path / "retrieval-report.html").is_file()
