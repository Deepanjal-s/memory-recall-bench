import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from memory_recall_bench import synthetic
from memory_recall_bench.cli import main
from memory_recall_bench.tune import sign_test


def test_contexts_sweep_and_uncapped_packing(tmp_path, capsys, monkeypatch):
    conv, = synthetic(n=1)
    conv.question += " detail"
    monkeypatch.setattr("memory_recall_bench.tune.load_conversations", lambda args: [conv])
    output = tmp_path / "contexts.jsonl"
    assert main(["tune", "contexts", "--limit", "1", "--recent-share", "0",
                 "--max-hits", "1,all", "--budgets", "2k,8k", "--out", str(output)]) == 0
    rows = {row["arm"]: row for row in map(json.loads, output.read_text().splitlines())}
    assert set(rows) == {"recent+bm25:2000:1", "recent+bm25:2000:all",
                         "recent+bm25:8000:1", "recent+bm25:8000:all"}
    capped, uncapped = rows["recent+bm25:8000:1"], rows["recent+bm25:8000:all"]
    assert capped["max_hits"] == 1
    assert uncapped["max_hits"] == "all"
    assert 0 < len(capped["ids"]) <= 2 < len(uncapped["ids"])
    messages = {message.id: message for message in conv.messages}
    assert uncapped["context"] == "\n".join(
        f"{messages[mid].role}: {messages[mid].content}" for mid in uncapped["ids"]
    )
    assert uncapped["recalled"] == uncapped["recalled_all"] == bool(conv.evidence_ids.intersection(uncapped["ids"]))
    assert uncapped["qid"] == conv.id and uncapped["question"] == conv.question
    assert "all-evidence recall" in capsys.readouterr().out


def test_contexts_default_sweep(tmp_path):
    output = tmp_path / "contexts.jsonl"
    assert main(["tune", "contexts", "--limit", "1", "--out", str(output)]) == 0
    rows = list(map(json.loads, output.read_text().splitlines()))
    assert [(row["budget"], row["max_hits"]) for row in rows] == [
        (8000, cap) for cap in (3, 5, 10, 20, "all")
    ]


@pytest.mark.parametrize("adapters", ["fifo", "recent+bm25,fifo"])
def test_contexts_reject_finite_caps_for_unsupported_adapters(tmp_path, capsys, adapters):
    output = tmp_path / "contexts.jsonl"
    args = ["tune", "contexts", "--adapters", adapters, "--limit", "1", "--out", str(output)]
    with pytest.raises(SystemExit) as exc:
        main([*args, "--max-hits", "3,all"])
    assert exc.value.code == 2
    assert "fifo does not support finite --max-hits" in capsys.readouterr().err
    assert not output.exists()
    assert main([*args, "--max-hits", "all"]) == 0


def test_score_rejects_legacy_label_for_unsupported_cap(tmp_path, capsys):
    contexts, answers = tmp_path / "contexts.jsonl", tmp_path / "answers.jsonl"
    key = dict(qid="q", arm="fifo:8000:3")
    contexts.write_text(json.dumps(dict(key, budget=8000, max_hits=3, recalled=True,
                                        recalled_all=True)) + "\n")
    answers.write_text(json.dumps(dict(key, correct=True)) + "\n")
    with pytest.raises(SystemExit) as exc:
        main(["tune", "score", "--contexts", str(contexts), "--answers", str(answers)])
    assert exc.value.code == 2
    assert "fifo does not support finite --max-hits" in capsys.readouterr().err


def test_contexts_export_judge_references(tmp_path, monkeypatch):
    convs = synthetic(n=2)
    for conv in convs:
        conv.answer = f"Judge-only reference for {conv.id}"
    monkeypatch.setattr("memory_recall_bench.tune.load_conversations", lambda args: convs)
    output = tmp_path / "contexts.jsonl"
    refs = tmp_path / "contexts.jsonl.refs.jsonl"

    assert main(["tune", "contexts", "--max-hits", "1,all", "--out", str(output)]) == 0
    assert list(map(json.loads, refs.read_text(encoding="utf-8").splitlines())) == [
        dict(qid=conv.id, question=conv.question, answer=conv.answer, kind=conv.kind)
        for conv in convs
    ]
    reader_text = output.read_text(encoding="utf-8")
    reader_rows = list(map(json.loads, reader_text.splitlines()))
    assert len(reader_rows) == 4
    assert {row["qid"] for row in reader_rows} == {conv.id for conv in convs}
    assert all("answer" not in row for row in reader_rows)
    assert all(conv.answer not in reader_text for conv in convs)


@pytest.fixture
def judgments(tmp_path):
    contexts, answers = tmp_path / "contexts.jsonl", tmp_path / "answers.jsonl"
    with contexts.open("w", encoding="utf-8") as context_file, answers.open("w", encoding="utf-8") as answer_file:
        for arm, cap, correct_count in [("small", 3, 8), ("medium", 5, 9), ("full", "all", 3)]:
            for i in range(10):
                key = {"qid": str(i), "arm": arm}
                context_file.write(json.dumps(dict(key, max_hits=cap, budget=8000,
                                                   ids=["m1"] * (i % 2 + 1),
                                                   recalled=i < 8, recalled_all=6 <= i < 8)) + "\n")
                answer_file.write(json.dumps(dict(key, correct=i < correct_count)) + "\n")
    return ["tune", "score", "--contexts", str(contexts), "--answers", str(answers)]


def test_score_math_and_recommendation(judgments, capsys):
    assert main([*judgments, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["baseline"] == "full"
    assert result["recommendation"] == "medium"
    small, medium, full = result["arms"]
    assert small["accuracy"] == 0.8
    assert small["mean_messages"] == 1.5
    assert small["recall"] == 0.8
    assert small["recall_all"] == 0.2
    assert small["accuracy_if_all_evidence"] == 1.0
    assert (medium["fixed"], medium["broken"], medium["p_value"]) == (6, 0, 0.03125)
    assert full["accuracy_if_all_evidence"] == 0.0
    assert result["note"] is None

    assert main([*judgments, "--tolerance", "10", "--baseline", "small", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["recommendation"] == "small"
    assert result["arms"][2]["broken"] == 5
    assert "No arm differed significantly" in result["note"]


@pytest.mark.parametrize("arms", [("<script>",), ("small", "<script>", "full")])
def test_score_html(tmp_path, arms):
    contexts = tmp_path / "contexts & ids.jsonl"
    answers = tmp_path / "answers.jsonl"
    output = tmp_path / "tuning.html"
    contexts.write_text("\n".join(
        json.dumps(dict(qid="q", arm=arm, max_hits=i, budget=8000, ids=[str(j) for j in range(i)],
                        recalled=True, recalled_all=True))
        for i, arm in enumerate(arms, 1)
    ), encoding="utf-8")
    answers.write_text("\n".join(json.dumps(dict(qid="q", arm=arm, correct=True)) for arm in arms),
                       encoding="utf-8")

    assert main(["tune", "score", "--contexts", str(contexts), "--answers", str(answers),
                 "--html", str(output)]) == 0
    page = output.read_text(encoding="utf-8")
    assert "<script>" not in page
    assert "contexts &amp; ids.jsonl" in page
    assert "Fixed" in page and "Broken" in page and "p-value" in page
    assert "Recommended:" in page and "This does not establish equivalence." in page
    for arm in arms:
        label = "&lt;script&gt;" if arm == "<script>" else arm
        assert f'<th scope="row">{label}</th>' in page
    svg = ElementTree.fromstring("<svg" + page.split("<svg", 1)[1].split("</svg>", 1)[0] + "</svg>")
    for series in ("accuracy", "recall-all"):
        points = svg.findall(f"circle[@class='{series}']")
        assert len(points) == len(arms)
        assert [point.findtext("title").split(" — ")[0] for point in points] == list(arms)


@pytest.mark.parametrize("fixed,broken,expected", [(0, 0, 1.0), (2, 2, 1.0), (1, 5, 0.21875)])
def test_exact_sign_test(fixed, broken, expected):
    assert sign_test(fixed, broken) == sign_test(broken, fixed) == expected


def test_missing_answer_errors(judgments, capsys):
    answers = Path(judgments[-1])
    lines = answers.read_text().splitlines()
    answers.write_text("\n".join(lines[1:]))
    with pytest.raises(SystemExit) as exc:
        main(judgments)
    assert exc.value.code == 2
    assert "missing answers" in capsys.readouterr().err


def test_failed_export_keeps_old_contexts(tmp_path):
    output = tmp_path / "contexts.jsonl"
    output.write_text("old\n", encoding="utf-8")
    (tmp_path / "contexts.jsonl.refs.jsonl").mkdir()  # references cannot be written
    with pytest.raises(SystemExit):  # the CLI reports the OSError and exits 2
        main(["tune", "contexts", "--max-hits", "all", "--out", str(output)])
    assert output.read_text(encoding="utf-8") == "old\n"
