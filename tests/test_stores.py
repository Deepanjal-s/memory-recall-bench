import json
import sys
from pathlib import Path

import pytest

from memory_recall_bench import RecentPlusBM25, run, synthetic
from memory_recall_bench.runner import replay
from memory_recall_bench.stores import (
    UserFirst, apply_store, first_words, shorten_replies_in_prompt, still_there, threadrecall_rule,
)
from memory_recall_bench.types import Conversation, Message, approx_tokens

REPLY = "Here are some ideas for the evening. " + "Bring a warm jacket. " * 20 + "The restaurant is called Zaffran."


def msg(mid, role, text):
    return Message(mid, role, text, approx_tokens(text))


def chat(answer="Zaffran", evidence=("a:1",)):
    messages = [msg("a:0", "user", "Where can I eat in Pune with my sister Priya?"), msg("a:1", "assistant", REPLY),
                msg("b:0", "user", "I sold my old bike to Arun."), msg("b:1", "assistant", "Nice, well done!")]
    groups = tuple(frozenset({i}) for i in evidence)
    return Conversation("c", messages, "Which restaurant did you name?", answer, frozenset(evidence), evidence_groups=groups)


def test_storing_everything_changes_nothing():
    for conv in [chat(), *synthetic(n=3, turns=40)]:
        assert apply_store(conv, first_words(None, None)) == conv


def test_only_the_first_words_are_stored():
    held = apply_store(chat(), first_words(None, 3))
    assert [m.content for m in held.messages] == [
        "Where can I eat in Pune with my sister Priya?", "Here are some", "I sold my old bike to Arun.", "Nice, well done!"]
    assert held.messages[1].tokens == approx_tokens("Here are some")
    assert [m.id for m in apply_store(chat(), first_words(None, 0)).messages] == ["a:0", "b:0"]


def test_a_shortened_message_is_evidence_only_if_the_answer_is_still_in_it():
    long, short = first_words(None, 200), first_words(None, 80)
    assert apply_store(chat(), short).evidence_ids == set()
    assert apply_store(chat("some ideas"), short).evidence_ids == {"a:1"}
    assert apply_store(chat("some ideas"), short, strict=True).evidence_ids == set()
    assert apply_store(chat(), long, strict=True).evidence_ids == {"a:1"}


def test_a_message_with_added_text_is_still_complete():
    conv = chat("Arun", evidence=("b:0",))
    held = apply_store(conv, lambda ms: [("(To whom?) " + m.content,) * 2 for m in ms], strict=True)
    assert held.evidence_ids == {"b:0"} and held.messages[2].tokens == approx_tokens("(To whom?) " + conv.messages[2].content)


def test_still_there_needs_most_of_the_answers_words():
    full = "one two three four five and the rest of it"
    assert still_there(full, "one two three four", "one two three four five six")
    assert not still_there(full, "one two three", "one two three four five six")
    # the message has no word of the answer: nearly all of it must be kept
    assert still_there(full, full[:-2], "42") and not still_there(full, full[:20], "42")


def test_evidence_that_is_not_stored_is_never_recalled():
    lost = apply_store(chat(evidence=("a:1", "b:0")), first_words(None, 0))
    assert lost.evidence_groups == (frozenset(), frozenset({"b:0"}))
    (partly,) = run([lambda: RecentPlusBM25(recent_share=0)], [lost], [1000])
    assert not partly.recalled_all
    (nothing,) = run([lambda: RecentPlusBM25()], [apply_store(chat(), first_words(None, 0))], [1000])
    assert not nothing.recalled and nothing.evidence_age_tokens == lost.total_tokens


def test_replies_can_be_searched_in_full_and_shortened_in_the_prompt():
    conv = chat("sister Priya", evidence=("a:0",))
    held = apply_store(conv, shorten_replies_in_prompt(first_words(None, 0)))
    assert [m.content for m in held.messages] == [m.content for m in conv.messages]
    assert [m.tokens for m in held.messages] == [conv.messages[0].tokens, 0, conv.messages[2].tokens, 0]
    # "restaurant" is only in the reply. It finds the exchange, and only the user's side of it uses the budget.
    _, ids, used, _, found = replay(RecentPlusBM25(recent_share=0), held, conv.messages[0].tokens)
    assert found and {"a:0", "a:1"} <= set(ids) and "b:0" not in ids and used == conv.messages[0].tokens
    assert not replay(RecentPlusBM25(recent_share=0), apply_store(conv, first_words(None, 0)), 1000)[4]


def test_the_users_messages_can_come_before_the_replies():
    messages = [msg("a:0", "user", "tea"), msg("a:1", "assistant", "tea " + "x" * 400),
                msg("b:0", "user", "Where can I buy green tea near the old station?"), msg("b:1", "assistant", "In the shop."),
                msg("c:0", "user", "No match here.")]
    conv = Conversation("c", messages, "tea", "a", frozenset({"b:0"}))
    size = {m.id: m.tokens for m in messages}
    # the best exchange has a long reply, so the other user message comes first, then the replies that still fit
    assert replay(UserFirst, conv, size["a:1"])[1] == ["a:0", "b:0", "b:1"]
    assert replay(UserFirst, conv, 3 * size["a:1"])[1] == ["a:0", "a:1", "b:0", "b:1"]
    assert replay(UserFirst, conv, size["a:0"])[1] == ["a:0"]
    nothing = Conversation("c", messages[-1:], "tea", "a", frozenset({"c:0"}))
    assert replay(UserFirst, nothing, 1000)[1] == []


def test_the_rule_keeps_sessions_apart_and_rare_words_out_of_the_prompt():
    pytest.importorskip("threadrecall.sift")
    conv = chat()
    twice = [*conv.messages, msg("b:2", "user", "I sold my old bike to Arun."), msg("c:0", "user", "I sold my old bike to Arun.")]
    held = {m.id: m for m in apply_store(Conversation("c", twice, "?", "a", frozenset({"a:0"})), threadrecall_rule).messages}
    assert held["a:0"] == conv.messages[0]
    assert "b:2" not in held and "c:0" in held  # said before in the same chat, not in the other one
    assert "zaffran" in held["a:1"].content and held["a:1"].tokens == approx_tokens("Here are some ideas for the evening.")


def test_script_measures_goes_on_and_prints_the_tables(tmp_path, monkeypatch, capsys):
    pytest.importorskip("threadrecall.sift")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import what_to_store

    def question(qid, kind, conv):
        turns = [{"role": m.role, "content": m.content, "has_answer": m.id in conv.evidence_ids} for m in conv.messages]
        return {"question_id": qid, "question_type": kind, "question": conv.question, "answer": conv.answer,
                "haystack_session_ids": ["a", "b"], "haystack_sessions": [turns[:2], turns[2:]]}
    practice = json.loads(what_to_store.PRACTICE.read_text())[0]
    data, out = tmp_path / "data.json", tmp_path / "rows.jsonl"
    data.write_text(json.dumps([question("q1", "single-session-assistant", chat()), question(practice, "x", chat()),
                                question("q2", "single-session-user", chat("Priya", evidence=("a:0",)))]))
    monkeypatch.setattr(sys, "argv", ["what_to_store.py", "--out", str(out), "--workers", "1", str(data)])
    what_to_store.main()
    first = capsys.readouterr().out
    assert "### user first, all: 2 questions" in first and "| user only | " in first
    rows = {r["id"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert set(rows) == {"q1", "q2"}  # the practice question is left out
    assert rows["q1"]["all"]["kept"] == [1, 1] and rows["q1"]["user only"]["kept"] == [0, 0]
    out.write_text(json.dumps(rows["q1"]) + "\n" + json.dumps(rows["q2"])[:50])  # stopped while it wrote
    what_to_store.main()
    assert capsys.readouterr().out == first
    assert {r["id"]: r for r in map(json.loads, out.read_text().splitlines())} == rows
