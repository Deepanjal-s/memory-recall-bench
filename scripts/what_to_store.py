"""How much of a chat has to be stored? Measures storing rules on LongMemEval_s, for results/README.md.

    pip install PATH_OR_URL_OF_THREADRECALL     # the rule under test, a version with threadrecall/sift.py
    python scripts/what_to_store.py --out rows.jsonl longmemeval_s_cleaned.json

The tables show the questions that were not used to choose any setting (--part test). Each finished question is
written to --out at once: start the script again to go on, or without data files to print the tables only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from memory_recall_bench import RecentPlusBM25, load_longmemeval
from memory_recall_bench.runner import replay
from memory_recall_bench.stores import apply_store, first_words, shorten_replies_in_prompt, threadrecall_rule
from memory_recall_bench.tune import sign_test

PRACTICE = Path(__file__).parents[1] / "results" / "what_to_store_practice.json"
BUDGETS = (500, 1000, 2000, 4000, 8000)
# Words of every message, and of every reply next to the user's full messages, that make these two stores hold about
# as much text as the rule. Chosen on the practice questions for the version of the rule named in results/README.md.
EVERY, REPLY = 81, 72
STORES = {
    "all": first_words(None, None),
    "all, prompt: replies by the rule": shorten_replies_in_prompt(threadrecall_rule),
    "all, prompt: user only": shorten_replies_in_prompt(first_words(None, 0)),
    "rule": threadrecall_rule,
    "user only": first_words(None, 0),
    "user + 25 words of replies": first_words(None, 25),
    f"user + {REPLY} words of replies": first_words(None, REPLY),
    "user + 150 words of replies": first_words(None, 150),
    "user + 300 words of replies": first_words(None, 300),
    f"{EVERY} words of everything": first_words(EVERY, EVERY),
}


def measure(conv, recent_share=0.0):
    """One question: for every store the letters it holds, and whether all evidence is found at each budget.
    The two flags are for the usual count and for the strict one (only messages that are not shortened).
    "no limit" is a budget for all that the store can put into a prompt."""
    row = {"id": conv.id, "kind": conv.kind, "letters": sum(len(m.content) for m in conv.messages)}
    for name, store in STORES.items():
        texts = list(store(conv.messages))
        held, strict = (apply_store(conv, lambda _: texts, only_full) for only_full in (False, True))
        out = row[name] = {
            "stored": sum(min(len(m.content), len(kept)) for m, (kept, _) in zip(conv.messages, texts)),
            "no limit": [all(held.evidence_groups), all(strict.evidence_groups)]}
        for budget in BUDGETS:
            _, ids, _, _, found = replay(RecentPlusBM25(recent_share), held, budget)
            out[str(budget)] = [found, all(group.intersection(ids) for group in strict.evidence_groups)]
    return row


def read_rows(path):
    """The finished questions. Text after the last line end is a row that a stopped run left half written."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    return {row["id"]: row for row in map(json.loads, text[:text.rfind("\n") + 1].splitlines())}


def compare(ours, theirs):
    """Ours minus theirs in points with a 95% interval, the questions won and lost, exact two-sided sign test."""
    won, lost, n = sum(a > b for a, b in zip(ours, theirs)), sum(a < b for a, b in zip(ours, theirs)), len(ours)
    around = 1.96 * math.sqrt(won + lost - (won - lost) ** 2 / n)
    return f"{100 * (won - lost) / n:+.1f} ± {100 * around / n:.1f} ({won} / {lost}, p={sign_test(won, lost):.2g})"


def tables(rows):
    sizes = ["no limit", *map(str, BUDGETS)]
    head = f"{' | '.join(sizes)} |\n|---|{'---|' * len(sizes)}"
    groups = {"all": rows, "about the user": [r for r in rows if r["kind"] != "single-session-assistant"],
              "about the assistant's words": [r for r in rows if r["kind"] == "single-session-assistant"]}
    for title, part in groups.items():
        if not part:
            continue
        print(f"\n### {title}: {len(part)} questions\n\nAll evidence found, in % (in brackets: only messages that are "
              f"not shortened count)\n\n| store | text stored | {head}---|")
        found = {name: [[[r[name][size][flag] for r in part] for flag in (0, 1)] for size in sizes] for name in STORES}
        for name in STORES:
            share = sum(r[name]["stored"] for r in part) / sum(r["letters"] for r in part)
            cells = (f"{100 * sum(a) / len(part):.1f} ({100 * sum(b) / len(part):.1f})" for a, b in found[name])
            print(f"| {name} | {share:.1%} | {' | '.join(cells)} |")
        for base in ("rule", "user only"):
            print(f"\n\"{base}\" minus the other store, in points (won / lost, sign test)\n\n| other store | {head}")
            for name in STORES:
                if name != base:
                    print(f"| {name} | {' | '.join(compare(a, b) for (a, _), (b, _) in zip(found[base], found[name]))} |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", nargs="*", help="LongMemEval_s, in one file or cut into several to save memory")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--part", choices=("test", "practice", "all"), default="test", help="questions in the tables")
    p.add_argument("--recent-share", type=float, default=0.0, help="share of the budget for the newest messages")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()

    practice, rows = set(json.loads(PRACTICE.read_text(encoding="utf-8"))), read_rows(args.out)
    wanted = {"test": lambda i: i not in practice, "practice": lambda i: i in practice, "all": lambda i: True}[args.part]
    if args.data:
        with Pool(args.workers) as pool, args.out.open("a", encoding="utf-8", newline="\n") as out:
            os.truncate(args.out, args.out.read_bytes().rfind(b"\n") + 1)
            for path in args.data:
                todo = [conv for conv in load_longmemeval(path) if conv.id not in rows and wanted(conv.id)]
                for row in pool.imap_unordered(partial(measure, recent_share=args.recent_share), todo):
                    rows[row["id"]] = row
                    print(json.dumps(row), file=out, flush=True)
    tables([row for i, row in sorted(rows.items()) if wanted(i)])


if __name__ == "__main__":
    main()
