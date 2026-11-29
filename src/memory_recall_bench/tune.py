"""Export contexts and score an external reader's paired answers."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from .adapters import BUILTIN
from .cli import _budgets, adapter_factories, add_run_options, load_conversations, max_hits_arg, supports_max_hits
from .report import tune_to_html
from .runner import replay


def _caps(text):
    return list(dict.fromkeys(None if cap.strip().lower() == "all" else max_hits_arg(cap)
                              for cap in text.split(",")))


def _validate_cap(adapter, cap):
    if cap not in (None, "all") and adapter in BUILTIN and not supports_max_hits(BUILTIN[adapter]):
        raise ValueError(f"{adapter} does not support finite --max-hits; use --max-hits all")


def _export(args, parser):
    if args.recent_share is None:  # the precision result was measured with no recent window (results/README.md)
        args.recent_share = 0.0
    budgets = list(dict.fromkeys(_budgets(args.budgets)))
    if any(budget <= 0 for budget in budgets):
        raise ValueError("budgets must be positive")
    names = args.adapters.split(",")
    for name in names:
        for cap in args.max_hits:
            _validate_cap(name, cap)
    arms = []
    for cap in args.max_hits:
        factories, _ = adapter_factories(parser, args.adapters, args.recent_share, cap, sweeping=True)
        for name, make in zip(names, factories):
            for budget in budgets:
                label = f"{name}:{budget}:{cap if cap is not None else 'all'}"
                arms.append((label, make, budget, cap))
    convs = load_conversations(args)
    if not convs or len({conv.id for conv in convs}) != len(convs):
        raise ValueError("dataset must contain at least one question and have unique question IDs")
    by_id = {conv.id: {message.id: message for message in conv.messages} for conv in convs}

    print(f"{'arm':<36} {'mean messages':>13} {'mean tokens':>12} {'all-evidence recall':>20}")
    out_tmp, refs_path = f"{args.out}.tmp", f"{args.out}.refs.jsonl"
    with open(out_tmp, "w", encoding="utf-8") as out:
        seen = set()
        for arm, make, budget, cap in arms:
            if arm in seen:
                continue
            seen.add(arm)
            messages = tokens = all_evidence = 0
            for conv in convs:
                _, ids, used, recalled, recalled_all = replay(make, conv, budget)
                context = "\n".join(f"{by_id[conv.id][mid].role}: {by_id[conv.id][mid].content}"
                                    for mid in ids)
                record = dict(qid=conv.id, kind=conv.kind, arm=arm, budget=budget,
                              max_hits=cap if cap is not None else "all", ids=ids,
                              context=context, question=conv.question, recalled=recalled,
                              recalled_all=recalled_all)
                out.write(json.dumps(record) + "\n")
                messages += len(ids)
                tokens += used
                all_evidence += recalled_all
            n = len(convs)
            print(f"{arm:<36} {messages / n:13.1f} {tokens / n:12.1f} {all_evidence / n:20.1%}")
    # both files are written to temp names first and swapped in only after both succeed, so a
    # failed export never leaves new contexts next to stale judge references
    with open(f"{refs_path}.tmp", "w", encoding="utf-8") as refs:
        for conv in convs:
            record = dict(qid=conv.id, question=conv.question, answer=conv.answer, kind=conv.kind)
            refs.write(json.dumps(record) + "\n")
    os.replace(f"{refs_path}.tmp", refs_path)
    os.replace(out_tmp, args.out)
    return 0


def sign_test(fixed: int, broken: int) -> float:
    """Exact two-sided binomial test over discordant pairs."""
    n = fixed + broken
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(fixed, broken) + 1)) / (1 << n))


def _read_records(path, flags):
    records = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = (row["qid"], row["arm"])
                if not all(isinstance(value, str) and value for value in key):
                    raise ValueError("qid and arm must be nonempty strings")
                if not all(type(row[flag]) is bool for flag in flags):
                    raise ValueError(f"{', '.join(flags)} must be boolean")
                if key in records:
                    raise ValueError(f"duplicate qid/arm pair {key!r}")
                records[key] = row
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return records


def _cap_order(arm):
    cap = arm["max_hits"]
    return (math.inf if cap == "all" else cap, arm["budget"])


def score(contexts_path, answers_path, baseline=None, tolerance=1.0):
    if not 0 <= tolerance <= 100:
        raise ValueError("tolerance must be between 0 and 100 percentage points")
    contexts = _read_records(contexts_path, ("recalled", "recalled_all"))
    answers = _read_records(answers_path, ("correct",))
    if not contexts:
        raise ValueError("contexts file contains no records")
    missing = contexts.keys() - answers.keys()
    if missing:
        raise ValueError(f"missing answers for {len(missing)} qid/arm pairs, including {min(missing)!r}")
    extra = answers.keys() - contexts.keys()
    if extra:
        raise ValueError(f"unexpected answer for qid/arm pair {min(extra)!r}")

    groups = {}
    for (qid, arm), row in contexts.items():
        groups.setdefault(arm, {})[qid] = row
    arms = []
    common = next(iter(groups.values())).keys()
    for arm, rows in groups.items():
        if rows.keys() != common:
            raise ValueError(f"arm {arm!r} must contain the same questions as the other arms")
        cap = next(iter(rows.values())).get("max_hits")
        budget = next(iter(rows.values())).get("budget")
        if cap != "all" and (type(cap) is not int or cap <= 0):
            raise ValueError(f"arm {arm!r} must have a positive max_hits or 'all'")
        if type(budget) is not int or budget <= 0:
            raise ValueError(f"arm {arm!r} must have a positive budget")
        if any(row.get("max_hits") != cap or row.get("budget") != budget for row in rows.values()):
            raise ValueError(f"arm {arm!r} has inconsistent max_hits or budget")
        adapter, sep, suffix = arm.partition(":")
        if sep and suffix == f"{budget}:{cap}":
            _validate_cap(adapter, cap)
        complete = [qid for qid, row in rows.items() if row["recalled_all"]]
        correct = sum(answers[qid, arm]["correct"] for qid in rows)
        ids = [row.get("ids") for row in rows.values()]
        mean_messages = (sum(map(len, ids)) / len(rows)
                         if all(isinstance(value, list) for value in ids) else None)
        arms.append(dict(arm=arm, max_hits=cap, budget=budget, n=len(rows), correct=correct,
                         mean_messages=mean_messages,
                         accuracy=correct / len(rows),
                         recall=sum(row["recalled"] for row in rows.values()) / len(rows),
                         recall_all=len(complete) / len(rows),
                         accuracy_if_all_evidence=(sum(answers[qid, arm]["correct"] for qid in complete)
                                                   / len(complete) if complete else None)))

    if baseline is None:
        baseline = max(arms, key=_cap_order)["arm"]
    if baseline not in groups:
        raise ValueError(f"unknown baseline arm {baseline!r}")
    for row in arms:
        arm = row["arm"]
        fixed = broken = 0
        for qid in common:
            before, after = answers[qid, baseline]["correct"], answers[qid, arm]["correct"]
            fixed += after and not before
            broken += before and not after
        row.update(fixed=fixed, broken=broken, p_value=sign_test(fixed, broken))

    best = max(row["correct"] for row in arms)
    eligible = [row for row in arms if 100 * (best - row["correct"]) / row["n"] <= tolerance]
    recommended = min(eligible, key=lambda row: (*_cap_order(row), -row["correct"]))
    note = None
    if all(row["p_value"] >= 0.05 for row in arms):
        note = "No arm differed significantly from the baseline at p < 0.05. This does not establish equivalence."
    return dict(baseline=baseline, tolerance=tolerance, arms=arms, recommendation=recommended["arm"], note=note)


def _print_score(result):
    print(f"Baseline: {result['baseline']} (exact two-sided sign tests, unadjusted)")
    print(f"{'arm':<36} {'mean messages':>13} {'accuracy':>9} {'recall':>8} {'all recall':>11} {'acc. if all':>12}"
          f" {'fixed':>6} {'broken':>7} {'p-value':>9}")
    for row in result["arms"]:
        conditional = row["accuracy_if_all_evidence"]
        conditional = "n/a" if conditional is None else f"{conditional:.1%}"
        mean = row["mean_messages"]
        messages = "n/a" if mean is None else f"{mean:.1f}"
        print(f"{row['arm']:<36} {messages:>13} {row['accuracy']:9.1%} {row['recall']:8.1%} {row['recall_all']:11.1%}"
              f" {conditional:>12} {row['fixed']:6d} {row['broken']:7d} {row['p_value']:9.3g}")
    print(f"Recommended: {result['recommendation']} (within {result['tolerance']:g} points of best accuracy)")
    if result["note"]:
        print(result["note"])


def tune_main(argv):
    parser = argparse.ArgumentParser(prog="mrb tune", description="Tune context caps for your reader.")
    commands = parser.add_subparsers(dest="command", required=True)
    contexts = commands.add_parser("contexts", help="Export contexts for your reader as JSONL.")
    add_run_options(contexts, budgets="8000", adapters="recent+bm25")
    contexts.add_argument("--max-hits", type=_caps, default="3,5,10,20,all",
                          help="Comma-separated ranked hit caps, including all (default: 3,5,10,20,all).")
    contexts.add_argument("--out", required=True,
                          help="Output contexts JSONL path. Judge references go to <out>.refs.jsonl.")
    scoring = commands.add_parser("score", help="Score external judgments against the exported arms.")
    scoring.add_argument("--contexts", required=True, help="Contexts JSONL from tune contexts.")
    scoring.add_argument("--answers", required=True, help="Judged answers JSONL with qid, arm and correct.")
    scoring.add_argument("--baseline", help="Arm to compare against (default: largest cap, then largest budget).")
    scoring.add_argument("--tolerance", type=float, default=1.0, help="Accuracy tolerance in percentage points.")
    scoring.add_argument("--json", action="store_true", help="Print results as JSON.")
    scoring.add_argument("--html", metavar="PATH", help="Write a self-contained HTML report.")
    args = parser.parse_args(argv)
    try:
        if args.command == "contexts":
            return _export(args, contexts)
        result = score(args.contexts, args.answers, args.baseline, args.tolerance)
        if args.html:
            Path(args.html).write_text(tune_to_html(result, args.contexts, args.answers), encoding="utf-8")
    except (OSError, ValueError, OverflowError) as exc:
        (contexts if args.command == "contexts" else scoring).error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_score(result)
    return 0
