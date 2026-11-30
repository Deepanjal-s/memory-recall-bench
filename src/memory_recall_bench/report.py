"""A readable retrieval audit report (one self-contained HTML file) from your system's rankings.

    mrb report --data longmemeval_s.json --rankings rankings.json --name "our search" --out report.html

It replays the rankings through the benchmark's budget rules at several budgets, then diagnoses every question
that misses evidence at the focus budget (default 4k), using the ranked hits and their packing decisions:

- **never retrieved**: no ranked hit or its reply partner contains the missing evidence. A recall problem: the
  first stage doesn't find it (hybrid search, embeddings, chunking, query rewriting help).
- **ranked too low**: earlier ranked hits consumed the space needed to fit the evidence.
- **skipped by packing**: the candidate group exceeded the available archive budget or the hit cap was reached.
- **partner of a recent hit**: a ranked hit is already in the recent window, so packing does not bring in
  its archive reply partner.
- **incomplete**: some needed sessions made it in and others didn't (typical for multi-session questions).
"""
from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

from .check import _budget, _load
from .cli import format_budget, max_hits_arg, positive_int_arg, recent_share_arg
from .external import RankedFromFile
from .runner import run

NEVER, LOW, SKIPPED = "never retrieved", "ranked too low", "skipped by packing"
RECENT_PARTNER = "partner of a recent hit"


def diagnose(conv, ranking: list[str], kept: set[str],
             skipped: list[tuple[str, list[str], bool]], *,
             recent_ids: frozenset[str] = frozenset()) -> dict:
    """Prefer actual packing rejections, then look for partners of ranked recent hits."""
    pos = {mid: i for i, mid in reversed(list(enumerate(ranking, start=1)))}
    rejected = {}
    for hit, ids, displaced in skipped:
        for mid in ids:
            rejected.setdefault(mid, (pos[hit], LOW if displaced else SKIPPED))
    # The recent window is a suffix. Only an assistant hit can have its partner across
    # the boundary: its preceding user message is in the archive.
    recent_partners = {
        user.id: pos[reply.id]
        for user, reply in pairwise(conv.messages)
        if user.role == "user" and reply.role == "assistant"
        and user.id not in recent_ids and reply.id in recent_ids and reply.id in pos
    } if recent_ids else {}
    groups = []
    for g in conv.evidence_groups:
        if g & kept:
            groups.append({"status": "kept"})
            continue
        rank, status = min((rejected[m] for m in g if m in rejected), default=(None, NEVER))
        if status == NEVER:
            rank = min((recent_partners[m] for m in g if m in recent_partners), default=None)
            if rank is not None:
                status = RECENT_PARTNER
        groups.append({"status": status, "best_rank": rank, "ids": sorted(g)})
    missing = [g for g in groups if g["status"] != "kept"]
    causes = {g["status"] for g in missing}
    cause = causes.pop() if len(causes) == 1 else "mixed"
    return {"cause": cause, "incomplete": len(missing) < len(groups), "groups": groups,
            "n_groups": len(groups), "n_missing": len(missing)}


def build(convs, rankings_path: str, budgets: list[int], focus: int, name: str = "your system",
          recent_share: float = 0.5, max_hits: int | None = None) -> dict:
    rankings = json.loads(Path(rankings_path).read_text(encoding="utf-8"))
    make = lambda: RankedFromFile(rankings_path, convs, name=name, recent_share=recent_share, max_hits=max_hits)
    results = run([make], convs, budgets)
    curve = {}
    for b in budgets:
        rs = [r for r in results if r.budget == b]
        curve[b] = {"any": sum(r.recalled for r in rs) / len(rs), "all": sum(r.recalled_all for r in rs) / len(rs)}
    kinds = sorted({c.kind for c in convs})
    focus_rs = {r.conversation: r for r in results if r.budget == focus}
    per_kind = {}
    for k in kinds:
        rs = [focus_rs[c.id] for c in convs if c.kind == k]
        per_kind[k] = {"n": len(rs), "all": sum(r.recalled_all for r in rs) / len(rs)}

    # Re-run the focus budget to get the kept ids per conversation (Result doesn't store them).
    misses = []
    for c in convs:
        if focus_rs[c.id].recalled_all:
            continue
        a = make()
        a.reset(focus)
        for m in c.messages:
            a.add(m)
        kept, skipped = a.audit_context(c.question)
        window, _, _ = a._split()
        d = diagnose(c, rankings[c.id], set(kept), skipped,
                     recent_ids=frozenset(m.id for m in window))
        by_id = {m.id: m for m in c.messages}
        first_missing = next(g for g in d["groups"] if g["status"] != "kept")
        sample = by_id[first_missing["ids"][0]].content if first_missing.get("ids") else ""
        misses.append({"id": c.id, "kind": c.kind, "question": c.question, "answer": str(c.answer),
                       "evidence": sample[:300], **d})
    causes = Counter(m["cause"] for m in misses)
    return {"name": name, "n": len(convs), "budgets": budgets, "focus": focus, "curve": curve,
            "per_kind": per_kind, "misses": misses, "causes": dict(causes),
            "incomplete": sum(m["incomplete"] for m in misses), "recent_share": recent_share,
            "fixes": fixes(causes, len(misses), sum(m["incomplete"] for m in misses), recent_share, max_hits),
            **({"max_hits": max_hits} if max_hits is not None else {})}


def fixes(causes: Counter, n_miss: int, n_incomplete: int, recent_share: float = 0.0,
          max_hits: int | None = None) -> list[str]:
    """Ranked suggestions, from the measured split of causes. Wording reflects results in this repo's results/."""
    if not n_miss:
        return ["No misses at this budget. Add harder questions (multi-session, temporal) before optimising."]
    out = []
    share = lambda k: causes.get(k, 0) / n_miss
    items = [
        (share(LOW), f"{share(LOW):.0%} of misses are **ranked too low**: earlier hits used the available space. "
                     "Add a cross-encoder re-ranker over the top 50-100 candidates (in memory-recall-bench's own LongMemEval run it lifted all-evidence "
                     "recall at 4k from 63% to 71%). Prefer this over a bigger budget: more context can lower "
                     "answer accuracy."),
        (share(SKIPPED), f"{share(SKIPPED):.0%} of misses were **skipped by packing**. "
                         "Check whether the message and its reply fit in the archive budget."
                         + (" Check how often the hit cap is reached." if max_hits is not None else "")),
        (share(RECENT_PARTNER), f"{share(RECENT_PARTNER):.0%} of misses are **{RECENT_PARTNER}**. "
                                "Packing only starts exchanges from ranked archive messages. Rank the archive "
                                "message itself so packing can consider it."),
        (share(NEVER), f"{share(NEVER):.0%} of misses are **never retrieved**: the first stage never finds the "
                       "evidence. Add the missing signal: BM25 if you only use embeddings, embeddings if you only "
                       "use keywords (fused with RRF), and check chunk size against your embedding model's limit."),
        (n_incomplete / n_miss, f"{n_incomplete / n_miss:.0%} of misses are **incomplete** (some needed sessions "
                                "in, others out). Typical of questions that combine facts across conversations; a "
                                "re-ranker helps most here, query expansion a little."),
    ]
    for fraction, text in sorted(items, key=lambda x: -x[0]):
        if fraction:
            out.append(text)
    if recent_share > 0 and (share(LOW) > 0 or share(SKIPPED) > 0 or causes.get("mixed")):
        out.append(f"{recent_share:.0%} of the budget goes to the most recent messages, so ranked evidence competes "
                   "for the rest. If your app sends the live conversation separately, rerun with --recent-share 0: "
                   "on LongMemEval that lifted all-evidence recall at 4k from 72.9% to 83.1% with the same "
                   "ranking, but answer accuracy showed no significant difference (64.3% vs 63.3%, p=0.64), so check answers too.")
    if causes.get("mixed"):
        out.append(f"{causes['mixed']} misses have different causes across missing sessions.")
    return out


def _html_page(title: str, body: str) -> str:
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>
:root{{--fg:#16181d;--mut:#5b6270;--line:#e3e6ea;--acc:#3b6fd8;--bg:#fff}}
@media (prefers-color-scheme:dark){{:root{{--fg:#e8eaee;--mut:#a0a7b4;--line:#2c313a;--acc:#7fa3e8;--bg:#14161a}}}}
body{{font:15px/1.5 system-ui,sans-serif;color:var(--fg);background:var(--bg);max-width:880px;margin:0 auto;padding:24px 16px}}
h1{{font-size:24px;margin:0}} h2{{font-size:17px;margin:28px 0 8px}} .mut{{color:var(--mut)}}
table{{border-collapse:collapse;width:100%}} td,th{{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line)}}
.bar{{display:inline-block;width:120px;height:8px;background:var(--line);border-radius:4px;vertical-align:middle;margin-left:6px}}
.bar span{{display:block;height:100%;background:var(--acc);border-radius:4px}}
details{{border:1px solid var(--line);border-radius:8px;padding:8px 12px;margin:6px 0}} summary{{cursor:pointer}}
.kpi{{font-size:32px;font-weight:700;color:var(--acc)}}
.chart{{display:block;width:100%;height:auto;color:var(--mut)}}
.chart text{{fill:currentColor;font-size:13px}}
.chart line{{stroke:var(--line)}}
.accuracy{{fill:var(--acc)}} .recall-all{{fill:var(--fg)}}
.table-scroll{{overflow-x:auto}}
</style></head><body>{body}</body></html>"""



def to_html(rep: dict, max_examples: int = 25) -> str:
    e = html.escape
    pct = lambda x: f"{100 * x:.1f}%"
    bar = lambda x: f'<span class="bar"><span style="width:{100 * x:.1f}%"></span></span>'
    curve = "".join(f"<tr><td>{format_budget(b)}</td><td>{pct(v['any'])}</td>"
                    f"<td>{pct(v['all'])} {bar(v['all'])}</td></tr>" for b, v in rep["curve"].items())
    kinds = "".join(f"<tr><td>{e(k)}</td><td>{v['n']}</td><td>{pct(v['all'])} {bar(v['all'])}</td></tr>"
                    for k, v in sorted(rep["per_kind"].items(), key=lambda kv: kv[1]["all"]))
    n_miss = len(rep["misses"])
    causes = "".join(f"<tr><td>{e(c)}</td><td>{k}</td><td>{pct(k / n_miss)}</td></tr>"
                     for c, k in sorted(rep["causes"].items(), key=lambda x: -x[1])) if n_miss else ""
    fixes = "".join(f"<li>{e(f).replace('**', '')}</li>" for f in rep["fixes"])
    ex = []
    for m in sorted(rep["misses"], key=lambda m: (m["cause"] != LOW, m["kind"]))[:max_examples]:
        ranks = ", ".join(f"{g['status']} (hit rank {g['best_rank']})" if g.get("best_rank") else g["status"]
                          for g in m["groups"] if g["status"] != "kept")
        ex.append(f"<details><summary><b>{e(m['cause'])}</b> · {e(m['kind'])} · {e(m['question'])}</summary>"
                  f"<p><b>Expected answer:</b> {e(m['answer'])}</p>"
                  f"<p><b>Missing sessions:</b> {m['n_missing']} of {m['n_groups']} ({e(ranks)})</p>"
                  f"<p><b>Evidence that should have been in context:</b> “{e(m['evidence'])}…”</p></details>")
    f = rep["focus"]
    focus_label = format_budget(f)
    packing = (f" · max_hits={rep['max_hits']} · recent_share={rep['recent_share']:g}"
               if "max_hits" in rep else "")
    body = f"""<h1>Retrieval audit: {e(rep['name'])}</h1>
<p class="mut">{rep['n']} questions · generated by memory-recall-bench (mrb report) · focus budget {focus_label} tokens{packing}</p>
<p><span class="kpi">{pct(rep['curve'][f]['all'])}</span><br>of questions get <b>all</b> the evidence they need into a {focus_label}-token context.</p>
<h2>Recall by context budget</h2><table><tr><th>budget</th><th>any evidence</th><th>all evidence</th></tr>{curve}</table>
<h2>By question type ({focus_label}, all evidence; weakest first)</h2><table><tr><th>type</th><th>n</th><th>all evidence</th></tr>{kinds}</table>
<h2>Why questions miss ({n_miss} at {focus_label})</h2><table><tr><th>cause</th><th>questions</th><th>share</th></tr>{causes}</table>
<h2>Suggested fixes, largest first</h2><ol>{fixes}</ol>
<h2>Examples ({min(n_miss, max_examples)} of {n_miss})</h2>{''.join(ex)}
<p class="mut">Hit rank is the position in your ranking of the hit linked to the missing evidence. Recall is
necessary but not sufficient: check answer accuracy too (see the benchmark's results page).</p>"""
    return _html_page(f"Retrieval audit: {rep['name']}", body)


def _tune_chart(arms: list[dict]) -> str:
    plotted = [arm for arm in arms if arm["mean_messages"] is not None]
    if not plotted:
        return "<p>Message counts are unavailable for these arms.</p>"
    xmax = max(arm["mean_messages"] for arm in plotted) or 1
    grid = []
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        x = 60 + 620 * fraction
        y = 225 - 200 * fraction
        grid.append(f'<line x1="60" x2="680" y1="{y}" y2="{y}"/>'
                    f'<text x="51" y="{y + 4}" text-anchor="end">{fraction:.0%}</text>'
                    f'<text x="{x}" y="244" text-anchor="middle">{xmax * fraction:.3g}</text>')
    points = []
    for arm in plotted:
        mean = arm["mean_messages"]
        x = 60 + 620 * mean / xmax
        for metric, css, label, radius in (("recall_all", "recall-all", "All-evidence recall", 6),
                                           ("accuracy", "accuracy", "Accuracy", 3)):
            rate = arm[metric]
            tooltip = html.escape(f"{arm['arm']} — {mean:.3g} messages, {label} {rate:.1%}")
            points.append(f'<circle class="{css}" cx="{x:.2f}" cy="{225 - 200 * rate:.2f}" r="{radius}">'
                          f'<title>{tooltip}</title></circle>')
    return f"""<svg class="chart" viewBox="0 0 720 278" role="img" aria-labelledby="chart-title">
<title id="chart-title">Accuracy and all-evidence recall vs mean messages per arm</title>
{''.join(grid)}{''.join(points)}
<text x="370" y="268" text-anchor="middle">Mean messages per arm</text></svg>
<p><span class="accuracy" style="color:var(--acc)">● Accuracy</span> · ● All-evidence recall</p>"""


def tune_to_html(result: dict, contexts_path: str, answers_path: str) -> str:
    e = html.escape
    rows = []
    for arm in result["arms"]:
        mean = arm["mean_messages"]
        messages = "n/a" if mean is None else f"{mean:.1f}"
        conditional = arm["accuracy_if_all_evidence"]
        accuracy_if_all = "n/a" if conditional is None else f"{conditional:.1%}"
        rows.append(f"<tr><th scope=\"row\">{e(arm['arm'])}</th><td>{messages}</td>"
                    f"<td>{arm['accuracy']:.1%}</td><td>{arm['recall']:.1%}</td>"
                    f"<td>{arm['recall_all']:.1%}</td><td>{accuracy_if_all}</td>"
                    f"<td>{arm['fixed']}</td><td>{arm['broken']}</td><td>{arm['p_value']:.3g}</td></tr>")
    note = f'<p class="mut">{e(result["note"])}</p>' if result["note"] else ""
    body = f"""<h1>Tuning results</h1>
<p class="mut">Contexts: {e(contexts_path)}<br>Answers: {e(answers_path)}</p>
<h2>Accuracy and all-evidence recall vs mean messages</h2>
{_tune_chart(result['arms'])}
<h2>Scores by arm</h2>
<p>Baseline: <b>{e(result['baseline'])}</b> (exact two-sided sign tests, unadjusted)</p>
<div class="table-scroll"><table><thead><tr><th>Arm</th><th>Mean messages</th><th>Accuracy</th>
<th>Any-evidence recall</th><th>All-evidence recall</th><th>Accuracy with all evidence</th>
<th>Fixed</th><th>Broken</th><th>p-value</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>Recommended: <b>{e(result['recommendation'])}</b> (within {result['tolerance']:g} points of best accuracy)</p>
{note}"""
    return _html_page("Tuning results", body)


def report_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="mrb report", description="Write an HTML retrieval audit from your rankings.")
    p.add_argument("--data", help="LongMemEval JSON file. Omit to use the built-in synthetic set.")
    p.add_argument("--limit", type=positive_int_arg)
    p.add_argument("--rankings", required=True, help="{conversation id: [message ids, best first]}")
    p.add_argument("--name", default="your system")
    p.add_argument("--budgets", default="2k,4k,8k,16k")
    p.add_argument("--focus", default="4k", help="Budget whose misses are diagnosed.")
    p.add_argument("--examples", type=int, default=25)
    p.add_argument("--out", default="retrieval-report.html")
    p.add_argument("--json", help="Also write the raw report data here.")
    p.add_argument("--recent-share", type=recent_share_arg, default=0.5,
                   help="Share of the budget kept for the most recent messages (default 0.5). 0 gives the whole "
                        "budget to your ranking, as when the app sends the live conversation separately.")
    p.add_argument("--max-hits", type=max_hits_arg, metavar="N",
                   help="Pack at most N ranked hits, plus their reply partners.")
    args = p.parse_args(argv)
    budgets = sorted({_budget(b) for b in args.budgets.split(",")} | {_budget(args.focus)})
    rep = build(_load(args), args.rankings, budgets, _budget(args.focus), args.name, args.recent_share, args.max_hits)
    Path(args.out).write_text(to_html(rep, args.examples), encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    c = rep["curve"][rep["focus"]]
    packing = f"max_hits={args.max_hits}, recent_share={args.recent_share:g}; " if args.max_hits is not None else ""
    print(f"{args.name}: all-evidence recall {c['all']:.1%} at {rep['focus']} tokens; "
          f"{len(rep['misses'])} misses {rep['causes']}; {packing}report written to {args.out}")
    return 0
