"""Evaluate which-llm on labelled samples and write a markdown report.

  python eval/evaluate.py eval/data/raid.jsonl eval/samples              # heuristic, test split
  python eval/evaluate.py eval/samples --split all
  python eval/evaluate.py eval/samples --mode hybrid --judge anthropic --limit 50   # costs API calls

Metrics
  AI vs human
    flagged-as-AI rate       AI texts labelled likely_ai (higher is better)
    false-alarm rate         human texts labelled likely_ai (lower is better, the harmful error)
    AUC                      how well ai_generated.probability ranks AI above human (0.5 = coin flip)
  Provider (AI texts whose label is a known provider)
    accuracy                 top provider == true provider, counting "no answer" as wrong
    answered                 share of texts where top is not null
    precision-when-answered  accuracy among the answered ones
    confusion matrix         true provider (rows) vs predicted (columns, "-" = no answer)
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "python" / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from dataset import load  # noqa: E402
from which_llm import Judge, detect  # noqa: E402
from which_llm._spec import providers  # noqa: E402

PROVIDER_IDS = [p["id"] for p in providers()]


def auc(scores_pos, scores_neg):
    if not scores_pos or not scores_neg:
        return None
    allv = sorted([(s, 1) for s in scores_pos] + [(s, 0) for s in scores_neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):  # average ranks for ties
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        rank_sum += avg * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    n1, n0 = len(scores_pos), len(scores_neg)
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0)


def fmt_auc(x):
    return "–" if x is None else f"{x:.2f}"


def pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def evaluate(rows, mode, judge):
    results = []
    for i, r in enumerate(rows):
        out = detect(r["text"], mode=mode, judge=judge if judge else False)
        results.append({**r, "pred_top": out["top"]["provider_id"] if out["top"] else None,
                        "pred_label": out["ai_generated"]["label"], "ai_p": out["ai_generated"]["probability"],
                        "signals": [e["signal"] for e in out["evidence"]]})
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(rows)}", file=sys.stderr)
    return results


def summarize(res):
    ai = [r for r in res if r["label"] != "human"]
    hu = [r for r in res if r["label"] == "human"]
    known = [r for r in ai if r["label"] in PROVIDER_IDS]
    answered = [r for r in known if r["pred_top"]]
    return {
        "n": len(res), "n_ai": len(ai), "n_human": len(hu),
        "flagged_ai": sum(r["pred_label"] == "likely_ai" for r in ai) / len(ai) if ai else None,
        "false_alarm": sum(r["pred_label"] == "likely_ai" for r in hu) / len(hu) if hu else None,
        "human_ok": sum(r["pred_label"] == "likely_human" for r in hu) / len(hu) if hu else None,
        "auc": auc([r["ai_p"] for r in ai], [r["ai_p"] for r in hu]),
        "prov_acc": sum(r["pred_top"] == r["label"] for r in known) / len(known) if known else None,
        "answered": len(answered) / len(known) if known else None,
        "precision": sum(r["pred_top"] == r["label"] for r in answered) / len(answered) if answered else None,
    }


def report(res, args, sources):
    s = summarize(res)
    L = [f"# which-llm evaluation — {datetime.date.today().isoformat()}", "",
         f"- mode: `{args.mode}`{' (judge: ' + args.judge + ')' if args.judge else ''}",
         f"- split: `{args.split}` · samples: {s['n']} ({s['n_ai']} AI, {s['n_human']} human)",
         f"- data: {', '.join(sources)}", "",
         "## Overall", "",
         "| flagged-as-AI (AI texts) | false alarms (human texts) | human labelled human | AUC | provider accuracy | answered | precision when answered |",
         "|---|---|---|---|---|---|---|",
         f"| {pct(s['flagged_ai'])} | {pct(s['false_alarm'])} | {pct(s['human_ok'])} | "
         f"{fmt_auc(s['auc'])} | {pct(s['prov_acc'])} | {pct(s['answered'])} | {pct(s['precision'])} |", ""]

    L += ["## By source model", "", "| label | model | n | flagged-as-AI | provider correct | answered |", "|---|---|---|---|---|---|"]
    by_model = collections.defaultdict(list)
    for r in res:
        by_model[(r["label"], r["model"])].append(r)
    for (label, model), rs in sorted(by_model.items()):
        if label == "human":
            L.append(f"| human | {model} | {len(rs)} | {pct(sum(r['pred_label'] == 'likely_ai' for r in rs) / len(rs))} (false alarms) | | |")
        else:
            L.append(f"| {label} | {model} | {len(rs)} | {pct(sum(r['pred_label'] == 'likely_ai' for r in rs) / len(rs))} | "
                     f"{pct(sum(r['pred_top'] == label for r in rs) / len(rs))} | {pct(sum(bool(r['pred_top']) for r in rs) / len(rs))} |")

    domains = sorted({r["domain"] for r in res if r.get("domain")})
    if domains:
        L += ["", "## By domain", "", "| domain | n | flagged-as-AI | false alarms | AUC |", "|---|---|---|---|---|"]
        for d in domains:
            sd = summarize([r for r in res if r.get("domain") == d])
            L.append(f"| {d} | {sd['n']} | {pct(sd['flagged_ai'])} | {pct(sd['false_alarm'])} | "
                     f"{fmt_auc(sd['auc'])} |")

    labels = sorted({r["label"] for r in res if r["label"] != "human"})
    if labels:
        cols = PROVIDER_IDS + ["-"]
        L += ["", "## Provider confusion (rows = true, columns = predicted)", "",
              "| true \\ pred | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for lab in labels + (["human"] if any(r["label"] == "human" for r in res) else []):
            rs = [r for r in res if r["label"] == lab]
            c = collections.Counter(r["pred_top"] or "-" for r in rs)
            L.append(f"| {lab} | " + " | ".join(str(c.get(k, "")) for k in cols) + " |")

    sig = collections.Counter()
    for r in res:
        sig.update(set(r["signals"]))
    if sig:
        L += ["", "## Signals that fired (share of samples, by true label)", "",
              "| signal | " + " | ".join(sorted({r['label'] for r in res})) + " |",
              "|---" * (len({r['label'] for r in res}) + 1) + "|"]
        labs = sorted({r["label"] for r in res})
        n_by = collections.Counter(r["label"] for r in res)
        for name, _ in sig.most_common(30):
            row = [pct(sum(name in r["signals"] for r in res if r["label"] == l) / n_by[l]) for l in labs]
            L.append(f"| `{name}` | " + " | ".join(row) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+", help="folders of .txt samples and/or .jsonl files")
    ap.add_argument("--mode", default="heuristic", choices=["heuristic", "hybrid", "ml"])
    ap.add_argument("--judge", choices=["anthropic", "openai", "google"], help="judge for hybrid mode")
    ap.add_argument("--split", default="test", choices=["test", "tune", "all"])
    ap.add_argument("--limit", type=int, help="max samples (use with paid judge calls)")
    ap.add_argument("--out", help="report path (default eval/reports/<date>-<mode>-<split>.md)")
    args = ap.parse_args()

    rows = [r for r in load(args.data) if args.split == "all" or r["split"] == args.split]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("No samples found for that split.")
    judge = Judge(args.judge) if args.judge else None
    if args.mode == "hybrid" and not (judge and judge.configured):
        print("warning: hybrid mode without a judge key = heuristic only", file=sys.stderr)

    res = evaluate(rows, args.mode, judge)
    out = pathlib.Path(args.out or ROOT / "eval" / "reports" / f"{datetime.date.today()}-{args.mode}-{args.split}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report(res, args, args.data), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(out.read_text())
    print(f"report: {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
