"""Find phrases one label (provider or human) uses much more than the others: candidate fingerprints.

  python eval/mine_phrases.py eval/data/raid.jsonl eval/samples --top 25

Uses only the TUNE split, so evaluating on the test split afterwards stays honest.
Scores each 1-4 word phrase by a smoothed log-odds z-score of "share of this label's texts containing it"
vs "share of all other texts containing it". A phrase must appear for several different prompts, so topic
words (which repeat when all models answer the same prompt) don't masquerade as style.

Review suggestions by hand before adding them to spec/signatures.json: prefer phrasing habits
("I'd be happy to", "Here's a breakdown") over content words, then re-run eval/evaluate.py on the test split.
"""
from __future__ import annotations

import argparse
import collections
import math
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dataset import load  # noqa: E402

TOKEN = re.compile(r"[a-z']+|[—!?:*#]")


def phrases(text: str, max_n: int):
    toks = TOKEN.findall(text.lower().replace("’", "'"))
    out = set()
    for n in range(1, max_n + 1):
        for i in range(len(toks) - n + 1):
            out.add(" ".join(toks[i:i + n]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--max-n", type=int, default=4)
    ap.add_argument("--min-prompts", type=int, default=3, help="phrase must occur for at least this many prompts")
    ap.add_argument("--split", default="tune", choices=["tune", "all"])
    args = ap.parse_args()

    rows = [r for r in load(args.data) if args.split == "all" or r["split"] == "tune"]
    labels = sorted({r["label"] for r in rows})
    if len(labels) < 2:
        raise SystemExit("Need at least two labels to compare.")
    docs = [(r["label"], r.get("prompt_id") or id(r), phrases(r["text"], args.max_n)) for r in rows]
    n_by = collections.Counter(l for l, _, _ in docs)
    df = collections.defaultdict(collections.Counter)          # phrase -> label -> docs containing it
    prompts = collections.defaultdict(lambda: collections.defaultdict(set))  # phrase -> label -> prompt ids
    for label, pid, ph in docs:
        for p in ph:
            df[p][label] += 1
            prompts[p][label].add(pid)

    a0 = 0.5
    print(f"tune samples: {dict(n_by)}\n")
    for lab in labels:
        n1, n0 = n_by[lab], sum(n_by.values()) - n_by[lab]
        scored = []
        for p, c in df.items():
            a, b = c[lab], sum(c.values()) - c[lab]
            if a < 3 or len(prompts[p][lab]) < args.min_prompts:
                continue
            lo = math.log((a + a0) / (n1 - a + a0)) - math.log((b + a0) / (n0 - b + a0))
            se = math.sqrt(1 / (a + a0) + 1 / (n1 - a + a0) + 1 / (b + a0) + 1 / (n0 - b + a0))
            scored.append((lo / se, p, a / n1, b / n0 if n0 else 0))
        scored.sort(reverse=True)
        print(f"## {lab}  ({n1} texts)   phrase | z | in {lab} | in others")
        for z, p, s_in, s_out in scored[: args.top]:
            print(f"   {p!r:38} z={z:5.1f}  {100 * s_in:5.1f}%  {100 * s_out:5.1f}%")
        print()


if __name__ == "__main__":
    main()
