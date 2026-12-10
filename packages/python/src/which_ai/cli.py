"""Command line: which-llm [--mode hybrid|heuristic|ml] [--judge PROVIDER] [--judge-model M] FILE|-"""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .core import MODES, detect
from .judge import Judge


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="which-llm", description="Guess which LLM provider/model wrote a text.")
    ap.add_argument("file", nargs="?", default="-", help="text file to analyse, or - for stdin (default)")
    ap.add_argument("--mode", choices=MODES, default="hybrid")
    ap.add_argument("--judge", choices=["anthropic", "openai", "google"],
                    help="judge provider for hybrid mode (key from WHICH_LLM_JUDGE_KEY or the provider's env var)")
    ap.add_argument("--judge-model", help="override the judge model id")
    ap.add_argument("--ml-model", help="Hugging Face repo id or local directory for ml mode")
    ap.add_argument("--compact", action="store_true", help="print JSON on one line")
    args = ap.parse_args(argv)

    text = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
    judge = Judge(provider=args.judge, model=args.judge_model) if args.judge else None
    ml = {"model": args.ml_model} if args.ml_model else None
    result = detect(text, mode=args.mode, judge=judge, ml=ml)
    print(json.dumps(result, ensure_ascii=False, indent=None if args.compact else 2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
