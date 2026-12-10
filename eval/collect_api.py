"""Ask every prompt in eval/PROMPTS.md (ml/prompts.txt) through a provider's API, one fresh request per
prompt with no system prompt, and save the answers in the eval/samples folder layout.

  export ANTHROPIC_API_KEY=...            # in your own terminal; never paste keys into chats
  python eval/collect_api.py anthropic:claude-sonnet-5-5
  python eval/collect_api.py anthropic:claude-opus-5-5 --per-prompt 2
  python eval/collect_api.py openai:gpt-5.5            (OPENAI_API_KEY)
  python eval/collect_api.py google:gemini-2.5-pro     (GEMINI_API_KEY)
  python eval/collect_api.py deepseek:deepseek-chat@https://api.deepseek.com/v1   (DEEPSEEK_API_KEY)

Writes eval/samples/<provider>/<model>-api/pNN_K.txt. It is resumable: prompts that already have
--per-prompt answers are skipped, so re-running only fills the gaps.
"""
from __future__ import annotations

import argparse
import datetime
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from collect import generate  # noqa: E402

PROVIDERS = {"openai", "anthropic", "google", "meta", "mistral", "deepseek", "xai"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="provider:model[@openai_compatible_base_url]")
    ap.add_argument("--folder", help="model folder name (default: <model>-api)")
    ap.add_argument("--per-prompt", type=int, default=1, help="answers per prompt (default 1)")
    ap.add_argument("--only", help="comma-separated prompt ids, e.g. p01,p02")
    args = ap.parse_args()

    label, rest = args.target.split(":", 1)
    model, _, base = rest.partition("@")
    if label not in PROVIDERS:
        raise SystemExit(f"provider must be one of {sorted(PROVIDERS)}")
    key_var = {"anthropic": "ANTHROPIC_API_KEY", "google": "GEMINI_API_KEY"}.get(label) if not base else None
    key_var = key_var or ("OPENAI_API_KEY" if label == "openai" else f"{label.upper()}_API_KEY")
    import os
    if not os.environ.get(key_var) and not (label not in ("anthropic", "google") and os.environ.get("OPENAI_API_KEY")):
        raise SystemExit(f"{key_var} is not set. In your terminal run:  export {key_var}=...   then re-run.")
    folder = ROOT / "eval" / "samples" / label / (args.folder or f"{model.replace('/', '_')}-api")
    folder.mkdir(parents=True, exist_ok=True)

    prompts = [p.strip() for p in (ROOT / "ml" / "prompts.txt").read_text().splitlines() if p.strip()]
    wanted = set(args.only.split(",")) if args.only else None
    saved = failed = 0
    for i, prompt in enumerate(prompts, 1):
        pid = f"p{i:02d}"
        if wanted and pid not in wanted:
            continue
        for k in range(1, args.per_prompt + 1):
            path = folder / f"{pid}_{k}.txt"
            if path.exists():
                continue
            try:
                text = generate(label, model, base or None, prompt).strip()
            except Exception as e:  # keep going; report at the end
                print(f"  {pid}_{k}: FAILED ({e})", file=sys.stderr)
                failed += 1
                time.sleep(1)
                continue
            if not text:
                print(f"  {pid}_{k}: empty answer, skipped", file=sys.stderr)
                failed += 1
                continue
            stamp = datetime.date.today().isoformat()
            path.write_text(f"source: {label} API, model={model}, {stamp}, no system prompt\n{text}\n", encoding="utf-8")
            saved += 1
            print(f"  saved {path.relative_to(ROOT)}  ({len(text.split())} words)")
    print(f"done: {saved} saved, {failed} failed -> {folder.relative_to(ROOT)}")
    return 1 if failed and not saved else 0


if __name__ == "__main__":
    sys.exit(main())
