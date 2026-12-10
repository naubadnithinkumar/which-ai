"""Build a labelled corpus: the same prompts answered by several LLMs, plus human-written text.

Output: ml/data/corpus.jsonl with one {"text", "label", "model", "prompt_id"} per line.
Labels are provider ids from spec/signatures.json plus "human".

Usage:
  python ml/collect.py --prompts ml/prompts.txt --per-model 1 \
      --model anthropic:claude-haiku-5-5 --model openai:gpt-4.1-mini \
      --model google:gemini-2.5-flash \
      --model deepseek:deepseek-chat@https://api.deepseek.com/v1 \
      --model xai:grok-3-mini@https://api.x.ai/v1 \
      --model meta:meta-llama/llama-3.3-70b-instruct@https://openrouter.ai/api/v1 \
      --model mistral:mistral-small-latest@https://api.mistral.ai/v1 \
      --human-jsonl my_human_texts.jsonl

Keys come from env: ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, and for
OpenAI-compatible endpoints <LABEL>_API_KEY (e.g. DEEPSEEK_API_KEY, XAI_API_KEY, META_API_KEY).
Generated outputs are subject to each provider's terms of use; check them before publishing a dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "data" / "corpus.jsonl"


def post(url: str, headers: dict, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def generate(label: str, model: str, base_url: str | None, prompt: str) -> str:
    """Return the model's plain answer to `prompt` (no system prompt). Raises on refusals or truncation,
    so incomplete answers never land in the dataset."""
    if label == "anthropic" and not base_url:
        # Deliberately no server-side model fallback: a fallback would answer with a different model
        # than the one this sample is labelled with.
        d = post("https://api.anthropic.com/v1/messages",
                 {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                 {"model": model, "max_tokens": 16000, "messages": [{"role": "user", "content": prompt}]})
        if d.get("stop_reason") in ("refusal", "max_tokens"):
            raise RuntimeError(f"stop_reason={d['stop_reason']}; sample skipped")
        return "".join(b.get("text", "") for b in d["content"] if b["type"] == "text")
    if label == "google" and not base_url:
        d = post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                 {"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                 {"contents": [{"parts": [{"text": prompt}]}]})
        return "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
    # OpenAI and any OpenAI-compatible endpoint
    key = os.environ.get(f"{label.upper()}_API_KEY") or os.environ["OPENAI_API_KEY"]
    d = post((base_url or "https://api.openai.com/v1") + "/chat/completions",
             {"authorization": f"Bearer {key}"},
             {"model": model, "messages": [{"role": "user", "content": prompt}]})
    choice = d["choices"][0]
    if choice.get("finish_reason") == "length":
        raise RuntimeError("answer truncated (finish_reason=length); sample skipped")
    return choice["message"]["content"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=str(ROOT / "prompts.txt"))
    ap.add_argument("--model", action="append", default=[], help="label:model[@base_url]")
    ap.add_argument("--per-model", type=int, default=1, help="samples per prompt per model")
    ap.add_argument("--human-jsonl", help='jsonl with {"text": ...} human-written samples')
    args = ap.parse_args()

    prompts = [p.strip() for p in pathlib.Path(args.prompts).read_text().splitlines() if p.strip()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with OUT.open("a", encoding="utf-8") as f:
        for spec in args.model:
            label, rest = spec.split(":", 1)
            model, _, base = rest.partition("@")
            for i, prompt in enumerate(prompts):
                for _ in range(args.per_model):
                    try:
                        text = generate(label, model, base or None, prompt)
                    except Exception as e:  # keep going; one failure shouldn't kill a long run
                        print(f"[{label}/{model}] prompt {i}: {e}", file=sys.stderr)
                        time.sleep(2)
                        continue
                    f.write(json.dumps({"text": text, "label": label, "model": model, "prompt_id": f"p{i + 1:02d}"}) + "\n")
                    n += 1
        if args.human_jsonl:
            for line in open(args.human_jsonl, encoding="utf-8"):
                row = json.loads(line)
                f.write(json.dumps({"text": row["text"], "label": "human", "model": None, "prompt_id": None}) + "\n")
                n += 1
    print(f"wrote {n} rows to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
