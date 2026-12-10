"""Import real labelled samples from the RAID benchmark (liamdugan/raid) into eval/data/raid.jsonl.

RAID gives real outputs from older models (GPT-4, ChatGPT, GPT-3, Llama-2-chat, Mistral-7B) and human text.
They are mostly "write an article/abstract titled X" generations, not chat-assistant answers, so they test
AI-vs-human well but contain few chat-style fingerprints. There is no Claude, Gemini, DeepSeek or Grok data.

  python eval/import_raid.py --per-source 100
"""
from __future__ import annotations

import argparse
import json
import pathlib
import urllib.parse
import urllib.request

OUT = pathlib.Path(__file__).resolve().parent / "data" / "raid.jsonl"
# RAID model name -> our provider label
MODELS = {"human": "human", "gpt4": "openai", "chatgpt": "openai", "gpt3": "openai",
          "llama-chat": "meta", "mistral-chat": "mistral", "mistral": "mistral"}
# Only these domains are fully indexed by the datasets-server filter API.
DOMAINS = ["abstracts", "news", "books"]


def fetch(model: str, domain: str, n: int) -> list:
    where = f"\"model\"='{model}' AND \"attack\"='none' AND \"domain\"='{domain}'"
    if model != "human":
        where += " AND \"decoding\"='greedy'"
    url = ("https://datasets-server.huggingface.co/filter?dataset=liamdugan/raid&config=raid&split=train"
           f"&where={urllib.parse.quote(where)}&offset=0&length={n}")
    data = json.loads(urllib.request.urlopen(url, timeout=120).read())
    return [r["row"] for r in data.get("rows", [])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-source", type=int, default=100, help="rows per (model, domain), max 100")
    args = ap.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with OUT.open("w", encoding="utf-8") as f:
        for model, label in MODELS.items():
            for domain in DOMAINS:
                rows = fetch(model, domain, args.per_source)
                for r in rows:
                    text = r["generation"].strip()
                    if len(text) < 200:
                        continue
                    # prompt_id = the human source document id, shared by every model's version of that item
                    f.write(json.dumps({"text": text, "label": label, "model": f"raid:{model}", "domain": domain,
                                        "prompt_id": f"raid:{r.get('source_id') or r.get('title')}",
                                        "source": "raid"}) + "\n")
                    n += 1
                print(f"{model:13} {domain:10} {len(rows)} rows")
    print(f"wrote {n} samples to {OUT}")


if __name__ == "__main__":
    main()
