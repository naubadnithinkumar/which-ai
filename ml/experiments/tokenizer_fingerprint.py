"""Experiment: can tokenizers identify the provider (or AI vs human)?

Hypothesis A (provider): text written by model X splits into relatively fewer tokens under X's own tokenizer.
Hypothesis B (AI vs human): AI text uses fewer tokens per character than human text, and one fixed
threshold works across domains.

Data: RAID benchmark (liamdugan/raid), real outputs from GPT-4, ChatGPT, Llama-2-chat, Mistral-7B and
human text, greedy decoding, no adversarial attacks. Fetched via the Hugging Face datasets-server.

  pip install tokenizers huggingface_hub
  python ml/experiments/tokenizer_fingerprint.py

Results, run 2026-12-10 (100 samples per source and domain):
  A: own-tokenizer hit rate was at or below chance (1/9 = 0.11): GPT-4 0.01, ChatGPT 0.02,
     Llama-2-chat 0.11, Mistral 0.07, Mistral-chat 0.29 (tied with another Mistral tokenizer). REJECTED.
  B: within one domain, chat-model text uses fewer tokens/char (o200k AUC: abstracts 0.93-1.00, news
     0.80-0.94, books 0.84-0.88; the Mistral-7B base model only 0.34-0.64). But the level varies more by domain (human 0.194 abstracts vs 0.216 news/books)
     than by author, so a fixed threshold set on abstracts caught only 14% of AI news text and 2% of
     AI books text. NOT USABLE as a fixed heuristic. Useful only with a known domain or inside a
     trained model, which already sees tokens.
"""
from __future__ import annotations

import json
import math
import pathlib
import statistics as st
import urllib.parse
import urllib.request

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

CACHE = pathlib.Path(__file__).resolve().parents[1] / "data" / "raid"
MODELS = ["gpt4", "chatgpt", "llama-chat", "mistral", "mistral-chat"]
DOMAINS = ["abstracts", "news", "books"]
TOKENIZERS = {
    "cl100k": "Xenova/gpt-4",           # GPT-4 / ChatGPT
    "o200k": "Xenova/gpt-4o",           # GPT-4o / 4.1 / 5
    "llama2": "Xenova/llama2-tokenizer",
    "llama3": "Xenova/llama3-tokenizer-new",
    "mistral-v1": "Xenova/mistral-tokenizer-v1",
    "tekken": "mistralai/Mistral-Nemo-Instruct-2407",
    "gemma2": "Xenova/gemma2-tokenizer",
    "deepseek-v3": "deepseek-ai/DeepSeek-V3",
    "claude-legacy": "Xenova/claude-tokenizer",
}
OWN = {"gpt4": "cl100k", "chatgpt": "cl100k", "llama-chat": "llama2", "mistral": "mistral-v1", "mistral-chat": "mistral-v1"}


def fetch(model: str, domain: str, n: int = 100) -> list[str]:
    path = CACHE / f"{domain}_{model}.json"
    if not path.exists():
        where = f"\"model\"='{model}' AND \"attack\"='none' AND \"domain\"='{domain}'"
        if model != "human":
            where += " AND \"decoding\"='greedy'"
        url = ("https://datasets-server.huggingface.co/filter?dataset=liamdugan/raid&config=raid&split=train"
               f"&where={urllib.parse.quote(where)}&offset=0&length={n}")
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(url, timeout=120).read())
    rows = json.loads(path.read_text()).get("rows", [])
    return [r["row"]["generation"] for r in rows if len(r["row"]["generation"].strip()) > 200]


def auc(pos: list[float], neg: list[float]) -> float:
    """P(an AI sample scores lower tokens/char than a human sample)."""
    return sum((p < q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def main() -> None:
    toks = {k: Tokenizer.from_file(hf_hub_download(r, "tokenizer.json")) for k, r in TOKENIZERS.items()}
    lr = lambda tok, t: math.log(len(tok.encode(t, add_special_tokens=False).ids) / len(t))

    # --- A: provider via own tokenizer (abstracts domain) ---
    human = fetch("human", "abstracts")
    calib = human[::2]
    mu = {k: st.mean(lr(t, x) for x in calib) for k, t in toks.items()}
    print("A) own-tokenizer hit rate (chance = %.2f)" % (1 / len(toks)))
    for m in MODELS:
        hits = 0
        texts = fetch(m, "abstracts")
        for x in texts:
            d = {k: lr(t, x) - mu[k] for k, t in toks.items()}
            c = st.mean(d.values())
            hits += min(d, key=lambda k: d[k] - c) == OWN[m]
        print(f"   {m:13} {hits / len(texts):.2f}")

    # --- B: AI vs human with o200k, across domains ---
    tok = toks["o200k"]
    data = {d: {m: [lr(tok, x) for x in fetch(m, d)] for m in ["human"] + MODELS} for d in DOMAINS}
    print("\nB) AUC within domain (o200k tokens/char)")
    for d, v in data.items():
        print(f"   {d:10}", "  ".join(f"{m}={auc(v[m], v['human']):.2f}" for m in MODELS if v[m]))
    ai = [x for m in MODELS for x in data["abstracts"][m]]
    thr = (st.median(data["abstracts"]["human"]) + st.median(ai)) / 2
    print(f"\n   fixed threshold from abstracts: {math.exp(thr):.3f} tokens/char")
    for d, v in data.items():
        a = [x for m in MODELS for x in v[m]]
        print(f"   {d:10} human kept human={sum(x >= thr for x in v['human']) / len(v['human']):.2f}"
              f"  AI caught={sum(x < thr for x in a) / len(a):.2f}")


if __name__ == "__main__":
    main()
