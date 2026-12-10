"""Text statistics. Must stay numerically identical to packages/js/src/stats.ts."""
from __future__ import annotations

import math
import re
from typing import Dict

from ._spec import round4

_WORD = re.compile(r"\S+")
_SENT_SPLIT = re.compile(r"[.!?]+(?=\s|$)|\n+")
_HAS_ALNUM = re.compile(r"[A-Za-z0-9]")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s")
_BOLD = re.compile(r"\*\*[^*\n]+\*\*")
_BOLD_LINE = re.compile(r"^\s*\*\*[^*\n]+\*\*\s*$")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
_NON_TOKEN = re.compile(r"[^a-z0-9']")

TTR_WINDOW = 300


def compute_stats(text: str) -> Dict[str, float]:
    words = _WORD.findall(text)
    n_words = len(words)

    sentences = [s for s in _SENT_SPLIT.split(text) if _HAS_ALNUM.search(s)]
    lens = [len(_WORD.findall(s)) for s in sentences]
    n_sent = len(sentences)
    mean = (sum(lens) / n_sent) if n_sent else 0.0
    if n_sent >= 2 and mean > 0:
        var = sum((l - mean) ** 2 for l in lens) / n_sent
        cv = math.sqrt(var) / mean
    else:
        cv = 0.0

    lines = [l for l in text.split("\n") if l.strip()]
    n_lines = len(lines)
    bullets = sum(1 for l in lines if _BULLET.search(l))
    headings = [l for l in lines if _HEADING.search(l)]
    emoji_headings = sum(1 for l in headings if _EMOJI.search(l))
    bold_lines = sum(1 for l in lines if _BOLD_LINE.search(l))

    tokens = [t for t in (_NON_TOKEN.sub("", w.lower()) for w in words) if t][:TTR_WINDOW]
    ttr = (len(set(tokens)) / len(tokens)) if tokens else 0.0

    return {
        "chars": len(text),
        "words": n_words,
        "sentences": n_sent,
        "avg_sentence_len": round4(mean),
        "sentence_len_cv": round4(cv),
        "em_dash_per_100w": round4((text.count("—") * 100 / n_words) if n_words else 0.0),
        "bullet_ratio": round4((bullets / n_lines) if n_lines else 0.0),
        "heading_count": len(headings),
        "bold_count": len(_BOLD.findall(text)),
        "emoji_count": len(_EMOJI.findall(text)),
        "emoji_heading_count": emoji_headings,
        "bold_line_count": bold_lines,
        "type_token_ratio": round4(ttr),
    }
