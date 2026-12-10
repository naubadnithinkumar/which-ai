"""Offline fingerprinting engine. Must stay numerically identical to packages/js/src/heuristic.ts."""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from ._spec import compile_pattern, load_signatures, providers, round4

AI_BIAS = 0.5
MAX_SPANS = 5

_OPS = {
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
    "==": lambda a, b: a == b,
}


@lru_cache(maxsize=1)
def _compiled() -> List[Tuple[Dict[str, Any], Any]]:
    out = []
    for sig in load_signatures()["signals"]:
        rx = compile_pattern(sig["pattern"], sig.get("flags", "")) if sig["type"] == "regex" else None
        out.append((sig, rx))
    return out


def softmax(scores: List[float]) -> List[float]:
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def ai_label(p: float) -> str:
    if p >= 0.7:
        return "likely_ai"
    if p <= 0.3:
        return "likely_human"
    return "uncertain"


def run_heuristic(text: str, stats: Dict[str, float]) -> Dict[str, Any]:
    plist = providers()
    scores = {p["id"]: 0.0 for p in plist}
    family_scores: Dict[str, Dict[str, float]] = {p["id"]: {} for p in plist}
    ai_score = 0.0
    evidence: List[Dict[str, Any]] = []

    for sig, rx in _compiled():
        match_text: Optional[str] = None
        spans: List[List[int]] = []
        if rx is not None:
            matches = list(rx.finditer(text))
            count = len(matches)
            if count == 0:
                continue
            hits = min(count, sig.get("max_hits", 1))
            match_text = matches[0].group(0)
            spans = [[m.start(), m.end()] for m in matches[:MAX_SPANS]]
        else:
            if not all(_OPS[c["op"]](stats[c["stat"]], c["value"]) for c in sig["when"]):
                continue
            count = 1
            hits = 1

        w = sig.get("weight", 0.0) * hits
        a = sig.get("ai", 0.0) * hits
        pid = sig.get("provider")
        if pid:
            scores[pid] += w
            fam = sig.get("family")
            if fam:
                family_scores[pid][fam] = family_scores[pid].get(fam, 0.0) + w
        ai_score += a

        ev: Dict[str, Any] = {
            "source": "heuristic",
            "signal": sig["id"],
            "provider": pid,
            "weight": round4(w),
            "ai_weight": round4(a),
            "count": count,
            "match": match_text,
        }
        if spans:
            ev["spans"] = spans
        evidence.append(ev)

    ids = [p["id"] for p in plist]
    probs = softmax([scores[i] for i in ids])
    candidates = []
    for p, prob in zip(plist, probs):
        fams = family_scores[p["id"]]
        family = p["default_family"]
        if fams:
            best = max(fams.items(), key=lambda kv: kv[1])
            if best[1] > 0:
                family = best[0]
        candidates.append({
            "provider_id": p["id"],
            "provider": p["name"],
            "family": family,
            "confidence": round4(prob),
            "score": round4(scores[p["id"]]),
        })
    candidates.sort(key=lambda c: -c["confidence"])

    ai_p = 1.0 / (1.0 + math.exp(-(ai_score - AI_BIAS)))
    return {
        "candidates": candidates,
        "has_provider_signal": max(scores.values()) > 0,
        "ai_probability": round4(ai_p),
        "ai_score": round4(ai_score),
        "evidence": evidence,
    }
