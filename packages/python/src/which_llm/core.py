"""Public detect() entry point: runs the requested mode and assembles the result JSON."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Union

from ._spec import SCHEMA_VERSION, providers, round4
from .heuristic import ai_label, run_heuristic
from .judge import Judge, JudgeError, run_judge
from .stats import compute_stats

MODES = ("hybrid", "heuristic", "ml")
HEURISTIC_WEIGHT = 0.4
JUDGE_WEIGHT = 0.6
SHORT_TEXT_WORDS = 50

JudgeArg = Union[Judge, Mapping[str, Any], bool, None]
MLArg = Union[Callable[[str], Dict[str, float]], Mapping[str, Any], None]


def _resolve_judge(judge: JudgeArg) -> Optional[Judge]:
    if judge is False:
        return None
    if isinstance(judge, Judge):
        return judge
    if isinstance(judge, Mapping):
        return Judge(**judge)
    return Judge.from_env()


def _resolve_classifier(ml: MLArg) -> Callable[[str], Dict[str, float]]:
    from .ml import OnnxClassifier, default_classifier

    if callable(ml):
        return ml
    if isinstance(ml, Mapping):
        if callable(ml.get("classifier")):
            return ml["classifier"]
        return OnnxClassifier(model=ml.get("model"), cache_dir=ml.get("cache_dir"))
    return default_classifier()


def _common_warnings(stats: Dict[str, float]) -> List[str]:
    if stats["words"] < SHORT_TEXT_WORDS:
        return [f"Short text ({int(stats['words'])} words): attribution is unreliable below ~{SHORT_TEXT_WORDS} words."]
    return []


def _finish(mode: str, modes_used: List[str], candidates: List[Dict[str, Any]], has_signal: bool,
            ai_p: float, evidence: List[Dict[str, Any]], stats: Dict[str, float], warnings: List[str]) -> Dict[str, Any]:
    candidates = sorted(candidates, key=lambda c: -c["confidence"])
    top = dict(candidates[0]) if (candidates and has_signal) else None
    if top is None:
        warnings.append("No provider-specific fingerprints found; provider attribution is not possible from this text.")
    elif top["confidence"] < 0.4:
        warnings.append("Weak provider signal; treat the top provider as a guess.")
    ai_p = round4(ai_p)
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "modes_used": modes_used,
        "ai_generated": {"probability": ai_p, "label": ai_label(ai_p)},
        "top": top,
        "candidates": candidates,
        "evidence": evidence,
        "stats": stats,
        "warnings": warnings,
    }


def detect(text: str, mode: str = "hybrid", judge: JudgeArg = None, ml: MLArg = None) -> Dict[str, Any]:
    """Guess which LLM provider/model wrote `text`.

    mode:
      "hybrid"    (default) heuristic + LLM judge when a judge key is available, else heuristic only.
      "heuristic" offline fingerprinting only; no network, no dependencies.
      "ml"        ONNX classifier (needs `pip install "which-llm[ml]"`).
    judge: a Judge, a dict of Judge kwargs, False to disable, or None to read WHICH_LLM_JUDGE_KEY.
    ml:    a callable text -> {label: prob}, or {"model": "<hf repo or local dir>"}.
    Returns a JSON-serialisable dict matching spec/result.schema.json.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    stats = compute_stats(text)
    warnings = _common_warnings(stats)

    if mode == "ml":
        return _detect_ml(text, stats, warnings, _resolve_classifier(ml))

    h = run_heuristic(text, stats)

    if mode == "hybrid":
        j = _resolve_judge(judge)
        if j is None or not j.configured:
            warnings.append("Hybrid mode: no judge API key configured, so only the heuristic engine ran. "
                            "Pass judge=... or set WHICH_LLM_JUDGE_KEY.")
        else:
            try:
                verdict = run_judge(text, j)
            except JudgeError as e:
                warnings.append(f"Hybrid mode: judge failed ({e}); falling back to heuristic only.")
            else:
                return _blend(h, verdict, j, stats, warnings)

    return _finish(mode, ["heuristic"], h["candidates"], h["has_provider_signal"], h["ai_probability"],
                   h["evidence"], stats, warnings)


def _blend(h: Dict[str, Any], verdict: Dict[str, Any], j: Judge, stats: Dict[str, float],
           warnings: List[str]) -> Dict[str, Any]:
    warnings.extend(verdict["warnings"])
    dist = verdict["distribution"]
    candidates = []
    for c in h["candidates"]:
        pid = c["provider_id"]
        conf = HEURISTIC_WEIGHT * c["confidence"] + JUDGE_WEIGHT * dist[pid]
        family = verdict["family"] if (pid == verdict["provider_id"] and verdict["family"]) else c["family"]
        candidates.append({**c, "family": family, "confidence": round4(conf)})
    ai_p = HEURISTIC_WEIGHT * h["ai_probability"] + JUDGE_WEIGHT * verdict["ai_probability"]
    evidence = list(h["evidence"])
    evidence.append({
        "source": "judge",
        "signal": f"judge:{j.provider}:{j.model}",
        "provider": verdict["provider_id"],
        "weight": round4(verdict["confidence"]),
        "ai_weight": round4(verdict["ai_probability"]),
        "match": verdict["raw_provider"] if isinstance(verdict["raw_provider"], str) else None,
        "detail": "; ".join(verdict["reasons"]),
    })
    has_signal = h["has_provider_signal"] or verdict["provider_id"] is not None
    return _finish("hybrid", ["heuristic", "judge"], candidates, has_signal, ai_p, evidence, stats, warnings)


def _detect_ml(text: str, stats: Dict[str, float], warnings: List[str],
               classifier: Callable[[str], Dict[str, float]]) -> Dict[str, Any]:
    probs = classifier(text)
    p_human = float(probs.get("human", 0.0))
    ai_p = 1.0 - p_human
    plist = providers()
    raw = [max(0.0, float(probs.get(p["id"], 0.0))) for p in plist]
    total = sum(raw)
    candidates = []
    for p, r in zip(plist, raw):
        candidates.append({
            "provider_id": p["id"],
            "provider": p["name"],
            "family": p["default_family"],
            "confidence": round4(r / total) if total > 0 else round4(1.0 / len(plist)),
        })
    unknown = sorted(set(probs) - {p["id"] for p in plist} - {"human"})
    if unknown:
        warnings.append(f"ML model returned labels not in the provider list (ignored): {', '.join(unknown)}")
    top_label = max(probs.items(), key=lambda kv: kv[1])[0] if probs else None
    evidence = [{
        "source": "ml",
        "signal": "ml:classifier",
        "provider": top_label if top_label in {p["id"] for p in plist} else None,
        "weight": round4(max(raw) if raw else 0.0),
        "ai_weight": round4(ai_p),
        "match": top_label,
        "detail": ", ".join(f"{k}={v:.3f}" for k, v in sorted(probs.items(), key=lambda kv: -kv[1])),
    }]
    has_signal = total > 0 and ai_p >= 0.3
    return _finish("ml", ["ml"], candidates, has_signal, ai_p, evidence, stats, warnings)
