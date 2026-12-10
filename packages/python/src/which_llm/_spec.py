"""Loads the shared signature spec bundled with the package."""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from importlib import resources
from typing import Any, Dict, List

SCHEMA_VERSION = "1.0"


@lru_cache(maxsize=1)
def load_signatures() -> Dict[str, Any]:
    data = resources.files("which_llm").joinpath("data/signatures.json").read_text(encoding="utf-8")
    return json.loads(data)


def providers() -> List[Dict[str, Any]]:
    return load_signatures()["providers"]


def provider_by_id() -> Dict[str, Dict[str, Any]]:
    return {p["id"]: p for p in providers()}


def resolve_provider_id(name: Any) -> Any:
    """Map a free-form provider name ('OpenAI', 'claude', 'gpt-4o') to a provider id, or None."""
    if not isinstance(name, str):
        return None
    n = name.strip().lower()
    if not n:
        return None
    for p in providers():
        if n == p["id"] or n == p["name"].lower():
            return p["id"]
    for p in providers():
        for alias in [p["id"], p["name"].lower()] + p.get("aliases", []):
            if alias in n:
                return p["id"]
    return None


def round4(x: float) -> float:
    """Half-up rounding to 4 decimals, identical to the JS implementation."""
    return math.floor(x * 10000 + 0.5) / 10000


_FLAG_MAP = {"i": re.IGNORECASE, "m": re.MULTILINE}


def compile_pattern(pattern: str, flags: str) -> "re.Pattern[str]":
    f = 0
    for ch in flags or "":
        f |= _FLAG_MAP[ch]
    return re.compile(pattern, f)
