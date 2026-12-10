"""Load labelled samples for evaluation, phrase mining and training.

Two formats are supported, and you can mix them:

1. Folder of .txt files (easy to fill by hand: paste one answer per file):

       eval/samples/<label>/<model>/<name>.txt

   <label> is a provider id from spec/signatures.json (openai, anthropic, google, meta, mistral,
   deepseek, xai) or "human". <model> is free text (e.g. gpt-4o-chatgpt-app, claude-sonnet-4-5).
   Start <name> with the prompt id, e.g. p07_1.txt, so every answer to the same prompt lands in the
   same tune/test split. An optional first line "source: <where it came from>" is read and removed.

2. JSONL with {"text", "label", "model", "prompt_id"?, "domain"?, "source"?} per line
   (written by ml/collect.py and eval/import_raid.py).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys
from typing import Dict, Iterable, List

TEST_FRACTION = 0.3


def _split_for(key: str) -> str:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 1000
    return "test" if h < TEST_FRACTION * 1000 else "tune"


def _finish(row: Dict) -> Dict:
    # Group by prompt so the same prompt never appears in both splits; fall back to the text itself.
    key = f"prompt:{row['prompt_id']}" if row.get("prompt_id") not in (None, "") else "text:" + row["text"][:200]
    row["split"] = _split_for(key)
    return row


def load_folder(root: pathlib.Path) -> List[Dict]:
    rows = []
    for f in sorted(root.glob("*/*/*.txt")):
        label, model = f.parent.parent.name, f.parent.name
        text = f.read_text(encoding="utf-8")
        source = "manual"
        first, _, rest = text.partition("\n")
        if first.lower().startswith("source:"):
            source, text = first.split(":", 1)[1].strip(), rest
        text = text.strip()
        if not text:
            continue
        m = re.match(r"(p\d+)", f.stem)
        rows.append(_finish({"text": text, "label": label.lower(), "model": model, "source": source,
                             "prompt_id": m.group(1) if m else None, "domain": None, "file": str(f)}))
    return rows


def load_jsonl(path: pathlib.Path) -> List[Dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not str(r.get("text", "")).strip():
            continue
        rows.append(_finish({"text": r["text"], "label": str(r["label"]).lower(), "model": r.get("model") or "?",
                             "source": r.get("source", path.name), "prompt_id": r.get("prompt_id"),
                             "domain": r.get("domain")}))
    return rows


def load(paths: Iterable[str]) -> List[Dict]:
    """Load every source, dropping exact duplicate texts (e.g. the same answer pasted twice)."""
    rows: List[Dict] = []
    for p in paths:
        path = pathlib.Path(p)
        if path.is_dir():
            rows += load_folder(path)
        elif path.suffix == ".jsonl":
            rows += load_jsonl(path)
        else:
            raise SystemExit(f"Don't know how to load {p} (expected a folder or a .jsonl file)")
    seen, unique = set(), []
    for r in rows:
        key = " ".join(r["text"].split())
        if key in seen:
            print(f"skipping duplicate sample: {r.get('file') or r['model']}", file=sys.stderr)
            continue
        seen.add(key)
        unique.append(r)
    return unique
