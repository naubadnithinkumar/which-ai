"""Cross-language parity: the Python and JS heuristic engines must agree.

Runs the built JS CLI (packages/js/dist/cli.cjs) on every fixture. Skipped if node or the build is missing.
"""
import json
import pathlib
import shutil
import subprocess

import pytest

from which_llm import detect

ROOT = pathlib.Path(__file__).resolve().parents[3]
JS_CLI = ROOT / "packages" / "js" / "dist" / "cli.cjs"
CASES = json.loads((ROOT / "spec" / "fixtures" / "cases.json").read_text())

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not JS_CLI.exists(), reason="node or JS build not available"
)


def strip(r):
    """Drop fields that legitimately differ (string offsets: UTF-16 in JS vs code points in Python)."""
    r = json.loads(json.dumps(r))
    for e in r["evidence"]:
        e.pop("spans", None)
    return r


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_parity(case):
    py = detect(case["text"], mode="heuristic")
    out = subprocess.run(["node", str(JS_CLI), "--mode", "heuristic", "-"], input=case["text"],
                         capture_output=True, text=True, check=True)
    js = json.loads(out.stdout)
    assert strip(js) == strip(py)
