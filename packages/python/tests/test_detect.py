import json
import pathlib

import jsonschema
import pytest

import which_llm
from which_llm import Judge, detect
from which_llm import judge as judge_mod

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCHEMA = json.loads((ROOT / "spec" / "result.schema.json").read_text())
CASES = json.loads((ROOT / "spec" / "fixtures" / "cases.json").read_text())


def validate(result):
    jsonschema.validate(result, SCHEMA)
    json.dumps(result)  # must be serialisable


@pytest.fixture(autouse=True)
def _no_env_judge(monkeypatch):
    for k in ("WHICH_LLM_JUDGE_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_fixture_heuristic(case):
    r = detect(case["text"], mode="heuristic")
    validate(r)
    top = r["top"]["provider_id"] if r["top"] else None
    assert top == case["expected_top"]
    assert r["ai_generated"]["label"] == case["expected_label"]
    assert abs(sum(c["confidence"] for c in r["candidates"]) - 1) < 1e-3


def test_hybrid_without_key_falls_back():
    r = detect(CASES[0]["text"])
    validate(r)
    assert r["mode"] == "hybrid" and r["modes_used"] == ["heuristic"]
    assert any("no judge API key" in w for w in r["warnings"])


def test_hybrid_blends_judge(monkeypatch):
    seen = {}

    def fake(judge, prompt):
        seen["prompt"] = prompt
        return 'Sure: {"ai_generated_probability": 0.9, "provider": "Anthropic", "family": "Claude Sonnet", "confidence": 0.8, "reasons": ["hedging", "em dashes"]}'

    monkeypatch.setattr(judge_mod, "call_judge_raw", fake)
    r = detect(CASES[1]["text"], judge=Judge("anthropic", api_key="test"))
    validate(r)
    assert r["modes_used"] == ["heuristic", "judge"]
    assert r["top"]["provider_id"] == "anthropic"
    assert r["top"]["family"] == "Claude Sonnet"
    assert any(e["source"] == "judge" for e in r["evidence"])
    assert "<text>" in seen["prompt"]


def test_low_confidence_judge_pick_is_ignored(monkeypatch):
    monkeypatch.setattr(judge_mod, "call_judge_raw",
                        lambda j, p: '{"provider":"openai","confidence":0.35,"ai_generated_probability":0.8,"reasons":[]}')
    r = detect(CASES[1]["text"], judge=Judge("openai", api_key="k"))
    validate(r)
    assert r["top"]["provider_id"] == "anthropic"  # heuristic evidence wins; weak judge pick dropped
    assert any("low confidence" in w for w in r["warnings"])


def test_prompt_rotates_providers_and_discourages_defaulting():
    first = lambda prompt: prompt.split("Candidate provider ids")[1].split("\n")[1]
    a, b = judge_mod.build_prompt("x"), judge_mod.build_prompt("xy")
    assert first(a) != first(b)
    assert "NOT evidence" in a and '"unknown"' in a


def test_hybrid_judge_error_falls_back(monkeypatch):
    def boom(judge, prompt):
        raise judge_mod.JudgeError("HTTP 401")

    monkeypatch.setattr(judge_mod, "call_judge_raw", boom)
    r = detect(CASES[0]["text"], judge={"provider": "openai", "api_key": "x"})
    validate(r)
    assert r["modes_used"] == ["heuristic"]
    assert any("judge failed" in w for w in r["warnings"])


def test_judge_reads_env(monkeypatch):
    monkeypatch.setenv("WHICH_LLM_JUDGE_KEY", "k")
    monkeypatch.setattr(judge_mod, "call_judge_raw",
                        lambda j, p: '{"provider":"human","confidence":0.9,"ai_generated_probability":0.1,"reasons":[]}')
    r = detect(CASES[-1]["text"])
    validate(r)
    assert r["modes_used"] == ["heuristic", "judge"]
    assert r["top"] is None


def test_ml_with_injected_classifier():
    r = detect(CASES[2]["text"], mode="ml",
               ml=lambda t: {"google": 0.7, "openai": 0.1, "anthropic": 0.05, "human": 0.15})
    validate(r)
    assert r["modes_used"] == ["ml"]
    assert r["top"]["provider_id"] == "google"
    assert r["ai_generated"]["probability"] == pytest.approx(0.85)


def test_ml_human():
    r = detect("hello there", mode="ml", ml={"classifier": lambda t: {"human": 0.9, "openai": 0.1}})
    validate(r)
    assert r["top"] is None and r["ai_generated"]["label"] == "likely_human"


def test_ml_without_model_fails_clearly(monkeypatch):
    from which_llm import MLUnavailableError

    monkeypatch.delenv("WHICH_LLM_ML_MODEL", raising=False)
    with pytest.raises(MLUnavailableError, match="No ML model configured"):
        detect(CASES[0]["text"], mode="ml")


def test_bad_input():
    with pytest.raises(TypeError):
        detect(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        detect("x", mode="magic")


def test_empty_text():
    r = detect("", mode="heuristic")
    validate(r)
    assert r["stats"]["words"] == 0 and r["top"] is None


def test_cli(capsys, tmp_path):
    from which_llm.cli import main

    f = tmp_path / "t.txt"
    f.write_text(CASES[3]["text"])
    assert main(["--mode", "heuristic", str(f)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["top"]["provider_id"] == "deepseek"


def test_version():
    assert which_llm.__version__
