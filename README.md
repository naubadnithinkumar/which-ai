# which-llm

Guess **whether a text was AI-generated and which provider/model wrote it**: OpenAI, Anthropic, Google,
Meta, Mistral, DeepSeek or xAI. It's one function, published to npm and PyPI, with identical output in both,
plus a single-page web UI.

> ⚠️ Attribution from text alone is **probabilistic**. Short texts, edited texts and new model versions all
> reduce accuracy. Every result includes confidences, the evidence behind them, and warnings. Don't use it
> as proof (for example, for academic-integrity decisions).

## Install

```bash
npm install which-llm          # JS / TS (Node 18+, browsers, Deno, Bun, edge)
pip install which-llm          # Python 3.9+, zero dependencies
pip install "which-llm[ml]"    # + ML mode
```

## Use

```ts
import { detect, detectSync } from "which-llm";

const r = await detect(text);                       // hybrid (default)
const h = detectSync(text);                         // heuristic only, synchronous
const j = await detect(text, { judge: { provider: "anthropic", apiKey } });
const m = await detect(text, { mode: "ml" });       // needs: npm i @huggingface/transformers
```

```python
from which_llm import detect, Judge

r = detect(text)                                    # hybrid (default)
r = detect(text, mode="heuristic")
r = detect(text, judge=Judge("openai", api_key="..."))
r = detect(text, mode="ml")
```

```html
<script src="https://unpkg.com/which-llm/dist/which-llm.global.js"></script>
<script> WhichLLM.detect(text).then(console.log) </script>
```

CLI (both packages ship one): `which-llm essay.txt`, `cat essay.txt | which-llm --mode heuristic`,
`which-llm --judge anthropic essay.txt`.

## Modes

| Mode | What it does | Network | Deps |
|---|---|---|---|
| **`hybrid`** (default) | Heuristic fingerprints. If a judge key is available, it also asks an LLM judge and blends the two (40% heuristic, 60% judge). Without a key, it falls back to heuristic and adds a warning. | Only with a key | none |
| `heuristic` | Regex and stylometric fingerprints from [`spec/signatures.json`](spec/signatures.json): self-identification, refusal templates, signature phrases, markdown habits, em-dash rate, sentence burstiness. | No | none |
| `ml` | A fine-tuned transformer classifier (ONNX), run locally. Train and publish one with [`ml/`](ml/README.md). | Model download once | optional |

**Judge keys.** Pass `judge` explicitly, or set `WHICH_LLM_JUDGE_KEY`, plus optionally
`WHICH_LLM_JUDGE_PROVIDER` (`anthropic` \| `openai` \| `google`) and `WHICH_LLM_JUDGE_MODEL`.

Default judge models: `claude-haiku-5-5`, `gpt-4.1-mini`, `gemini-2.5-flash`. Override them with `model`.

The judge sees at most the first 12,000 characters. The text is sent only to the provider you configure.

## Output

Every mode returns the same JSON, defined by [`spec/result.schema.json`](spec/result.schema.json):

```json
{
  "schema_version": "1.0",
  "mode": "hybrid",
  "modes_used": ["heuristic"],
  "ai_generated": { "probability": 0.9988, "label": "likely_ai" },
  "top": { "provider_id": "openai", "provider": "OpenAI", "family": "GPT-4o / GPT-4.x / GPT-5", "confidence": 0.9048, "score": 4.1 },
  "candidates": [ { "provider_id": "openai", "provider": "OpenAI", "family": "…", "confidence": 0.9048, "score": 4.1 }, "…" ],
  "evidence": [ { "source": "heuristic", "signal": "openai:delve", "provider": "openai", "weight": 1.0, "ai_weight": 0.8, "count": 1, "match": "delve", "spans": [[22, 27]] } ],
  "stats": { "chars": 812, "words": 131, "sentences": 9, "avg_sentence_len": 14.6, "sentence_len_cv": 0.41, "em_dash_per_100w": 1.53, "…": 0 },
  "warnings": ["Hybrid mode: no judge API key configured, …"]
}
```

| Field | Meaning |
|---|---|
| `top` | Best guess. It is `null` when no provider-specific evidence was found. |
| `ai_generated.label` | `likely_ai` (≥ 0.7), `uncertain`, or `likely_human` (≤ 0.3). |
| `evidence[].spans` | `[start, end)` offsets into the input: UTF-16 units in JS, code points in Python. |

## Web UI

```bash
npm run web        # builds the browser bundle into web/ and serves it
```

[`web/index.html`](web/index.html) is one static file with no backend, so you can deploy it to GitHub Pages or any static host. The page has:
- a mode switch
- judge settings (your key stays in `localStorage` and is sent only to the provider you pick)
- evidence highlighted in the text
- a list of all providers with their confidence
- text statistics
- a "Copy JSON" button

## Repo layout

```
spec/            signatures.json (source of truth), result.schema.json, fixtures/
packages/js/     npm package (TypeScript → ESM, CJS, browser IIFE, CLI)
packages/python/ PyPI package (stdlib only; [ml] extra)
web/             single-page UI
ml/              corpus collection, fine-tuning, ONNX export
scripts/         sync-spec.mjs: copies spec/signatures.json into both packages
```

## Development

```bash
npm install --prefix packages/js
(cd packages/python && python -m venv .venv && .venv/bin/pip install -e ".[dev]")
npm test           # builds JS, runs vitest, then pytest (incl. JS↔Python parity tests)
```

To add or tune a fingerprint:
1. Edit `spec/signatures.json`. Patterns must work in both JS and Python regex: no lookbehind, named groups or `\p{}`.
2. Run `npm run sync-spec`.
3. Add a case to `spec/fixtures/cases.json`.
4. Run `npm test`.

The parity test fails if the two engines drift apart.

## Publishing

Tag `vX.Y.Z` after bumping the version in `packages/js/package.json`, `packages/python/pyproject.toml`,
`packages/python/src/which_llm/__init__.py` and `packages/js/src/index.ts`. The
[`publish`](.github/workflows/publish.yml) workflow then publishes to npm (needs `NPM_TOKEN`) and to PyPI
(trusted publishing).

## License

MIT
