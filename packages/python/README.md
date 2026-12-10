# which-ai (Python)

Guess which LLM provider/model generated a piece of text. Zero dependencies by default.

```bash
pip install which-ai            # heuristic + hybrid (judge) modes
pip install "which-ai[ml]"      # adds the ONNX classifier mode
```

```python
from which_ai import detect, Judge

detect(text)                                   # hybrid (default): heuristic, plus judge if WHICH_AI_JUDGE_KEY is set
detect(text, mode="heuristic")                 # offline only
detect(text, judge=Judge("anthropic", api_key="sk-ant-..."))   # hybrid with an explicit judge
detect(text, mode="ml")                        # ONNX classifier (needs the [ml] extra)
```

CLI: `which-ai essay.txt`, `cat essay.txt | which-ai --mode heuristic`, `which-ai --judge openai essay.txt`.

The returned dict follows [`spec/result.schema.json`](../../spec/result.schema.json). See the [project README](../../README.md) for the full output reference, modes, and accuracy caveats.
