# which-llm (Python)

Guess which LLM provider/model generated a piece of text. Zero dependencies by default.

```bash
pip install which-llm            # heuristic + hybrid (judge) modes
pip install "which-llm[ml]"      # adds the ONNX classifier mode
```

```python
from which_llm import detect, Judge

detect(text)                                   # hybrid (default): heuristic, plus judge if WHICH_LLM_JUDGE_KEY is set
detect(text, mode="heuristic")                 # offline only
detect(text, judge=Judge("anthropic", api_key="sk-ant-..."))   # hybrid with an explicit judge
detect(text, mode="ml")                        # ONNX classifier (needs the [ml] extra)
```

CLI: `which-llm essay.txt`, `cat essay.txt | which-llm --mode heuristic`, `which-llm --judge openai essay.txt`.

The returned dict follows [`spec/result.schema.json`](../../spec/result.schema.json). See the [project README](../../README.md) for the full output reference, modes, and accuracy caveats.
