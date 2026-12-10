# ML mode: training pipeline

The `ml` detection mode runs a fine-tuned transformer classifier exported to ONNX. Both packages load the
same model files, Python through onnxruntime and JS through transformers.js. **No pretrained model ships
yet.** Train one with the steps below, publish it, and point the packages at it.

```bash
pip install -r ml/requirements.txt

# 1. Collect a corpus: the same prompts answered by each provider, plus human text you have rights to
python ml/collect.py --model anthropic:claude-haiku-5-5 --model openai:gpt-4.1-mini \
    --model google:gemini-2.5-flash --per-model 3 --human-jsonl human.jsonl

# 2. Fine-tune (split by prompt so eval prompts are never seen in training)
python ml/train.py --data ml/data/corpus.jsonl --base distilroberta-base

# 3. Export to ONNX (+ int8 quantized) and publish to the Hugging Face Hub
python ml/export_onnx.py --push your-name/which-llm-detector
```

To use it:
- Python: `detect(text, mode="ml", ml={"model": "your-name/which-llm-detector"})`, or set `WHICH_LLM_ML_MODEL`
- JS: `detect(text, { mode: "ml", ml: { model: "your-name/which-llm-detector" } })`
- Web UI: enter the repo id in the "ML model" field

Data tips:
- Use **many prompts × several samples**. Labels must be provider ids from `spec/signatures.json`, plus `human`.
- Vary the system prompts and temperatures. Include short and long answers, and rewrites of human text.
- Balance the classes. Report per-class accuracy on held-out *prompts*, not held-out samples.
- Retrain when providers ship new models: style drifts between model generations.
- Check each provider's terms of use before publishing generated data or a model trained on it.

## Experiments

- [`experiments/tokenizer_fingerprint.py`](experiments/tokenizer_fingerprint.py) tests whether tokenizers can
  identify the provider, or tell AI from human text, using real RAID benchmark outputs.
  - **Provider: no.** A model's text was not more token-efficient under its own tokenizer: hit rates were
    at or below chance.
  - **AI vs human: only within a known domain.** A fixed threshold fails across domains, so it is not used
    as a heuristic signal.
