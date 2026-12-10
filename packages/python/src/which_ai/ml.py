"""ML mode: a fine-tuned transformer classifier exported to ONNX.

Optional dependencies: `pip install "which-llm[ml]"` (onnxruntime, tokenizers, huggingface_hub, numpy).
The model repo must contain `onnx/model.onnx`, `tokenizer.json` and `config.json` (with `id2label`
whose labels are provider ids plus `human`) — the same layout transformers.js uses, so one model
serves both the Python and JS packages. See ml/README.md for how to train and publish one.
"""
from __future__ import annotations

import json
import math
import os
from typing import Callable, Dict, Optional

MAX_TOKENS = 512
NO_MODEL_MESSAGE = (
    "No ML model configured. ML mode needs a trained classifier: pass ml={'model': '<hf repo id or local dir>'}, "
    "set WHICH_LLM_ML_MODEL, or pass ml=<callable>. See ml/README.md to train and publish one."
)

Classifier = Callable[[str], Dict[str, float]]


class MLUnavailableError(RuntimeError):
    pass


class OnnxClassifier:
    """Lazy-loading ONNX classifier. Call it like a function: clf(text) -> {label: prob}."""

    def __init__(self, model: Optional[str] = None, cache_dir: Optional[str] = None) -> None:
        resolved = model or os.environ.get("WHICH_LLM_ML_MODEL")
        if not resolved:
            raise MLUnavailableError(NO_MODEL_MESSAGE)
        self.model = resolved
        self.cache_dir = cache_dir
        self._session = None
        self._tokenizer = None
        self._labels: Dict[int, str] = {}

    def _load(self) -> None:
        if self._session is not None:
            return
        try:
            import numpy  # noqa: F401
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
        except ImportError as e:  # pragma: no cover - depends on environment
            raise MLUnavailableError(
                'ML mode needs optional dependencies: pip install "which-llm[ml]"'
            ) from e

        def fetch(name: str) -> str:
            if os.path.isdir(self.model):
                return os.path.join(self.model, name)
            try:
                return hf_hub_download(self.model, name, cache_dir=self.cache_dir)
            except Exception as e:  # pragma: no cover - network
                msg = str(e)
                hint = " (repo not found or private; check the repo id)" if any(
                    s in msg for s in ("401", "404", "RepositoryNotFound", "not found")) else ""
                raise MLUnavailableError(f"Could not download {name} from model repo {self.model!r}{hint}: {msg}") from e

        with open(fetch("config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        self._labels = {int(k): v for k, v in cfg["id2label"].items()}
        self._tokenizer = Tokenizer.from_file(fetch("tokenizer.json"))
        self._tokenizer.enable_truncation(MAX_TOKENS)
        self._session = ort.InferenceSession(fetch("onnx/model.onnx"), providers=["CPUExecutionProvider"])

    def __call__(self, text: str) -> Dict[str, float]:
        import numpy as np

        self._load()
        enc = self._tokenizer.encode(text)  # type: ignore[union-attr]
        feeds = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        }
        input_names = {i.name for i in self._session.get_inputs()}  # type: ignore[union-attr]
        feeds = {k: v for k, v in feeds.items() if k in input_names}
        logits = self._session.run(None, feeds)[0][0]  # type: ignore[union-attr]
        m = max(logits)
        exps = [math.exp(float(x) - m) for x in logits]
        total = sum(exps)
        return {self._labels[i]: e / total for i, e in enumerate(exps)}


_default: Optional[OnnxClassifier] = None


def default_classifier() -> OnnxClassifier:
    global _default
    if _default is None:
        _default = OnnxClassifier()
    return _default
