"""which-llm: guess which LLM provider/model generated a piece of text.

    >>> from which_llm import detect
    >>> result = detect("Certainly! Let's delve into ...", mode="heuristic")
    >>> result["top"]["provider"]
    'OpenAI'
"""
from .core import MODES, detect
from .judge import Judge, JudgeError
from .ml import MLUnavailableError, OnnxClassifier

__version__ = "0.1.0"
__all__ = ["detect", "Judge", "JudgeError", "OnnxClassifier", "MLUnavailableError", "MODES", "__version__"]
