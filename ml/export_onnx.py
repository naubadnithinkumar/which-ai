"""Export the fine-tuned model to ONNX in the layout both packages load, and optionally publish it.

  python ml/export_onnx.py --model ml/out/model --out ml/out/onnx [--push your-hf-user/which-llm-detector]

Output layout (what transformers.js and which_llm.ml.OnnxClassifier expect):
  config.json        (with id2label)
  tokenizer.json
  onnx/model.onnx
  onnx/model_quantized.onnx   (int8, smaller; transformers.js picks it by default in the browser)
"""
from __future__ import annotations

import argparse
import pathlib
import shutil

from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ml/out/model")
    ap.add_argument("--out", default="ml/out/onnx")
    ap.add_argument("--push", help="Hugging Face repo id to upload to")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    tmp = out / "_export"
    ort_model = ORTModelForSequenceClassification.from_pretrained(args.model, export=True)
    ort_model.save_pretrained(tmp)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(out)

    (out / "onnx").mkdir(parents=True, exist_ok=True)
    shutil.copy(tmp / "model.onnx", out / "onnx" / "model.onnx")
    shutil.copy(tmp / "config.json", out / "config.json")

    quantizer = ORTQuantizer.from_pretrained(tmp)
    quantizer.quantize(save_dir=tmp / "q", quantization_config=AutoQuantizationConfig.avx2(is_static=False))
    q = next((tmp / "q").glob("*.onnx"))
    shutil.copy(q, out / "onnx" / "model_quantized.onnx")
    shutil.rmtree(tmp)
    print(f"exported to {out}")

    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push, exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.push)
        print(f"pushed to https://huggingface.co/{args.push}")
        print(f"use it with: WHICH_LLM_ML_MODEL={args.push}  or  detect(text, mode='ml', ml={{'model': '{args.push}'}})")


if __name__ == "__main__":
    main()
