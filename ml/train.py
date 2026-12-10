"""Fine-tune a small transformer to classify text by provider (+ "human").

  pip install -r ml/requirements.txt
  python ml/train.py --data ml/data/corpus.jsonl --base distilroberta-base --out ml/out/model

Splits by prompt_id so the same prompt never appears in both train and eval (avoids topic leakage).
Labels are written into config.json id2label, which both packages read at inference time.
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="ml/data/corpus.jsonl")
    ap.add_argument("--base", default="distilroberta-base")
    ap.add_argument("--out", default="ml/out/model")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--eval-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    labels = sorted({r["label"] for r in rows})
    label2id = {l: i for i, l in enumerate(labels)}

    random.seed(args.seed)
    prompt_ids = sorted({r["prompt_id"] for r in rows if r["prompt_id"] is not None})
    random.shuffle(prompt_ids)
    eval_prompts = set(prompt_ids[: max(1, int(len(prompt_ids) * args.eval_frac))])

    def is_eval(r: dict) -> bool:
        if r["prompt_id"] is None:  # human rows: random split
            return random.random() < args.eval_frac
        return r["prompt_id"] in eval_prompts

    train = [r for r in rows if not is_eval(r)]
    evals = [r for r in rows if is_eval(r)]
    print(f"labels={labels} train={len(train)} eval={len(evals)}")

    tok = AutoTokenizer.from_pretrained(args.base)

    def encode(batch):
        enc = tok(batch["text"], truncation=True, max_length=512)
        enc["labels"] = [label2id[l] for l in batch["label"]]
        return enc

    ds_train = Dataset.from_list(train).map(encode, batched=True, remove_columns=["text", "label", "model", "prompt_id"])
    ds_eval = Dataset.from_list(evals).map(encode, batched=True, remove_columns=["text", "label", "model", "prompt_id"])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=label2id)

    def metrics(p):
        preds = np.argmax(p.predictions, axis=-1)
        acc = float((preds == p.label_ids).mean())
        per = {f"acc_{labels[i]}": float((preds[p.label_ids == i] == i).mean())
               for i in range(len(labels)) if (p.label_ids == i).any()}
        return {"accuracy": acc, **per}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir=args.out + "-ckpt", num_train_epochs=args.epochs,
                               per_device_train_batch_size=16, per_device_eval_batch_size=32,
                               learning_rate=3e-5, eval_strategy="epoch", save_strategy="no",
                               seed=args.seed, report_to=[]),
        train_dataset=ds_train, eval_dataset=ds_eval, tokenizer=tok,
        data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
    )
    trainer.train()
    print(trainer.evaluate())
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)


if __name__ == "__main__":
    main()
