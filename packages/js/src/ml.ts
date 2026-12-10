// ML mode: a fine-tuned transformer classifier (ONNX) run through transformers.js.
// Optional peer dependency: npm i @huggingface/transformers
// The model repo uses the transformers.js layout (onnx/model.onnx, tokenizer.json, config.json with
// id2label = provider ids + "human"), the same files the Python package loads.
import type { Classifier, MLConfig } from "./types";


export class MLUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "MLUnavailableError";
  }
}

const cache = new Map<string, Promise<Classifier>>();

async function loadTransformers(cfg: MLConfig) {
  if (cfg.transformers) return cfg.transformers;
  const name = "@huggingface/transformers"; // variable keeps bundlers from resolving it eagerly
  try {
    return (await import(/* @vite-ignore */ /* webpackIgnore: true */ name)) as { pipeline: (...a: any[]) => Promise<any> };
  } catch {
    throw new MLUnavailableError(
      'ML mode needs the optional peer dependency: npm i @huggingface/transformers (or pass ml.transformers / ml.classifier)',
    );
  }
}

export const NO_MODEL_MESSAGE =
  "No ML model configured. ML mode needs a trained classifier: pass ml.model (a Hugging Face repo id), " +
  "set WHICH_LLM_ML_MODEL, or pass ml.classifier. See ml/README.md to train and publish one.";

export function getClassifier(cfg: MLConfig = {}): Promise<Classifier> {
  if (cfg.classifier) return Promise.resolve(cfg.classifier);
  const model = cfg.model || (typeof process !== "undefined" ? process.env?.WHICH_LLM_ML_MODEL : undefined);
  if (!model) return Promise.reject(new MLUnavailableError(NO_MODEL_MESSAGE));
  if (!cache.has(model)) {
    const p = (async () => {
      const { pipeline } = await loadTransformers(cfg);
      let clf: any;
      try {
        clf = await pipeline("text-classification", model);
      } catch (e) {
        const msg = (e as Error).message;
        const hint = /401|404|Unauthorized|not found/i.test(msg) ? " (repo not found or private; check the repo id)" : "";
        throw new MLUnavailableError(`Could not load ML model "${model}"${hint}: ${msg}`);
      }
      return async (text: string) => {
        const out: { label: string; score: number }[] = await clf(text, { top_k: null, truncation: true });
        return Object.fromEntries(out.map((o) => [o.label, o.score]));
      };
    })();
    p.catch(() => cache.delete(model));
    cache.set(model, p);
  }
  return cache.get(model)!;
}
