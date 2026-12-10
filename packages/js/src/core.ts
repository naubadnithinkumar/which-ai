import { aiLabel, runHeuristic, type HeuristicResult } from "./heuristic";
import { JudgeError, resolveJudge, runJudge, type JudgeVerdict } from "./judge";
import { getClassifier } from "./ml";
import { PROVIDERS, SCHEMA_VERSION, round4 } from "./spec";
import { computeStats } from "./stats";
import type { Candidate, Classifier, DetectOptions, DetectionResult, Evidence, Mode, ModeUsed, Stats } from "./types";

export const MODES: Mode[] = ["hybrid", "heuristic", "ml"];
const HEURISTIC_WEIGHT = 0.4;
const JUDGE_WEIGHT = 0.6;
const SHORT_TEXT_WORDS = 50;

function commonWarnings(stats: Stats): string[] {
  return stats.words < SHORT_TEXT_WORDS
    ? [`Short text (${stats.words} words): attribution is unreliable below ~${SHORT_TEXT_WORDS} words.`]
    : [];
}

function finish(
  mode: Mode,
  modesUsed: ModeUsed[],
  candidates: Candidate[],
  hasSignal: boolean,
  aiP: number,
  evidence: Evidence[],
  stats: Stats,
  warnings: string[],
): DetectionResult {
  candidates = [...candidates].sort((a, b) => b.confidence - a.confidence);
  const top = candidates.length && hasSignal ? { ...candidates[0] } : null;
  if (!top) warnings.push("No provider-specific fingerprints found; provider attribution is not possible from this text.");
  else if (top.confidence < 0.4) warnings.push("Weak provider signal; treat the top provider as a guess.");
  const p = round4(aiP);
  return {
    schema_version: SCHEMA_VERSION,
    mode,
    modes_used: modesUsed,
    ai_generated: { probability: p, label: aiLabel(p) },
    top,
    candidates,
    evidence,
    stats,
    warnings,
  };
}

function validate(text: unknown, mode: unknown): asserts text is string {
  if (typeof text !== "string") throw new TypeError("text must be a string");
  if (!MODES.includes(mode as Mode)) throw new RangeError(`mode must be one of ${MODES.join(", ")}, got ${String(mode)}`);
}

function heuristicResult(mode: Mode, h: HeuristicResult, stats: Stats, warnings: string[]) {
  return finish(mode, ["heuristic"], h.candidates, h.hasProviderSignal, h.aiProbability, h.evidence, stats, warnings);
}

/** Offline, synchronous, heuristic-only detection. */
export function detectSync(text: string): DetectionResult {
  validate(text, "heuristic");
  const stats = computeStats(text);
  return heuristicResult("heuristic", runHeuristic(text, stats), stats, commonWarnings(stats));
}

/**
 * Guess which LLM provider/model wrote `text`.
 *  - mode "hybrid" (default): heuristic + LLM judge when an API key is available, else heuristic only.
 *  - mode "heuristic": offline fingerprinting only.
 *  - mode "ml": ONNX classifier via transformers.js (optional peer dependency).
 */
export async function detect(text: string, options: DetectOptions = {}): Promise<DetectionResult> {
  const mode = options.mode ?? "hybrid";
  validate(text, mode);
  const stats = computeStats(text);
  const warnings = commonWarnings(stats);

  if (mode === "ml") return detectML(text, stats, warnings, await getClassifier(options.ml));

  const h = runHeuristic(text, stats);
  if (mode === "hybrid") {
    const j = resolveJudge(options.judge);
    if (!j || !j.apiKey) {
      warnings.push(
        "Hybrid mode: no judge API key configured, so only the heuristic engine ran. Pass options.judge or set WHICH_LLM_JUDGE_KEY.",
      );
    } else {
      try {
        const verdict = await runJudge(text, j);
        return blend(h, verdict, stats, warnings);
      } catch (e) {
        if (!(e instanceof JudgeError)) throw e;
        warnings.push(`Hybrid mode: judge failed (${e.message}); falling back to heuristic only.`);
      }
    }
  }
  return heuristicResult(mode, h, stats, warnings);
}

function blend(h: HeuristicResult, v: JudgeVerdict, stats: Stats, warnings: string[]): DetectionResult {
  warnings.push(...v.warnings);
  const candidates = h.candidates.map((c) => ({
    ...c,
    family: c.provider_id === v.provider_id && v.family ? v.family : c.family,
    confidence: round4(HEURISTIC_WEIGHT * c.confidence + JUDGE_WEIGHT * v.distribution[c.provider_id]),
  }));
  const aiP = HEURISTIC_WEIGHT * h.aiProbability + JUDGE_WEIGHT * v.ai_probability;
  const evidence: Evidence[] = [
    ...h.evidence,
    {
      source: "judge",
      signal: `judge:${v.provider}:${v.model}`,
      provider: v.provider_id,
      weight: round4(v.confidence),
      ai_weight: round4(v.ai_probability),
      match: typeof v.raw_provider === "string" ? v.raw_provider : null,
      detail: v.reasons.join("; "),
    },
  ];
  return finish("hybrid", ["heuristic", "judge"], candidates, h.hasProviderSignal || v.provider_id !== null, aiP, evidence, stats, warnings);
}

async function detectML(text: string, stats: Stats, warnings: string[], classifier: Classifier): Promise<DetectionResult> {
  const probs = await classifier(text);
  const aiP = 1 - (Number(probs.human) || 0);
  const raw = PROVIDERS.map((p) => Math.max(0, Number(probs[p.id]) || 0));
  const total = raw.reduce((a, b) => a + b, 0);
  const candidates: Candidate[] = PROVIDERS.map((p, i) => ({
    provider_id: p.id,
    provider: p.name,
    family: p.default_family,
    confidence: round4(total > 0 ? raw[i] / total : 1 / PROVIDERS.length),
  }));
  const ids = new Set(PROVIDERS.map((p) => p.id));
  const unknown = Object.keys(probs).filter((k) => !ids.has(k) && k !== "human").sort();
  if (unknown.length) warnings.push(`ML model returned labels not in the provider list (ignored): ${unknown.join(", ")}`);
  const sorted = Object.entries(probs).sort((a, b) => b[1] - a[1]);
  const topLabel = sorted.length ? sorted[0][0] : null;
  const evidence: Evidence[] = [
    {
      source: "ml",
      signal: "ml:classifier",
      provider: topLabel && ids.has(topLabel) ? topLabel : null,
      weight: round4(raw.length ? Math.max(...raw) : 0),
      ai_weight: round4(aiP),
      match: topLabel,
      detail: sorted.map(([k, v]) => `${k}=${v.toFixed(3)}`).join(", "),
    },
  ];
  return finish("ml", ["ml"], candidates, total > 0 && aiP >= 0.3, aiP, evidence, stats, warnings);
}
