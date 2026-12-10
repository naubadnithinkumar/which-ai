// Offline fingerprinting engine. Must stay numerically identical to packages/python/src/which_llm/heuristic.py.
import { PROVIDERS, SPEC, round4, type SignalSpec } from "./spec";
import type { Candidate, DetectionResult, Evidence, Stats } from "./types";

export const AI_BIAS = 0.5;
const MAX_SPANS = 5;

const OPS: Record<string, (a: number, b: number) => boolean> = {
  ">=": (a, b) => a >= b,
  "<=": (a, b) => a <= b,
  ">": (a, b) => a > b,
  "<": (a, b) => a < b,
  "==": (a, b) => a === b,
};

let compiled: [SignalSpec, RegExp | null][] | null = null;
function signals(): [SignalSpec, RegExp | null][] {
  if (!compiled) {
    compiled = SPEC.signals.map((s) => [s, s.type === "regex" ? new RegExp(s.pattern!, (s.flags ?? "") + "g") : null]);
  }
  return compiled;
}

export function softmax(scores: number[]): number[] {
  const m = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(s - m));
  let total = 0;
  for (const e of exps) total += e;
  return exps.map((e) => e / total);
}

export function aiLabel(p: number): DetectionResult["ai_generated"]["label"] {
  if (p >= 0.7) return "likely_ai";
  if (p <= 0.3) return "likely_human";
  return "uncertain";
}

export interface HeuristicResult {
  candidates: Candidate[];
  hasProviderSignal: boolean;
  aiProbability: number;
  aiScore: number;
  evidence: Evidence[];
}

export function runHeuristic(text: string, stats: Stats): HeuristicResult {
  const scores: Record<string, number> = {};
  const familyScores: Record<string, Map<string, number>> = {};
  for (const p of PROVIDERS) {
    scores[p.id] = 0;
    familyScores[p.id] = new Map();
  }
  let aiScore = 0;
  const evidence: Evidence[] = [];

  for (const [sig, rx] of signals()) {
    let count: number;
    let hits: number;
    let matchText: string | null = null;
    let spans: [number, number][] = [];
    if (rx) {
      const matches = Array.from(text.matchAll(rx));
      count = matches.length;
      if (count === 0) continue;
      hits = Math.min(count, sig.max_hits ?? 1);
      matchText = matches[0][0];
      spans = matches.slice(0, MAX_SPANS).map((m) => [m.index!, m.index! + m[0].length]);
    } else {
      if (!sig.when!.every((c) => OPS[c.op](stats[c.stat], c.value))) continue;
      count = 1;
      hits = 1;
    }

    const w = (sig.weight ?? 0) * hits;
    const a = (sig.ai ?? 0) * hits;
    const pid = sig.provider ?? null;
    if (pid) {
      scores[pid] += w;
      if (sig.family) {
        const fam = familyScores[pid];
        fam.set(sig.family, (fam.get(sig.family) ?? 0) + w);
      }
    }
    aiScore += a;

    const ev: Evidence = {
      source: "heuristic",
      signal: sig.id,
      provider: pid,
      weight: round4(w),
      ai_weight: round4(a),
      count,
      match: matchText,
    };
    if (spans.length) ev.spans = spans;
    evidence.push(ev);
  }

  const probs = softmax(PROVIDERS.map((p) => scores[p.id]));
  const candidates: Candidate[] = PROVIDERS.map((p, i) => {
    let family = p.default_family;
    let best = -Infinity;
    for (const [f, s] of familyScores[p.id]) {
      if (s > best) {
        best = s;
        if (s > 0) family = f;
      }
    }
    return {
      provider_id: p.id,
      provider: p.name,
      family,
      confidence: round4(probs[i]),
      score: round4(scores[p.id]),
    };
  });
  candidates.sort((a, b) => b.confidence - a.confidence);

  const aiP = 1 / (1 + Math.exp(-(aiScore - AI_BIAS)));
  return {
    candidates,
    hasProviderSignal: Math.max(...Object.values(scores)) > 0,
    aiProbability: round4(aiP),
    aiScore: round4(aiScore),
    evidence,
  };
}
