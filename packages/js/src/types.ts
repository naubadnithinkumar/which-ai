export type Mode = "hybrid" | "heuristic" | "ml";
export type ModeUsed = "heuristic" | "judge" | "ml";
export type JudgeProvider = "anthropic" | "openai" | "google";

export interface Candidate {
  provider_id: string;
  provider: string;
  family: string;
  confidence: number;
  score?: number;
}

export interface Evidence {
  source: ModeUsed;
  signal: string;
  provider?: string | null;
  weight: number;
  ai_weight?: number;
  count?: number;
  match?: string | null;
  /** [start, end) offsets into the input, in JS string (UTF-16) units. */
  spans?: [number, number][];
  detail?: string;
}

export interface Stats {
  chars: number;
  words: number;
  sentences: number;
  avg_sentence_len: number;
  sentence_len_cv: number;
  em_dash_per_100w: number;
  bullet_ratio: number;
  heading_count: number;
  bold_count: number;
  emoji_count: number;
  emoji_heading_count: number;
  bold_line_count: number;
  type_token_ratio: number;
  [k: string]: number;
}

export interface DetectionResult {
  schema_version: "1.0";
  mode: Mode;
  modes_used: ModeUsed[];
  ai_generated: { probability: number; label: "likely_ai" | "uncertain" | "likely_human" };
  top: Candidate | null;
  candidates: Candidate[];
  evidence: Evidence[];
  stats: Stats;
  warnings: string[];
}

export interface JudgeConfig {
  provider?: JudgeProvider;
  apiKey?: string;
  model?: string;
  baseUrl?: string;
  /** Request timeout in milliseconds (default 60000). */
  timeoutMs?: number;
  headers?: Record<string, string>;
  /** Custom fetch (tests, proxies). Defaults to globalThis.fetch. */
  fetch?: typeof fetch;
}

/** text -> { label: probability }, labels are provider ids plus "human". */
export type Classifier = (text: string) => Promise<Record<string, number>> | Record<string, number>;

export interface MLConfig {
  /** Hugging Face repo id (transformers.js layout). */
  model?: string;
  /** Bring your own classifier instead of the ONNX model. */
  classifier?: Classifier;
  /** Inject the @huggingface/transformers module (e.g. loaded from a CDN in the browser). */
  transformers?: { pipeline: (...args: any[]) => Promise<any> };
}

export interface DetectOptions {
  mode?: Mode;
  /** Judge for hybrid mode. `false` disables it. */
  judge?: JudgeConfig | false;
  ml?: MLConfig;
}
