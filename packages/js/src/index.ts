export { detect, detectSync, MODES } from "./core";
export { JudgeError, DEFAULT_JUDGE_MODELS, buildPrompt } from "./judge";
export { MLUnavailableError } from "./ml";
export { PROVIDERS, SPEC as SIGNATURES } from "./spec";
export { computeStats } from "./stats";
export type * from "./types";
export const VERSION = "0.1.0";
