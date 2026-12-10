import signatures from "./signatures.json";

export const SCHEMA_VERSION = "1.0" as const;

export interface ProviderSpec {
  id: string;
  name: string;
  default_family: string;
  aliases?: string[];
}

export interface Condition {
  stat: string;
  op: ">=" | "<=" | ">" | "<" | "==";
  value: number;
}

export interface SignalSpec {
  id: string;
  type: "regex" | "stat";
  pattern?: string;
  flags?: string;
  when?: Condition[];
  provider?: string;
  family?: string;
  weight?: number;
  ai?: number;
  max_hits?: number;
}

export interface SignatureSpec {
  version: string;
  providers: ProviderSpec[];
  signals: SignalSpec[];
}

export const SPEC = signatures as unknown as SignatureSpec;
export const PROVIDERS: ProviderSpec[] = SPEC.providers;

/** Half-up rounding to 4 decimals, identical to the Python implementation. */
export function round4(x: number): number {
  return Math.floor(x * 10000 + 0.5) / 10000;
}

/** Map a free-form provider name ('OpenAI', 'claude', 'gpt-4o') to a provider id, or null. */
export function resolveProviderId(name: unknown): string | null {
  if (typeof name !== "string") return null;
  const n = name.trim().toLowerCase();
  if (!n) return null;
  for (const p of PROVIDERS) if (n === p.id || n === p.name.toLowerCase()) return p.id;
  for (const p of PROVIDERS) {
    for (const alias of [p.id, p.name.toLowerCase(), ...(p.aliases ?? [])]) if (n.includes(alias)) return p.id;
  }
  return null;
}
