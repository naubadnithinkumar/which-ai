import { readFileSync } from "node:fs";
import { join } from "node:path";
import Ajv2020 from "ajv/dist/2020";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { buildPrompt, detect, detectSync } from "../src/index";

const ROOT = join(__dirname, "..", "..", "..");
const schema = JSON.parse(readFileSync(join(ROOT, "spec", "result.schema.json"), "utf8"));
const cases: { id: string; text: string; expected_top: string | null; expected_label: string }[] = JSON.parse(
  readFileSync(join(ROOT, "spec", "fixtures", "cases.json"), "utf8"),
);
const validate = new Ajv2020({ strict: false }).compile(schema);

function check(r: unknown) {
  const ok = validate(r);
  if (!ok) throw new Error(JSON.stringify(validate.errors, null, 2));
}

const ENV_KEYS = ["WHICH_LLM_JUDGE_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "WHICH_LLM_JUDGE_PROVIDER"];
const saved: Record<string, string | undefined> = {};
beforeEach(() => {
  for (const k of ENV_KEYS) {
    saved[k] = process.env[k];
    delete process.env[k];
  }
});
afterEach(() => {
  for (const k of ENV_KEYS) if (saved[k] !== undefined) process.env[k] = saved[k];
});

describe("heuristic fixtures", () => {
  for (const c of cases) {
    it(c.id, async () => {
      const r = await detect(c.text, { mode: "heuristic" });
      check(r);
      expect(r.top?.provider_id ?? null).toBe(c.expected_top);
      expect(r.ai_generated.label).toBe(c.expected_label);
      expect(detectSync(c.text)).toEqual(r);
    });
  }
});

function fakeFetch(reply: unknown, status = 200) {
  return vi.fn(async (_url: string, _init: any) => new Response(JSON.stringify(reply), { status }));
}

describe("hybrid", () => {
  it("falls back to heuristic without a key", async () => {
    const r = await detect(cases[0].text);
    check(r);
    expect(r.modes_used).toEqual(["heuristic"]);
    expect(r.warnings.some((w) => w.includes("no judge API key"))).toBe(true);
  });

  it("blends an Anthropic judge verdict", async () => {
    const f = fakeFetch({
      stop_reason: "end_turn",
      content: [
        { type: "thinking", thinking: "" },
        { type: "text", text: '{"ai_generated_probability":0.9,"provider":"anthropic","family":"Claude Sonnet","confidence":0.8,"reasons":["hedging"]}' },
      ],
    });
    const r = await detect(cases[1].text, { judge: { provider: "anthropic", apiKey: "k", fetch: f as any } });
    check(r);
    expect(r.modes_used).toEqual(["heuristic", "judge"]);
    expect(r.top?.provider_id).toBe("anthropic");
    expect(r.top?.family).toBe("Claude Sonnet");
    const [url, init] = f.mock.calls[0];
    expect(url).toBe("https://api.anthropic.com/v1/messages");
    expect(init.headers["x-api-key"]).toBe("k");
    expect(JSON.parse(init.body).model).toBe("claude-haiku-5-5");
  });

  it("parses an OpenAI judge verdict", async () => {
    const f = fakeFetch({ choices: [{ message: { content: '{"provider":"OpenAI","confidence":0.7,"ai_generated_probability":0.95,"reasons":[]}' } }] });
    const r = await detect(cases[0].text, { judge: { provider: "openai", apiKey: "k", fetch: f as any } });
    check(r);
    expect(r.top?.provider_id).toBe("openai");
  });

  it("parses a Google judge verdict", async () => {
    const f = fakeFetch({ candidates: [{ content: { parts: [{ text: '{"provider":"gemini","confidence":0.7,"ai_generated_probability":0.95,"reasons":[]}' }] } }] });
    const r = await detect(cases[2].text, { judge: { provider: "google", apiKey: "k", fetch: f as any } });
    check(r);
    expect(r.top?.provider_id).toBe("google");
  });

  it("ignores a low-confidence judge pick", async () => {
    const f = fakeFetch({ choices: [{ message: { content: '{"provider":"openai","confidence":0.35,"ai_generated_probability":0.8,"reasons":[]}' } }] });
    const r = await detect(cases[1].text, { judge: { provider: "openai", apiKey: "k", fetch: f as any } });
    check(r);
    expect(r.top?.provider_id).toBe("anthropic");
    expect(r.warnings.some((w) => w.includes("low confidence"))).toBe(true);
  });

  it("rotates providers in the prompt", () => {
    const first = (p: string) => p.split("Candidate provider ids")[1].split("\n")[1];
    expect(first(buildPrompt("x"))).not.toBe(first(buildPrompt("xy")));
    expect(buildPrompt("x")).toContain("NOT evidence");
  });

  it("falls back when the judge errors", async () => {
    const f = fakeFetch({ error: "bad key" }, 401);
    const r = await detect(cases[0].text, { judge: { provider: "anthropic", apiKey: "bad", fetch: f as any } });
    check(r);
    expect(r.modes_used).toEqual(["heuristic"]);
    expect(r.warnings.some((w) => w.includes("judge failed") && w.includes("401"))).toBe(true);
  });

  it("can be disabled", async () => {
    process.env.WHICH_LLM_JUDGE_KEY = "k";
    const r = await detect(cases[0].text, { judge: false });
    expect(r.modes_used).toEqual(["heuristic"]);
  });
});

describe("ml", () => {
  it("uses an injected classifier", async () => {
    const r = await detect(cases[2].text, {
      mode: "ml",
      ml: { classifier: () => ({ google: 0.7, openai: 0.1, anthropic: 0.05, human: 0.15 }) },
    });
    check(r);
    expect(r.modes_used).toEqual(["ml"]);
    expect(r.top?.provider_id).toBe("google");
    expect(r.ai_generated.probability).toBeCloseTo(0.85);
  });

  it("fails clearly when no model is configured", async () => {
    delete process.env.WHICH_LLM_ML_MODEL;
    const pipeline = vi.fn();
    await expect(detect(cases[0].text, { mode: "ml", ml: { transformers: { pipeline } } })).rejects.toThrow(/No ML model configured/);
    expect(pipeline).not.toHaveBeenCalled();
  });

  it("explains a missing model repo", async () => {
    const pipeline = vi.fn(async () => { throw new Error("Unauthorized access to file: 401"); });
    await expect(detect(cases[0].text, { mode: "ml", ml: { transformers: { pipeline }, model: "nope/missing" } })).rejects.toThrow(/repo not found or private/);
  });

  it("uses an injected transformers module", async () => {
    const pipeline = vi.fn(async () => async () => [
      { label: "deepseek", score: 0.8 },
      { label: "human", score: 0.2 },
    ]);
    const r = await detect(cases[3].text, { mode: "ml", ml: { transformers: { pipeline }, model: "x/y" } });
    check(r);
    expect(pipeline).toHaveBeenCalledWith("text-classification", "x/y");
    expect(r.top?.provider_id).toBe("deepseek");
  });
});

describe("validation", () => {
  it("rejects bad input", async () => {
    await expect(detect(123 as any)).rejects.toThrow(TypeError);
    await expect(detect("x", { mode: "magic" as any })).rejects.toThrow(RangeError);
  });
  it("handles empty text", () => {
    const r = detectSync("");
    check(r);
    expect(r.top).toBeNull();
    expect(r.stats.words).toBe(0);
  });
});
