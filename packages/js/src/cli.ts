// which-llm [--mode hybrid|heuristic|ml] [--judge anthropic|openai|google] [--judge-model M] [--ml-model M] [--compact] [FILE|-]
import { readFileSync } from "node:fs";
import { detect, MODES } from "./core";
import type { JudgeProvider, Mode } from "./types";

const HELP = `Usage: which-llm [options] [FILE|-]

Guess which LLM provider/model wrote a text. Reads stdin when FILE is - or omitted.

Options:
  --mode <hybrid|heuristic|ml>        detection mode (default: hybrid)
  --judge <anthropic|openai|google>   judge provider for hybrid mode (key: WHICH_LLM_JUDGE_KEY or provider env var)
  --judge-model <id>                  override the judge model
  --ml-model <repo>                   Hugging Face repo for ml mode
  --compact                           single-line JSON
  -h, --help                          show this help`;

async function main(argv: string[]): Promise<number> {
  const opts: Record<string, string | boolean> = {};
  let file = "-";
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "-h" || a === "--help") {
      console.log(HELP);
      return 0;
    }
    if (a === "--compact") opts.compact = true;
    else if (a.startsWith("--")) {
      const v = argv[++i];
      if (v === undefined) throw new Error(`Missing value for ${a}`);
      opts[a.slice(2)] = v;
    } else file = a;
  }
  const mode = (opts.mode as Mode) ?? "hybrid";
  if (!MODES.includes(mode)) throw new Error(`--mode must be one of ${MODES.join(", ")}`);
  const text = readFileSync(file === "-" ? 0 : file, "utf8");
  const result = await detect(text, {
    mode,
    judge: opts.judge ? { provider: opts.judge as JudgeProvider, model: opts["judge-model"] as string | undefined } : undefined,
    ml: opts["ml-model"] ? { model: opts["ml-model"] as string } : undefined,
  });
  console.log(JSON.stringify(result, null, opts.compact ? undefined : 2));
  return 0;
}

main(process.argv.slice(2)).then(
  (code) => process.exit(code),
  (err) => {
    console.error(`which-llm: ${err.message}`);
    process.exit(1);
  },
);
