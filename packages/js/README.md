# which-ai (JavaScript / TypeScript)

> **Experimental.** Results are estimates, not proof. Don't use them to judge a person's work.

Guess which LLM provider/model generated a piece of text. No runtime dependencies. Works in Node 18+,
browsers, Deno, Bun and edge runtimes.

```bash
npm install which-ai
npm install @huggingface/transformers   # only for mode: "ml"
```

```ts
import { detect, detectSync } from "which-ai";

await detect(text);                                               // hybrid (default)
detectSync(text);                                                 // heuristic, synchronous, offline
await detect(text, { judge: { provider: "anthropic", apiKey } }); // hybrid with an LLM judge
await detect(text, { mode: "ml", ml: { model: "you/which-ai-detector" } });
```

Browser, without a bundler:

```html
<script src="https://unpkg.com/which-ai/dist/which-ai.global.js"></script>
<script> WhichAI.detect(text).then((r) => console.log(r.top)); </script>
```

CLI: `npx which-ai essay.txt`, `cat essay.txt | npx which-ai --mode heuristic`.

The result follows [`spec/result.schema.json`](https://github.com/naubadnithinkumar/which-llm/blob/main/spec/result.schema.json). TypeScript types are exported (`DetectionResult`, `DetectOptions`, …).
See the [project README](https://github.com/naubadnithinkumar/which-llm#readme) for the full reference and accuracy caveats.
