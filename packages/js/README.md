# which-llm (JavaScript / TypeScript)

Guess which LLM provider/model generated a piece of text. No runtime dependencies. Works in Node 18+,
browsers, Deno, Bun and edge runtimes.

```bash
npm install which-llm
npm install @huggingface/transformers   # only for mode: "ml"
```

```ts
import { detect, detectSync } from "which-llm";

await detect(text);                                               // hybrid (default)
detectSync(text);                                                 // heuristic, synchronous, offline
await detect(text, { judge: { provider: "anthropic", apiKey } }); // hybrid with an LLM judge
await detect(text, { mode: "ml", ml: { model: "you/which-llm-detector" } });
```

Browser, without a bundler:

```html
<script src="https://unpkg.com/which-llm/dist/which-llm.global.js"></script>
<script> WhichLLM.detect(text).then((r) => console.log(r.top)); </script>
```

CLI: `npx which-llm essay.txt`, `cat essay.txt | npx which-llm --mode heuristic`.

The result follows [`spec/result.schema.json`](../../spec/result.schema.json). TypeScript types are exported (`DetectionResult`, `DetectOptions`, …).
See the [project README](../../README.md) for the full reference and accuracy caveats.
