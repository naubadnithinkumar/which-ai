import { defineConfig } from "tsup";

export default defineConfig([
  // Library: ESM + CJS + type declarations
  { entry: { index: "src/index.ts" }, format: ["esm", "cjs"], dts: true, clean: true, target: "es2020" },
  // CLI (Node)
  {
    entry: { cli: "src/cli.ts" },
    format: ["cjs"],
    platform: "node",
    target: "node18",
    banner: { js: "#!/usr/bin/env node" },
  },
  // Browser global build: <script src=".../which-llm.global.js"> exposes window.WhichLLM
  {
    entry: { "which-llm": "src/index.ts" },
    format: ["iife"],
    globalName: "WhichLLM",
    platform: "browser",
    minify: true,
    target: "es2020",
  },
]);
