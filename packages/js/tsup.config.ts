import { defineConfig } from "tsup";

export default defineConfig([
  // Library: ESM + CJS + type declarations
  { entry: { index: "src/index.ts" }, format: ["esm", "cjs"], dts: true, target: "es2020" },
  // CLI (Node)
  {
    entry: { cli: "src/cli.ts" },
    format: ["cjs"],
    platform: "node",
    target: "node18",
    banner: { js: "#!/usr/bin/env node" },
  },
  // Browser global build: <script src=".../which-ai.global.js"> exposes window.WhichAI
  {
    entry: { "which-ai": "src/index.ts" },
    format: ["iife"],
    globalName: "WhichAI",
    platform: "browser",
    minify: true,
    target: "es2020",
  },
]);
