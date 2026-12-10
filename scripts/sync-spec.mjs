#!/usr/bin/env node
// Copies spec/signatures.json into both packages so each ships its own copy.
// Run automatically by `npm run build` (JS) and before `python -m build` (see Makefile).
import { copyFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(root, "spec", "signatures.json");
const targets = [
  join(root, "packages", "js", "src", "signatures.json"),
  join(root, "packages", "python", "src", "which_llm", "data", "signatures.json"),
];
for (const t of targets) {
  mkdirSync(dirname(t), { recursive: true });
  copyFileSync(src, t);
  console.log(`synced ${t.slice(root.length + 1)}`);
}
