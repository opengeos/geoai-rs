#!/usr/bin/env node
// Builds crates/geoai-wasm into js/pkg via wasm-pack and copies LICENSE into js/.

import { execFileSync } from "node:child_process";
import { copyFileSync, rmSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, "..");
const crateDir = resolve(repoRoot, "crates/geoai-wasm");
const target = process.argv[2] || "web";
const profile = process.argv[3] || "wasm-release";
const outDir = resolve(here, "pkg");

const args = [
  "build",
  "--target",
  target,
  "--out-dir",
  outDir,
  "--out-name",
  "geoai_wasm",
];
if (profile === "dev") {
  args.push("--profile", "wasm-dev");
} else {
  args.push("--profile", profile);
}
args.push(crateDir);

execFileSync("wasm-pack", args, { stdio: "inherit" });
// wasm-pack writes pkg/.gitignore containing `*`, which causes `npm pack` to silently
// exclude the compiled WebAssembly files in pkg/ when packaging `js/`. Remove it along
// with wasm-pack's nested pkg/package.json.
rmSync(resolve(outDir, ".gitignore"), { force: true });
rmSync(resolve(outDir, "package.json"), { force: true });
copyFileSync(resolve(repoRoot, "LICENSE"), resolve(here, "LICENSE"));
console.log(`Built geoai-wasm (${target}, ${profile}) into ${outDir}`);
