// Cross-OS test runner: list test/*.test.mjs with fs and pass them to `node --test` explicitly
// (no shell globs, which differ between bash, cmd and PowerShell, and across Node 18/20/22).
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dir = path.join(SITE, "test");
const files = fs.readdirSync(dir).filter((f) => f.endsWith(".test.mjs")).sort().map((f) => path.join(dir, f));
if (!files.length) { console.error(`no test files in ${dir}`); process.exit(1); }
// Node 18 has Web Crypto only behind this flag. Node 19+ exposes global crypto, and the flag is gone.
const nodeArgs = Number(process.versions.node.split(".")[0]) < 19 ? ["--experimental-global-webcrypto"] : [];
const r = spawnSync(process.execPath, [...nodeArgs, "--test", ...process.argv.slice(2), ...files], { stdio: "inherit", cwd: SITE });
process.exit(r.status ?? 1);
