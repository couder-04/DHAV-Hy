import { spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const SCRIPTS = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../scripts");

// Fire and forget: the script holds a lock (a second click while it runs is a no-op) and writes sync-status.json.
export function start(script, args = []) {
  const p = spawn("bash", [path.join(SCRIPTS, script), ...args], { detached: true, stdio: "ignore" });
  p.on("error", () => {});
  p.unref();
}

// Behind the site login (middleware). POST only.
export function POST() {
  start("xterra-sync.sh");
  return Response.json({ started: true }, { status: 202, headers: { "cache-control": "no-store" } });
}
