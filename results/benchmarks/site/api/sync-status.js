import fs from "node:fs";
import path from "node:path";

// Status files are written by scripts/xterra-sync.sh and scripts/xterra-submit.sh.
export const STATE_DIR = () => process.env.XTERRA_STATE || path.join(process.env.HOME || "", "apps/xterra");

function read(name) {
  try { return JSON.parse(fs.readFileSync(path.join(STATE_DIR(), name), "utf8")); } catch { return null; }
}

export function GET() {
  return Response.json({ sync: read("sync-status.json"), submit: read("submit-status.json") }, { headers: { "cache-control": "no-store" } });
}
