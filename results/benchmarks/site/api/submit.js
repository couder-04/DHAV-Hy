import { safeEqual } from "../lib/auth.js";
import { start } from "./sync.js";

// "Make submission": dark -> fork snapshot. Needs the site login AND SUBMIT_PASSWORD (env var, never in the repo).
export async function POST(request) {
  const secret = process.env.SUBMIT_PASSWORD;
  if (!secret) return new Response("SUBMIT_PASSWORD is not set", { status: 500 });
  let given = "", message = "";
  try {
    const body = await request.json();
    given = String(body.password || "");
    message = String(body.message || "").split("\n")[0].trim();
  } catch {
    return new Response("bad request", { status: 400 });
  }
  if (!(await safeEqual(given, secret))) {
    await new Promise((r) => setTimeout(r, 600)); // slow down guessing
    return Response.json({ error: "wrong password" }, { status: 403, headers: { "cache-control": "no-store" } });
  }
  start("xterra-submit.sh", [message || "Update solution"]);
  return Response.json({ started: true }, { status: 202, headers: { "cache-control": "no-store" } });
}
