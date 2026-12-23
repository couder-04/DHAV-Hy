import { makeToken, safeEqual, sessionCookie } from "../lib/auth.js";

function safeNext(n) {
  return typeof n === "string" && n.startsWith("/") && !n.startsWith("//") && !n.startsWith("/\\") ? n : "/";
}

export async function POST(request) {
  const password = process.env.LEADERBOARD_PASSWORD;
  if (!password) return new Response("LEADERBOARD_PASSWORD is not set", { status: 500 });
  let given = "", next = "/";
  try {
    const form = await request.formData();
    given = String(form.get("password") || "");
    next = safeNext(String(form.get("next") || "/"));
  } catch {
    return new Response("bad request", { status: 400 });
  }
  if (!(await safeEqual(given, password))) {
    await new Promise((r) => setTimeout(r, 400)); // slow down guessing a little
    return new Response(null, { status: 303, headers: { location: `/login?error=1&next=${encodeURIComponent(next)}`, "cache-control": "no-store" } });
  }
  return new Response(null, {
    status: 303,
    headers: { location: next, "set-cookie": sessionCookie(await makeToken(password)), "cache-control": "no-store" },
  });
}

export function GET() {
  return new Response(null, { status: 303, headers: { location: "/login" } });
}
