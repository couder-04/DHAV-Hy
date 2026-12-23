import { sessionCookie } from "../lib/auth.js";

function bye() {
  return new Response(null, { status: 303, headers: { location: "/login", "set-cookie": sessionCookie("", 0), "cache-control": "no-store" } });
}

export const GET = bye;
export const POST = bye;
