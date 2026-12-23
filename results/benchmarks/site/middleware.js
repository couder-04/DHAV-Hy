// Vercel Routing Middleware (file convention, project root = site/). Runs before every request,
// static files and data.json included. First the network allowlist (ALLOWED_IPS, every path),
// then the password; only the login page and /api/login|logout skip the password.
import { gate, networkGate } from "./lib/auth.js";

// No `config.matcher`: it runs on every path.

export default async function middleware(request) {
  const blocked = networkGate(request, process.env.ALLOWED_IPS);
  if (blocked) return blocked;
  const denied = await gate(request, process.env.LEADERBOARD_PASSWORD);
  if (denied) return denied;
  // Same as `next()` from @vercel/functions: continue to the static file, with no dependency.
  return new Response(null, { headers: { "x-middleware-next": "1" } });
}
