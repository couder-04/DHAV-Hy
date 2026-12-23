// Shared by middleware.js and api/*.js. Web APIs only (crypto.subtle, TextEncoder).
// The cookie holds `<expiry>.<hmac>` where hmac = HMAC-SHA256(key = password, msg = "lb1.<expiry>").
// The password itself is never stored client-side; changing LEADERBOARD_PASSWORD logs everyone out.

export const COOKIE = "lb_session";
export const MAX_AGE_S = 30 * 24 * 3600;
export const PUBLIC_PATHS = new Set(["/login", "/login.html", "/api/login", "/api/logout", "/favicon.svg"]);

const enc = new TextEncoder();

async function hmacHex(key, msg) {
  const k = await crypto.subtle.importKey("raw", enc.encode(key), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const sig = new Uint8Array(await crypto.subtle.sign("HMAC", k, enc.encode(msg)));
  return Array.from(sig, (b) => b.toString(16).padStart(2, "0")).join("");
}

async function sha256(s) {
  return new Uint8Array(await crypto.subtle.digest("SHA-256", enc.encode(String(s))));
}

/** Constant-time-ish string compare: hash both sides to fixed length, XOR every byte. */
export async function safeEqual(a, b) {
  const [x, y] = await Promise.all([sha256(a), sha256(b)]);
  let d = 0;
  for (let i = 0; i < x.length; i++) d |= x[i] ^ y[i];
  return d === 0;
}

export async function makeToken(password, nowS = Math.floor(Date.now() / 1000)) {
  const exp = nowS + MAX_AGE_S;
  return `${exp}.${await hmacHex(password, `lb1.${exp}`)}`;
}

export async function verifyToken(token, password, nowS = Math.floor(Date.now() / 1000)) {
  if (!password || typeof token !== "string") return false;
  const m = /^(\d{1,12})\.([0-9a-f]{64})$/.exec(token);
  if (!m || Number(m[1]) < nowS || Number(m[1]) > nowS + MAX_AGE_S + 60) return false;
  return safeEqual(m[2], await hmacHex(password, `lb1.${m[1]}`));
}

export function readCookie(request, name = COOKIE) {
  const raw = request.headers.get("cookie") || "";
  for (const part of raw.split(";")) {
    const i = part.indexOf("=");
    if (i > 0 && part.slice(0, i).trim() === name) return decodeURIComponent(part.slice(i + 1).trim());
  }
  return null;
}

export function sessionCookie(value, maxAge = MAX_AGE_S) {
  return `${COOKIE}=${encodeURIComponent(value)}; Path=/; Max-Age=${maxAge}; HttpOnly; Secure; SameSite=Lax`;
}

/** Gate decision for one request: null = let it through, else a Response (redirect / 401). */
export async function gate(request, password) {
  const url = new URL(request.url);
  if (PUBLIC_PATHS.has(url.pathname)) return null;
  if (password && (await verifyToken(readCookie(request), password))) return null;
  if (url.pathname.endsWith(".json") || url.pathname.startsWith("/api/")) {
    return new Response("unauthorized", { status: 401, headers: { "cache-control": "no-store" } });
  }
  const next = url.pathname + url.search;
  return new Response(null, {
    status: 302,
    headers: { location: `/login${next && next !== "/" ? `?next=${encodeURIComponent(next)}` : ""}`, "cache-control": "no-store" },
  });
}

// ---- Network allowlist (ALLOWED_IPS="1.2.3.4,10.0.0.0/8") -----------------------------------
// Vercel sets x-real-ip / x-forwarded-for itself (client-supplied values are overwritten).

function ipv4ToInt(ip) {
  const m = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(String(ip).trim());
  if (!m) return null;
  const p = m.slice(1).map(Number);
  if (p.some((x) => x > 255)) return null;
  return ((p[0] << 24) >>> 0) + (p[1] << 16) + (p[2] << 8) + p[3];
}

export function clientIp(request) {
  const h = request.headers;
  return (h.get("x-real-ip") || (h.get("x-forwarded-for") || "").split(",")[0] || "").trim();
}

/** true if ip matches any entry of the comma-separated allowlist (exact IPv4/IPv6 or IPv4 CIDR). */
export function ipAllowed(ip, allowlist) {
  if (!ip || !allowlist) return false;
  const n = ipv4ToInt(ip);
  for (const raw of String(allowlist).split(",")) {
    const e = raw.trim();
    if (!e) continue;
    if (e.includes("/")) {
      const [base, bitsS] = e.split("/");
      const b = ipv4ToInt(base), bits = Number(bitsS);
      if (n === null || b === null || !(bits >= 0 && bits <= 32)) continue;
      const mask = bits === 0 ? 0 : (0xffffffff << (32 - bits)) >>> 0;
      if (((n & mask) >>> 0) === ((b & mask) >>> 0)) return true;
    } else if (e.toLowerCase() === ip.toLowerCase()) return true;
  }
  return false;
}

/** Fails closed: with ALLOWED_IPS unset every request is refused. */
export function networkGate(request, allowlist) {
  if (ipAllowed(clientIp(request), allowlist)) return null;
  return new Response("Not Authorised to use this\n", {
    status: 403, headers: { "content-type": "text/plain; charset=utf-8", "cache-control": "no-store" },
  });
}
