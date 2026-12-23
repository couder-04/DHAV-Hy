import test from "node:test";
import assert from "node:assert/strict";
import { gate, networkGate, ipAllowed, clientIp, makeToken, verifyToken, safeEqual, readCookie, sessionCookie, MAX_AGE_S } from "../lib/auth.js";
import middleware from "../middleware.js";
import { POST as login } from "../api/login.js";
import { GET as logout } from "../api/logout.js";

const PW = "test-secret-123";
const IP = "203.0.113.7";
const req = (path, init = {}) => new Request(`https://lb.example${path}`, { ...init, headers: { "x-real-ip": IP, ...(init.headers || {}) } });
const withCookie = (path, tok) => req(path, { headers: { cookie: `a=b; lb_session=${encodeURIComponent(tok)}` } });

test("token round trip, expiry, wrong password, tampering", async () => {
  const now = 1_800_000_000, t = await makeToken(PW, now);
  assert.ok(!t.includes(PW));
  assert.ok(await verifyToken(t, PW, now));
  assert.ok(await verifyToken(t, PW, now + MAX_AGE_S - 1));
  assert.ok(!(await verifyToken(t, PW, now + MAX_AGE_S + 1)));
  assert.ok(!(await verifyToken(t, "other", now)));
  assert.ok(!(await verifyToken(t.replace(/.$/, (c) => (c === "0" ? "1" : "0")), PW, now)));
  const [exp, mac] = t.split(".");
  assert.ok(!(await verifyToken(`${Number(exp) + 999999}.${mac}`, PW, now)));
  assert.ok(!(await verifyToken(PW, PW, now)) && !(await verifyToken(null, PW, now)) && !(await verifyToken(t, "", now)));
});

test("safeEqual", async () => {
  assert.ok(await safeEqual("abc", "abc"));
  assert.ok(!(await safeEqual("abc", "abd")) && !(await safeEqual("abc", "abcd")) && !(await safeEqual("", "x")));
});

test("cookie helpers", () => {
  assert.equal(readCookie(withCookie("/", "1.ab")), "1.ab");
  const c = sessionCookie("v");
  for (const s of ["HttpOnly", "Secure", "SameSite=Lax", "Path=/", `Max-Age=${MAX_AGE_S}`]) assert.ok(c.includes(s), s);
});

test("gate protects everything except login", async () => {
  for (const p of ["/login", "/login.html", "/api/login", "/api/logout", "/favicon.svg"]) assert.equal(await gate(req(p), PW), null, p);
  const r = await gate(req("/"), PW);
  assert.equal(r.status, 302);
  assert.equal(r.headers.get("location"), "/login");
  assert.equal((await gate(req("/index.html?suite=v1"), PW)).headers.get("location"), "/login?next=%2Findex.html%3Fsuite%3Dv1");
  assert.equal((await gate(req("/data.json"), PW)).status, 401);
  assert.equal((await gate(withCookie("/data.json", "123.abc"), PW)).status, 401);
  assert.equal(await gate(withCookie("/data.json", await makeToken(PW)), PW), null);
  assert.equal((await gate(withCookie("/data.json", await makeToken(PW)), undefined)).status, 401);  // unset env: closed
});

test("middleware + login + logout flow", async (t) => {
  process.env.LEADERBOARD_PASSWORD = PW;
  process.env.ALLOWED_IPS = IP;
  t.after(() => { delete process.env.LEADERBOARD_PASSWORD; delete process.env.ALLOWED_IPS; });
  assert.equal((await middleware(req("/"))).status, 302);
  const form = (pw, next) => { const f = new FormData(); f.set("password", pw); f.set("next", next); return req("/api/login", { method: "POST", body: f }); };
  const bad = await login(form("nope", "/"));
  assert.equal(bad.status, 303);
  assert.ok(bad.headers.get("location").startsWith("/login?error=1"));
  assert.equal(bad.headers.get("set-cookie"), null);
  const ok = await login(form(PW, "//evil.example"));
  assert.equal(ok.headers.get("location"), "/");                 // no open redirect
  const sc = ok.headers.get("set-cookie");
  assert.ok(sc.includes("HttpOnly") && !sc.includes(PW));
  const tok = decodeURIComponent(/lb_session=([^;]+)/.exec(sc)[1]);
  const pass = await middleware(withCookie("/data.json", tok));
  assert.equal(pass.headers.get("x-middleware-next"), "1");
  assert.ok((await logout()).headers.get("set-cookie").includes("Max-Age=0"));
});

test("network allowlist: exact, CIDR, fail closed, blocks every path", async (t) => {
  assert.ok(ipAllowed("198.51.100.114", "198.51.100.114"));
  assert.ok(ipAllowed("198.51.100.9", " 1.2.3.4 , 198.51.100.0/24"));
  assert.ok(!ipAllowed("198.51.101.9", "198.51.100.0/24"));
  assert.ok(!ipAllowed("198.51.100.114", ""));
  assert.ok(!ipAllowed("", "198.51.100.114"));
  assert.ok(ipAllowed("2001:db8::1", "2001:DB8::1"));
  assert.equal(clientIp(new Request("https://x/", { headers: { "x-forwarded-for": "9.9.9.9, 10.0.0.1" } })), "9.9.9.9");
  assert.equal(networkGate(req("/"), undefined).status, 403);        // unset -> closed
  assert.equal(networkGate(req("/"), IP), null);
  process.env.LEADERBOARD_PASSWORD = PW;
  process.env.ALLOWED_IPS = "198.51.100.1";
  t.after(() => { delete process.env.LEADERBOARD_PASSWORD; delete process.env.ALLOWED_IPS; });
  for (const p of ["/", "/login", "/api/login", "/data.json", "/favicon.svg"]) {
    assert.equal((await middleware(req(p))).status, 403, p);
  }
  const tok = await makeToken(PW);
  assert.equal((await middleware(withCookie("/data.json", tok))).status, 403); // valid cookie, wrong network
});
