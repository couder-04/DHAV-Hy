// Local preview that serves the built site (production on the self-hosted server): middleware.js first, then api/*.js, then dist/ (cleanUrls).
// Usage: npm run build && ALLOWED_IPS=127.0.0.1,::1 LEADERBOARD_PASSWORD=... npm run dev   (http://localhost:3000)
// Note: the cookie is `Secure`; browsers accept it on http://localhost.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { webcrypto } from "node:crypto";
import { fileURLToPath, pathToFileURL } from "node:url";
import { execFileSync } from "node:child_process";

// Node 18 has no global crypto; Edge and Node 19+ do. Set it before middleware loads auth.js.
if (!globalThis.crypto?.subtle) globalThis.crypto = webcrypto;
const { default: middleware } = await import("../middleware.js");

const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DIST = path.join(SITE, "dist");
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml" };

// Shown in the page footer via /api/version (behind the same login as everything else).
const STARTED = new Date().toISOString();
let COMMIT = process.env.COMMIT_SHA || "";
if (!COMMIT) { try { COMMIT = execFileSync("git", ["rev-parse", "--short", "HEAD"], { cwd: SITE, encoding: "utf8" }).trim(); } catch { COMMIT = ""; } }

async function toRequest(req) {
  const chunks = [];
  for await (const c of req) chunks.push(c);
  const body = chunks.length ? Buffer.concat(chunks) : undefined;
  const headers = new Headers(req.headers);
  headers.set("x-real-ip", String(req.socket.remoteAddress || "").replace(/^::ffff:/, "")); 
  return new Request(`http://${req.headers.host}${req.url}`, { method: req.method, headers, body: ["GET", "HEAD"].includes(req.method) ? undefined : body });
}

async function send(res, r) {
  const h = {};
  r.headers.forEach((v, k) => (h[k] = v));
  res.writeHead(r.status, h);
  res.end(Buffer.from(await r.arrayBuffer()));
}

http.createServer(async (req, res) => {
  try {
    const request = await toRequest(req);
    const m = await middleware(request);
    if (!m.headers.get("x-middleware-next")) return send(res, m);
    const p = new URL(request.url).pathname;
    if (p === "/api/version") {
      // deploy-status.json is written by xterra-update.sh after every attempt; the page shows it when the last deploy failed.
      let deploy = null;
      try { deploy = JSON.parse(fs.readFileSync(process.env.DEPLOY_STATUS || path.join(process.env.HOME || "", "apps/xterra/deploy-status.json"), "utf8")); } catch {}
      return send(res, Response.json({ commit: COMMIT || null, started: STARTED, deploy }, { headers: { "cache-control": "no-store" } }));
    }
    if (p.startsWith("/api/")) {
      const f = path.join(SITE, "api", `${path.basename(p)}.js`);
      if (!fs.existsSync(f)) return send(res, new Response("not found", { status: 404 }));
      const mod = await import(pathToFileURL(f).href);
      const h = mod[request.method];
      return send(res, h ? await h(request) : new Response("method not allowed", { status: 405 }));
    }
    let f = path.join(DIST, path.normalize(p).replace(/^(\.\.[/\\])+/, ""));
    if (fs.existsSync(f) && fs.statSync(f).isDirectory()) f = path.join(f, "index.html");
    else if (!fs.existsSync(f) && fs.existsSync(`${f}.html`)) f = `${f}.html`;
    if (!fs.existsSync(f)) return send(res, new Response("not found", { status: 404 }));
    res.writeHead(200, { "content-type": TYPES[path.extname(f)] || "application/octet-stream", "x-robots-tag": "noindex, nofollow", "x-frame-options": "DENY", "referrer-policy": "no-referrer" });
    res.end(fs.readFileSync(f));
  } catch (e) {
    res.writeHead(500); res.end(String(e));
  }
}).listen(Number(process.env.PORT || 3000), process.env.HOST || undefined, () => console.log(`preview on http://localhost:${process.env.PORT || 3000}`));
