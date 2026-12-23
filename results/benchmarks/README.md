# benchmarks

## Website

`site/` is a small password-protected leaderboard page, self-hosted (plain HTML/CSS/JS, no dependencies).

- **Build:** `node scripts/build.mjs` (run from `site/`, or `npm run build`) reads `../LEADERBOARD.csv` (rank order) and `../runs/*/*/{results,meta}.json` (details) and writes `site/dist/` with `data.json`. Nothing in `dist/` is committed.
- **Deploy:** self-hosted on the lab server. Cron runs `~/apps/xterra-update.sh` every minute: when `origin/main` moves it pulls, runs `npm test && npm run build`, and restarts the `xterra` pm2 process (`site/scripts/dev.mjs`, config in `~/apps/xterra/.env`). A failing test blocks the rebuild, so check `~/apps/xterra-update.log`.
- **Network:** set `ALLOWED_IPS` in `~/apps/xterra/.env` to the team network's public IP(s), comma-separated, IPv4 CIDR allowed (e.g. `1.2.3.4,5.6.7.0/24`). Every path, the login page included, returns 403 from anywhere else. If it is unset, everything is refused.
- **Password:** set the env var `LEADERBOARD_PASSWORD` in `~/apps/xterra/.env`. The password is never stored in the repo. `site/middleware.js` checks a signed session cookie on every path, `data.json` included. Only `/login` and `/api/login|logout` are public. The cookie holds an expiry plus an HMAC-SHA256 of it keyed by the password (HttpOnly, Secure, SameSite=Lax, 30 days). Changing the password signs everyone out.
- **Local preview:** `cd site && npm run build && ALLOWED_IPS=127.0.0.1,::1 LEADERBOARD_PASSWORD=... npm run dev`, then open http://localhost:3000. Run the tests with `npm test`.
