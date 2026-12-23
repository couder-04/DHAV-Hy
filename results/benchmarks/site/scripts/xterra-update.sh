#!/usr/bin/env bash
# Self-hosted auto-deploy, run by cron every minute (copy to ~/apps/xterra-update.sh).
# If origin/main moved: reset to it, run tests + build, restart pm2. Every attempt writes
# ~/apps/xterra/deploy-status.json; a failed attempt keeps the old build running and the
# site shows the error. A failed commit is not retried until origin/main moves again.
set -uo pipefail
APP="$HOME/apps/xterra"
REPO="$HOME/apps/xterra-repo"
LOG="$HOME/apps/xterra-update.log"
STATUS="$APP/deploy-status.json"
GOOD="$APP/.deployed-sha"
BAD="$APP/.failed-sha"
exec 9>"$HOME/apps/.xterra-update.lock"; flock -n 9 || exit 0
export PATH="/usr/local/bin:/usr/bin:/bin:$PATH"
cd "$REPO" || exit 1
git fetch -q origin main || exit 0   # network blip: try again next minute
REMOTE=$(git rev-parse origin/main)
[ "$(cat "$GOOD" 2>/dev/null)" = "$REMOTE" ] && exit 0
[ "$(cat "$BAD" 2>/dev/null)" = "$REMOTE" ] && exit 0
SHORT=$(git rev-parse --short "$REMOTE")

OUT=$(mktemp); trap 'rm -f "$OUT"' EXIT
write_status() { # ok(true|false)
  OK="$1" SHA="$SHORT" OUTF="$OUT" node -e '
    const fs = require("fs"), e = process.env;
    const tail = fs.readFileSync(e.OUTF, "utf8").replace(/\x1b\[[0-9;]*m/g, "").split("\n").slice(-60).join("\n").slice(-6000);
    fs.writeFileSync(process.argv[1], JSON.stringify({ ok: e.OK === "true", commit: e.SHA, at: new Date().toISOString(), error: e.OK === "true" ? null : tail }));
  ' "$STATUS"
}

echo "$(date -Is) updating to $SHORT" >>"$LOG"
if { git reset -q --hard "$REMOTE" && cd site && npm test && npm run build; } >"$OUT" 2>&1; then
  sed -i "/^COMMIT_SHA=/d" "$APP/.env"
  pm2 restart xterra --update-env >/dev/null 2>&1
  echo "$REMOTE" >"$GOOD"; rm -f "$BAD"
  write_status true
  echo "$(date -Is) done at $SHORT" >>"$LOG"
else
  echo "$REMOTE" >"$BAD"
  write_status false
  { echo "$(date -Is) FAILED at $SHORT"; tail -40 "$OUT"; } >>"$LOG"
fi
