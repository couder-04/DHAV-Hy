#!/usr/bin/env bash
# Merge upstream main into dark main and push (replaces the sync-upstream GitHub Action).
# Runs from cron every 30 min and from the site's "Run sync" button (api/sync.js).
# Needs ~/apps/xterra/sync.env with GH_TOKEN=... (chmod 600). Status: ~/apps/xterra/sync-status.json
set -uo pipefail
APPS="$HOME/apps"; STATE="$APPS/xterra"; DARK="$APPS/dark-repo"
DARK_URL="https://github.com/energy-dust/dark.git"
UP_URL="https://github.com/xterra-robotics/xterra_high_speed_challenge.git"
STATUS="$STATE/sync-status.json"
export PATH="/usr/local/bin:/usr/bin:/bin:$PATH"
exec 9>"$APPS/.xterra-sync.lock"; flock -n 9 || exit 0
set -a; . "$STATE/sync.env" 2>/dev/null; set +a
[ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN missing in $STATE/sync.env" >&2; }

AUTH="Authorization: basic $(printf 'x-access-token:%s' "${GH_TOKEN:-}" | base64 -w0)"
g() { git -c "http.extraheader=$AUTH" -c user.name=IIT-5709-IIITTM15 -c user.email=349451648+IIT-5709-IIITTM15@users.noreply.github.com "$@"; }

OUT=$(mktemp); trap 'rm -f "$OUT"' EXIT
status() { # running|ok|fail, message, upstream-sha
  S="$1" MSG="$2" UP="${3:-}" node -e '
    const fs = require("fs"), e = process.env, f = process.argv[1];
    let old = {}; try { old = JSON.parse(fs.readFileSync(f, "utf8")); } catch {}
    const now = new Date().toISOString();
    const o = { state: e.S, message: e.MSG, at: now, upstream: e.UP || old.upstream || null,
                syncedAt: e.S === "ok" ? now : old.syncedAt || null };
    fs.writeFileSync(f, JSON.stringify(o));
  ' "$STATUS"
}

status running "sync running"
run() {
  [ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN missing"; return 1; }
  if [ ! -d "$DARK/.git" ]; then g clone -q "$DARK_URL" "$DARK" || return 1; fi
  cd "$DARK" || return 1
  g remote remove upstream 2>/dev/null; g remote add upstream "$UP_URL"
  g fetch -q origin main && g checkout -q main && g reset -q --hard origin/main || return 1
  g fetch -q upstream main || return 1
  SHORT=$(git rev-parse --short upstream/main); echo "$SHORT" >"$OUT.sha"
  if git merge-base --is-ancestor upstream/main HEAD; then echo "Already up to date"; return 0; fi
  if g merge --no-edit upstream/main; then
    g push -q origin HEAD:main || return 1
    echo "Merged upstream $SHORT and pushed"
  else
    g merge --abort
    echo "Merge conflict with upstream $SHORT: merge it manually"; return 1
  fi
}
if run >"$OUT" 2>&1; then
  status ok "$(tail -n1 "$OUT")" "$(cat "$OUT.sha" 2>/dev/null)"
else
  status fail "$(tail -n3 "$OUT" | sed "s/$GH_TOKEN/***/g" | tr '\n' ' ')" "$(cat "$OUT.sha" 2>/dev/null)"
fi
rm -f "$OUT.sha"
