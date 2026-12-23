#!/usr/bin/env bash
# Snapshot dark main onto the fork as ONE commit by the IIT account (replaces the checkpoint GitHub Action).
# Usage: xterra-submit.sh "single line commit message"   (called by api/submit.js after the password check)
# Needs ~/apps/xterra/sync.env with GH_TOKEN=... Status: ~/apps/xterra/submit-status.json
set -uo pipefail
APPS="$HOME/apps"; STATE="$APPS/xterra"; DARK="$APPS/dark-repo"; FORK="$APPS/fork-repo"
FORK_URL="https://github.com/IIT-5709-IIITTM15/xterra_high_speed_challenge.git"
STATUS="$STATE/submit-status.json"
NAME="IIT-5709-IIITTM15"; EMAIL="349451648+IIT-5709-IIITTM15@users.noreply.github.com"
export PATH="/usr/local/bin:/usr/bin:/bin:$PATH"
exec 9>"$APPS/.xterra-submit.lock"; flock -n 9 || exit 0
exec 8>"$APPS/.xterra-sync.lock"; flock -w 120 8 || exit 0   # don't snapshot mid-sync
set -a; . "$STATE/sync.env" 2>/dev/null; set +a

M="$(printf '%s' "${1:-Update solution}" | head -n1 | cut -c1-200)"
[ -n "$M" ] || M="Update solution"
AUTH="Authorization: basic $(printf 'x-access-token:%s' "${GH_TOKEN:-}" | base64 -w0)"
g() { git -c "http.extraheader=$AUTH" -c commit.gpgsign=false "$@"; }

OUT=$(mktemp); trap 'rm -f "$OUT"' EXIT
status() {
  S="$1" MSG="$2" node -e '
    const e = process.env;
    require("fs").writeFileSync(process.argv[1], JSON.stringify({ state: e.S, message: e.MSG, at: new Date().toISOString() }));
  ' "$STATUS"
}
status running "submitting"
run() {
  [ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN missing"; return 1; }
  [ -d "$DARK/.git" ] || { echo "dark-repo missing: run the sync once first"; return 1; }
  (cd "$DARK" && g fetch -q origin main && git reset -q --hard origin/main) || return 1
  if [ ! -d "$FORK/.git" ]; then g clone -q "$FORK_URL" "$FORK" || return 1; fi
  cd "$FORK" || return 1
  g fetch -q origin && git reset -q --hard '@{u}' || return 1
  EX=(--exclude='.git' --exclude='.github'); [ -f "$DARK/.checkpointignore" ] && EX+=(--exclude-from="$DARK/.checkpointignore")
  rsync -a --delete "${EX[@]}" "$DARK/" "$FORK/" || return 1
  git add -A
  if git diff --cached --quiet; then echo "No changes to submit"; return 0; fi
  GIT_AUTHOR_NAME="$NAME" GIT_AUTHOR_EMAIL="$EMAIL" GIT_COMMITTER_NAME="$NAME" GIT_COMMITTER_EMAIL="$EMAIL" \
    git commit -q -m "$M" || return 1
  [ "$(git rev-list --count '@{u}'..HEAD)" = "1" ] || { echo "Expected exactly 1 new commit"; return 1; }
  [ "$(git log -1 --format='%ae|%ce')" = "$EMAIL|$EMAIL" ] || { echo "Author/committer mismatch"; return 1; }
  [ "$(git log -1 --format=%B | wc -l)" -le 2 ] || { echo "Unexpected message body"; return 1; }
  g push -q || return 1
  echo "Submitted $(git rev-parse --short HEAD): $M"
}
if run >"$OUT" 2>&1; then status ok "$(tail -n1 "$OUT")"
else status fail "$(tail -n3 "$OUT" | sed "s/${GH_TOKEN:-@@@}/***/g" | tr '\n' ' ')"; fi
