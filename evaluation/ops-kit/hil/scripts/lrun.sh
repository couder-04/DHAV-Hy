#!/bin/zsh
# lrun.sh "<command>" [outfile]
#
# Runs a command as a launchd job instead of a child of the calling app. macOS Local Network privacy is granted
# per app: a shell inside an app that was never allowed (an agent's shell in Cursor, for one) gets "No route to
# host" for every address on a directly attached subnet, the Pis included, while a launchd job does not. Use it
# for anything that talks to a board from such a shell: ssh, rsync, hil.py bench, hil_farm.sh.
#   zsh ops_kit/hil/scripts/lrun.sh 'bash ops_kit/hil/hil_farm.sh find'
# The command runs in the current directory with HOME and a plain PATH. Its output goes to the outfile
# (default /tmp/lrun_<pid>.out, printed first so a long run can be followed with tail -f) and is printed when it
# ends. Exit code: the command's. LRUN_TIMEOUT_S (default 86400) bounds the wait; the job is removed either way.
set -u
CMD="$1"
OUT="${2:-/tmp/lrun_$$.out}"
NAME="xterra_lrun_$$"
SCRIPT="/tmp/lrun_cmd_$$.sh"
TIMEOUT_S="${LRUN_TIMEOUT_S:-86400}"
rm -f "$OUT"
{
  echo '#!/bin/zsh'
  echo "export HOME=$HOME PATH=/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
  echo "cd ${(q)PWD}"
  echo '('
  echo "$CMD"
  echo ") > ${(q)OUT} 2>&1"
  echo "echo \"__LRUN_DONE rc=\$?\" >> ${(q)OUT}"
} > "$SCRIPT"
chmod +x "$SCRIPT"
echo "[lrun] output: $OUT"
# launchd restarts a submitted job when it exits (after its 10 s throttle): remove it as soon as it is done
trap 'launchctl remove "$NAME" 2>/dev/null; rm -f "$SCRIPT"' EXIT INT TERM
launchctl submit -l "$NAME" -- /bin/zsh "$SCRIPT"
for (( i = 0; i < TIMEOUT_S; i++ )); do
  grep -q "__LRUN_DONE" "$OUT" 2>/dev/null && break
  sleep 1
done
launchctl remove "$NAME" 2>/dev/null
cat "$OUT" 2>/dev/null
rc="$(sed -n 's/^__LRUN_DONE rc=//p' "$OUT" 2>/dev/null | tail -1)"
if [ -z "$rc" ]; then echo "[lrun] no result after ${TIMEOUT_S}s; job removed" >&2; exit 124; fi
exit "$rc"
