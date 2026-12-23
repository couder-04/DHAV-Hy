#!/usr/bin/env bash
# HIL farm driver. Run ON THE MAC. One scored HIL lane = one Mac physics process + one Pi brain.
# N Pi 4s = N lanes = one bench split into N disjoint shards and merged into ONE verdict. Two boards today.
# Torch stays at ONE thread per board (the +cu* wheel SIGILLs at >=2); the spare cores are for the kernel and
# --load-sim hw, NOT for a second policy.
#
# Lanes: LANES="letter:ip:target_port[:sensor_port] ..." (order is lane 0,1,...). Default, two boards on the
# Mac's Internet Sharing bridge (bridge100, 192.168.2.1):
#   A  xterra-pi-a  192.168.2.12  47011
#   B  xterra-pi-b  192.168.2.13  47021
# Internet Sharing hands the addresses out by DHCP, so check them before a run: `bash hil_farm.sh find`.
# A third board is one more lane, e.g. LANES="A:192.168.2.12:47011 B:192.168.2.13:47021 C:<ip>:47031".
# target_port is BOTH the Pi's --target-port and the port this Mac listens on for that lane, so it must differ
# per lane. sensor_port (default 47010) is where that Pi listens; it only has to differ when two brains share
# one address. Each letter needs an ~/.ssh/config Host xterra-pi-<letter> that key-logs in (ALIAS_<LETTER>=host
# overrides the name).
#
# The Mac's python must be allowed on the local network (System Settings > Privacy & Security > Local Network).
# From a shell that is not (an agent's shell inside Cursor), run the farm through scripts/lrun.sh.
#
# A lane whose ip is 127.0.0.1 is a LOCAL lane: its brain is onboard.py on this Mac, no ssh. Local lanes
# rehearse the whole farm (sharding, ports, merge, exit codes) without the boards. Their timing is this Mac's,
# not a Pi's: a rehearsal checks the farm, it is never a readiness result.
#   export LANES="A:127.0.0.1:47111:47110 B:127.0.0.1:47121:47120" GATE=off
#   bash hil_farm.sh brains <policy> && bash hil_farm.sh run <policy> stage1_smoke 0 none; bash hil_farm.sh stop
# (export them: brains, run and stop each read LANES. The brains and worlds share this Mac's cores, so a
# rehearsal's policy timing is slow and its pass rate means nothing.)
#
# Usage:
#   bash hil_farm.sh find                          # Raspberry Pis this Mac can see, as a LANES line
#   bash hil_farm.sh bringup <policy-rel-path>     # rsync + stop xterra-live + threads sweep, per lane
#   bash hil_farm.sh brains  <policy-rel-path>     # start one onboard.py per lane (threads=1, cpu3, load-sim hw)
#   bash hil_farm.sh run     <policy-rel-path> [suite] [seeds] [batch]
#                                                  # smoke gate once on lane 0, then one shard per lane, then merge
#   bash hil_farm.sh stop                          # stop every lane's brain
#
# run: suite defaults to ladder; seeds to 0; batch to `stage` for the ladder / a stage suite (each case runs the
# ten factor sets of its own stage), else none. Pass `none` for the suite as it is, or a batch number 1-5.
# Env: OUT=<dir> (default runs/hil_farm/<stamp>), GATE=stage1_smoke|off, FARM_ARGS="extra hil.py bench flags".
#      BRAIN_WAIT_S=60 (longest wait for a brain to load its policy). `run` stops (exit 2) when a lane has no brain.
# Exit code: the MERGED verdict (0 PASS / not scored, 1 FAIL, 3 RERUN NEEDED), 2 for a usage or lane error.
#
# <policy-rel-path> is relative to the xTerra root on BOTH machines, e.g. policies/mine/final.pt.
set -euo pipefail

XT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # the xTerra folder on the Mac
PY="${PY:-$XT/.mujoco-venv/bin/python}"
HIL="$XT/ops_kit/hil"
DEFAULT_LANES="A:192.168.2.12:47011 B:192.168.2.13:47021"
DEFAULT_SENSOR_PORT=47010
STATE="${FARM_STATE:-$XT/runs/hil_farm/.brains}"          # pid + log of local brains
BRAIN_WAIT_S="${BRAIN_WAIT_S:-60}"                           # longest wait for a brain to load its policy

read -r -a LANE_ARR <<< "${LANES:-$DEFAULT_LANES}"
lane_count() { echo "${#LANE_ARR[@]}"; }
lane_field() { echo "${LANE_ARR[$1]}" | cut -d: -f"$2"; }   # $1=index, $2=1 letter|2 ip|3 target port|4 sensor port
lane_sensor() { local s; s="$(lane_field "$1" 4)"; echo "${s:-$DEFAULT_SENSOR_PORT}"; }
# On a board, processes are matched as '[o]nboard.py': the pattern still finds onboard.py but not the ssh shell
# that carries the pattern in its own command line (pkill would otherwise end the session it runs in).
is_local() { case "$1" in 127.0.0.1|localhost) return 0;; *) return 1;; esac; }
alias_for() {                                                # ssh host of a lane letter
  local var="ALIAS_$1"
  if [ -n "${!var:-}" ]; then echo "${!var}"; else echo "xterra-pi-$(echo "$1" | tr '[:upper:]' '[:lower:]')"; fi
}

check_lanes() {
  local n; n="$(lane_count)"
  [ "$n" -ge 1 ] || { echo "[farm] no lanes" >&2; exit 2; }
  local seen_t=" " seen_s=" "
  for i in $(seq 0 $((n - 1))); do
    local letter ip tp sp; letter="$(lane_field "$i" 1)"; ip="$(lane_field "$i" 2)"; tp="$(lane_field "$i" 3)"
    sp="$(lane_sensor "$i")"
    if [ -z "$letter" ] || [ -z "$ip" ] || [ -z "$tp" ]; then
      echo "[farm] lane '${LANE_ARR[$i]}' must be letter:ip:target_port[:sensor_port]" >&2; exit 2
    fi
    case "$seen_t" in *" $tp "*) echo "[farm] two lanes share target port $tp: the Mac can bind it once" >&2; exit 2;; esac
    seen_t="$seen_t$tp "
    case "$seen_s" in *" $ip:$sp "*) echo "[farm] two lanes share brain $ip:$sp" >&2; exit 2;; esac
    seen_s="$seen_s$ip:$sp "
  done
}

# Raspberry Pi Ltd / Foundation MAC prefixes. macOS arp drops leading zeros in each byte (e4:5f:01 -> e4:5f:1).
PI_OUI='^(b8:27:eb|dc:a6:32|e4:5f:0?1|d8:3a:dd|2c:cf:67|88:a2:9e):'

do_find() {
  local ports=(47011 47021 47031 47041) letters=(A B C D) k=0 lanes="" ip mac
  # ARP only lists boards that have talked recently: ping the shared subnets once to fill it
  for net in $(ifconfig | awk '/inet (192\.168\.2|10\.42\.0)\./ {split($2, a, "."); print a[1]"."a[2]"."a[3]}' | sort -u); do
    for h in $(seq 2 40); do ping -c1 -t1 "$net.$h" >/dev/null 2>&1 & done
  done
  wait
  while read -r ip mac; do
    echo "$mac" | grep -Eqi "$PI_OUI" || continue
    echo "  Raspberry Pi $mac at $ip"
    [ "$k" -lt 4 ] && lanes="$lanes ${letters[$k]}:$ip:${ports[$k]}"
    k=$((k + 1))
  done < <(arp -an | awk '$4 ~ /:/ {gsub(/[()]/, "", $2); print $2, $4}' | sort -t. -k4 -n)
  if [ "$k" -eq 0 ]; then
    echo "[farm] no Raspberry Pi in this Mac's ARP table (cable, Internet Sharing, or Local Network blocked)" >&2
    exit 2
  fi
  echo "LANES=\"${lanes# }\""
}

cmd="${1:?usage: find|bringup|brains|run|stop ...}"; shift || true
if [ "$cmd" = "find" ]; then do_find; exit 0; fi
check_lanes

do_bringup() {
  local pol="${1:?bringup needs <policy-rel-path>}"
  local n; n="$(lane_count)"
  local stem; stem="$(basename "${pol%.*}")"
  mkdir -p "$XT/runs/hil_runtime"
  for i in $(seq 0 $((n - 1))); do
    local letter ip host; letter="$(lane_field "$i" 1)"; ip="$(lane_field "$i" 2)"; host="$(alias_for "$letter")"
    if is_local "$ip"; then
      echo "== lane $letter (local, $ip): nothing to bring up; a local lane is a rehearsal, run it with GATE=off =="
      continue
    fi
    echo "== lane $letter ($host / $ip): rsync + threads sweep =="
    PI_HOST="$host" bash "$XT/ops_kit/rpi4/push_to_pi.sh" "$XT/$pol"
    ssh "$host" "sudo systemctl stop xterra-live 2>/dev/null || true; pkill -f '[o]nboard.py' 2>/dev/null || true; \
      . ~/.xterra_env && cd ~/xterra && \
      python ops_kit/hil/hil.py runtime pi $pol --with load_sim --threads-sweep 1"
    # the Mac's gate reads the sweep result: bring each board's own report back
    scp -q "$host:xterra/runs/hil_runtime/${stem}_threads.json" "$XT/runs/hil_runtime/${stem}_threads_lane$letter.json" \
      || { echo "[farm] lane $letter: no threads report came back" >&2; exit 2; }
    [ "$i" -eq 0 ] && cp "$XT/runs/hil_runtime/${stem}_threads_lane$letter.json" "$XT/runs/hil_runtime/${stem}_threads.json"
  done
  echo "[farm] bringup done. Each lane printed its own runtime verdict above (REAL Pi compute p50 / p99 against"
  echo "       the 20 ms policy period). The gate before a run refuses a board whose verdict is 'over'."
}

do_brains() {
  local pol="${1:?brains needs <policy-rel-path>}"
  local n; n="$(lane_count)"
  local bad=0
  mkdir -p "$STATE"
  for i in $(seq 0 $((n - 1))); do
    local letter ip tp sp host
    letter="$(lane_field "$i" 1)"; ip="$(lane_field "$i" 2)"; tp="$(lane_field "$i" 3)"; sp="$(lane_sensor "$i")"
    if is_local "$ip"; then
      echo "== lane $letter (local): brain on 127.0.0.1 sensors :$sp targets :$tp =="
      if [ -f "$STATE/lane$letter.pid" ]; then kill "$(cat "$STATE/lane$letter.pid")" 2>/dev/null || true; fi
      nohup "$PY" "$HIL/onboard.py" --policy "$XT/$pol" --listen 127.0.0.1 --threads 1 --js none --log "" \
        --sensor-port "$sp" --target-port "$tp" > "$STATE/lane$letter.log" 2>&1 &
      echo "$!" > "$STATE/lane$letter.pid"
      # loading torch and the policy takes as long as it takes: wait for the brain to say so, do not guess
      local k=0
      while [ "$k" -lt "$BRAIN_WAIT_S" ] && ! grep -q listening "$STATE/lane$letter.log" 2>/dev/null \
          && kill -0 "$(cat "$STATE/lane$letter.pid")" 2>/dev/null; do sleep 1; k=$((k + 1)); done
      grep -m1 listening "$STATE/lane$letter.log" \
        || { echo "[farm] lane $letter: brain not up after ${k}s; see $STATE/lane$letter.log" >&2; bad=1; }
      continue
    fi
    host="$(alias_for "$letter")"
    echo "== lane $letter ($host): brain on sensors :$sp targets :$tp =="
    # The kill gets its own ssh. '[o]nboard.py' spares the shell that carries it only while that is the
    # one occurrence on the command line, and the start below names ops_kit/hil/onboard.py outright: in
    # one command pkill matches the shell, kills the session, and no brain ever starts (ssh exits 255).
    ssh "$host" "pkill -f '[o]nboard.py' 2>/dev/null || true"
    # The brain outlives this ssh, so nothing it owns may stay on the ssh channel: ssh returns only once
    # every descriptor there is closed. Hence -n and all three redirections, and `;` rather than `&&`
    # between the steps -- after `a && b &` the `&` takes the whole list, so a subshell waits on the brain
    # and holds the channel open. set -e keeps the earlier short-circuit: no env, no cd, no brain.
    ssh -n "$host" "set -e; . ~/.xterra_env; cd ~/xterra; \
      nohup python ops_kit/hil/onboard.py --policy ~/xterra/$pol --listen 0.0.0.0 \
        --threads 1 --cpu 3 --js none --load-sim hw --sensor-port $sp --target-port $tp \
        > ~/xterra/onboard_lane_$letter.log 2>&1 < /dev/null &"
    # a Pi 4 needs several seconds to import torch and load the policy: wait for the brain to say it is listening
    ssh "$host" "k=0; while [ \$k -lt $BRAIN_WAIT_S ] && ! grep -q listening ~/xterra/onboard_lane_$letter.log 2>/dev/null \
        && pgrep -f '[o]nboard.py' >/dev/null; do sleep 1; k=\$((k + 1)); done; \
      grep -m1 listening ~/xterra/onboard_lane_$letter.log" \
      || { echo "[farm] lane $letter: brain not up; see ~/xterra/onboard_lane_$letter.log on $host" >&2; bad=1; }
  done
  if [ "$bad" -ne 0 ]; then
    echo "[farm] not every lane has a brain. A run now would void that lane's share (RERUN NEEDED)." >&2; exit 2
  fi
}

# Is the brain of lane $1 running? A lane without one cannot produce a single run: stop before hours are spent.
brain_alive() {
  local letter ip; letter="$(lane_field "$1" 1)"; ip="$(lane_field "$1" 2)"
  if is_local "$ip"; then
    [ -f "$STATE/lane$letter.pid" ] && kill -0 "$(cat "$STATE/lane$letter.pid")" 2>/dev/null
  else
    ssh -o ConnectTimeout=8 "$(alias_for "$letter")" "pgrep -f '[o]nboard.py' >/dev/null"
  fi
}

do_run() {
  local pol="${1:?run needs <policy-rel-path>}"; local suite="${2:-ladder}"; local seeds="${3:-0}"
  local batch="${4:-}"
  if [ -z "$batch" ]; then
    case "$suite" in ladder|stage[1-7]*) batch="stage";; *) batch="none";; esac
  fi
  local n; n="$(lane_count)"
  local out_root="${OUT:-$XT/runs/hil_farm/$(date +%Y%m%d_%H%M%S)}"
  local gate="${GATE:-stage1_smoke}"
  mkdir -p "$out_root"
  local extra=()
  if [ -n "${FARM_ARGS:-}" ]; then read -r -a extra <<< "$FARM_ARGS"; fi
  local batch_args=()
  if [ "$batch" != "none" ]; then batch_args=(--batch "$batch"); fi

  for i in $(seq 0 $((n - 1))); do
    brain_alive "$i" || { echo "[farm] lane $(lane_field "$i" 1) has no brain running: bash hil_farm.sh brains $pol" >&2; exit 2; }
  done

  if [ "$gate" != "off" ]; then
    # Smoke gate ONCE on lane 0 (the seven stage-1 cases as they are), not once per shard. Its exit code is the
    # verdict: a FAIL or a RERUN NEEDED stops the farm before anything is fanned out.
    local g_ip g_tp g_sp; g_ip="$(lane_field 0 2)"; g_tp="$(lane_field 0 3)"; g_sp="$(lane_sensor 0)"
    echo "[farm] smoke gate (stage1_smoke) on lane $(lane_field 0 1) before fan-out…"
    "$PY" "$HIL/hil.py" bench --policy "$XT/$pol" --suite stage1_smoke --seeds 0 --gate "$gate" \
      --pi "$g_ip" --target-port "$g_tp" --sensor-port "$g_sp" --out "$out_root/gate" \
      || { echo "[farm] gate did not pass (exit $?) — not fanning out" >&2; exit 1; }
    echo "[farm] gate passed."
  else
    echo "[farm] GATE=off: no smoke gate, no runtime check. A rehearsal or a re-run of lanes already gated."
  fi

  echo "[farm] $suite, seeds $seeds, batch $batch -> $n disjoint shards -> $out_root"
  local pids=() lane_dirs=()
  for i in $(seq 0 $((n - 1))); do
    local letter ip tp sp
    letter="$(lane_field "$i" 1)"; ip="$(lane_field "$i" 2)"; tp="$(lane_field "$i" 3)"; sp="$(lane_sensor "$i")"
    "$PY" "$HIL/hil.py" bench --policy "$XT/$pol" --suite "$suite" --seeds "$seeds" \
      ${batch_args[@]+"${batch_args[@]}"} --shard "$i/$n" --gate off \
      --pi "$ip" --target-port "$tp" --sensor-port "$sp" --out "$out_root/lane$letter" \
      ${extra[@]+"${extra[@]}"} > "$out_root/lane$letter.stdout.log" 2>&1 &
    local pid="$!"
    pids+=("$pid"); lane_dirs+=("$out_root/lane$letter")
    echo "  lane $letter: shard $i/$n -> $ip (sensors :$sp, targets :$tp) -> $out_root/lane$letter (pid $pid)"
  done
  local i=0
  for pid in "${pids[@]}"; do
    local rc=0; wait "$pid" || rc=$?
    local letter; letter="$(lane_field "$i" 1)"
    # a lane's own exit code covers one shard of the bench: reported, not the farm's result
    echo "[farm] lane $letter finished (its own exit $rc): $(grep -m1 'verdict' "$out_root/lane$letter.stdout.log" | tail -1 || true)"
    if [ "$rc" -eq 2 ]; then
      echo "[farm] lane $letter stopped on a usage / setup error; last lines:" >&2
      tail -5 "$out_root/lane$letter.stdout.log" >&2
    fi
    i=$((i + 1))
  done

  # ONE verdict over every lane: the pass rate, the rig-fault budget and the Wilson gate only mean something
  # over the whole bench. The merged report keeps REAL / MODEL / RIG per run and per lane (one line per Pi).
  local mrc=0
  "$PY" "$HIL/hil.py" merge "${lane_dirs[@]}" --out "$out_root/merged" || mrc=$?
  echo "[farm] merged report: $out_root/merged/report.md (exit $mrc: 0 PASS / not scored, 1 FAIL, 3 RERUN NEEDED, 2 lane missing)"
  grep -E "^(All [0-9]+ run|- lane |RIG reached)" "$out_root/merged/report.md" 2>/dev/null || true
  return $mrc
}

do_stop() {
  local n; n="$(lane_count)"
  for i in $(seq 0 $((n - 1))); do
    local letter ip host; letter="$(lane_field "$i" 1)"; ip="$(lane_field "$i" 2)"
    if is_local "$ip"; then
      if [ -f "$STATE/lane$letter.pid" ]; then
        kill "$(cat "$STATE/lane$letter.pid")" 2>/dev/null || true
        rm -f "$STATE/lane$letter.pid"
        echo "[farm] local brain of lane $letter stopped"
      fi
      continue
    fi
    host="$(alias_for "$letter")"
    ssh "$host" "pkill -f '[o]nboard.py' 2>/dev/null || true; echo '[pi] onboard stopped on '\$(hostname)"
  done
}

case "$cmd" in
  bringup) do_bringup "$@";;
  brains)  do_brains "$@";;
  run)     do_run "$@";;
  stop)    do_stop "$@";;
  *) echo "unknown command $cmd; use find|bringup|brains|run|stop" >&2; exit 2;;
esac
