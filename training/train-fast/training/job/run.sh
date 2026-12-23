#!/bin/bash
# Written by gpu-runner for xterra_1152. Everything stays inside this folder.
WS="$HOME/IITM15/xterra/xterra_1152"
T="$HOME/IITM15/xterra/tools/mamba/envs/tools/bin"
export PATH="$HOME/IITM15/xterra/tools/envs/train/bin:$T:$PATH" TMPDIR="$WS/tmp" PYTHONUNBUFFERED=1 MUJOCO_GL=egl XTERRA_JOB=xterra_1152 XTERRA_OUT="$WS/out"
export DHAV_ASSETS_DIR="$HOME/IITM15/xterra/tools/src/dark/xterra_loco/mjlab/assets/dhav1w"
export XTERRA_BOTS=16000
export UV_CACHE_DIR="$HOME/IITM15/xterra/tools/uv-cache" PIP_CACHE_DIR="$HOME/IITM15/xterra/tools/pip-cache"

export XTERRA_NUM_GPUS=2 XTERRA_GPU_MODE=parallel
export XTERRA_GPU_IDS="${CUDA_VISIBLE_DEVICES:-0,1}"
cd "$WS/code" || exit 1
( rm -f "$WS/gpu_idle"; : > "$WS/gpu_usage.csv"; declare -a idle=(0 0); t0=$(date +%s)
  while sleep "${XTERRA_GPU_EVERY:-30}"; do
    while IFS=', ' read -r i u m; do
      echo "$(date +%s),$i,$u,$m" >> "$WS/gpu_usage.csv"
      if [ "${u:-0}" -lt 5 ] && [ $(( $(date +%s) - t0 )) -ge "${XTERRA_GPU_GRACE:-300}" ]; then idle[$i]=$(( ${idle[$i]:-0} + 1 )); else idle[$i]=0; fi
      if [ "${idle[$i]}" -eq "${XTERRA_GPU_IDLE_SAMPLES:-10}" ]; then
        echo "[xterra] GPU $i has been idle (under 5 % busy) for a while. This node was given to the job with both GPUs: use both." >> "$WS/train.log"; touch "$WS/gpu_idle"; fi
    done < <(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null)
  done ) &
MONITOR=$!
# Largest VRAM this job and all its child processes use, sampled every 20 s. A job's children may start their
# own sessions, so this follows the process tree. Where MIG hides processes, it reads the slice's own memory.
( peak=0; root=$$; while sleep "${XTERRA_SAMPLE_EVERY:-20}"; do
    kids=$(ps -e -o pid=,ppid= | awk -v r="$root" 'BEGIN { s[r]=1 } { p[$1]=$2 } END { do { c=0; for (k in p) if (!(k in s) && (p[k] in s)) { s[k]=1; c=1 } } while (c); for (k in s) print k }')
    now=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F, -v list="$(echo $kids)" 'BEGIN { n=split(list,a," "); for (i=1;i<=n;i++) m[a[i]]=1 } ($1+0) in m { t+=$2 } END { print t+0 }')
    if [ "${now:-0}" -gt "$peak" ]; then peak=$now; echo "$peak" > "$WS/peak_vram_mib"; fi
  done ) &
SAMPLER=$!
START=$(date +%s)
trap 'kill -TERM "$CHILD" 2>/dev/null' TERM INT
( python train_job.py dhav-r6-s-f12 ) >> "$WS/train.log" 2>&1 &
CHILD=$!
wait "$CHILD"; RC=$?
kill "$SAMPLER" $MONITOR 2>/dev/null
REASON=ok; [ "$RC" -ne 0 ] && REASON=failed
tail -n 400 "$WS/train.log" | grep -qE 'CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|out of memory|oom-kill|Killed process' && [ "$RC" -ne 0 ] && REASON=oom
PEAK=$(cat "$WS/peak_vram_mib" 2>/dev/null || echo 0)
GPUJSON=""
if [ -s "$WS/gpu_usage.csv" ]; then
  GPUJSON=", \"gpu_util\": {$(awk -F, '{ s[$2]+=$3; n[$2]++ } END { c=0; for (g in s) { printf "%s\"%s\": %.1f", (c++ ? ", " : ""), g, s[g]/n[g] } }' "$WS/gpu_usage.csv")}"
fi
printf '{"exit": %s, "reason": "%s", "wall_s": %s, "peak_vram_gib": %s%s}\n' "$RC" "$REASON" "$(( $(date +%s) - START ))" \
  "$(awk -v p="$PEAK" 'BEGIN { printf "%.1f", p/1024 }')" "$GPUJSON" > "$WS/result.json.part"
mv -f "$WS/result.json.part" "$WS/result.json"
exit "$RC"
