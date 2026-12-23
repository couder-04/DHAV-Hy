#!/usr/bin/env bash
# Render a video + speed summary for every new model_N.pt (N % 100 == 0) of a run.
set -u
RUN_DIR="$1"; OUT="$HOME/dark/viz"; mkdir -p "$OUT"
cd "$HOME/dark"; . .venv/bin/activate
SCENE=xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml
while true; do
  for ck in $(ls "$RUN_DIR"/model_*.pt 2>/dev/null | sort -V); do
    n=$(basename "$ck" .pt | sed "s/model_//"); (( n % 100 == 0 )) || continue; m=$((n+${OFFSET:-0}))
    [[ -e "$OUT/it_$m.mp4" ]] && continue
    MUJOCO_GL=egl timeout 600 python scripts/sim2sim_mujoco_dhav1w.py --model $SCENE --policy "$ck" \
       --cmd-vel 3.0 0 0 --duration 12 --video-out "$OUT/it_$m.mp4" > "$OUT/it_$m.log" 2>&1
    echo "it $m: $(grep 'Final:' "$OUT/it_$m.log" || echo 'render failed')" >> "$OUT/progress.log"
    { echo "<meta http-equiv=refresh content=30><body style='background:#111;color:#eee;font-family:sans-serif'><h2>DHAV training, cmd 3.0 m/s</h2><pre>$(cat $OUT/progress.log)</pre>"
      for f in $(ls $OUT/it_*.mp4 | sort -V -r); do echo "<p>$(basename $f)<br><video src='$(basename $f)' width=640 controls loop></video></p>"; done; } > "$OUT/index.html"
  done
  pgrep -f "scripts/mjlab/train.py" >/dev/null || { sleep 20; pgrep -f "scripts/mjlab/train.py" >/dev/null || break; }
  sleep 30
done
