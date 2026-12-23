#!/usr/bin/env bash
# Bit-identical proof: original instrumented world vs this world with --s2r off, same inputs; compares the per-step logs.
H="$(cd "$(dirname "$0")" && pwd)"; P="$(cd "$H/../../.." && pwd)"; POL="${1:-${S2R_RELEASE:-$P/release/superspeed}/policies/fast/final.pt}"
for v in orig off; do
  A=(--policy "$POL" --vx-max 11 --track 2 --test-s 8 --test-cmd "1:5,0;4:2,0.1,0.2" --test-events "3:push left" --test-log "$H/res/proof_$v.npz" --test-vx 0 --test-jitter 0)
  if [ $v = orig ]; then ORIG=1 "$H/run_world.sh" "${A[@]}" 2>&1 | tail -1; else "$H/run_world.sh" "${A[@]}" --s2r off 2>&1 | tail -1; fi
done
python3 - "$H/res" <<'PY'
import sys, numpy as np
d = sys.argv[1]
a = np.load(d + "/proof_orig.npz")["log"]; b = np.load(d + "/proof_off.npz")["log"]
ok = a.shape[0] == b.shape[0] and np.array_equal(a, b[:, :a.shape[1]])
print("rows", a.shape[0], "cols orig", a.shape[1], "cols s2r-off", b.shape[1], "| first", a.shape[1], "columns bit-identical:", ok)
PY
