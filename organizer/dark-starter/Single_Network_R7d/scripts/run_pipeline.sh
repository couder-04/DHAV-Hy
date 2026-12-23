#!/usr/bin/env bash
# End-to-end reproduction pipeline for Single_Network (768-512-256 ELU stateless MLP).
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-$SCRIPTS_DIR/out_repro}"
DEP_YAML="${DEPLOY_YAML:-$SCRIPTS_DIR/../submission/deploy.yaml}"
WORKERS="${WORKERS:-32}"
N0="${N0:-2000}"
N1="${N1:-1200}"
EPOCHS="${EPOCHS:-95}"
PPO_ITERS="${PPO_ITERS:-30}"

mkdir -p "$OUT_DIR/d0" "$OUT_DIR/d1" "$OUT_DIR/ppo"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONWARNINGS=ignore
ulimit -n 65536 || true

echo "=== Stage 1a: Collect $N0 zero-fall/zero-SC DAgger episodes (beta=1.0) ==="
DAGGER_DEPLOY="$DEP_YAML" python3 "$SCRIPTS_DIR/collect_dagger.py" "$OUT_DIR/d0" "$N0" 1.0 3010 "$WORKERS"

echo "=== Stage 1a: Train 768-512-256 ELU MLP (Round 0) ==="
python3 "$SCRIPTS_DIR/train_mlp.py" "$OUT_DIR/dag_r0.pt" "$OUT_DIR/d0" \
  --hidden 768,512,256 --epochs "$EPOCHS" --lr 9e-4 --sym-coef 0.07 --seed 301

echo "=== Stage 1b: Collect $N1 DAgger episodes (beta=0.35) ==="
DAGGER_DEPLOY="$DEP_YAML" python3 "$SCRIPTS_DIR/collect_dagger.py" "$OUT_DIR/d1" "$N1" 0.35 3020 "$WORKERS" \
  --student "$OUT_DIR/dag_r0.pt"

echo "=== Stage 1b: Train 768-512-256 ELU MLP (Round 1) ==="
python3 "$SCRIPTS_DIR/train_mlp.py" "$OUT_DIR/dag_r1.pt" "$OUT_DIR/d0" "$OUT_DIR/d1" \
  --init "$OUT_DIR/dag_r0.pt" --hidden 768,512,256 --epochs 80 --lr 5e-4 --sym-coef 0.07 --seed 302

echo "=== Stage 2: Unfolded Safety-Only CPU-PPO ($PPO_ITERS iterations) ==="
python3 "$SCRIPTS_DIR/ppo_safety.py" \
  --init-sd "$OUT_DIR/dag_r1_sd.pt" \
  --deploy "$DEP_YAML" \
  --out-dir "$OUT_DIR/ppo" \
  --hidden 768,512,256 \
  --iters "$PPO_ITERS" \
  --eps-per-iter 96 \
  --workers "$WORKERS" \
  --lr 2e-5 --kl-coef 0.85 --sym-coef 0.06 --critic-warmup 5 --save-every 15

echo "=== Export identity-stripped base MLP + wrap with R7d command guard ==="
python3 "$SCRIPTS_DIR/strip_policy.py" \
  "$OUT_DIR/ppo/v30_ppo_it030.pt" \
  "$OUT_DIR/base_mlp_stripped.pt" \
  "$OUT_DIR/base_mlp_weights.pt"

python3 "$SCRIPTS_DIR/build_r7d_router.py" \
  "$OUT_DIR/base_mlp_stripped.pt" \
  "$OUT_DIR/final.pt" \
  "$OUT_DIR/final_weights.pt"

echo "=== 3-Corner Evaluation (vnl_33, damp_33, base_40) ==="
python3 "$SCRIPTS_DIR/eval_corners.py" \
  --policy "$OUT_DIR/final.pt" \
  --deploy "$DEP_YAML" \
  --out-json "$OUT_DIR/eval_corners.json" \
  --workers "$WORKERS"

echo "=== REPRODUCTION COMPLETE: $OUT_DIR/final.pt ==="
