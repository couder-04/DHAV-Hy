# Complete Engineering Handoff — `DHAV-Hy` Blind 50 Hz Locomotion Policy (`claude_handoff`)

> **Updated:** 2026-12-06 21:36 IST  
> **Purpose:** Complete, self-contained local state, logs, scripts, physics findings, checkpoint inventory, and exact commands so Claude can immediately continue monitoring, auditing, and promoting the best fast + zero-collision policy.

---

## 1. Hard Guardrails (READ FIRST)

1. **ONLY commit and push inside `/home/noblehalogen/InterIIT26/pulsar-s3off-stage1f`** (`git@github.com:energy-dust/pulsar-s3off-stage1f.git`, author `jayinaksha <jayinksha_2302cm08@iitp.ac.in>`).
2. **NEVER commit or push inside `/home/noblehalogen/InterIIT26/deep`** (`energy-dust/deep` at commit `a22d035`) or `energy-dust/dark`.
3. **NEVER destroy Vast instances `64381079` (GPU 1) or `64382299` (GPU 2)**, and NEVER touch any team instances.
4. **NEVER upload large `.pt` files to `ssh7.vast.ai` (GPU 2)** — it throttles uploads; run large evaluations on GPU 1 (`ssh5.vast.ai:22238`).
5. **Local PyTorch environment:** Always use `/home/noblehalogen/InterIIT26/deep/.venv/bin/python` with pinned 1-thread CPU:
   ```bash
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2 \
     /home/noblehalogen/InterIIT26/deep/.venv/bin/python ...
   ```

---

## 2. Live Vast RTX 5090 Training Instances (Active Right Now — `U13A` & `U13B` Zero-Drift `FastStatelessMLP`)

> **Why `U12A`/`U12B` (`FastGRUPolicy`) were stopped at 21:33 IST:**
> - `U12A` (`u60`): `0/7` smoke falls/SC/`knee<0.12`/`mech`/`dwell` and `0` calf slams (`0.00 J`), **but stuck at `1.94–2.14 m/s`** because `T_chunk=36` GRU DAgger blew up `r2 loss=0.40276` and Stage 2 anchored to slow `u12a_dagger`.
> - `U12B` (`u90`): reached `6.97 m/s` (`regear_7`) and `6.93 m/s` (`dash100_steer`), **but stayed stuck in `U6B`'s `2.27 m/s` `hold_5` dead-zone with `1/7` fall, `3/7` SC, `21.5–22.6%` mech hits, `0.14 m` stride, `220 ms` dwell**.
> - **Fix (`U13A` + `U13B`):** Switch to zero-drift `FastStatelessMLP` (`ELU` only, `rvf=0.0`, `inference_mode` PASS, `~2.5–3.5 ms` Pi 4B, zero GRU hidden-state drift).

| Track | Instance / Host | SSH Command | PID | Result Dir (on Vast) | Config / Target |
|---|---|---|---:|---|---|
| **`U13A` (`primary_KXB` -> `FastStatelessMLP(768,512,256)`, `806,416` params)** | `64381079` (192 CPUs, RTX 5090) | `ssh -i /home/noblehalogen/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p 22238 root@ssh5.vast.ai` | `95495` | `/workspace/xterra_s4/results/u13a_fast_mlp_kxb` | Clean 3-rd DAgger -> Stage 2 PPO (`WARMUP=15` + `80` upd, slam penalty, sprint unlock `u30/u60/u80`) |
| **`U13B` (`U9B_v2_u90` -> `FastStatelessMLP(512,384,192)`, `458,832` params)** | `64382299` (256 CPUs, RTX 5090) | `ssh -i /home/noblehalogen/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=45 -o ServerAliveInterval=5 -p 39080 root@ssh7.vast.ai` | `84420` | `/workspace/xterra_s4/results/u13b_fast_mlp_u9b_ppo` | Warm-start PPO from `7.64 m/s` `U9B_v2_u90` (`WARMUP=15` + `120` upd, zero SC/fall/slam + break `hold_5` dead-zone, `u40/u80/u120`) |

### Local Copies Inside `/home/noblehalogen/InterIIT26/claude_handoff/`
- [scripts/train_u13a_fast_mlp_kxb.py](scripts/train_u13a_fast_mlp_kxb.py) — LIVE GPU 1 `U13A` Stage 1 Stateless DAgger + Stage 2 PPO script
- [scripts/train_u13b_fast_mlp_u9b_ppo.py](scripts/train_u13b_fast_mlp_u9b_ppo.py) — LIVE GPU 2 `U13B` Warm-Start PPO script
- [scripts/train_u12a_fast_gru_kxb.py](scripts/train_u12a_fast_gru_kxb.py) / [scripts/train_u12b_fast_gru_u6b.py](scripts/train_u12b_fast_gru_u6b.py) — archived `U12` GRU runs
- [scripts/eval_smoke_proxy.py](scripts/eval_smoke_proxy.py) — upgraded 7-case `dyno_p50` smoke proxy (`mech_hit_pct`, `hip_splay_max`, `stride_min_m` FK)
- [scripts/check_local_policy.py](scripts/check_local_policy.py) — local pinned 1-thread CPU verifier
- [scripts/check_calf_shock.py](scripts/check_calf_shock.py) — calf mechanical-stop outward impact velocity & 3 ms bumper shock calculator
- [logs/](logs/) — archived logs including `u12a_train.log`, `u12a_smoke_u60.log`, `u12b_train.log`, `u12b_smoke_u90.log`, `u11a_*`, `u11b_*`, `u9a_*`, `u10a_*`, `bt2_exact_smoke.log`

---

## 3. Architecture & Physics Decisions (What Fixed What)

### A. Why `U4B_u360` Failed Parth's Pi 4B Smoke (`1/7 PASS`)
1. `U4B_u360` used `S3OffPipelinePolicy` (`belief_fast` `s2_network` with `4x LayerNorm + 5x GELU + 12x torch.cat` + `yaw_keeper` `.item()`), running **`19–21 ms` med / `32 ms` p99** on Raspberry Pi 4B (`799/1363` ticks > 20 ms -> `40 ms` lag) and crashing under Torch 2.15 `inference_mode` on `reset()`.
2. It also had a `2.25 m/s` mid-band dead-zone on `4–5 m/s` commands (`std_hold_5`) and `36/65` leg torque dwell `> 100 ms` (`220–360 ms`).

### B. Solution: `FastGRUPolicy` (`597,328` params, `~3.5–4.5 ms` projected Pi 4B)
- `GRUCell(60 -> 128)` on the newest normalized 60-D frame (`IDX5`) + `MLP(488 -> 512 -> 384 -> 192 -> 16)` using `ELU()` ONLY (zero `LayerNorm`, zero `GELU`, zero `Conv1d`, zero `.item()`).
- **Term-major oldest-first exact indices (`FRAME_TERM_WIDTHS = (3, 3, 3, 16, 16, 16, 3)`):**
  - `IDX5 = [15,16,17, 33,34,35, 51,52,53] + [134..149] + [230..245] + [326..341] + [357,358,359]` (`vx_cmd=15, vy_cmd=16, wz_cmd=17, wz_body=35*4.0`)
  - `IDX4 = [12,13,14, 30,31,32, 48,49,50] + [118..133] + [214..229] + [310..325] + [354,355,356]`
- **Torch 2.15 `inference_mode` safe:** `reset()` uses out-of-place `self.h = torch.zeros(...)` (NEVER `.zero_()`), and `forward()` auto-resets `h_prev` when `|obs[:, IDX5] - obs[:, IDX4]|_inf < 1e-6` (backfilled history).
- **CRITICAL serialization rule:** Always call `scripted.reset()` *after* sanity calls and *before* `scripted.save()`, otherwise `self.h` is saved non-zero and `reset_vs_fresh != 0.0`! Fixed cleanly in `U12A` & `U12B`'s `export_gru()`.
- **Pinned 1-thread x86 latency:** `0.2831 ms` med / `0.6354 ms` p99 locally (`0.1739 / 0.1872 ms` Vast EPYC), vs `U4B_u360` `0.4909 / 1.2558 ms` and Sai `BT2_20_R6_CBF_WIN35_WTX` `1.2199 / 2.0539 ms`.

### C. Why `U11A`/`U11B` Were Too Slow (`1.5–3.9 m/s`) & How `U12A`/`U12B` Fix It
- **Root cause:** `U11A`/`U11B` applied a static penalty on virtual PD target `q_tgt = default_pos + 0.25 * mu` whenever `q_tgt_calf > -0.98 rad`. With `kp=40`, stance push-off *needs* virtual `q_tgt` to go past `-0.86 rad` (up to `+0.5 rad`) to produce `50–70 N·m`! Clamping `q_tgt` recreated the `Unitree PositionLimit` torque-starvation failure (`3.77 -> 1.5 m/s`) and caused `U11B` to collapse from `8.43 -> 2.59 m/s` and `U11A` from `7.3 -> 1.52–3.98 m/s`.
- **Physics-correct fix in `U12A` & `U12B`:**
  1. **Stage 1 DAgger:** Zero static `q_tgt` clamp! Only pure `smooth_l1` on actions, 3 longer rounds (`240` ticks, `betas=[1.0, 0.65, 0.25]`), dropping ONLY `fall | self_contact | nonfinite` episodes (not mild ground touches).
  2. **Stage 2 Warm-Critic PPO (`WARMUP=20`, `r * 0.01`):** Replace static calf clamp with exact **outward calf-stop impact-velocity slam penalty**:
     `q_calf > -1.00 & dq_calf > 2.5 -> -0.15 * (dq_calf - 2.5)^2`
     Leaves stance push-off 100% untouched while crushing `10–20 rad/s` passive-whip slams (`285–666 N·m`, `5–11 J`). Plus `-20` on `sc | leg_floor_contact`, `-30` on `fall`, `hip_limit_rad=0.13`, `0.24 m` FK stride clearance, `C3_torque=5.5` (`0.84` overload / `0.07s` run), `offcenter_push_share=0.92`, `thermal_derate_max=0.10`.

---

## 4. Complete Checkpoint Inventory & Benchmarks (Verified Data)

Current pushed `HEAD` on `energy-dust/pulsar-s3off-stage1f` (`main`): **`U13A_DAGGER`** (`FastStatelessMLP(768,512,256)`, `806,416` params, `sha256=078e7199de595ef7001c0d8988752eb815a7baa6feb232541b4dbd827a748dca`, `4.98 m/s` `hold_5`, `4.91 m/s` `rough_6`, `6.31 m/s` `dash100`, `0/7` smoke falls, `0/7` `knee<0.12`, `0/65` dwell fails, `41/86` OB / `60/86` safe; `U11A_DAGGER` preserved at commit `90222b0`).

| Policy | Where Stored | Params (`<=1M`) | 1-Thr CPU (`taskset -c 2`) | `inf_mode` | `OB --realistic` (`86`) | Core-37 / B1–B9 | 7-Case Smoke (`25ms`) | Calf Slams (`dq>=4`) / `Ek` | Speed (`hold_5` / `dash`) |
|---|---|---|---|---|---|---|---|---|---|
| **`U12A` / `U12B` (`FastGRUPolicy`)** | *Training live on GPU 1 & 2* | **597,328** | ~0.28 ms | **PASS** | *pending* | *pending* | *pending* | *pending* | *Target `4.5+ / 6.5–8.5 m/s`* |
| `U11A_DAGGER` (current git `90222b0`) | `pulsar-s3off-stage1f/submission/final.pt` | **597,328** | **0.283 / 0.635 ms** | **PASS** | **61/86** (**80 safe**, **6f**, 3SC) | `36/37` (0f/0SC), `15/28` | **0f / 0SC / 0knee / 0str / 0dw** | **0 slams / 0.38 J (`1.42x`)** | `3.98 / 2.05 m/s` *(too slow)* |
| `U9A_HYBRID_DAGGER` | GPU 1 `u9a_fast_kxb_hybrid_mlp/exported_dagger` | **458,832** | 0.064 ms (EPYC) | PASS | **61/86** (`73` safe, `10f`, `3SC`) | `0f/0SC`, `16/28`, `7/65` dw | `0f / 0SC / 0knee / 3str / 3dw` | `19 slams / 8.41 J (6.66x)` | `4.37 / 2.74 m/s` *(rough 4.85)* |
| `U10A_V2_u25` | GPU 1 `u9a_fast_kxb_hybrid_mlp/exported_v2_u25` | **458,832** | ~0.09 ms (EPYC) | PASS | `56/86` (`71` safe, `9f`, `4SC`) | `0f/0SC`, **`18/28`**, **`4/65` dw** | `0f / 0SC / 0knee / 2str / 2dw` | `17 slams / 4.22 J (4.72x)` | **`4.51 / 2.78 m/s`** *(regear 5.33)* |
| `U4B_u360` | `pulsar-s3off-stage1f/backup_U4B_u360/` | 395,008 | 0.491 / 1.256 ms | **FAIL** | `43/86` (`53` safe, `15f`, `7SC`) | `30/37` (0f/0SC), `17/28`, `36/65` dw | *(Pi 4B 1/7 PASS, 19–32 ms)* | `36/65 dwell > 0.1s` | `2.25` / **`8.61 m/s`** |
| `R4A_v2_u120` | `pulsar-s3off-stage1f/backup_R4A_v2_u120/` | 395,008 | 0.466 / 0.780 ms | FAIL | `38/86` (`53` safe, `20f`, `5SC`) | `30/37` (0f/0SC), `15/28` | — | `30/65 dwell > 0.1s` | `2.23` / **`8.69 m/s`** |
| `BT2_20_R6_CBF_EXACT_WTX` (Sai) | `/home/noblehalogen/Downloads/BT2_20_R6_CBF_EXACT_WTX.zip` | 1,141,754 *(OVER)* | 1.257 / 2.969 ms | **FAIL** (`zero_()`) | *(sibling `KXB`: 70/86, 7f, 3SC)* | — | `1f(push)/3SC/1knee/5str/3dw` | **`115 slams / 10.01 J (7.27x)`** | `4.45 / 6.23 m/s` (`kd=0.05` risk) |
| `BT2_20_R6_CBF_WIN35_WTX` (Sai) | `/home/noblehalogen/Downloads/BT2_20_R6_CBF_WIN35_WTX.zip` | 1,141,754 *(OVER)* | 1.220 / 2.054 ms | **FAIL** (`zero_()`) | — | — | — | — | Same 6-net + `calf kd=0.05` |

---

## 5. Exact Pitfalls & Commands for Next Steps

### Pitfalls Already Discovered (Do Not Repeat)
1. `load_robot_config(Path(...))` requires a `Path`, not a `str`.
2. `results.json` stores scenario entries under `d["runs"]`, not `"rows"`.
3. `eval_smoke_proxy.py` must use `terrain="uneven"` (not `"rough_medium"`).
4. `TeamTeacher` on GPU 1 needs `worker_count=16` and `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` to avoid `BlockingIOError: [Errno 11]`.
5. Remember to inspect `eval_remote_parallel.py` key `tag` / `group` (not `scenario`).
6. Do NOT inline TorchScript classes in heredoc `<stdin>` — `inspect.getsource` throws `OSError`; write `.py` files on disk first.

### Ready-to-Run Commands for Monitoring & Promoting `U12A` / `U12B`

1. **Check live `U12A` (GPU 1) and `U12B` (GPU 2) progress & smoke proxies:**
   ```bash
   ssh -i /home/noblehalogen/.ssh/id_ed25519 -o StrictHostKeyChecking=no -p 22238 root@ssh5.vast.ai '
     tail -n 25 /workspace/xterra_s4/results/u12a_fast_gru_kxb/train.log
     for f in /workspace/xterra_s4/results/u12a_fast_gru_kxb/smoke_*.log; do echo "=== $f ==="; tail -n 10 "$f"; done
   '
   ssh -i /home/noblehalogen/.ssh/id_ed25519 -o StrictHostKeyChecking=no -p 39080 root@ssh7.vast.ai '
     tail -n 25 /workspace/xterra_s4/results/u12b_fast_gru_u6b/train.log
     for f in /workspace/xterra_s4/results/u12b_fast_gru_u6b/smoke_*.log; do echo "=== $f ==="; tail -n 10 "$f"; done
   '
   ```
2. **Run Full Triple Audit on the winning GPU 1 checkpoint (`$EDIR`):**
   ```bash
   /workspace/xterra_s4/venv/bin/python /workspace/eval_bundle/eval_smoke_proxy.py --dir "$EDIR" --delay-ms 25
   /workspace/xterra_s4/venv/bin/python /workspace/eval_bundle/eval_remote_parallel.py --guarded-dir "$EDIR" --out-dir "${EDIR}_65" --label WINNER --workers 32 --include-b1-b9
   /workspace/xterra_s4/venv/bin/python /workspace/eval_bundle/official_bench_package/run_benchmark.py --policy "$EDIR/final.pt" --deploy "$EDIR/deploy.yaml" --out "${EDIR}_ob86" --mode all --n-random 60 --workers 32 --include-uneven --realistic
   ```
   *(If the winner is on GPU 2 `U12B`, run the same 3 commands directly on GPU 2 — it has 256 CPUs — and download only the final `final.pt`, `weights`, and reports locally!)*
3. **Verify locally & push ONLY inside `/home/noblehalogen/InterIIT26/pulsar-s3off-stage1f`:**
   ```bash
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2 \
     /home/noblehalogen/InterIIT26/deep/.venv/bin/python \
     /home/noblehalogen/InterIIT26/claude_handoff/scripts/check_local_policy.py \
     /home/noblehalogen/InterIIT26/pulsar-s3off-stage1f/submission/final.pt
   R=/home/noblehalogen/InterIIT26/pulsar-s3off-stage1f
   git -C "$R" add -A && git -C "$R" -c user.name=jayinaksha -c user.email=jayinksha_2302cm08@iitp.ac.in commit -m "<message>"
   GIT_SSH_COMMAND="ssh -i /home/noblehalogen/.ssh/id_ed25519 -o StrictHostKeyChecking=no" git -C "$R" push origin main
   ```

---

## 6. Key Reference Files Outside `claude_handoff`
- Pushed repo: [pulsar-s3off-stage1f](file:///home/noblehalogen/InterIIT26/pulsar-s3off-stage1f/README.md) · [REPORTS.md](file:///home/noblehalogen/InterIIT26/pulsar-s3off-stage1f/REPORTS.md) · [MODEL_CARD.md](file:///home/noblehalogen/InterIIT26/pulsar-s3off-stage1f/submission/MODEL_CARD.md)
- Ajitesh forensic review: [ajitesh.md](file:///home/noblehalogen/InterIIT26/pulsar-design-wt/design/experiments/policy_review_2026-12-04/codex/ajitesh.md)
- Sai latest zips: [BT2_20_R6_CBF_WIN35_WTX.zip](file:///home/noblehalogen/Downloads/BT2_20_R6_CBF_WIN35_WTX.zip) · [BT2_20_R6_CBF_EXACT_WTX.zip](file:///home/noblehalogen/Downloads/BT2_20_R6_CBF_EXACT_WTX.zip)
