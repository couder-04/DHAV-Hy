# 4-hour sim-to-real plan (2× Pi + Rudra)

Policy: `dark/submission/final.pt`  
Goal: find HIL failures fast, fix on Rudra, re-prove on Pi.  
Do **not** start full ladder (`214×10 ≈ 6.1 h` on 2 boards).

Known holes (model card): rear-left hip pushes, hands-off drift, self-contact.

---

## Parallel tracks

```mermaid
flowchart LR
  subgraph A["Track A — Rudra"]
    triage[Mac S2R triage]
    fix[Fix / rebuild]
    triage --> fix
  end
  subgraph B["Track B — 2× Pi farm"]
    bringup[Bringup + threads]
    hil[HIL Pass 1]
    retest[Targeted HIL Pass 2]
    bringup --> hil --> retest
  end
  fix -->|"push final.pt"| retest
  hil -->|"fail clusters"| triage
```

| Track | Where | Job |
|-------|--------|-----|
| A — triage / fix | Rudra GPU+CPU | Mac S2R reproduce + rebuild |
| B — truth | 2× Pi farm | HIL with real compute |

Keep Pis for **verdicts**; keep Rudra for **iteration**.

---

## Timeline

```mermaid
gantt
  title 4-hour wall clock
  dateFormat mm
  axisFormat %M min
  section Setup
  Bringup 2 Pis + threads SAFE     :a1, 00, 25m
  section Rudra
  Mac bench_std + gate_s2r         :b1, 00, 40m
  Fix loop from fail clusters      :b2, 100, 100m
  section HIL farm
  stage1_smoke × batch stage       :c1, 25, 75m
  Optional stage2 if smoke OK      :c2, 100, 60m
  Targeted retest failed cases     :c3, 200, 35m
  Stop + notes                     :c4, 235, 5m
```

### 0:00–0:25 — Bringup (Mac Terminal.app, not Cursor)

```bash
cd ~/code_playground/interiit_26/xTerra
POL=dark/submission/final.pt
bash ops_kit/hil/hil_farm.sh find
bash ops_kit/hil/hil_farm.sh bringup $POL   # rsync, stop xterra-live, threads sweep
# need SAFE: p99 compute < 12 ms at threads=1
bash ops_kit/hil/hil_farm.sh brains $POL
```

### 0:00–0:40 — Rudra in parallel

```bash
python3 sim2real_bench/bench_std.py dark/submission/final.pt \
  --suite standard --profiles organiser --seeds 0,1,2 --workers 6
python3 sim2real_bench/gate_s2r.py dark/submission/final.pt /tmp/gate_sub.txt \
  --profiles organiser,standard --seeds 0,1,2 --workers 4
```

Cluster fails: `self_collision`, `push_*`, `hands_off`/`drift`, `regear`/`hold`, `dash`.

### 0:25–1:40 — HIL Pass 1 (2 Pis)

```bash
bash ops_kit/hil/hil_farm.sh run $POL stage1_smoke 0 stage
# → runs/hil_farm/<stamp>/merged/report.md
```

- If fixed_rate ≪ 0.5 → **stop expanding**, fix from Rudra + this report.
- If ≥ ~0.7 and time remains:

```bash
bash ops_kit/hil/hil_farm.sh run $POL stage2_core 0 stage
```

Prefer **stage1 full + stage2 only if smoke clears**. Skip stage3–7 today.

### 1:40–3:20 — Fix loop on Rudra

Pick **one** failure mode:

| Fail signature | Likely fix |
|----------------|------------|
| `self_collision` / thigh torque_dwell on dash | tighten CBF / look-ahead; soft-cap thigh; reduce HIGH aggression |
| `push_*` (esp. rear hip) | push recovery / MID hold; don’t hand to HIGH mid-push |
| `regear` / `hold` stuck | ROLL↔MID thresholds, stall brake |
| lane drift / hands-off | heading bias corrector gains |

1. Reproduce one failing case on Mac (same seed/profile).
2. Patch supervisor or rebuild TorchScript.
3. Re-run only that case cluster on Rudra.
4. Push new `final.pt`+`deploy.yaml` (`bringup` again).

### 3:20–3:55 — HIL Pass 2 (targeted)

```bash
$PY ops_kit/hil/hil.py bench --policy $POL \
  --only std/dash100,std/push_5,std/regear_7 \
  --seeds 0 --batch stage --gate off \
  --shard 0/2 --pi <A> --out runs/hil_farm/retest/laneA
# shard 1/2 on B, then merge
```

### 3:55–4:00 — Stop

```bash
bash ops_kit/hil/hil_farm.sh stop
```

Note: Pass1 rate → top 3 fail reasons → change → Pass2 delta. Ignore RIG; only REAL+MODEL.

---

## Decision flow

```mermaid
flowchart TD
  start([Start 4h]) --> bringup[Bringup + threads SAFE]
  bringup --> smoke[HIL stage1_smoke × batch stage]
  smoke --> rate{fixed_rate?}
  rate -->|"≪ 0.5"| fix1[Fix on Rudra from smoke + Mac fails]
  rate -->|">= ~0.7 and time"| core[Optional stage2_core]
  rate -->|mid| fix1
  core --> fix1
  fix1 --> one[Pick one fail mode]
  one --> mac[Mac reproduce + patch]
  mac --> push[Push pt to Pis]
  push --> retest[HIL --only failed cases]
  retest --> done([Stop + write delta])
```

---

## Do not do in 4h

- Full `ladder --batch stage`
- Envsuite `real` 44-factor or official 86 on the farm
- Training from scratch (fine-tune / supervisor knobs only)
- `realism eval` until `off` baseline is green
- Judging a run where RIG was applied (exit 3 → rerun)

---

## Success bar

- Threads SAFE on both boards
- Stage1 HIL fixed_rate known for this `final.pt`
- ≥1 failure mode improved on Mac **and** confirmed on short HIL retest
