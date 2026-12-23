# GPU board

_Updated 2026-12-06 08:49 IST_

## Servers

| Server | Health | Recent checks | Last answer |
|---|---|---|---|
| a100 | Unreachable | 0/10 worked | 1599 min ago |
| h100 | Unreachable | 0/10 worked | - |
| rudra | Unreachable | 0/10 worked | - |

## Free GPUs

| Server | GPU | Slot | Free VRAM (GiB) | Total (GiB) | Free units | Busy % |
|---|---|---|--:|--:|--:|--:|
| a100 | unreachable: nvidia-smi failed | | | | | |
| h100 | unreachable: h100: not trying to log in again for 108 s (the last 131 rou | | | | | |
| rudra | unreachable: rudra: not trying to log in again for 360 s (the last 127 ro | | | | | |

## Jobs

| Job | State | Server | Slot | Goal | Submitter | Note |
|---|---|---|---|---|---|---|
| xterra_1329 | done | a100 | 2 | Vectorized S2 (ESIKF+GMO, beta-NLL, SwAV) and cuBLAS-safe S3 | builder |  |
| xterra_1328 | done | a100 | 4 | Pulsar S4 Hybrid retry with valid rollout prefixes, sprint a | builder |  |
| xterra_1327 | failed | a100 | 2 | Fast vectorized S2 (ESIKF+GMO, beta-NLL, SwAV) and S3 (confo | builder | exit 1; see train.log |
| xterra_1326 | done | a100 | 2 | rarl-mk7 GPU smoke | team |  |
| xterra_1325 | done | a100 | 2 | rarl-mk7 GPU smoke | team |  |
| xterra_1324 | cancelled |  |  | rarl-mk7 GPU smoke | team | cancelled by request |
| xterra_1323 | failed | a100 | 4 | Train Pulsar S4 from Hybrid 6383842 measured MuJoCo rollouts | builder | exit 1; see train.log |
| xterra_1322 | failed | a100 | 0 | Matched S2 and S3 retry with paired calibration, fixed-prior | builder | exit 1; see train.log |
| xterra_1321 | failed | a100 | 1 | S2 grip expert, seed 2: grip-only GRU / 3-Gaussian mixture / | <redacted> | exit 1; see train.log |
| xterra_1320 | failed | a100 | 1 | S2 grip expert, seed 1: grip-only GRU / 3-Gaussian mixture / | <redacted> | exit 1; see train.log |
| xterra_1319 | done | a100 | 1 | S2 grip expert, seed 0: grip-only GRU / 3-Gaussian mixture / | <redacted> |  |
| xterra_1318 | done | a100 | 0 | S2 on Pacejka tyre physics (~1 h): same 80 worlds, seed and  | <redacted> |  |
| xterra_1317 | done | a100 | 0 | S2 quick round 2: all 9 held-out drivers, seed 0, up to 100  | <redacted> |  |
| xterra_1316 | done | a100 | 0 | S2 quick round 1 (short): 10 estimator arms incl. new ideas  | <redacted> |  |
| xterra_1315 | cancelled | a100 | 2 | S2 transfer study, seed 2 (rerun of xterra_1314, which hit G | <redacted> | cancelled by request |
| xterra_1314 | failed | a100 | 1 | S2 transfer study, seed 2: TCN vs GRU vs LRU (+ t-head, rand | <redacted> | exit 1; see train.log |
| xterra_1313 | cancelled | a100 | 0 | S2 transfer study, seed 1: TCN vs GRU vs LRU (+ t-head, rand | <redacted> | cancelled by request |
| xterra_1312 | cancelled | a100 | 1 | S2 transfer study, seed 0: TCN vs GRU vs LRU (+ t-head, rand | <redacted> | cancelled by request |
| xterra_1311 | failed | a100 | 1 | Train & ablate Stage 2 (ESIKF+GMO, beta-NLL, SwAV) and Stage | builder | exit 1; see train.log |
| xterra_1310 | done | a100 | 2 | Train sf_brake_sprint | team |  |
| xterra_1309 | done | a100 | 2 | Train sf_brake_mid | team |  |
| xterra_1308 | done | a100 | 2 | Train sf_roll_r4 | team |  |
| xterra_1307 | done | a100 | 4 | Train sf_mid_l13 | team |  |
| xterra_1306 | done | a100 | 1 | Train sf_roll_long | team |  |
| xterra_1305 | done | a100 | 2 | Train sf_mid_long | team |  |
| xterra_1304 | done | a100 | 2 | Train sf_mid_smoke | team |  |
| xterra_1303 | cancelled | a100 | 2 | Train sf_mid_long | team | cancelled by request |
| xterra_1302 | done | a100 | 2 | X3b hedge: exact job-1297 recipe (team RMA r10j warm start,  | team |  |
| xterra_1301 | done | a100 | 1 | X3: fine-tune team RMA r10j (the base that climbs 8 cm stair | team |  |
| xterra_1300 | done | a100 | 2 | X2 stairs: fine-tune team RMA r10k with a real stair curricu | team |  |
| xterra_1299 | done | a100 | 0 | X1 driving policy: fine-tune team RMA r10k (sim2real-policy) | team |  |
| xterra_1298 | done | a100 | 2 | X1 driving policy: fine-tune team RMA r10k (sim2real-policy) | team |  |
| xterra_1297 | done | a100 | 1 | X1 driving policy: fine-tune team RMA r10j (sim2real-policy) | team |  |
| xterra_1296 | done | a100 | 1 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1295 | done | a100 | 2 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1294 | done | a100 | 2 | x1281 sweep PART 2 wave shard 1/2 from block 1000 | team |  |
| xterra_1293 | done | a100 | 2 | x1281 sweep PART 2 wave shard 0/2 from block 1000 | team |  |
| xterra_1292 | done | a100 | 2 | x1281 sweep PART 2 wave shard 2/3 from block 0 | team |  |
| xterra_1291 | done | a100 | 2 | x1281 sweep PART 2 wave shard 1/3 from block 0 | team |  |
| xterra_1290 | done | a100 | 2 | x1281 sweep PART 2 wave shard 0/3 from block 0 | team |  |
| xterra_1289 | done | a100 | 2 | x1281 sweep PART 1 wave shard 4/5 reps 0+ factors v_cmd,vy_c | team |  |
| xterra_1288 | done | a100 | 2 | x1281 sweep PART 1 wave shard 3/5 reps 0+ factors v_cmd,vy_c | team |  |
| xterra_1287 | done | a100 | 2 | x1281 sweep PART 1 wave shard 2/5 reps 0+ factors v_cmd,vy_c | team |  |
| xterra_1286 | done | a100 | 2 | x1281 sweep PART 1 wave shard 1/5 reps 0+ factors v_cmd,vy_c | team |  |
| xterra_1285 | done | a100 | 2 | x1281 sweep PART 1 wave shard 0/5 reps 0+ factors v_cmd,vy_c | team |  |
| xterra_1284 | done | a100 | 2 | x1281 sweep BENCH: gate (flat 100 m at the deploy.yaml max c | team |  |
| xterra_1283 | done | a100 | 1 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1282 | done | a100 | 1 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1281 | done | a100 | 1 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1280 | done | a100 | 2 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1279 | oom | a100 | 4 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team | ran out of GPU memory; the card needs fewer bots or a bigger GPU |
| xterra_1278 | oom | a100 | 2 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team | ran out of GPU memory; the card needs fewer bots or a bigger GPU |
| xterra_1277 | done | a100 | 0 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1276 | done | a100 | 4 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1275 | done | a100 | 1 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1274 | done | a100 | 0 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1273 | done | a100 | 4 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1272 | done | a100 | 4 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1271 | done | a100 | 1 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
| xterra_1270 | done | a100 | 4 | Sim2real (base arm, motor/kp/latency DR) from C_full_s2, no  | team |  |
