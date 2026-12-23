# T19 phase 1 - SPRINT (BTs3) + heading hold (16 Nov 2026, 20:09-20:20)

Files: `work/runs/t19/h0/k<k>_i<i>/` (exports + probes), `work/runs/t19/scan.sh`, `equiv.py`, `trace_y.py`.
Hold = `cpg.yaw_hold` inside `export_gait.py` (non-learned, A2 applies). It engages only while |wz command| < 0.02 and
v_ref > 0.5, so a steering driver overrides it. Organisers' physics, policy reset on, probes F G H. Gate course NOT used.

## Checks
- Re-export of `candidates/BTs3` ckpt at yaw 0/0 vs the current `final.pt`: max |output diff| 0 over 2000 random steps (equiv.py). Same ckpt file confirmed (cmp).
- **Seeds 0 and 1 gave identical numbers in every row: the evaluator is deterministic here, so each config is ONE sample, not two.**

## Scan (hands-off 100 m lateral offset, signed metres; no hold: 1.41 m unloaded, 35.81 m with 10 kg)
| k \ i | i=0 (0 kg / 10 kg) | i=0.25 | i=0.5 |
|---|---|---|---|
| 0.5 | -4.56 / 7.52 | -5.90 / -0.86 | -4.85 / -1.49 |
| 1.0 | -4.78 / 3.46 | -5.31 / -0.65 | -5.24 / -1.08 |
| 2.0 | -6.18 / 1.30 | -4.51 / -0.51 | -4.46 / -1.10 |

Other rows, all 9 configs: 0 falls in F/G/H; driven 100 m 18.56-18.62 s (no hold 18.58 / 18.60), 0 lane exits; yaw-step gain
at 1/2/4/6 m/s 0.17-0.18 / 0.18 / 0.40-0.45 / 0.40-0.51 (no hold 0.18 / 0.18 / 0.42 / 0.41): the hold does not fight a commanded turn in this probe.

## Against the plan's pass line (drift <= 2 m hands-off, every point)
- **10 kg: met for i >= 0.25** (0.5-1.5 m vs 35.8 m); i = 0 not met except k2 (1.30).
- **0 kg: NOT met at any of the 9 points** (4.5-6.2 m vs 1.41 m without the hold): the hold makes the unloaded drift worse.
- Trace (k1.0 i0.25, 0 kg): heading sits at about -2 to -2.6 deg from t = 8 s on and the offset grows to -4.7 m by t = 18 s; with 10 kg it stays within 0.2 m.
  Cause not established (guess: residual heading error left by the launch phase, slowly removed by the integral).
- Not done: carry-over without reset, more BT seeds, no-reset gate (0 falls), turn-in-place. So H0 is NOT a validated candidate yet.

## Addendum 1b (16 Nov, 20:20-20:30): later engagement of the hold - hypothesis NOT supported
Question: is the unloaded offset caused by the heading estimate going wrong during the launch? Test: hold engages only when
v_ref exceeds 2 / 3 / 4 (private copies in `work/runs/t19/vth/`, live tree untouched; k 1.0, i 0.25; one deterministic run each).
| engage above | y100 0 kg | y100 10 kg | falls (F, G, H) | driven 100 m |
|---|---|---|---|---|
| 0.5 (scan) | -5.31 | -0.65 | 0 | 18.58 s |
| 2 | -5.64 | -1.38 | 0 | 18.58 s |
| 3 | -8.26 | -1.45 | 0 | 18.58 s |
| 4 | -3.99 | -1.61 | 0 | 18.60 s |
No setting gets the unloaded offset near the no-hold 1.41 m. Caveat: the full launch lasts only ~2 s (speed 4 m/s at 1.92 s),
so v_ref > 4 still engages inside the first 2 s; later engagement than that was not tested.
Measured on the 4 m/s variant, 0 kg: the hold's own heading estimate and the true yaw both wander by 1-2 deg during the
whole run and differ by 0.2-1.9 deg (estimate minus true: 0.2 / 0.7 / 1.0 / 0.7 / 0.3 / 0.7 / 1.4 / 1.9 deg at t = 2, 6, 8, 10, 14, 18, 24, 30 s); the estimate does not stay at 0 either.
Inferred (not tested): the hold is an outer loop on a yaw-rate response with measured gain ~0.4 at 4-6 m/s, so it cannot
keep heading within about 1 deg, and at 5.4 m/s a 2 deg error is about 0.2 m/s sideways. Raising k to 2.0 did not help (4.5-6.2 m).
Where this leaves H0: the hold is a trade, not a fix. Loaded drift 35.8 -> about 0.5-1.6 m; unloaded 1.4 -> 4-8 m.
Whether the competition's lanes are loaded or unloaded decides which side wins; that was not checked.

## Addendum 1c (16 Nov, 20:35-20:45): no policy reset (as the organisers' own scripts run) reverses the unloaded verdict
Hands-off 100 m lateral offset, three consecutive runs in ONE worker without reset (sim seeds 0, 1, 2), unloaded / 10 kg, metres:
| policy | unloaded run 1, 2, 3 | 10 kg run 1, 2, 3 |
|---|---|---|
| BTs3, no hold | 1.41, 15.59, 19.26 | 43.21, 45.28, 48.14 |
| BTs3 + hold k1.0 i0.25 | -5.31, -5.85, -6.04 | -1.58, 0.10, -0.20 |
| BTs3 + hold k2.0 i0.25 | -4.51, -5.88, -5.07 | -1.54, 0.56, 0.29 |
- The 1.41 m of the plain export is the first run only (reset state); carried over, plain BTs3 drifts 15-19 m unloaded. Cause of the growth not investigated (state carried between runs is CPG phase, speed reference, launch latch, last-action history).
- The earlier broader no-reset run of plain BTs3 (F + the other probes in one worker, F came after other tests): 4.27 m unloaded, 48.65 m loaded; other probes within ~0.03 m/s of the reset run; 2 falls, the same two 250 N pushes (rows not in both runs: C and D were not run).
- With the hold the offset is steady run to run (-5.3 / -5.9 / -6.0) and loaded runs end within 1.6 m, but it is still above the plan's 2 m line unloaded.
- Decision (user said unloaded; the user also pointed at the other pipeline's controller, whose deploy.yaml has yaw_k 1.0, yaw_i 0.25 = the same hold): **H0 = BTs3 + hold k1.0 i0.25** (`work/runs/t19/H0_export`), because in the no-reset condition the plain export is worse than the hold even unloaded (worst case 19 m vs 6 m).
- That other pipeline's own README says its low-drift result holds in one MuJoCo run and that its official-suite dash left the lane within metres; copying its controller adds nothing beyond what was tested here.
- Still not done for H0: the no-reset gate with falls, more BT seeds (the deterministic evaluator gives one sample per config), turn-in-place, torque-ratio time.
