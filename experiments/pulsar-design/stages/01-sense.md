# Stage 1: Sense

**Status:** design closed, 16 Nov 2026. A few sizes are still filled in by experiment.

**What it does:** every 20 ms, it gives the network what the robot can sense, plus a view of the
recent past.

## 1. What comes in (fixed)

One frame of 60 numbers. We cannot add to it.

| Part | Numbers |
|---|---|
| Speed command (forward, sideways, turn) | 3 |
| Gyro: how fast the body turns | 3 |
| Gravity direction: which way is down | 3 |
| Joint angles | 16 |
| Joint speeds | 16 |
| Last action | 16 |
| Pose command (height, pitch, roll) | 3 |

No accelerometer, no speed sensor, no compass. Those exist only in the simulator. We use them in
training (critic, true answers), never in the policy.

## 2. What we decided

| | Choice | Value |
|---|---|---|
| D10 | Command range | stick −1 to 1 on every axis, times our declared maxima. The network sees m/s |
| D12 | History | layers by age: raw recent frames → every 5th frame out to 50 → slow running averages → a GRU last, only if needed |
| D11 | Delay in training | legs 0 to 60 ms (wheels half), observation 0 to 40 ms |
| D9 | Gyro errors in training | a bias per run that drifts slowly |
| D15 | More sensing cases in training | gyro noise, gravity bias and lag, joint angle noise / wrong zero / coarse steps, joint speed noise, gear play and flex. Starting ranges in Note 4, set by 1b |
| D14 | More timing cases in training | delay jitter, frame drop, loop-rate jitter, driver smoothing. Starting ranges: 0–20 ms, 0–5 %, ±10 %, set by 1b |
| D13 | Test | the three checks below |

## 3. Real-robot cases (Note 4)

What the real robot does to the 60 numbers, and where each case stands.

| Group | Cases | Decided | Proposed, not decided |
|---|---|---|---|
| Timing | command delay, observation delay, delay jitter, frame drop, loop-rate jitter, driver smoothing | all six: both delays (D11); the other four (D14), ranges still set by 1b and 1c | none |
| Sensing | gyro noise and drift, gravity bias and lag, joint angle errors, joint speed noise, gear play | all of them: gyro drift (D9); the rest (D15), ranges still set by 1b and 1c | none |
| Start and format | history start fill, number precision | to be tested, not modelled (user, 16 Nov); tests in sub-stage 1a | none |

Stage 1 is finished when every case has a model, a range and a passed test.

## 4. Sub-stages (Note 4, section 4; none run)

| | Question | Needs |
|---|---|---|
| 1a | Same frame and history as every evaluator? | one evaluator run |
| 1b | Which cases does an existing policy already survive? | `sim2real-bench`, CPU, no training |
| 1c | Ranges for each case | 1b's result |
| 1d | Does training with the cases keep the speed? | GPU training |
| 1e | Size of each history layer | GPU training |

Exact plan for 1a and 1b: Note 4, section 5. **1b done (E8, Note 4 section 5b):** both
policies survive all timing cases up to 60 ms; a wrong joint zero is the weak spot for both. 1a
not run yet.

## 5. Still to fill in

| What | How |
|---|---|
| Size of each history layer | experiment (ledger O12) |
| Ranges for the proposed real-robot cases | sub-stages 1b and 1c (O24) |
| Delay: guess it or look ahead | when the pipeline exists (O22) |

## 6. How we test it

| Check | Status |
|---|---|
| 1. Our frame equals the evaluator's frame | needs an evaluator run |
| 2. Our history is stacked and started the same way | needs an evaluator run |
| 3. The evaluator accepts our history length | passed for 10, 25, 50 frames (E7) |

## 7. Where it goes in the code

Not written yet. When it is:

- **Policy file:** builds the history layers from the evaluator's frames.
- **deploy.yaml:** `history_size` set to the length of the raw layer plus thinned layer.
- **Training config:** command range, delay, gyro drift, each tagged with its ID.
- **Checks:** `tools/check_history_len.py` (check 3); checks 1 and 2 to write.

The reasons behind each choice are in the Note 3 tab.

## 8. Maths behind the explainer tab (22 Nov)

Shown in `reports/pipeline_explainer.html`, tab "1 · Sense". Sources and status of each line:

| Item | Formula / number | Source | Status |
|---|---|---|---|
| Frame | x_t in R^60 every 20 ms: cmd 3, gyro 3, gravity 3, q 16, qdot 16, last action 16, pose cmd 3 | section 1; Note 3 section 1 | given |
| Wheel speed as a speed cue | v ~ omega*r; 70 rad/s x 0.086 m = 6.0 m/s | r from constants (0.086 m); 70 rad/s is an example | worked example, not measured |
| Delay distance | d = v*tau; 8 m/s x 0.04 s = 0.32 m | Note 3 section 1b | given |
| Delay phase lag | 360 deg * f * tau; f = 3 Hz assumed, tau = 40 ms -> 43 deg | standard delay phase; f = 3 Hz is an assumption, not measured on F3v7 | worked example |
| Delay ranges | legs 0-60 ms (wheels half), observation 0-40 ms | D11 | decided |
| History layers | F1 10 raw = 600, F2 5 thinned = 300, F3 2 averages = 120; total ~1,020 (E10 layered used 1,081) | D12; Note 3 section 3 | decided shape, sizes open (O12) |
| Running average | s <- a s + (1-a) x, a = exp(-dt/T); T=1 s -> 0.980, T=3 s -> 0.9934; 95 % forgotten after 3T | Note 3 (E1 option) | maths |
| Joint-zero torque error | tau_err = kp * delta = 40 x 0.02 = 0.8 N m | kp 40 from deploy.yaml (Note 3 PD example) | maths |
| E8 | 954 trials per policy; delays to 60 ms, frame drop 10 %, jitter, play, flex: pass; obs delay 60 ms r10k 0.89; encoder offset 0.04 rad r10k 0.78, 1700 0.60 | results/stage1/E8_1b_summary.txt | measured |
| Open | 1a frame match; O12 layer sizes; 1c ranges | section 4 | open |

## 9. Sub-page "Frames and memory length: the maths" (22 Nov)

Opened from the Stage 1 tab only (`reports/pipeline_explainer.html#s1-mem`). All maths, no new runs.

| Item | Formula | Worked number | Status |
|---|---|---|---|
| Nyquist at 50 Hz | f_max = 1/(2 dt) | 25 Hz | maths |
| F1 length | must hold tau_max/dt frames + response | 60 ms = 3 frames; F1 = 10 frames = 0.2 s | maths; F1 size still open (O12) |
| Stride length in frames | 1/(f dt) | 3 Hz -> 17 frames | f = 3 Hz assumed, gait rate not measured |
| F2 thinning | f_max = 1/(2 * 5 * dt) | 5 Hz; 3.3 samples per 3 Hz stride; 1 s window ~ 3 strides | maths |
| EMA filter | a = exp(-dt/T); f_c = 1/(2 pi T); var ratio (1-a)/(1+a) ~ dt/(2T); ramp lag = T | T=1 s: f_c 0.16 Hz, noise x0.1 (0.5 -> 0.05 rad/s), 3 Hz ripple ~5 % | maths |
| Best T | E^2 = sigma^2 dt/(2T) + (rT)^2 -> T* = (sigma^2 dt / (4 r^2))^(1/3) | slope: sigma 0.01 (2e gravity noise), r 0.17 rad/s (assumed 10 deg in 1 s) -> T* 0.026 s | maths; r is an assumption |
| Check against E13 | slope R2 0.96 at 6 frames; payload 0.61 (6 frames) -> 0.76 (50) | — | measured (E13) |
| Speed-dependent fade | 3T <= L/v | L = 5 m assumed: 8 m/s -> T <= 0.21 s; 2 m/s -> T <= 0.83 s | assumption on L; fade in metres a = exp(-v dt / L_T) is an open option, not decided |

## 10. Sub-page "Is 50 Hz guaranteed?" (22 Nov)
| Item | Formula / fact | Source | Status |
|---|---|---|---|
| Sim timing | dt_sim 0.0005 s RK4; decimation round(0.02/0.0005) = 40; tick in simulated time | dhav1w.xml line 24; eval_policy_dhav1w.py:336-337 | given |
| policy_dt | read from our deploy.yaml; wall-clock pacing only with the viewer | eval_policy_dhav1w.py:182, 533-540 | given |
| Real-robot condition | on time iff worst-case loop time C_max < 20 ms | — | maths; C_max not measured (G13) |
| Compute estimate | ~1.35 M MAC (guesser 0.35 M + actor ~1 M) -> ~2.7 ms at ASSUMED 1 GFLOP/s | — | estimate |
| Tick-counted clock | f_real = f/(1+eps): 3 Hz at +10 % -> 2.73 Hz | — | maths |
| Delay margin | stable while omega_c * tau < phase margin; PM 45 deg, omega_c 2 pi 5 Hz -> 25 ms | — | ASSUMED numbers, illustration |
| Period observable | dt_hat ~ (q_t - q_{t-1}) / qdot | — | idea: stage 2 guess candidate (user decides) |
| Handling | train with rate jitter +-30 %, drop 10 %, jitter 40 ms (decided widest ranges); E8: both policies 100 % at those levels | worlds-and-ranges.md; E8 | measured (E8) |
