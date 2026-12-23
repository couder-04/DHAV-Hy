# S2 problem definition (draft T1, 24 Nov 2026) - Pulsar, blind 16-joint wheeled quadruped (4 legs x hip/thigh/calf/wheel)

JOB. A causal network g reads the robot's own frames x_1..x_t (60 numbers every 20 ms, 50 Hz, evaluator-fixed) and
outputs, every tick, a belief about hidden truths z_t: for each amount a mean mu and spread sigma (Gaussian), for each
yes/no a probability p. Ideal output = the posterior p(z_t | x_1..x_t). Readers: S3 (safe speed limits), S4 (the
policy, actor ~1M weights per organiser guidance), S5 (guard).

FRAME x_t (60): cmd vx,vy,wz (3) | gyro x0.25 (3) | gravity unit vector in body (3) | 16 joint angles minus stand pose
(wheel angles zeroed) | 16 joint speeds x0.05 | last action (16) | pose cmd height,pitch,roll (3).
Real-robot errors present in data: cmd delay 0-60 ms, obs delay 0-40 ms, jitter, frame drop, loop-rate jitter,
bias, noise, rounding, gear play.

TARGETS (targets.py; 67 recorded, 53 guessed by default: 42 Gaussian, 11 yes/no):
- fast state (tau 0.02-2 s, ICC 0.05-0.65): vx vy vz height vx_com vy_com, contact x4 (yes/no), slip x4, slip_flag x4
- world constants (fixed per episode, ICC 1): grip, payload, payload_z, slope, side_slope, motor, rolling, sinkage,
  stickiness, air_drag, resistance, cmd_delay_ms, obs_delay_ms, tick_s, bus_sag, battery_r
- events: push_recent, drop_recent, saturated (yes/no); new (decided 24 Nov): fall within H (H 0.5 or 1 s open)
- effort: use_j = |tau|/limit for 16 joints
Some constants are visible only after an event (grip after slip, motor after saturation); label modes M1 true /
M2 lower bound until the event / M3 always-visible margin are open.

LOSS. Gaussian NLL log sigma + (y-mu)^2/(2 sigma^2); weighted BCE for yes/no (p corrected by logit - log w).
Model selection per guess: gain over the train-mean prior, mean over heads (decided 23 Nov).

DATA (32k collection, 24 Nov): 29,022 episodes x 12 s, 8 driver policies (4 gait families), max-entropy world draws,
96.7 h recorded, 74.3 h before the fall cut, 38.5 % of episodes fall (median 4.0 s; driven by delays).
Each slow constant is off-nominal in 2,976-6,808 episodes; 19-25 % of those have < 4 s before the cut.
Piles at nominal 77-98 % of rows for many constants. Split 64/16/20 by episode.

WHAT WENT WRONG BEFORE (round 1c, 1,309 worlds, H1 = age-layered history (10 raw frames + 8 thinned every 5th +
2 running averages T=1,3 s) -> MLP ~0.41M): fast states learn (vx R2 0.81); constants stay at the mean
(pred spread 7-37 % of true), no gain after 6 s -> no memory over seconds. Causes found: too few worlds, no dropout,
pooled early stop, biased BCE, sequence path drops the mask.

CANDIDATES BUILT (nets.py, all ~0.4M weights, causal on the per-step channel stream): A TCN + slow EMA bank,
B fast+slow GRU, C gated linear recurrence (LRU, tau 0.2-20 s), D token transformer over age-gathered rows.
Inputs today: sense.py layered history, fills (random N(mean,std) + mask at start), EMA fades a=exp(-dt/T),
fade bank 0.1..6.4 s, theory T* = (sigma^2 dt / 4 r^2)^(1/3).

CONSTRAINTS. Causal, streaming at 50 Hz, same code in sim and on a Pi-class robot (latency not measured), start with
no past (fill + mask), blind (60 numbers only), official actuator config, no training on the laptop.

MEASURES. Per guess on held-out episodes: NLL gain over prior, R2, calibration (|y-mu|<sigma ~ 68 %), AUC/Brier for
yes/no; split by time since start, by evidence (before/after first slip or saturation), near/far from a fall,
held-out driver.
