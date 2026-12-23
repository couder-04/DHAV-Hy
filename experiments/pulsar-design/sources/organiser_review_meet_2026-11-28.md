# Organisers' review meet (PDF shared by the user, 28 Nov 2026), and what it changes

Later confirmations and the thread status are in `organiser_status_2026-11-30.md` (braking flip timed 29 Nov
12:32pm; eval uses only the measured leg curve; 100+ scenarios daily; hardware run has no FPV camera).

Source: `pulsar/something_nothing/organisers Robotics Review Meet.pdf` (3 pages; not committed). Summary in our words.

Gate first (deployable in sim: stable posture, no self-collision, no erratic motion, follows commands), then speed
and COT (battery power on hardware). Not accepted: base too low or too high, large height changes, too much lean in
sideways motion, wheels tucked in / behind hips, front wheels at or below the CoM, hip spreading (advice: hip-side
joint at 0), wheels or legs nearly touching, sudden motion on a new command, heavy leg use when not needed (4-5 m/s),
not tracking vx / vy / yaw (vy: after a kick it cannot slow down), drift at zero command, yaw that works only on low
friction (tested at higher friction), cannot stand up, slides. Also: no nosedive at high acceleration; smooth joint
motion; self-collision may get a distance margin; pushes any time, also while rolling; "No stairs" (ambiguous: no
stairs in the tests, or no pushes on stairs); motors derated on hardware, do not rely on peak torque; saturation
allowed but cut needless power; commands outside the trained range can be ignored; policy size cap to come;
hardware run 100 m track; leg dyno curve shared, wheel curve to follow, braking = flip the curve; sensor history
synchronised, length can change.

## S2
- Keep / emphasise: height, tilt (gravity), vx / vy / yaw, slips, torque use (derating), bus sag / battery (COT).
- Candidates: a power / COT estimate head; min wheel-to-wheel distance (self-collision margin, for S5); posture
  margin (height vs stance band).
## S3
- "Safe" (Q2) must include the gate, not only falls: posture in band, tilt / lean limit in sideways motion, no
  self-collision margin breach, no violent motion -> R-a extended.
- Speed-up cap also against nosedive (pitch), not only grip and wheel lift.
- Torque margin cap (L7) supported: hardware derates, do not rely on peak torque.
- Governor needs a jerk / smoothness limit too (no sudden motion on a new command).
- Pushes at any time while rolling: push sweep should include higher speeds (6, 8 m/s).
- Stairs maybe not tested: the terrain table loses priority (ask the organisers to confirm).
- Commands outside the declared range are ignored: S3 caps only matter inside it; do not over-cap (tracking scored).
## S4
- Reward / constraints: height near stance, hip-side near 0, wheels under the front, no hip spread, smooth joints,
  stance hold at zero command (joint-position or joint-force penalty), yaw tracking trained at high friction, COT
  from battery power, roll (not legs) at moderate speed, torque derating in training, self-collision distance margin,
  pushes while rolling, no nosedive.

## Gate metrics and S3 additions (side chat, 28 Nov; draft, thresholds open)
Measurable form of each "not accepted" item (per episode; thresholds to set from today's policies and T1-T5):
| Item | Metric | Stage |
|---|---|---|
| Jerk / violent motion | base jerk RMS ||da/dt||; action rate ||a_t - a_(t-1)||; action 2nd diff ||a_t - 2a_(t-1) + a_(t-2)||; joint accel RMS | S3 governor, S4 reward, gate |
| Start wobble | overshoot and settling time after a command step | S3 governor, gate |
| Height | |z - z_stance| mean and max; std(z) while moving | S4, gate |
| Tilt / lean | |roll|, |pitch| max; roll in sideways motion | S3 lateral cap, S4, gate |
| Nosedive | peak pitch rate and min front-body clearance in hard braking / obstacle | S3 brake cap, S4 |
| Hip-side joint | |q_hipside| mean (target 0); hip spread | S4, gate |
| Wheel placement | x_front_wheel - x_CoM >= margin; wheels not behind hips | S4, gate |
| Self-collision margin | min wheel/leg pair distance (not only contact), e.g. FK wheel-wheel vs 0.215 m | S5, S4, gate |
| Needless effort | sum tau^2, peak contact force, mechanical power at 4-5 m/s | S4 |
| COT | P / (m g v), P = sum max(tau qdot, 0) + I^2 R (battery side) | S4, report |
| Derating | share of time |tau| / tau_avail > 0.8 | S3 L7, S4 |
| Drift at zero command | position and heading drift over 10 s; joint deviation from stance | S3 deadband, S4 |
| Tracking | yaw-rate error during pure vx; vy error; yaw at high friction | S3 (do not over-cap), S4 |
S3 additions: (1) jerk limit in the governor (S-curve: |du/dt| <= a_max, |d2u/dt2| <= j_max); (2) brake cap vs
nosedive a_brake <= g x_f / h and speed-up cap a <= g x_r / h (x_f, x_r: CoM to front / rear wheel contact, h CoM
height; values from the model, not set); (3) lateral cap |v w_z + dvy/dt| <= g tan(phi_max); (4) deadband + stance
flag at near-zero command; (5) cap at reachable speed (no straining at 5 m/s); (6) torque margin L7 for both
policies (derating); (7) after a detected push, short speed hold / lower cap; (8) clamp to the declared range only.
