DHAV-Hy Bounded-Adversary RA-RL + Real2Sim Testing Bundle
=========================================================

Included Policies:
- MODEL_A/: Primary full-speed RA-RL champion
  * Top sprint: 8.30-8.46 m/s (0 falls across 32 / 33 / 35 rad/s wheel band)
  * 0/5 falls on diagnostics (incl. imu_lpf15_delay20ms PASS at 5.13/7.51 m/s, 0 SC)
  * 0/6 falls, 0 SC on hardware-stress (stiction, +-12% motor asym, battery sag, 10ms obs + 20ms act delay)
  * 0/5 falls, 0 SC on gait-transition smoothness
  * 90/92 PASS on downhill 92-scenario core matrix
  * Pi 4B inference latency: 4.35 ms p99 (< 5.0 ms)

- MODEL_B/: Zero-SC RA-RL champion (sprint-gated full-SC guard)
  * 21/21 PASS with 0 self-collisions across unseen OOD seeds (9500, 9600, 9700)
  * 0/6 falls, 0 SC on hardware-stress
  * 0/5 falls on diagnostics (imu_lpf15_delay20ms PASS, 0 SC)
  * 0/5 falls, 0 SC on gait-transition smoothness
  * Pi 4B inference latency: 4.54 ms p99 (< 5.0 ms)

I/O & Deployment Contract:
- Artifact: self-contained TorchScript nn.Module (final.pt)
- Input: (1, 360) or (360,) float32 tensor in term_major_oldest_first 6-frame format
- Output: (1, 16) or (16,) float32 raw actions
- State Reset: automatic internal state reset when last_action == 0
- Verified Physics Settings: 0.5 ms RK4 substeps, kd=deploy, wheel speed band 32-35 rad/s
