These expectations assume a blind, 23 kg, 16-DoF wheeled-legged robot (12 leg joints, 4 sagittal wheels) running a 50 Hz policy. Thresholds not taken from a formal standard are marked **GUESS**. Uncertain or non-standardized literature links are marked **UNSURE**.

---

## 1. Command Following

### 1.1 Forward and reverse speed tracking (`vx`)
- **Meaning:** Matches commanded forward and backward speeds across slow, cruise, and sprint ranges.
- **Test:** RMSE of base `vx` across a command sweep from −2.0 to +4.5 m/s after settling; pass if RMSE < 0.15 m/s or < 8% of command (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022 (`legged_gym`); Bjelonic et al., 2022; Margolis et al., 2022.

### 1.2 Lateral velocity tracking (`vy`)
- **Meaning:** Moves sideways cleanly via stepping or leg-wheel coordination despite fixed sagittal wheels.
- **Test:** RMSE of base `vy` for commands in [−1.0, +1.0] m/s with `vx = 0, wz = 0`; pass if RMSE < 0.15 m/s and unintended yaw drift < 5 deg/s (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022; Bjelonic et al., 2021.

### 1.3 Yaw-rate tracking (`wz`)
- **Meaning:** Turns in place and steers while moving at the commanded angular rate.
- **Test:** RMSE of yaw rate across [−2.0, +2.0] rad/s at `vx = 0` and `vx = 2.0` m/s; pass if RMSE < 0.15 rad/s and in-place XY center drift < 0.20 m over 360 deg (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022; Margolis et al., 2022.

### 1.4 Combined omnidirectional tracking (`vx + vy + wz`)
- **Meaning:** Tracks simultaneous forward, sideways, and turning commands without axis cross-talk.
- **Test:** Random 3-axis command episodes; pass if all three axes stay within 15% of command after 0.5 s settling and fall rate = 0% (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022; Bjelonic et al., 2021.

### 1.5 Straight-line heading hold
- **Meaning:** Runs straight with zero yaw command instead of veering left or right during a 100 m dash.
- **Test:** 100 m straight run with `wz = 0`; pass if lateral lane deviation < 2.0 m over 100 m (or < 1.5 deg mean drift) without operator correction (**GUESS**).
- **Benchmarks/Papers:** NIST/ASTM E2803 mobility lane tests (Jacoff et al., 2010–2023, **UNSURE** on exact test ID).

### 1.6 Low-speed creep and precision positioning
- **Meaning:** Moves smoothly at tiny commands without stick-slip jerks or deadband jumps.
- **Test:** Command `vx = 0.08` to `0.25` m/s for 5 s; pass if speed RMSE < 0.05 m/s and longitudinal jerk RMS < 5 m/s³ (**GUESS**).
- **Benchmarks/Papers:** **UNSURE** (rarely reported as a standalone RL metric; common in industrial Spot/ANYmal acceptance tests).

### 1.7 Top-speed sprint tracking
- **Meaning:** Reaches and holds high forward speed cleanly for the full 100 m dash.
- **Test:** 100 m sprint on flat ground and grass; pass if sustained speed ≥ 4.0–5.0 m/s (target class dependent), speed ripple < 5%, and 0 falls (**GUESS**).
- **Benchmarks/Papers:** Margolis et al., 2022; Ji et al., 2022; Bjelonic et al., 2022 (**UNSURE** on wheeled 100 m benchmark).

### 1.8 Command responsiveness (latency and rise time)
- **Meaning:** Reacts promptly to joystick changes without sluggish lag or phase oscillation.
- **Test:** Step input from 0 to 1.5 m/s; pass if 10–90% rise time < 0.6 s and overshoot < 15% (**GUESS**).
- **Benchmarks/Papers:** Hwangbo et al., 2019; Margolis et al., 2022 (**UNSURE** on standard step-response metric).

### 1.9 Infeasible-command clamping
- **Meaning:** Safely caps impossible command combinations (e.g., max `vx` + max `vy` + max `wz` at lowest crouch) instead of tumbling.
- **Test:** Inject corner-of-envelope commands simultaneously for 5 s; pass if robot stays upright, obeys limits, and moves in the commanded direction (**GUESS**).
- **Benchmarks/Papers:** **UNSURE** (common in commercial controllers; rarely standardized in academic RL papers).

### 1.10 Crisp stopping on zero command
- **Meaning:** Stops promptly when velocity commands drop to zero, with no long coasting or step-stumble.
- **Test:** Drop command from 2.0 m/s to 0; pass if speed falls below 0.05 m/s within 0.8 s and stopping distance < 1.0 m (**GUESS**).
- **Benchmarks/Papers:** **UNSURE** (standard in NIST braking/control tests, Jacoff et al., **UNSURE**).

---

## 2. Transitions

### 2.1 Stand-up from rest or crouch
- **Meaning:** Rises smoothly from folded rest to nominal standing height without wheel slip or joint slam.
- **Test:** Transition from belly-rest to standing height; pass if completion time < 2.5 s, XY drift < 0.10 m, and peak vertical impact < 1.5 × body weight (**GUESS**).
- **Benchmarks/Papers:** Hwangbo et al., 2019; Smith et al., 2022 (**UNSURE** on stand-up benchmark).

### 2.2 Controlled lie-down / sit
- **Meaning:** Lowers gently to rest with wheels braked and no hard chassis slap.
- **Test:** Command transition to rest posture; pass if torso touchdown vertical speed < 0.25 m/s and XY roll-away < 0.05 m (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

### 2.3 High-acceleration launch (100 m sprint start)
- **Meaning:** Launches hard from standstill to sprint speed without pitching up into a wheelie flip or spinning wheels uselessly.
- **Test:** Step `vx` from 0 to max sprint on grass; pass if 0→3.5 m/s takes < 1.5 s, pitch stays < 15 deg, and 0 falls (**GUESS**).
- **Benchmarks/Papers:** Margolis et al., 2022; Ji et al., 2022 (**UNSURE** for wheeled launch).

### 2.4 Hard braking and emergency stop from sprint
- **Meaning:** Decelerates rapidly from top speed without nose-diving, endo-flipping, or fishtailing.
- **Test:** Step `vx` from 4.5 m/s to 0; pass if robot stops upright, pitch stays > −18 deg, and yaw spin < 15 deg (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

### 2.5 Direction reversal
- **Meaning:** Reverses `+vx` to `−vx`, `+vy` to `−vy`, or `+wz` to `−wz` cleanly without base whip or leg collision.
- **Test:** Instant sign flip from +2.0 to −2.0 m/s (and ±1.0 m/s lateral, ±1.5 rad/s yaw); pass if zero falls and reversal completes within 1.5 s (**GUESS**).
- **Benchmarks/Papers:** Margolis et al., 2022 (**UNSURE** on formal reversal metric).

### 2.6 Smooth policy handover / activation
- **Meaning:** Engages from a default standing controller without a sudden jump, torque spike, or squat.
- **Test:** Switch into 50 Hz policy from static PD stand at random minor leg offsets (±3 deg); pass if height dip < 3 cm and peak torque < 60% max (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

### 2.7 Turn entry and exit blending
- **Meaning:** Enters and exits high-speed curves smoothly without roll overshoot or outer-wheel liftoff.
- **Test:** S-curve command (`vx = 3.0` m/s, `wz` alternating ±1.0 rad/s); pass if all 4 wheels maintain controlled contact/stepping and roll error < 10 deg (**GUESS**).
- **Benchmarks/Papers:** Bjelonic et al., 2021; Caluwaerts et al., 2023 (Barkour, **UNSURE** on roll metric).

---

## 3. Posture and Pose Commands

### 3.1 Body height tracking (`z`)
- **Meaning:** Holds commanded height from low crouch to tall stance while still or moving.
- **Test:** Sweep height across operational range (e.g., 0.25–0.45 m for a 23 kg dog) while stationary and at 1.5 m/s; pass if RMSE < 0.02 m (**GUESS**).
- **Benchmarks/Papers:** Margolis & Agrawal, 2023 (*Walk These Ways*); Bjelonic et al., 2021.

### 3.2 Body pitch tracking
- **Meaning:** Tracks commanded nose-up or nose-down torso pitch accurately.
- **Test:** Sweep pitch in [−15, +15] deg at rest and at 1.0 m/s; pass if RMSE < 2.5 deg (**GUESS**).
- **Benchmarks/Papers:** Margolis & Agrawal, 2023; Bjelonic et al., 2019.

### 3.3 Body roll tracking
- **Meaning:** Tracks commanded sideways torso lean without legs slipping or lifting off unintendedly.
- **Test:** Sweep roll in [−12, +12] deg at rest and at 1.0 m/s; pass if RMSE < 2.5 deg and no unintended foot liftoff (**GUESS**).
- **Benchmarks/Papers:** Margolis & Agrawal, 2023 (**UNSURE** on roll command benchmark).

### 3.4 Pose–locomotion decoupling
- **Meaning:** Changing height, pitch, or roll does not cause unwanted velocity drift, and changing velocity does not break commanded pose.
- **Test:** Step height by ±8 cm or pitch by ±10 deg while `vx = vy = wz = 0`; pass if induced XY drift < 0.08 m and speed < 0.15 m/s (**GUESS**).
- **Benchmarks/Papers:** Bjelonic et al., 2019; Margolis & Agrawal, 2023.

### 3.5 Neutral-pose anti-squat, anti-dive, and turn banking
- **Meaning:** Keeps torso composed under acceleration, braking, and cornering when neutral pose is commanded.
- **Test:** Accelerate/brake at 3 m/s² and turn at 0.4 g lateral with neutral pose command; pass if undesired pitch/roll excursion < 8 deg (**GUESS**).
- **Benchmarks/Papers:** Bjelonic et al., 2019 (**UNSURE** on standard threshold).

### 3.6 Balanced weight distribution
- **Meaning:** Shares vertical load evenly across legs at neutral stance instead of overloading one corner.
- **Test:** Measure vertical ground reaction forces on flat ground at neutral pose; pass if each wheel carries 20–30% of body weight (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

### 3.7 Kinematic-limit clamping for extreme pose commands
- **Meaning:** Softly saturates extreme combined pose commands before belly strike, knee lock, or hip self-collision.
- **Test:** Command min height + max pitch + max roll simultaneously; pass if 0 self-collisions, 0 chassis hits, and robot stays stable (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

---

## 4. Disturbance Response

### 4.1 Lateral impulse push recovery
- **Meaning:** Survives sudden sideways shoves at standstill and while rolling by leaning, steering, or stepping sideways.
- **Test:** Apply sideways impulse equal to 0.8–1.2 m/s instantaneous lateral Δv (at `vx = 0` and `vx = 2.0` m/s); pass if recovery rate ≥ 95% and settling < 2.0 s (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022; Lee et al., 2020; Bjelonic et al., 2022.

### 4.2 Longitudinal impulse push recovery
- **Meaning:** Recovers from forward or backward kicks using wheel traction plus protective stepping without flipping.
- **Test:** Apply longitudinal impulse equal to ±1.2 m/s Δv; pass if recovery rate ≥ 95% and 0 body contacts (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022; Lee et al., 2020.

### 4.3 Yaw impulse recovery
- **Meaning:** Absorbs sudden twisting kicks around the vertical axis without spinning out.
- **Test:** Apply yaw angular impulse giving ±2.0 rad/s instantaneous Δwz while moving at 2.0 m/s; pass if heading recovers within 2.0 s and 0 falls (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

### 4.4 Sustained external force / pull / wind resistance
- **Meaning:** Braces legs and leans into a continuous push, leash pull, or strong gust without toppling or runaway drift.
- **Test:** Apply constant 30–50 N horizontal force (~15–22% body weight) for 5 s from 8 compass directions; pass if upright and speed error < 0.35 m/s (**GUESS**).
- **Benchmarks/Papers:** Kumar et al., 2021 (RMA); Lee et al., 2020.

### 4.5 Unmodeled payload adaptation
- **Meaning:** Carries added or off-center mass without sagging, limping, or losing velocity tracking.
- **Test:** Add +5 kg centered and +3 kg shifted 10 cm off-center (no policy re-tuning); pass if height sag < 3 cm, `vx` error < 12%, and 0 falls (**GUESS**).
- **Benchmarks/Papers:** Kumar et al., 2021 (RMA); Lee et al., 2020.

### 4.6 Drop landing absorption
- **Meaning:** Lands cleanly from a small vertical drop with compliant legs and no bounce-flip.
- **Test:** Drop from 0.25–0.40 m height at 0 and 1.5 m/s forward speed; pass if upright, no belly strike, and settled within 1.0 s (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2021/2022 (**UNSURE** on standard drop test); Hwangbo et al., 2019 (**UNSURE**).

### 4.7 Blind foot-snag / stumble recovery
- **Meaning:** Detects a blocked leg or wheel hitting a hidden curb/root and lifts over or complies instead of tripping forward.
- **Test:** Place unexpected 6–10 cm rigid bar in the path of a front wheel at 1.5 m/s; pass if robot steps/rolls over without falling in ≥ 90% of trials (**GUESS**).
- **Benchmarks/Papers:** Lee et al., 2020; Miki et al., 2022 (blind ablation).

### 4.8 Sudden friction drop (ice/mud patch)
- **Meaning:** Recovers smoothly when one or more wheels hit a sudden low-friction patch mid-stride or mid-turn.
- **Test:** Transition from μ = 0.8 to μ = 0.15 patch for 1.5 m at 2.5 m/s (straight and turning); pass if 0 falls and yaw deviation < 25 deg (**GUESS**).
- **Benchmarks/Papers:** Kumar et al., 2021; Ji et al., 2022; Lee et al., 2020.

---

## 5. Fall Anticipation and Avoidance

### 5.1 Protective stepping (capture-point response)
- **Meaning:** Takes a timely catch step before the center of mass leaves the support polygon.
- **Test:** Apply near-limit lateral push where rolling alone cannot save the robot; pass if a lateral catch step initiates within 0.20 s and prevents fall (**GUESS**).
- **Benchmarks/Papers:** Bjelonic et al., 2021/2022; Bellicoso et al., 2018 (**UNSURE**).

### 5.2 Active anti-wheelie and anti-endo balance
- **Meaning:** Uses wheel torque and leg extension to arrest incipient forward or backward tip-overs.
- **Test:** Rapid pitch disturbance (±20 deg) on a slope or during hard braking; pass if pitch rate reverses within 0.25 s and robot recovers (**GUESS**).
- **Benchmarks/Papers:** Bjelonic et al., 2022 (**UNSURE**).

### 5.3 Graceful command sacrifice for survival
- **Meaning:** Temporarily ignores aggressive speed or turn commands when close to tipping, prioritizing staying upright.
- **Test:** Command sudden `wz = 2.0` rad/s at `vx = 4.0` m/s on low-friction turf (μ = 0.3); pass if robot widens turn/slows down instead of rolling over (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

### 5.4 Self-righting after a fall
- **Meaning:** Detects side-lying or upside-down states and safely rolls back onto all four wheels and stands up.
- **Test:** Spawn robot inverted and on left/right sides (10 trials each); pass if ≥ 95% recover to standing within 8 s without exceeding torque limits (**GUESS**).
- **Benchmarks/Papers:** Hwangbo et al., 2019; Lee et al., 2019 (*Robust Recovery Controller*).

### 5.5 Safe-fall impact mitigation
- **Meaning:** When a fall cannot be prevented, reduces stiffness or tucks limbs instead of slamming rigid legs into the ground.
- **Test:** Unrecoverable drop/tip test; pass if peak impulse at hip/knee joints stays below structural limit (< 3× nominal peak torque) (**GUESS**).
- **Benchmarks/Papers:** **UNSURE** (discussed in fall-damage mitigation papers, e.g., Ha & Liu, 2015, **UNSURE** for quadruped RL).

### 5.6 Belly-contact / high-centering escape
- **Meaning:** Pushes itself free with legs and wheels if the torso briefly bottoms out on a ridge or mound.
- **Test:** Spawn or drive onto a low mound contacting the belly plate; pass if robot frees itself within 5 s without stalling motors (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

---

## 6. Terrain

### 6.1 Uphill and downhill slopes
- **Meaning:** Climbs and descends ramps smoothly without slipping backward uphill or running away downhill.
- **Test:** Traverse 15–20 deg slopes up and down at 0.5–2.0 m/s; pass if speed RMSE < 0.25 m/s and 0 falls (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022; Bjelonic et al., 2021/2022; ASTM E2803 ramps (Jacoff et al., **UNSURE**).

### 6.2 Cross-slope (side-hill) traversal
- **Meaning:** Drives across an angled slope (including a crowned football pitch) without sliding sideways or rolling downhill.
- **Test:** Drive straight across a 10–15 deg cross-slope for 20 m at 2.0 m/s; pass if downhill lateral slip < 0.5 m per 10 m and 0 falls (**GUESS**).
- **Benchmarks/Papers:** Lee et al., 2020; Bjelonic et al., 2021 (**UNSURE** on cross-slope threshold).

### 6.3 Blind stairs and curbs (up and down)
- **Meaning:** Climbs and descends discrete steps without vision by using leg contact feedback and wheel stabilization.
- **Test:** Ascend and descend 12–16 cm steps (25–30 cm tread) at 0.5–1.0 m/s; pass if completion rate ≥ 90% and 0 falls (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022; Lee et al., 2020; Bjelonic et al., 2022.

### 6.4 Uneven, rocky, and bumpy ground
- **Meaning:** Keeps the body smooth over random elevation changes via active leg suspension.
- **Test:** Traverse Perlin/random rough terrain with ±6–10 cm height noise at 1.5–2.5 m/s; pass if 0 falls and torso vertical acceleration RMS < 3.5 m/s² (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022; Lee et al., 2020; Miki et al., 2022.

### 6.5 Compliant and deformable ground (grass, soft turf, mud)
- **Meaning:** Runs fast and stably on yielding surfaces like football grass without bouncing, sinking, or losing rhythm.
- **Test:** Sim compliant contact (ground stiffness 2–20 kN/m) + real 100 m grass dash; pass if speed loss vs rigid ground < 15% and 0 stumbles (**GUESS**).
- **Benchmarks/Papers:** Lee et al., 2020; Kumar et al., 2021 (**UNSURE** on grass stiffness benchmark).

### 6.6 Low-friction and wet surfaces
- **Meaning:** Limits wheelspin and lateral skidding on wet grass, painted pitch lines, or slick floors.
- **Test:** Run velocity and turn sweeps on μ = 0.25–0.35; pass if wheel slip ratio stays < 25% in cruise and 0 spinouts (**GUESS**).
- **Benchmarks/Papers:** Kumar et al., 2021; Ji et al., 2022.

### 6.7 High-friction / turf-grab surfaces
- **Meaning:** Turns and strafes on sticky turf or dense grass without twisting legs, hopping, or overcurrenting hip motors.
- **Test:** In-place yaw and `vy = 0.8` m/s on μ = 1.2–1.5; pass if hip abduction torque stays < 80% peak and 0 falls (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

### 6.8 Shallow holes, divots, and small gaps
- **Meaning:** Recovers smoothly when a wheel drops unexpectedly into a turf divot or small trench.
- **Test:** Random 5–8 cm deep, 15–25 cm wide depressions at 2.5 m/s; pass if 0 falls and pitch disturbance < 12 deg (**GUESS**).
- **Benchmarks/Papers:** Lee et al., 2020 (**UNSURE** on divot test).

### 6.9 Grade breaks and surface transitions
- **Meaning:** Crosses abrupt flat-to-slope, slope-to-flat, or track-to-grass boundaries without nose-diving or wheel hop.
- **Test:** Drive across 0→15 deg and 15→0 deg abrupt grade breaks at 2.0 m/s; pass if 0 belly strikes and speed dip < 20% (**GUESS**).
- **Benchmarks/Papers:** ASTM E2803 crossing ramps (Jacoff et al., **UNSURE**); Bjelonic et al., 2021.

---

## 7. Gaits and Gait Transitions

### 7.1 Pure four-wheel rolling
- **Meaning:** Rolls cleanly on all four wheels on smooth ground for maximum speed, low noise, and low energy.
- **Test:** Cruise at 2.5 m/s on flat ground; pass if all four wheels maintain ≥ 95% contact time with zero unnecessary stepping (**GUESS**).
- **Benchmarks/Papers:** Bjelonic et al., 2019; Bjelonic et al., 2022.

### 7.2 Hybrid rolling-stepping (skating / wheel-walking)
- **Meaning:** Blends rolling propulsion with leg stepping for lateral movement, tight turns, and moderate roughness.
- **Test:** Execute `vx = 1.5, vy = 0.5, wz = 0.5` on mildly rough ground; pass if tracking error < 15% and smooth contact schedule (**GUESS**).
- **Benchmarks/Papers:** Bjelonic et al., 2021; Bjelonic et al., 2022.

### 7.3 Legged stepping / trotting over obstacles
- **Meaning:** Lifts wheels cleanly to step over barriers (curbs, stairs, deep ruts) that cannot be rolled over.
- **Test:** Blind 14 cm step climb; pass if swing wheel clears riser cleanly with ≥ 3 cm margin after contact-triggered lift (**GUESS**).
- **Benchmarks/Papers:** Bjelonic et al., 2021; Lee et al., 2020.

### 7.4 Seamless automatic gait switching
- **Meaning:** Transitions automatically between rolling, hybrid, and stepping without pauses, body drops, or velocity jerks.
- **Test:** Drive from flat ground onto stairs/rough terrain and back to flat at 1.0–1.5 m/s; pass if height dip < 4 cm and no command stall > 0.3 s (**GUESS**).
- **Benchmarks/Papers:** Bjelonic et al., 2021; Bjelonic et al., 2022.

### 7.5 Swing clearance and anti-scuffing
- **Meaning:** Lifts feet high enough when stepping on grass so wheels do not drag through turf or catch obstacles.
- **Test:** Stepping/lateral motion on rough terrain; pass if horizontal impact count during mid-swing < 1 per 10 steps (**GUESS**).
- **Benchmarks/Papers:** Margolis & Agrawal, 2023; Rudin et al., 2022 (feet-air-time / clearance rewards).

### 7.6 Left-right gait symmetry
- **Meaning:** Moves symmetrically without favoring one side, limping, or chronically dragging one leg.
- **Test:** Compare left vs right duty factor, peak torque, and hip height over 20 s straight cruise; pass if asymmetry < 10% (**GUESS**).
- **Benchmarks/Papers:** **UNSURE** (frequently enforced via symmetry augmentation, e.g., Mittal et al., 2024, **UNSURE**).

### 7.7 Anti-scrubbing wheel-leg coordination in turns
- **Meaning:** Coordinates differential wheel velocities with leg angles during turns so wheels roll rather than drag sideways.
- **Test:** Constant-radius 3 m turn at 2.0 m/s; pass if average lateral wheel slip velocity < 0.20 m/s (**GUESS**).
- **Benchmarks/Papers:** Bjelonic et al., 2019; Bjelonic et al., 2021.

---

## 8. Efficiency

### 8.1 Low mechanical Cost of Transport (CoT)
- **Meaning:** Uses low mechanical energy per unit mass and distance, exploiting wheel efficiency on flat ground.
- **Test:** Compute $\text{CoT} = P_{\text{mech}} / (m g v)$ at 2.5 m/s on flat ground; pass if CoT < 0.35 (well below pure legged ~0.6–1.0) (**GUESS**).
- **Benchmarks/Papers:** Bjelonic et al., 2019; Bjelonic et al., 2022.

### 8.2 Low electrical / battery power draw
- **Meaning:** Minimizes total electrical power (including Joule heating $I^2 R$) so battery lasts through sprints and endurance tests.
- **Test:** Electrical energy over a 100 m dash at 3.5+ m/s; pass if total energy < 25–40 Wh (~1–1.5 kJ/kg) and no internal motor fighting (**GUESS**).
- **Benchmarks/Papers:** Bjelonic et al., 2019 (**UNSURE** on standard electrical CoT threshold).

### 8.3 Low wheel slip loss
- **Meaning:** Avoids wasting power spinning wheels faster than ground speed or dragging braked wheels.
- **Test:** Compare $\omega_{\text{wheel}} r$ vs projected foot ground speed during cruise; pass if mean slip ratio < 8% on dry ground (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

### 8.4 Low standing / idle power
- **Meaning:** Stands near mechanically advantageous knee/hip angles to minimize static holding current and heat.
- **Test:** Measure steady electrical power at neutral standstill for 60 s; pass if actuator power < 80–120 W for a 23 kg robot (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

### 8.5 Action smoothness and low control chatter
- **Meaning:** Outputs smooth 50 Hz actions with minimal step-to-step oscillation, protecting gearboxes and reducing heat.
- **Test:** RMS of action first difference $\|a_t - a_{t-1}\|$ and second difference; pass if high-frequency (>10 Hz) torque energy < 10% of total (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022 (action-rate penalty); Mysore et al., 2021 (CAPS, **UNSURE** for quadrupeds).

### 8.6 Zero antagonistic torque fighting
- **Meaning:** Front and rear wheels (or left and right legs) do not push against each other internally.
- **Test:** Measure sign agreement of wheel torques during steady cruise; pass if opposing wheel torque conflict < 5% of total drive torque (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

---

## 9. Safety and Self-Protection

### 9.1 Joint position limit compliance
- **Meaning:** Stays inside soft joint limits and never slams mechanical end-stops.
- **Test:** All dynamic tests combined; pass if joint angles stay within 95% of physical ROM with 0 hard-stop impacts (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022 (`dof_pos_limits` penalty).

### 9.2 Joint velocity and wheel RPM limit compliance
- **Meaning:** Respects leg joint speed limits and wheel motor back-EMF speed limits.
- **Test:** Sprint and rough-terrain episodes; pass if joint/wheel speeds exceed 95% rated max for < 1% of steps (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022 (`dof_vel_limits` penalty).

### 9.3 Motor torque and current limit compliance
- **Meaning:** Keeps continuous torque below thermal limits and peak torque below driver overcurrent trip thresholds.
- **Test:** Monitor per-joint torque over full test suite; pass if 0 overcurrent trips and RMS torque stays below continuous rating over any 60 s window (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022 (`torque_limits` penalty); Hwangbo et al., 2019.

### 9.4 Self-collision avoidance
- **Meaning:** Prevents wheels, shins, thighs, and chassis from hitting each other in any pose or maneuver.
- **Test:** Count non-foot self-contact events across all 100 sim scenarios; pass if self-collision count = 0 (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022 (undesired contacts penalty).

### 9.5 Low foot-impact forces
- **Meaning:** Places wheels gently onto the ground when stepping or landing to protect hub motors and bearings.
- **Test:** Peak vertical foot impact force during stepping/trotting; pass if peak per-wheel force < 2.5 × body weight in cruise (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022 (`feet_stumble` / contact force penalties).

### 9.6 Thermal self-preservation
- **Meaning:** Avoids sustained high-current stall states that trip thermal cutoffs mid-run.
- **Test:** 100 m sprint + 5 min mixed agility test; pass if all actuator temperatures stay < 75–80 °C and 0 thermal derating faults occur (**GUESS**).
- **Benchmarks/Papers:** **UNSURE** (standard in Unitree/ANYbotics hardware qualification, rarely in sim papers).

### 9.7 Safe stop on E-stop or command timeout
- **Meaning:** Executes a controlled brake-and-hold (or gentle crouch) if operator packets stop arriving.
- **Test:** Cut joystick stream mid-run at 3.0 m/s; pass if robot commands zero velocity within 0.2 s and stops upright safely (**GUESS**).
- **Benchmarks/Papers:** ISO 13482 (2014) safe-stop principles (**UNSURE** on numeric threshold).

### 9.8 No out-of-distribution policy blow-up
- **Meaning:** Never explodes into violent high-frequency thrashing when encountering unseen states.
- **Test:** Inject extreme random states (unusual joint angles, sudden lift-off in air, held-by-handle test); pass if actions remain bounded and smooth without violent oscillation (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

---

## 10. Behaviour at Rest

### 10.1 Rock-steady stationary stance
- **Meaning:** Stands completely still when commanded zero velocity, with no wheel creep or torso sway.
- **Test:** Hold `vx = vy = wz = 0` on flat ground for 30 s; pass if total XY drift < 0.02 m and yaw drift < 1 deg (**GUESS**).
- **Benchmarks/Papers:** Rudin et al., 2022 (`stand_still` penalty); Bjelonic et al., 2022.

### 10.2 Hill-hold on slopes (zero roll-away)
- **Meaning:** Holds position motionless on an incline without rolling downhill or nervously stepping in place.
- **Test:** Hold zero velocity on a 15 deg slope (facing uphill, downhill, and sideways) for 30 s; pass if drift < 0.05 m and 0 unneeded steps (**GUESS**).
- **Benchmarks/Papers:** Bjelonic et al., 2021 (**UNSURE** on standardized hill-hold metric).

### 10.3 Zero-command quietness (no buzz or micro-jitter)
- **Meaning:** Keeps actuators calm and quiet at rest without vibrating or chattering gearboxes.
- **Test:** Measure joint velocity RMS at standstill over 10 s; pass if leg joint velocity RMS < 0.03 rad/s and wheel speed RMS < 0.05 rad/s (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

### 10.4 Stance re-centering after stopping
- **Meaning:** Settles into a neat, symmetric four-square stance after stopping instead of staying frozen in an awkward splayed split.
- **Test:** Stop abruptly from 2.5 m/s or a lateral step; pass if feet settle within 5 cm of nominal symmetric stance within 1.5 s (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

### 10.5 Long-duration idle stability
- **Meaning:** Stays calm indefinitely at zero command without integrator windup, slow sagging, or spontaneous stepping.
- **Test:** Stand idle for 5 min; pass if height drift < 1 cm, XY drift < 3 cm, and 0 spontaneous steps (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

### 10.6 Composed reaction to gentle nudges at rest
- **Meaning:** Absorbs light casual bumps compliantly at standstill without overreacting or bolting away.
- **Test:** Apply light 5–10 N tap at standstill; pass if robot stays within 0.10 m and returns to calm rest within 1.0 s (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

---

## 11. Behaviour Under Faults or Bad Sensors

### 11.1 IMU noise, bias, and vibration tolerance
- **Meaning:** Stays stable under realistic gyro/accel noise, bias drift, and chassis vibration from rough ground.
- **Test:** Inject gyro bias (±0.05 rad/s), accel bias (±0.3 m/s²), and high-frequency vibration noise; pass if 0 falls and speed RMSE increase < 15% (**GUESS**).
- **Benchmarks/Papers:** Lee et al., 2020; Rudin et al., 2022 (observation noise randomization).

### 11.2 Heading / world-yaw drift immunity
- **Meaning:** Does not fail when absolute compass/yaw estimate drifts, because blind control uses local body frame.
- **Test:** Apply continuous artificial yaw offset/drift (e.g., 5 deg/s in estimator if unused, or remove world yaw completely); pass if performance is invariant (**GUESS**).
- **Benchmarks/Papers:** Lee et al., 2020; Kumar et al., 2021.

### 11.3 Joint encoder offset and backlash tolerance
- **Meaning:** Tolerates small calibration errors (1–3 deg) and gearbox backlash without leaning hard or pulling sideways.
- **Test:** Perturb joint zero offsets by ±2 deg randomly per leg; pass if 0 falls, heading drift < 3 deg over 20 m, and height error < 3 cm (**GUESS**).
- **Benchmarks/Papers:** Hwangbo et al., 2019; Lee et al., 2020.

### 11.4 Control-loop latency and jitter tolerance
- **Meaning:** Remains stable if observation or action transport has extra delay (10–30 ms) or occasional dropped 50 Hz ticks.
- **Test:** Add 20 ms random latency plus 2% dropped frames during sprints and rough terrain; pass if 0 falls and no divergent oscillation (**GUESS**).
- **Benchmarks/Papers:** Hwangbo et al., 2019; Tan et al., 2018 (sim-to-real latency modeling).

### 11.5 Actuator strength, friction, and voltage-sag mismatch
- **Meaning:** Handles weaker/stronger motors, higher gearbox friction, and lower battery voltage without retuning.
- **Test:** Randomize motor strength ±20%, joint friction 2×, and wheel torque ceiling −20% (simulating low battery); pass if ≥ 95% task completion (**GUESS**).
- **Benchmarks/Papers:** Kumar et al., 2021 (RMA); Lee et al., 2020; Margolis et al., 2022.

### 11.6 Partial limb/wheel torque degradation
- **Meaning:** Stays upright or stops safely if one wheel loses drive torque or one leg enters 50% thermal derating.
- **Test:** Drop one wheel max torque to 0 (freewheel) or one leg torque to 50% mid-run at 2.0 m/s; pass if robot stays upright and comes to a safe stop (or limps at reduced speed) (**GUESS**).
- **Benchmarks/Papers:** **UNSURE** (fault-tolerant locomotion papers exist, e.g., Yang et al., 2020, **UNSURE** for wheeled quadrupeds).

### 11.7 Single-sensor glitch / stale frame resilience
- **Meaning:** Does not explode if one encoder frame repeats, spikes briefly, or gets clamped by safety middleware.
- **Test:** Freeze one joint or wheel reading for 3 consecutive ticks (60 ms) mid-motion; pass if 0 falls and no torque spike > 90% max (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

---

## 12. Long-Run Consistency

### 12.1 Full 100 m sprint endurance (thermal + voltage sag)
- **Meaning:** Maintains sprint speed and stability across all 100 m as battery voltage sags and motors heat up.
- **Test:** 100 m continuous sprint on football grass; pass if final-20 m speed stays ≥ 90% of peak cruise speed and 0 faults occur (**GUESS**).
- **Benchmarks/Papers:** **UNSURE** (100 m robot sprint events exist, e.g., Cassie 2022, RAIBO / Hound 2023, **UNSURE** on standardized wheeled metrics).

### 12.2 Hidden-state / history stability over long runs
- **Meaning:** Recurrent or history-buffered policies never drift, saturate, or develop weird habits over multi-minute runs.
- **Test:** Run a continuous 10-minute mixed-command episode in sim; pass if tracking metrics in minutes 8–10 stay within 5% of minutes 0–2 (**GUESS**).
- **Benchmarks/Papers:** **UNSURE** (often overlooked in short 20 s episodic RL training).

### 12.3 Trial-to-trial repeatability
- **Meaning:** Behaves predictably across repeated runs and minor starting variations instead of succeeding only on lucky seeds.
- **Test:** 20 repeated runs per scenario with perturbed initial pose and headings; pass if success rate ≥ 95% and finish-time CV < 3% (**GUESS**).
- **Benchmarks/Papers:** Lee et al., 2020; DARPA SubT field reliability reports (Tranzatto et al., 2022, **UNSURE** on CV metric).

### 12.4 Zero progressive posture or gait degradation
- **Meaning:** Does not slowly sag in height, drift in speed, or develop an asymmetric limp over long operation.
- **Test:** Compare body height, pitch, and torque balance at `t = 10 s` vs `t = 300 s`; pass if height drift < 1 cm and torque asymmetry delta < 5% (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

### 12.5 Cold-start vs warm-hardware consistency
- **Meaning:** Runs equally well on run #1 (cold grease, full 100% battery) and run #10 (warm actuators, 30% battery).
- **Test:** Compare speed tracking and stopping distance at 100% vs 30% battery state of charge; pass if tracking error stays within 10% and 0 falls (**GUESS**).
- **Benchmarks/Papers:** **UNSURE**.

---

## Behaviours Teams Usually Forget

1. **Crowned football pitch cross-slope:** Real football fields have a subtle 1–2% crown for drainage. A blind robot with `wz = 0` slowly drifts downhill out of its sprint lane unless it resists gentle cross-slope yaw/lateral drift.
2. **Wet grass and painted pitch-line slip:** White chalk/paint lines on grass are much slicker than turf. Launching or braking with one wheel on a painted line causes sudden asymmetric spinout.
3. **Grass drag and lateral wheel-scrubbing:** Simulators model rigid point contact. Real 3–5 cm grass wraps around wheels and spikes hip abduction torque during turns and `vy` motion.
4. **Hill-hold without creeping or oscillating:** Policies trained on flat ground often roll slowly downhill at `vx = 0` on a 5–10 deg ramp, or rock back and forth endlessly.
5. **Stance re-centering after stopping:** Many policies stop cleanly in velocity but stay frozen forever in an ugly, unbalanced split stance.
6. **The two bookends of the 100 m dash (launch and finish stop):** Teams tune steady-state top speed and forget that wheelie-flipping at `t = 0.5 s` or somersaulting during braking after the finish line ruins the run.
7. **Wheel motor back-EMF ceiling at high RPM:** Real hub motors lose available torque sharply near max speed, especially under battery sag. Policies trained with flat torque limits stall or pitch forward at 70 m into a sprint.
8. **Tiny micro-commands and joystick ramps:** Policies trained on uniform random commands often buzz, jitter, or ignore commands like `vx = 0.10` m/s, and behave differently on smooth human joystick ramps versus instant sim steps.
9. **Dirty initial conditions at `t = 0`:** In real life, the robot rarely starts on perfectly flat ground with exact nominal joint angles. Policies that only see clean sim spawns twitch violently on startup.
10. **RNN / observation-history warm-up:** Zero-padded history buffers at policy activation cause a 0.2–0.5 s startup kick unless trained with reset/warm-up transients.
11. **Downhill braking and speed holding:** Going downhill is much harder for wheeled legs than going uphill. Gravity accelerates the wheels and loads the front legs, causing nose-dives or runaway speed.
12. **Wheel-hop resonance on small bumps at sprint speed:** Tiny 2–3 cm turf divots, seams, or twigs hit at 4.5 m/s excite vertical oscillation if leg compliance is too stiff.
13. **Left-right handedness:** Unconstrained RL policies often learn to turn left smoothly and stumble turning right, or lean slightly to one side during straight runs.
14. **Being lifted in the air (bench / carrying test):** Judges and handlers lift the robot by its handle while enabled. A naive policy spins wheels to max RPM and flails legs dangerously when foot contact disappears.
15. **Simultaneous pose + high-speed commands:** Testing height/pitch/roll only at standstill misses self-collisions and belly strikes that happen when crouching low during a fast turn or bump.
16. **Long-horizon hidden-state drift:** Policies trained on 20-second episodes can silently drift or saturate internal states after 3–5 minutes of continuous operation.
