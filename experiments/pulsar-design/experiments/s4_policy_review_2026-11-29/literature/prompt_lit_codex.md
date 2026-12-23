Use web search to find and verify every paper you cite (give arXiv links). Do not modify any files.

You are a robotics RL researcher. Give a careful literature-based answer for designing the learned locomotion policy
("S4") of a blind wheeled-legged quadruped. Cite papers by authors, title, venue and year. Mark anything you are not
sure about as UNSURE. Do not invent results or numbers; if you do not remember a number, say so.

## Setting
- 16-DoF wheeled quadruped (~23 kg; 12 leg joints position-controlled with FIXED PD gains, 4 wheels velocity
  controlled), 50 Hz, proprioception only (gyro, gravity vector, joint pos/vel, last action, stick command), one
  TorchScript file on a Raspberry Pi class CPU, size cap ~1M params (to be confirmed). Simulator MuJoCo / MJX-style.
- Score: real-robot 100 m dash from standing on a football field (grass, maybe mud/sand) is 60 %; hidden sim safety
  test 25 %. One fall = run lost. Also measured: lateral and yaw tracking, yaw at high speed, low cost of transport,
  250 N lateral push for 0.1 s, payload >= 10 kg with CoM shift +-7 cm x/y, +14 cm z, unknown friction.
- Allowed: any algorithm, privileged info in training (asymmetric actor-critic), DR, curricula, history/recurrent nets.
  Not allowed: switching policies during a run (a single policy file is allowed to contain several networks), fixed
  friction assumption, changing gains.
- Our pipeline before S4: S1 history of the 60 raw numbers; S2 a learned world guesser (~57 outputs: body velocity,
  height, slips, contacts, friction, slope, payload, delays, ... each with mu and sigma); S3 hand-written + learned
  safety limits (~33 numbers: safe command u, caps on speed/accel/turn/lean, torque margin, fall risk, mode scores).
- Previous team policies (PPO, AuxPPO, RMA, HIM-PPO, CPG dash gaits, specialists + switch) reached 7.3-7.6 m/s in sim,
  but rewards often fought each other and caused chaotic behaviour.

## Questions (answer every one, with the options, evidence, pros/cons, and what you would test first)
1. Training algorithm: is on-policy PPO still the best choice for massively parallel sim locomotion? Compare PPO,
   asymmetric PPO, AuxPPO / auxiliary losses, off-policy (SAC, FastTD3, FastSAC, parallel Q-learning), model-based
   (Dreamer-style, TD-MPC2), evolution strategies, and distillation (DAgger, teacher-student). For wheeled-legged.
2. Adaptation methods: RMA (Kumar 2021), teacher-student with privileged teacher (Lee 2020, Miki 2022), HIMLoco,
   DreamWaQ, concurrent estimator (Ji 2022), regularised online adaptation, belief encoders. Which fits when an
   explicit learned estimator (our S2) already exists? Should S4 also read the raw history directly (S2/S3 may miss
   information)? What do papers say about feeding estimates vs latent vs raw history?
3. World models: worth it for this task? World-model-based locomotion papers (e.g. Wu/Hafner DayDreamer, WMP, other
   2023-2026 work); how they would be trained and used at 50 Hz on a Pi; risks.
4. Gaits for a wheeled-legged robot: rolling, trotting, galloping, hybrid wheel-leg gaits; CPG priors, gait
   generators, phase-based rewards, residual policies over a generator, mixture of experts / gating networks, AMP
   (adversarial motion priors) and style rewards; how one policy holds many gaits and switches smoothly. Wheeled-legged
   papers: ANYmal on wheels (Bjelonic, Lee et al. "Learning robust autonomous navigation and locomotion for
   wheeled-legged robots" Science Robotics 2024), Swiss-Mile, Unitree B2W/Go2-W, others.
5. Network architecture: MLP vs GRU/LSTM vs TCN vs transformer vs state-space for actor and critic; critic inputs
   (privileged); sizes; latency on a Raspberry Pi; observation normalisation.
6. Reward design without conflicts: task vs regularisation terms, multiplicative vs additive rewards, constraints as
   terminations (CaT, Chane-Sane 2024), constrained RL (Lagrangian PPO, P3O, IPO), reward curricula and fading,
   potential-based shaping, gating by command; how to detect terms cancelling each other; how to give positive vs
   negative rewards; termination penalties; what high-speed locomotion papers used (e.g. MIT Cheetah "Rapid
   Locomotion" Margolis 2022, ANYmal parkour, Unitree speed records).
7. Domain randomisation and coverage: how to make sure every situation in the randomisation is trained and tested
   (curricula, automatic DR, adversarial/worst-case DR, terrain curricula), soft ground (grass, mud, sand) modelling,
   payload with CoM shift, pushes, latency, actuator models / actuator nets, sim-to-real for high speed.
8. Evaluation: how papers evaluate robustness (success rates, metrics, test suites), statistical sample sizes, and
   how to match an external evaluator that runs ~100 metrics daily.
9. Standing start and a 100 m straight dash on grass: acceleration strategies, traction control, wheel slip control.
10. Your recommended S4 design (2-3 candidate designs to test against each other), with how to build, train and test
   each, in order.
