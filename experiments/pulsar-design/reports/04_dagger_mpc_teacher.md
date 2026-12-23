# DAgger with an MPC teacher — explained from zero

*Private (git-ignored). Code: `pulsar/distill/` + `script/dagger_train.py`. Status: written, NOT run.*

## 1. The idea in one paragraph

A **teacher** that cheats: a sampling MPC that sees the true simulator state (exact speed,
friction, payload, centre of mass) and plans the best 16 motor commands by trying hundreds of
futures. A **student** that can't cheat: our blind 360→16 MLP that only sees the 6-frame sensor
history. **DAgger** teaches the student to copy the teacher *on the situations the student itself
gets into* — including its own mistakes — which is exactly where plain copying fails.

## 2. Why not just copy the teacher (behaviour cloning)?

If you only record the teacher driving, the student only ever sees *perfect* states. On its own,
it makes a small error ε, drifts into a state the teacher never visited, has no idea what to do,
errs more, drifts further. The errors compound:

$$\text{behaviour cloning: } J(\pi) \le J(\pi^*) + \mathcal{O}(T^2 \varepsilon)
\qquad\quad \text{DAgger: } J(\pi) \le J(\pi^*) + \mathcal{O}(T \varepsilon)$$

(Ross, Gordon & Bagnell, 2011; $T$ = episode length.) Plain words: cloning's cost grows with the
*square* of episode length, DAgger's only linearly — because DAgger shows the student how to
recover from its own drift.

## 3. The DAgger loop (what `distill/dagger.py` does)

```
D = {}                                        # aggregated dataset
for i = 0, 1, 2, ...:
    β_i = max(β_min, β0 · decay^i)            # 1.0 → 0.9 → 0.81 → …
    run envs; at every step:
        a_T = teacher(true state)             # label
        a_S = student(history)
        execute a_T with prob β_i, else a_S   # who drives
        store (history, a_T)                  # ALWAYS the teacher's label
    measure student error on THIS iteration's data   ← "on-policy loss"
    D ← D ∪ new data
    train student:  min_θ  Σ_{(h,a_T) ∈ D} ‖π_θ(h) − a_T‖²
```

- Iteration 0 has β = 1 → pure teacher driving = behaviour cloning, a warm start.
- As β falls, the **student drives** more and the teacher only labels → the dataset fills with
  the student's own states.
- **The number to watch: `student/onpolicy_loss`** — error on fresh data from the student's own
  distribution, measured *before* training on it. If DAgger works, it falls over iterations.

## 4. The teacher: sampling MPC (what `distill/mpc.py` does)

**Model Predictive Control** = at every step, plan a short future, execute only the first
action, re-plan next step.

**Our version (MPPI with annealing, like CMU's DIAL-MPC):**

1. A plan is a few **knots** $U \in \mathbb{R}^{5 \times 16}$ (5 control points over a 0.4 s
   horizon = 20 control steps). A fixed matrix $W$ interpolates knots → one action per step:
   $A = W U$. Few knots = smooth plans + far fewer numbers to search.
2. Sample $K$ noisy plans $U_k = U + \epsilon_k$, $\epsilon_k \sim \mathcal{N}(0, \sigma^2)$.
3. **Roll each out** in the simulator (MJX, all in parallel) and add up a cost:

$$J_k = \sum_{t=1}^{H}\Big[ w_{v}(v_x - v_x^{cmd})^2 + w_{vy}(v_y - v_y^{cmd})^2 + w_{\omega}(\omega_z - \omega_z^{cmd})^2
+ w_{up}\lVert g_{xy} - g^{target}_{xy}\rVert^2 + w_h (z - h^{target})^2$$
$$\qquad + w_{vz} v_z^2 + w_{ang}\lVert\omega_{xy}\rVert^2 + w_{pose}\lVert q_{leg} - q_0\rVert^2
+ w_{P}\textstyle\sum\lvert\tau\dot q\rvert + w_{rate}\lVert a_t - a_{t-1}\rVert^2 + w_{fall}\,\mathbb{1}[\text{fell}]\Big]$$

   Plain words: go at the commanded speed and turn rate, stay upright at the right height, keep
   legs near the stance, don't waste power, don't jerk, and **never fall** (a fallen rollout pays
   the fall penalty every remaining step).
4. **Weighted average** — good plans count more:

$$\tilde J_k = \frac{J_k - \min J}{\operatorname{std} J},\qquad
w_k = \frac{e^{-\tilde J_k/\lambda}}{\sum_j e^{-\tilde J_j/\lambda}},\qquad
U \leftarrow \sum_k w_k U_k$$

   $\lambda$ (temperature) small = trust the best few; large = average many.
5. **Annealing:** repeat steps 2–4 with smaller noise each round,
   $\sigma_j = \sigma_0 \cdot 0.5^j$ — first explore widely, then refine.
6. Execute $a = (WU)_0$; shift the plan one step forward as the next step's starting guess.

**Health metric `mpc/ess`** (effective sample size) $= 1/\sum_k w_k^2$: ≈1 means one sample
dominated (noise too big / temperature too low); ≈K means all equal (noise too small / nothing
to choose).

**Why this teacher fits DAgger perfectly:** it plans in *exactly* the student's action space
(the same 16 numbers, through the same PD + DC-motor model), so its output **is** the label —
no conversion.

## 5. Making sure the student matches the real evaluator

Everything the evaluator assumes is read from `deploy.yaml` (`distill/robot.py`):

| Contract item | Value (from deploy.yaml) | Where used |
|---|---|---|
| joint order | FL,FR,RL,RR × hip,thigh,calf,wheel | indices everywhere |
| leg control | $\tau = k_p(q_0 + s\,a - q) - k_d\dot q$, $k_p{=}40, k_d{=}1$ | `Env.physics` |
| wheel control | $\tau = k_d(\text{clip}(s\,a) - \dot q)$, $k_d{=}0.5$, clip ±45 rad/s | `Env.physics` |
| motor limits | DC curve: $\tau_{max} = \min(\text{sat}(1 - v/v_{nl}), \tau_{eff})$, braking side mirrored | `Env._dc_clip` (copy of the stack's `_actuator.py`) |
| timing | sim 5 ms × decimation 4 = 50 Hz | `Env.physics` |
| observation | 7 terms, 60 per frame, scales 0.25 / 0.05, uniform noise | `Env._frame` |
| history | 6 frames, term-major, oldest first, back-filled on reset | `Env.observe` |

The exported checkpoint (`distill/export.py`) is a **plain MLP** saved with `mlp.0/2/4/6`
keys + `params/deploy.yaml` + `params/agent.yaml` (ELU) → **the stack's evaluator loads it
directly, no TorchScript needed.**

## 6. What the code cannot do yet (honest limits)

1. **Untested.** Written against MuJoCo 3.10 / MJX APIs from memory and reading; expect a round
   of fixes in the smoke run.
2. **Flat ground only.** MJX can't collide cylinder wheels with heightfields. Rough terrain must
   come from the later PPO fine-tune in the stack.
3. **Simplified contacts:** only wheels + trunk touch the floor (leg links can pass through it).
   Fine for driving; wrong if the robot tries to kneel.
4. **The teacher is only as good as its cost and horizon.** 0.4 s of look-ahead mostly finds
   *rolling*; discovering leg-assisted speed above 3.44 m/s may need longer horizons/more samples.
   First job: run with β = 1 and check the teacher alone tracks speed without falling.
5. **Imitation gap:** the teacher knows friction/payload, the student must guess them from
   history. Some teacher behaviour may be impossible to copy blind. Fix after DAgger: fine-tune
   the student with PPO in the stack (warm start) — needs a small "actor-only warm start" addition.
6. **Physics differences:** student trained in MJX, scored in CPU MuJoCo — same engine family,
   but contact settings differ (pruned contacts, `frictionloss` zeroed). Always check with the
   stack's evaluator.
7. `uv.lock` doesn't include the new `tpu` extra yet (needs `uv lock`, which I haven't run).

## 7. How to run it (each step needs your OK)

```bash
uv lock                                              # resolve the new tpu extra
set -a; source ~/.config/pulsar/stack.env; set +a    # robot paths (private)
JAX_PLATFORMS=cpu uv run --extra tpu python script/dagger_train.py \
    --config distill/configs/smoke.yaml --out runs/dagger_smoke     # tiny CPU smoke test
cd dark && uv run bash scripts/eval_hs_dhav1w.sh ../runs/dagger_smoke/export/model_2.pt
```
Then a private Kaggle TPU kernel with `distill/configs/tpu_v3_8.yaml`.

## 8. What gets logged (`runs/<name>/metrics.jsonl`, `manifest.json`, `tb/`)

| Group | Metrics |
|---|---|
| dagger | beta, forward-speed cap, buffer size |
| student | **on-policy loss**, train loss (last/mean), grad norm, action gap (student vs teacher on visited states) |
| rollout | teacher share of steps, vx error, yaw-rate error, mean moving speed, max speed, falls, episodes, power, worst tilt |
| mpc | best/mean rollout cost, effective sample size |
| perf | collect seconds, fit seconds, env steps/s |
