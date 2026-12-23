# Learning to run fast without eyes — a from-zero guide to our plan

*Private study guide. Lives in `claude_reports/` (git-ignored). Uses neutral names: "the robot",
"the organizers", "the stack" (their pipeline, which you keep privately under a new name).*

How to read this: every section has **(1) the idea in plain words, (2) the maths, (3) a worked
number, (4) what it means for us**. Math is written in LaTeX (`$...$`); VS Code's Markdown
preview (Ctrl+Shift+V) renders it. If a formula scares you, read the plain-words line under it —
that line is the whole point; the formula is just the precise version.

---

## Part 0 — The whole plan on one page

**Goal.** Train one neural network (the *policy*) that reads the robot's own sensors 50 times a
second and outputs 16 motor commands, so that the robot drives as fast as possible, turns when
told, carries 10 kg, survives a shove, and never falls.

**The difficulty.** The robot is *blind*: it only feels its joints and its IMU (a gyroscope +
gravity sensor). It does **not** know its own speed, the ground friction, how heavy the payload
is, or what the ground looks like. Yet all of those decide what the right motor command is.

**The idea we are testing.** Give the policy a short *memory* (the last 6 sensor readings) and a
small extra network that learns to *infer the hidden things* from that memory. There are several
published ways to train that extra network (Estimator, RMA, DreamWaQ, HIM, CTS). We will train
each one under identical conditions and measure which gives the fastest, steadiest, most robust
robot.

**How.**

```
 you: private Kaggle dataset ──┐
   (the stack, renamed)        │      ┌─────────────── Kaggle kernel (private, 2× T4 GPU) ───────────────┐
                               ├────► │ 1. uv sync  (exact same packages as your laptop)                 │
 me: private dataset ──────────┘      │ 2. train method A on GPU 0, method B on GPU 1                    │
   pulsar-adapt (our code)            │ 3. evaluate each with the stack's own evaluator (normal, +10 kg) │
                                      │ 4. write a comparison table + curves + checkpoints               │
                                      └──────────────────────────────┬───────────────────────────────────┘
                                                                     ▼
                                     kaggle kernels output → pulsar/runs/ → read table, decide
```

**Phases.** Smoke test (does it run?) → Pilot (1 seed, cheap, drop weak methods) → Final (best
2–3 methods, 3 seeds, speed cap raised, push/friction tests) → pick the winner → it becomes the
basis of `final.pt`.

---

## Part 1 — The problem, written as maths

### 1.1 The four things in every control loop

| Symbol | Name | For our robot |
|---|---|---|
| $s_t$ | **state** — *everything* true about the world at time $t$ | body position & speed, every joint, friction, payload, terrain shape… |
| $o_t$ | **observation** — the part the robot can measure | joint angles & speeds, gyro, gravity direction, last action, the command |
| $a_t$ | **action** — what the policy outputs | 12 leg joint *target angles* + 4 wheel *target speeds* |
| $r_t$ | **reward** — a score for this moment | + for tracking the commanded speed, − for wobbling, wasting energy, … |

Time step: 50 Hz ⇒ one step = $\Delta t = 0.02$ s.

**Plain words:** the world has a true state; the robot only sees a slice of it; it acts; the world
moves on and hands back a score.

### 1.2 Why "blind" makes this hard: partial observability

If the robot could see $s_t$ it could just learn a rule $a_t = \pi(s_t)$. It can't. Two very
different worlds can produce **the same** observation:

> Example: the wheels are commanded to spin at 30 rad/s. On grippy ground the robot moves at
> $30 \times 0.086 = 2.58$ m/s. On ice the wheels spin at 30 rad/s and the body barely moves.
> *This instant's* joint readings are almost identical. The right action is completely different.

This setting is called a **POMDP** (Partially Observable Markov Decision Process). The standard
fix: give the policy a **history** $h_t = (o_{t-5}, \dots, o_t)$ so it can notice *how things
changed*. On ice, commanding more wheel speed doesn't change the gyro/gravity pattern the way it
does on grip — the history reveals the slip.

The hidden quantities that matter most for us:

$$
e_t = \big(\underbrace{v_t}_{\text{body velocity}},\ \underbrace{\mu}_{\text{friction}},\ \underbrace{m_{\text{payload}},\ \text{COM}}_{\text{load}},\ \underbrace{\text{terrain}}_{\text{bumps, slopes}},\ \underbrace{F_{\text{push}}}_{\text{shoves}}\big)
$$

Every method in Part 4 is a different recipe for estimating (some of) $e_t$ from $h_t$.

---

## Part 2 — Reinforcement learning in one sitting

### 2.1 What we optimise: the return

The policy is a probability distribution $\pi_\theta(a \mid o)$ with weights $\theta$ (for us: a
Gaussian whose mean comes from a neural network). We want high reward **over time**, not just
now:

$$
G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \dots = \sum_{k=0}^{\infty} \gamma^k r_{t+k}
$$

**Plain words:** add up future scores, but count each later step a little less ($\gamma < 1$).

**Worked number:** $\gamma = 0.99$. The "effective horizon" is $1/(1-\gamma) = 100$ steps
$= 100 \times 0.02 = 2$ seconds. So the robot plans roughly 2 s ahead — enough to brace for a
turn, not enough to plan a whole 100 m dash (that's the command's job).

### 2.2 Value and advantage — "was that better than usual?"

- **Value** $V(s_t)$: how much return we *expect* from here. A second network, the **critic**,
  learns it.
- **TD error** — the surprise in one step:

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

- **Advantage** (GAE, with $\lambda = 0.95$): a smoothed sum of surprises:

$$
A_t = \sum_{l=0}^{\infty} (\gamma\lambda)^l\, \delta_{t+l}
$$

**Plain words:** $A_t > 0$ means "the action I took turned out better than I expected" → do it
more. $A_t < 0$ → do it less. $\lambda$ trades bias against noise.

### 2.3 PPO — take careful steps

The probability ratio between the new and old policy:

$$
\rho_t(\theta) = \frac{\pi_\theta(a_t \mid o_t)}{\pi_{\theta_{\text{old}}}(a_t \mid o_t)}
$$

PPO maximises

$$
L^{\text{PPO}}(\theta) = \mathbb{E}_t\Big[\min\big(\rho_t A_t,\ \operatorname{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon)\, A_t\big)\Big],
\qquad \varepsilon = 0.2
$$

**Plain words:** push up the probability of good actions and down for bad ones, **but never by
more than ±20 % per update**. That clip is what keeps training from blowing up. Two more terms
ride along: the critic's error $(V - G)^2$ and an *entropy bonus* that keeps some randomness so
the robot keeps exploring.

**One training iteration in our setup:**

```
4096 simulated robots × 24 steps each  = 98,304 experiences (one "rollout")
→ compute advantages → 5 epochs × 8 mini-batches of PPO updates → repeat
```

### 2.4 Asymmetric actor–critic — the critic may cheat

The **actor** (policy) runs on the real robot, so it may only see $o$. The **critic** only exists
during training in simulation, so it may see *privileged* information — true velocity, terrain
height scan, contact forces (in the stack: 414 numbers vs. the actor's 360).

**Why it helps:** the critic's job is to judge "how good is this situation". With the true
velocity and terrain it judges far more accurately, so the advantages $A_t$ are less noisy, so
the actor learns faster. The actor never sees those numbers, so nothing breaks at deployment.

---

## Part 3 — What the robot actually sees (and why the order matters)

### 3.1 One frame = 60 numbers

| Term | Size | Meaning |
|---|---|---|
| command | 3 | desired forward speed, sideways speed, turn rate |
| base angular velocity | 3 | gyro (scaled ×0.25) |
| projected gravity | 3 | which way is "down" in the body frame → tilt |
| joint positions | 16 | angle minus the standing pose (wheel angles zeroed — they spin forever) |
| joint velocities | 16 | (scaled ×0.05) |
| last action | 16 | what we commanded one step ago |
| pose command | 3 | desired body height, pitch, roll |

### 3.2 Six frames, **term-major**

The 360-number input is **not** "frame 1, frame 2, …". It is "all 6 commands, then all 6 gyro
readings, then …", each term's 6 frames oldest → newest:

```
index:   0 ─ 17        18 ─ 35       36 ─ 53       54 ─ 149        150 ─ 245      246 ─ 341      342 ─ 359
term:    command×6     ang_vel×6     gravity×6     joint_pos×6     joint_vel×6    action×6       pose×6
```

**Formula** for where the *newest* reading of a term starts: if term $k$ has width $d_k$, block
start $b_k$, and history $H = 6$:

$$
\text{newest}_k = b_k + (H-1)\, d_k
$$

**Worked number:** gyro has $d=3$, block starts at $b=18$ → newest gyro = indices
$18 + 5\cdot 3 = 33, 34, 35$. Joint positions: $b=54, d=16$ → $54 + 80 = 134 \dots 149$.

**Why you must care:** a network trained on term-major input, fed the same numbers in frame-major
order, behaves like noise and **raises no error**. Our code (`adapt/layout.py`) reads the layout
from the environment itself instead of hard-coding it, for exactly this reason.

> **Try it yourself (5 min, Python):**
> ```python
> dims, H = [3, 3, 3, 16, 16, 16, 3], 6
> b, idx = 0, []
> for d in dims:
>     idx += range(b + (H - 1) * d, b + H * d); b += d * H
> print(len(idx), idx[:6], idx[-3:])   # 60, [15,16,17,33,34,35], [357,358,359]
> ```

### 3.3 Why a memory of 6 frames is enough to infer things — a physics example

Newton: $F = m a$. Over 6 frames (0.12 s) the policy sees: what it *commanded* (last actions),
how the joints *responded* (positions/velocities), and how the body *rotated/tilted* (gyro,
gravity). With a heavy payload, the same leg command produces more sag (bigger joint-position
error) and slower body response. On slippery ground, wheel speed rises without the matching body
pitch reaction. The network learns these fingerprints — that is what "implicit system
identification" means.

---

## Part 4 — The methods we will compare

All learned methods share one shape (this is how `adapt/actor.py` is built):

```
history h (360) ──► encoder ──► feature f  (estimated hidden stuff)
history h ──► newest frame o_t (60) ──────────┴──► policy MLP [512,256,128] ──► 16 actions
```

and one rule: **the encoder is trained only by its own "auxiliary" loss, never by PPO.** In code
the feature enters the policy through `.detach()` (a *stop-gradient*). Why? If PPO were allowed
to reshape the encoder, the feature would drift toward "whatever helps reward this minute" and
stop meaning "velocity" or "terrain"; separating them keeps the feature honest and makes the
estimator's accuracy something we can measure.

Each training iteration does: **(1) auxiliary update** on the fresh rollout, **(2) PPO update**
(`adapt/algorithm.py`).

### 4.0 Baseline — the organizers' default

$$
a_t = \pi_\theta(h_t), \qquad h_t \in \mathbb{R}^{360}
$$

A plain MLP on the whole history. It must discover the hidden variables *implicitly* from reward
alone. This is the bar everything else must beat.

### 4.1 Concurrent velocity estimator (2022)

The single most useful hidden number for a speed task is the body's **velocity** $v_t$ (3
numbers). In simulation we know it, so we teach a small network to predict it:

$$
\hat v_t = E_\phi(h_t), \qquad
\mathcal{L}_{\text{est}} = \lVert \hat v_t - v_t \rVert^2
$$

The policy gets $[o_t,\ \hat v_t]$.

**Plain words:** a speedometer built from the robot's own feelings. **Cheap, simple, strong.**

### 4.2 RMA — Rapid Motor Adaptation (2021)

Two phases.

**Phase 1 (teacher).** A *privileged encoder* compresses the true hidden info into a small code
$z$ (8 numbers); PPO trains it together with the policy:

$$
z_t = \mu_\psi(e_t), \qquad a_t = \pi_\theta(o_t, z_t)
$$

**Phase 2 (adaptation).** Freeze the policy. Train a history encoder to *imitate* the code:

$$
\hat z_t = \phi(h_t), \qquad \mathcal{L}_{\text{RMA}} = \lVert \hat z_t - z_t \rVert^2
$$

At deployment: $a_t = \pi_\theta(o_t, \hat z_t)$.

**Plain words:** first train a "cheater" who knows the world, then train a student to guess what
the cheater knew. **Weakness:** the student never sees exactly what the cheater saw, so some
information is lost in the copy (the "imitation gap"); later papers beat it.

### 4.3 DreamWaQ (2023) — a variational auto-encoder

The encoder outputs a velocity guess *and* a probabilistic code: a mean $\mu$ and a spread
$\sigma$ for 16 numbers. We sample

$$
z = \mu + \sigma \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)
$$

and a decoder must rebuild the **next** observation from it. Loss:

$$
\mathcal{L}_{\text{DWQ}} =
\underbrace{\lVert \hat v - v \rVert^2}_{\text{speedometer}}
+ \underbrace{\lVert \text{Dec}(\hat v, z) - o_{t+1} \rVert^2}_{\text{predict the future}}
+ \beta \underbrace{\Big(-\tfrac12 \sum_j \big(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\big)\Big)}_{\text{KL: keep the code simple}}
$$

**Plain words:** "if your summary of the past lets you predict the next moment, it must contain
what matters." The KL term stops the code from memorising noise by pulling it toward a plain bell
curve. **Weakness (per HIM authors):** forcing an exact reconstruction makes the network also fit
the random noise we inject in training.

### 4.4 HIM — Hybrid Internal Model (2023/24) — contrastive learning

Explicit velocity (as 4.1) **plus** a 16-number "response" code $z$ trained by *contrast* rather
than reconstruction. The test is not "rebuild $o_{t+1}$ exactly" but "**your summary of the past
should land in the same cluster as the next moment of the same robot, and different clusters
from other robots**".

How (SwAV-style):

1. Source code $z_s = \text{normalize}(\text{enc}(h_t))$; target code
   $z_t = \text{normalize}(\text{tgt}(o_{t+1}))$. Normalising puts them on a unit sphere.
2. $K$ learnable **prototypes** $c_1..c_K$ (cluster centres, also on the sphere). Scores are
   cosine similarities: $s_k = z \cdot c_k$.
3. Turn scores into probabilities with a temperature $\tau$:
   $p_k = \dfrac{e^{s_k/\tau}}{\sum_j e^{s_j/\tau}}$.
4. Build *targets* $q$ with the **Sinkhorn** trick: rescale the batch's score matrix
   alternately by rows and columns so every prototype gets an equal share of the batch.
   *(Plain words: forbids the lazy answer "everyone is cluster 1".)*
5. **Swap:** predict the target's cluster from the source and vice-versa:

$$
\mathcal{L}_{\text{SwAV}} = -\tfrac12\Big(\sum_k q^{(t)}_k \log p^{(s)}_k + \sum_k q^{(s)}_k \log p^{(t)}_k\Big)
$$

Total: $\mathcal{L}_{\text{HIM}} = \lVert \hat v - v\rVert^2 + \mathcal{L}_{\text{SwAV}}$.

**Plain words:** "I can't tell you the exact friction, but I can tell you *this situation feels
like those other icy ones*." That's all the policy needs to act differently on ice.
**Reported:** in the authors' sim tests, lower tracking error than RMA everywhere (e.g. rough
slopes, ±2 m/s: 0.085 vs 0.294 m/s); more payload and stairs on real robots; ~1 h on an RTX 4090.
No privileged inputs needed at all.

### 4.5 CTS — Concurrent Teacher–Student (2024)

Split the fleet: 75 % **teachers** (policy fed a code from the privileged encoder), 25 %
**students** (code from the history encoder). **One shared policy**, trained by PPO on *both*
groups at once. The student encoder chases the teacher's code:

$$
\mathcal{L}_{\text{CTS}} = \big\lVert \text{norm}(\phi(h_t)) - \text{norm}(\mu_\psi(e_t)) \big\rVert^2 \quad \text{(on student robots)}
$$

**Plain words:** RMA's two phases squeezed into one, and the policy itself practises with the
student's imperfect code — so it learns to cope with it. **Reported:** up to ~20 % lower tracking
error than two-phase teacher–student, better push survival.

### 4.6 Side-by-side

| | needs privileged data? | phases | what the encoder learns | cost |
|---|---|---|---|---|
| Baseline | no | 1 | nothing explicit | lowest |
| Estimator | velocity only | 1 | velocity | low |
| RMA | yes | 2 | imitate teacher code | medium |
| DreamWaQ | velocity only | 1 | velocity + predictive code | medium |
| HIM | velocity only | 1 | velocity + contrastive code | medium |
| CTS | yes | 1 | imitate teacher code, jointly | medium |

---

## Part 5 — The physics of going fast (what limits speed)

### 5.1 The wheel ceiling

Rolling speed = wheel angular speed × radius:

$$
v = \omega r = 40\ \text{rad/s} \times 0.086\ \text{m} = 3.44\ \text{m/s}
$$

(45 rad/s is the *no-load* speed where torque hits zero — unreachable. $45 \times 0.086 = 3.87$
m/s is a trap number.)

### 5.2 Torque falls as the motor spins faster

A brushless motor's available torque drops roughly linearly with speed:

$$
\tau_{\text{avail}}(\omega) = \tau_{\text{stall}}\Big(1 - \frac{\omega}{\omega_{\text{no-load}}}\Big)
$$

**Worked number (wheel):** $\tau_{\text{stall}} = 14$ N·m, $\omega_{\text{no-load}} = 45$ rad/s.
At 40 rad/s: $14 \times (1 - 40/45) = 1.56$ N·m left — and the joint's own friction + damping were
set to eat exactly that, so 40 rad/s is the *free-spin* top. **Under real load (rolling
resistance, slopes, payload) the true top speed is a bit lower.** Near the top there is almost no
torque left to accelerate or climb.

### 5.3 Off the line: friction limits acceleration, not torque

Max wheel push at stall: $F = 4 \times \tau/r = 4 \times 14 / 0.086 \approx 651$ N. The ground
can only hold $F_{\max} = \mu m g$. With $\mu = 0.6$:

$$
a_{\max} \approx \mu g = 0.6 \times 9.81 \approx 5.9\ \text{m/s}^2
$$

So at the start, **grip** is the limit; at the top, **motor torque** is. A good policy accelerates
hard without wheel-spin, then holds speed efficiently.

### 5.4 How long does a 100 m dash take?

Accelerate at $a$ to top speed $v$, then cruise: $T \approx \dfrac{100}{v} + \dfrac{v}{2a}$.

| top speed $v$ | accel $a$ | time $T$ |
|---|---|---|
| 3.0 m/s | 3 m/s² | 33.3 + 0.5 = **33.8 s** |
| 3.44 m/s | 3 m/s² | 29.1 + 0.6 = **29.7 s** |

**Lesson:** top speed dominates; acceleration is worth well under a second. Every 0.1 m/s of top
speed ≈ 1 s off the dash.

### 5.5 Why the speed reward "goes blind" if you're careless

The tracking reward is a bell curve of the speed error $e = v - v_{\text{cmd}}$:

$$
r_{\text{track}} = \exp\!\Big(-\frac{e^2}{\sigma^2}\Big), \qquad
\sigma = \operatorname{clip}(k\,|v_{\text{cmd}}|,\ \sigma_{\min},\ \sigma_{\max}),\ k = 0.4
$$

**Worked number:** command 3 m/s, robot does 2 m/s ($e = 1$).
- If $\sigma_{\max} = 0.25$: $r = e^{-16} \approx 0.0000001$ — flat, **no learning signal**; the
  robot learns standing still is just as good.
- If $\sigma_{\max} = 0.4 \times 3 = 1.2$: $r = e^{-0.69} \approx 0.5$ — a clear slope toward
  faster.

**Rule:** whenever we raise the top commanded speed $x_{\max}$, set $\sigma_{\max} = k \cdot
x_{\max}$.

### 5.6 Adaptive Command Scheduling (from the 2026 speed-record paper)

Instead of asking "go 3 m/s" when the robot is standing still, only ask for something near what
it's doing now:

$$
v^{\text{cmd}}_{t+1} \in \big[\,v_t - \Delta v,\ v_t + \Delta v\,\big], \qquad \Delta v = 1\ \text{m/s}
$$

**Plain words:** don't shout impossible orders; nudge. In that paper, removing this cut top speed
from 12.4 to 11.0 m/s and fixed acceleration schedules made training collapse.

---

## Part 6 — Robustness numbers we must hit

### 6.1 The push

A 250 N shove for 0.1 s is an **impulse**:

$$
J = F\,\Delta t = 250 \times 0.1 = 25\ \text{N·s}, \qquad \Delta v = \frac{J}{m}
$$

| robot mass | $\Delta v$ |
|---|---|
| 22.9 kg (empty) | **1.09 m/s** sideways |
| 32.9 kg (+10 kg) | 0.76 m/s |

The stack's training pushes are only up to ±0.6 m/s — **weaker than the real test**. That's a
gap to fix in the shared environment later.

### 6.2 Payload and centre of mass

A 10 kg load raised 14 cm and shifted 7 cm moves the whole robot's centre of mass. Tipping happens
when the line from the COM down through gravity leaves the area between the wheels — higher COM ⇒
smaller tilt needed to tip, and a hard brake or sharp turn at speed pitches/rolls it further. The
stack randomises payload COM only ±2.5 cm (x/y) and up to +10 cm (z): **also smaller than the
spec.**

### 6.3 Cost of Transport (energy efficiency, scored)

$$
\text{CoT} = \frac{P}{m g v} = \frac{E}{m g d}
$$

**Worked number:** 200 W average power, 32.9 kg, 3 m/s →
$\text{CoT} = 200 / (32.9 \times 9.81 \times 3) \approx 0.21$. Lower is better. Wheels make low CoT
possible; legs flailing at speed ruin it.

---

## Part 7 — The benchmark: how to compare fairly

### 7.1 The scientific rule: change one thing

Everything identical except the method: same environment, rewards, randomisation, curriculum,
PPO settings, policy size (512-256-128), history (6 frames), number of robots, iterations, and
seeds. Then a difference in results is **caused by the method**, not by luck or settings.

### 7.2 Seeds and luck

RL is noisy: the same method with a different random seed can score noticeably differently. So
we train each method with several seeds $i = 1..n$ and report mean ± standard deviation:

$$
\bar x = \frac1n\sum_i x_i, \qquad s = \sqrt{\frac{1}{n-1}\sum_i (x_i - \bar x)^2}
$$

Rule of thumb: believe "A beats B" only if the gap is clearly bigger than both spreads (roughly
$> 2s$). With 1 seed (the pilot) we only drop methods that are **far** behind.

### 7.3 The metrics, defined

| Metric | Definition | Why it matters |
|---|---|---|
| **top_vx** | largest forward command $c$ where the robot didn't fall and $\lvert \bar v_x - c\rvert \le \max(0.1,\ 0.1c)$ | speed you can actually *command* |
| **max_vx** | largest measured forward speed in any no-fall run | raw headroom |
| **vx_err** | $\sqrt{\frac1T\sum_t (v_{x,t} - c_{x,t})^2}$, averaged over the sweep | tracking |
| **yaw_err** | same, for turn rate | controllability |
| **CoT** | Part 6.3 | efficiency |
| **falls** | runs ending in a fall / total runs | one fall = zero on that run |
| **estimator error** (training) | $\lVert \hat v - v \rVert$ | does the method actually "know" its speed? |
| **inference cost** | parameters, ms per step on CPU | must run on a Pi-class computer |

Each evaluation holds a command for 8 s and **discards the first 2.5 s** (the transient), so we
judge steady behaviour.

### 7.4 Test conditions

1. **Nominal:** flat ground, sweep forward −2…3 m/s, sideways −1.5…1.5, turn −2…2 rad/s, pose.
2. **+10 kg payload** (later also COM +14 cm).
3. *Final round:* rough terrain pass, **push test** (250 N × 0.1 s at speed), **friction sweep**
   — the last two need a small evaluator of our own (not built yet).

### 7.5 How we decide

1. Pilot: drop any method clearly worse than baseline on falls or top_vx.
2. Final: rank by **falls first** (a fall zeroes a run), then **top_vx**, then **yaw_err**, then
   **CoT**. Tie → prefer the simpler/cheaper method.

---

## Part 8 — The code, file by file

| File (pulsar) | What it does | Concept from this guide |
|---|---|---|
| `adapt/layout.py` | reads term sizes/order from the env; computes newest-frame indices and the critic's velocity slice | Part 3 |
| `adapt/actor.py` | one actor class, modes `estimator / him / dreamwaq / rma / cts`; the `Feature` encoder; `aux_loss`; TorchScript export | Part 4 |
| `adapt/algorithm.py` | PPO + separate optimizer for the encoder; aux step before each PPO step; RMA phase 2 = PPO off | Parts 2, 4 |
| `adapt/runner.py` | wraps the stack's runner: injects layout, tags CTS teacher robots, writes `model_N.jit.pt` | Parts 4.5, 8 |
| `adapt/methods.py` | name → actor/algorithm settings | Part 7.1 (only the method changes) |
| `script/adapt_train.py` | registers "base task + method" and calls the stack's trainer | — |
| `script/adapt_matrix.sh` | loops methods × seeds: train → evaluate (normal, +10 kg) | Part 7 |
| `script/adapt_summary.py` | builds the comparison table from evaluator CSVs | Part 7.3 |

**Why TorchScript (`.jit.pt`)?** The stack's public evaluator can only rebuild a *plain* MLP or
load a TorchScript file. Our methods have an extra encoder, so each checkpoint is also exported
as one self-contained TorchScript function: *360 numbers in → 16 actions out*. **Open question
for the organizers:** may `final.pt` be TorchScript / a custom architecture?

**Private config, never in the repo** (`~/.config/pulsar/stack.env`): where the stack lives, its
module name, base task id, evaluator script. You'll update it when you rename the stack.

---

## Part 9 — Running it on Kaggle, step by step

**Rules:** only *private* datasets and kernels; never public notebooks; verify
`is_private = True` after every push; always `uv`.

1. **You:** upload the renamed stack as a private dataset. Tell me its slug and the new
   module/task names.
2. **Me (after your OK):** upload pulsar's `adapt/`, `script/`, `pyproject.toml`, `uv.lock` as
   private dataset `pulsar-adapt`.
3. **Me:** write the kernel; you review it; then `kaggle kernels push` with GPU **T4 ×2**,
   internet on, private.
4. **Kernel runs:**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh     # get uv
   uv sync --frozen                                     # exact env from uv.lock
   nvidia-smi; uv run python -c "import torch; print(torch.cuda.is_available())"
   # two methods in parallel, one per GPU:
   CUDA_VISIBLE_DEVICES=0 METHODS="him" bash script/adapt_matrix.sh &
   CUDA_VISIBLE_DEVICES=1 METHODS="cts" bash script/adapt_matrix.sh &
   wait
   ```
5. **Me:** `kaggle kernels status …` while it runs; `kaggle kernels output … -p runs/…` after.
6. **Together:** `uv run tensorboard --logdir runs/` for curves; read `summary.md`; decide.

**Why T4, not P100:** the pinned torch is a CUDA 12.x build; recent CUDA 12.8+ builds dropped the
P100's chip generation, and the T4 (Turing) is supported. We use torch 2.13.0 **+cu126** — same
torch version the stack pins, CUDA 12.6 build because the 12.8 index has no 2.13.0 wheel.

**Budget:** Kaggle gives ~30 GPU-hours/week, max 12 h per session. Pilot ≈ 6 arms × ~1,500
iterations, 2 at a time — measure real speed in the smoke test first, then size it.

---

## Part 10 — The full checklist

**Done**
- [x] Read the stack; know its interface, limits and gaps
- [x] Literature: Estimator, RMA, DreamWaQ, HIM, CTS, 2026 speed paper
- [x] Pipeline code in pulsar (`adapt/`, `script/adapt_*`), no organizer names
- [x] pulsar uv env pinned to the stack's versions (Python 3.12, mjlab 1.5.3, torch 2.13 cu126)

**Next**
- [ ] You: private dataset with the renamed stack → slug + module/task names
- [ ] Me: private `pulsar-adapt` dataset + smoke-test kernel (after your OK)
- [ ] Smoke test: every method runs, exports, evaluates
- [ ] Pilot: 1 seed, ~1,500 iterations, nominal + payload
- [ ] Decide: raise speed cap to 3.0 m/s ($\sigma_{\max} = 1.2$) + command scheduling, for all arms
- [ ] Build push + friction evaluator
- [ ] Final: best 2–3 methods × 3 seeds, all tests
- [ ] Ask organizers: is a TorchScript / custom-architecture `final.pt` accepted?

---

## Glossary

- **Policy / actor** — the network that turns observations into actions.
- **Critic** — the training-only network that predicts expected future reward.
- **Return $G$** — discounted sum of future rewards.
- **Advantage $A$** — "better or worse than expected"; PPO's steering signal.
- **PPO** — the RL algorithm; updates the policy in small clipped steps.
- **POMDP** — a problem where you can't see the full state.
- **Privileged information** — things only the simulator knows (true velocity, terrain).
- **Encoder / latent / feature** — a small network and its compact output summarising history.
- **Auxiliary loss** — an extra training objective for the encoder, separate from reward.
- **Stop-gradient / detach** — use a value without letting learning flow back through it.
- **Domain randomisation** — training on many random worlds (friction, mass…) so reality is
  "just another one".
- **Curriculum** — start easy (slow, flat), make it harder as the robot improves.
- **Seed** — the random-number starting point; different seeds ⇒ different luck.
- **TorchScript** — a saved, self-contained version of a PyTorch model that runs without our
  Python code.
- **Sim-to-real gap** — everything that differs between simulation and the real robot.

## Sources

- RMA — Kumar et al., 2021, arXiv:2107.04034
- Concurrent estimator — Ji et al., RA-L 2022
- DreamWaQ — Nahrendra et al., ICRA 2023, arXiv:2301.10602
- HIM — Long et al., 2023/24, arXiv:2312.11460
- CTS — Wang et al., RA-L 2024, arXiv:2405.10830
- Speed record (actuator envelope + adaptive command scheduling) — Tao et al., RA-L 2026,
  arXiv:2609.13289
