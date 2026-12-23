"""Sub-stage 2a (Note 5, section 3): which stage 2 guesses can be worked out from the history?

Part 1, collect: drive one existing policy with the organisers' rollout (eval_policy_dhav1w,
unchanged) on flat ground, one random world per episode, and record at every policy step the
newest frame the policy got plus the simulator's true values (now 34: 18 plus torque use of all 16 joints).
Part 2, fit: for each history length and with or without the command, train one small network
that outputs a guess and a "how sure" spread for every true value (D17), and report the error on
held-out episodes, plus how often the truth falls inside one spread (68 % if the spread is honest).

World per episode (drawn at random; none of this changes an evaluator file):
  grip scale on every geom 0.3..1.2, payload 0..10 kg on the base, slope -10..10 deg (gravity
  tilted about the body's sideways axis), motor strength 0.8..1.0, half the episodes one side or
  front push of 100..200 N for 0.2 s, command vx 0..6.5, vy and wz -0.3..0.3, 6 s.

usage: python stage2a_identify.py collect <organisers' scripts copy> <policy dir> <out dir> <episodes> <workers> [cases]
       (add "cases" for 2e: the real-robot problems of class RealRobot are switched on)
       python stage2a_identify.py fit <out dir>
       python stage2a_identify.py physics <out dir>   (2b: hand formulas on the same data)
       python stage2a_identify.py design <out dir>    (2c: plain vs layered history vs layered + physics, 3 seeds)
       python stage2a_identify.py cross <train dir> <test dir>   (2e: train on one data set, test on another)
"""
import sys, os, glob, json, types
import numpy as np

JOINTS = [f"{l}_{j}" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
TRUE = ["vx", "vy", "vz", "height", "c_FL", "c_FR", "c_RL", "c_RR", "slip_FL", "slip_FR", "slip_RL", "slip_RR",
        "grip", "payload", "slope", "motor", "push_x", "push_y"] + [f"u_{n}" for n in JOINTS]
TRUE += ["obs_delay_ms", "cmd_delay_ms"]  # 0 in clean runs; drawn per episode in 2e runs
TRUE += ["push_recent"]  # 1 while a push is on or ended less than 0.5 s ago (the force itself is too rare a target)
CONTACT = [k for k in TRUE if k.startswith("c_")]
BINARY = CONTACT + ["push_recent"]
DUR, OBS = 6.0, 60
FLOOR_TAG = '<geom name="floor" type="plane"'


class RealRobot:
    """2e: what a real robot does to the frame (Doc 1 start ranges), drawn once per episode.

    Sits between the evaluator and the policy. It keeps its own history of corrupted frames, so the
    policy and the recorder see the same frames a real robot would give: gyro bias and slow drift,
    gravity bias and lag, joint zero offsets (not wheels), coarse joint readings, sensor noise,
    observation delay, dropped frames, and a command delay (the policy's action reaches the motors
    late; the frame's last-action term then shows the late action, a small simplification).
    Frame layout: 0-2 cmd, 3-5 gyro x0.25, 6-8 gravity, 9-24 q, 25-40 qdot x0.05, 41-56 last action.
    """
    WHEEL_Q = [9 + j for j in (3, 7, 11, 15)]

    def __init__(self, rng, H, dt=0.02):
        self.rng, self.H, self.dt = rng, H, dt

    def reset(self):
        r = self.rng
        self.gyro_bias = r.uniform(-0.03, 0.03, 3); self.gyro_walk = np.zeros(3)
        self.grav_bias = r.uniform(-0.03, 0.03, 3); self.grav_tau = r.uniform(0.02, 0.10)
        self.q_off = r.uniform(0, 0.02, 16) * r.choice([-1, 1], 16); self.q_off[[3, 7, 11, 15]] = 0.0
        self.q_step = 0.001
        self.obs_delay = int(r.integers(0, 3)); self.cmd_delay = int(r.integers(0, 4))   # frames of 20 ms
        self.drop_p = r.uniform(0, 0.05)
        self.grav_lp, self.sent, self.hist, self.acts = None, [], [], []
        return {"obs_delay_ms": 20.0 * self.obs_delay, "cmd_delay_ms": 20.0 * self.cmd_delay}

    def corrupt(self, f):
        r, g = self.rng, f.copy()
        self.gyro_walk += r.normal(0, 0.0005, 3)
        g[3:6] += 0.25 * (self.gyro_bias + self.gyro_walk + r.normal(0, 0.02, 3))
        grav = f[6:9] + self.grav_bias + r.normal(0, 0.01, 3)
        self.grav_lp = grav if self.grav_lp is None else self.grav_lp + min(1.0, self.dt / self.grav_tau) * (grav - self.grav_lp)
        g[6:9] = self.grav_lp / (np.linalg.norm(self.grav_lp) + 1e-9)
        q = f[9:25] + self.q_off + r.normal(0, 0.003, 16)
        g[9:25] = np.round(q / self.q_step) * self.q_step
        g[self.WHEEL_Q] = f[self.WHEEL_Q]
        g[25:41] += 0.05 * r.normal(0, 0.05, 16)
        return g

    def frame(self, f_clean):
        """New clean frame in, the frame the policy gets out; also returns the full history (oldest first)."""
        self.sent.append(self.corrupt(f_clean))
        f = self.sent[max(0, len(self.sent) - 1 - self.obs_delay)]
        if self.hist and self.rng.random() < self.drop_p:
            f = self.hist[-1]                                   # dropped: the old frame again
        if not self.hist:
            self.hist = [f] * self.H                           # start: copies of the first frame
        self.hist = self.hist[1:] + [f]
        return f, np.array(self.hist)

    def action(self, a):
        self.acts.append(a)
        return self.acts[max(0, len(self.acts) - 1 - self.cmd_delay)]


def collect_worker(job):
    org, pol_dir, out, wid, eps, seed, scene, cases = job
    sys.path.insert(0, org)
    import mujoco, torch
    import eval_policy_dhav1w as ev
    import sim2sim_mujoco_dhav1w as drv
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    pt = next(f"{pol_dir}/{n}" for n in ("final.pt", "policy.pt") if os.path.exists(f"{pol_dir}/{n}"))
    rt = ev.build_runtime("2a", pt, f"{pol_dir}/deploy.yaml", False, actuator_args=types.SimpleNamespace(actuator_model="p50"))
    rt.spawn_yaw = 0.0
    net = rt.policy
    eff0, sat0 = rt.actuator.effort.copy(), rt.actuator.sat.copy()
    H, n1 = rt.num_obs_history // rt.num_one_step_obs, rt.num_one_step_obs
    frames, truth, epi = [], [], []
    term_major = rt.history_layout == drv.LAYOUT_TERM_MAJOR
    flat_xml = ev.scenebuild.build_flat_scene()
    assert FLOOR_TAG in flat_xml, "flat scene floor tag changed; update FLOOR_TAG"
    robot = RealRobot(rng, H, rt.policy_dt) if cases else None

    for e in range(eps):
        delays = robot.reset() if robot else {"obs_delay_ms": 0.0, "cmd_delay_ms": 0.0}
        w = dict(grip=rng.uniform(0.3, 1.2), payload=rng.uniform(0, 10), slope=rng.uniform(-10, 10),
                 motor=rng.uniform(0.8, 1.0), push=rng.random() < 0.5)
        cmd = np.array([rng.uniform(0, 6.5), rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)], dtype=np.float32)
        # slope: tilt the floor in the scene file (positive = uphill along +x). Tilting gravity is invisible to the
        # robot (the evaluator's gravity reading uses a fixed "down"); editing model.geom_quat did not take (E10).
        th = np.radians(w["slope"])
        xml = flat_xml.replace(FLOOR_TAG, f'{FLOOR_TAG} zaxis="{-np.sin(th):.6f} 0 {np.cos(th):.6f}"', 1)
        model = ev.load_model(str(ev.scenebuild.write_scene(xml, f"scene_2a_w{wid:03d}.xml")), w["payload"], 0.10)
        model.geom_friction[:, 0] *= w["grip"]
        floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        data = mujoco.MjData(model); idx = ev.index_model(model)
        mujoco.mj_forward(model, data)  # loud check: the floor really has the drawn slope (E10's model edit did not)
        n = data.geom_xmat[floor].reshape(3, 3)[:, 2]
        got = np.degrees(np.arctan2(-n[0], n[2]))
        if abs(got - w["slope"]) > 0.5:
            raise RuntimeError(f"floor slope {got:.2f} deg, wanted {w['slope']:.2f} deg")
        rt.actuator.effort[:], rt.actuator.sat[:] = eff0 * w["motor"], sat0 * w["motor"]
        feet = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in drv.FOOT_GEOM_NAMES]
        wjid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, drv.POLICY_JOINT_NAMES[i]) for i in ev.WHEEL_COLS]
        wbody = [int(model.jnt_bodyid[j]) for j in wjid]
        effort = np.broadcast_to(rt.actuator.effort, (16,))
        t_push = rng.uniform(1.0, 4.0); f_push = rng.uniform(100, 200) * (np.array([0, 1, 0]) if rng.random() < 0.5 else np.array([1, 0, 0])) * rng.choice([-1, 1])
        if hasattr(net, "reset"):
            try: net.reset()
            except Exception: pass
        step = [0]

        def rec(x):
            d = data; rot = drv._rot_from_quat(d.xquat[idx.base_id]); t = step[0] * rt.policy_dt
            v = drv.root_link_lin_vel_b(d, idx.base_id, rot)
            touch = [0.0] * 4
            for k in range(d.ncon):
                c = d.contact[k]
                for j, g in enumerate(feet):
                    if g in (c.geom1, c.geom2) and floor in (c.geom1, c.geom2): touch[j] = 1.0
            # slip per wheel: rim speed minus the wheel centre's ground speed along its rolling direction
            # (rolling direction = spin axis x up), so it stays right when turning or when the legs move
            slip, vel6 = [], np.zeros(6)
            for i, j, b in zip(ev.WHEEL_COLS, wjid, wbody):
                mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, b, vel6, 0)
                fwd = np.cross(d.xaxis[j], [0.0, 0.0, 1.0]); fwd /= np.linalg.norm(fwd) + 1e-9
                slip.append(d.qvel[idx.dof_idx[i]] * idx.wheel_radius - float(vel6[3:] @ fwd))
            use = np.abs([d.qfrc_actuator[idx.dof_idx[i]] for i in range(16)]) / effort  # torque use per joint
            on = w["push"] and t_push <= t < t_push + 0.2
            recent = float(w["push"] and t_push <= t < t_push + 0.7)
            d.xfrc_applied[idx.base_id, :3] = f_push if on else 0.0
            frames.append(_newest(x.numpy().reshape(-1), rt, H, n1, term_major)); epi.append(wid * 100000 + e)
            hgt = float((d.xpos[idx.base_id] - d.geom_xpos[floor]) @ d.geom_xmat[floor].reshape(3, 3)[:, 2])  # above the tilted floor
            truth.append([*v, hgt, *touch, *slip, w["grip"], w["payload"], w["slope"], w["motor"],
                          *(f_push[:2] if on else (0.0, 0.0)), *use, delays["obs_delay_ms"], delays["cmd_delay_ms"], recent])
            step[0] += 1

        def call(x, fn):
            if robot is None:
                rec(x); return fn(x)
            _, hist = robot.frame(_newest(x.numpy().reshape(-1), rt, H, n1, term_major))
            x2 = torch.tensor(_rebuild(hist, rt, H, term_major), dtype=x.dtype).reshape(x.shape)
            rec(x2); return robot.action(fn(x2))

        class Rec:
            def __call__(self, x): return call(x, net)
            def act_inference(self, x): return call(x, net.act_inference)
        rt.policy = Rec()
        ev.rollout(model, data, rt, idx, cmd, DUR)
        rt.policy = net
    np.savez_compressed(f"{out}/part_{wid:03d}.npz", frames=np.array(frames, np.float32), truth=np.array(truth, np.float32), epi=np.array(epi))


def _newest(vec, rt, H, n1, term_major):
    """Newest frame of a history vector: term-major = last row of each term block (oldest first);
    step-major = first frame (newest first, as assumed when this script was written)."""
    return np.concatenate([vec[o:o + H * k].reshape(H, k)[-1] for o, k in _blocks(rt, H)]) if term_major else vec[:n1].copy()


def _rebuild(hist, rt, H, term_major):
    """History vector in the policy's layout from frames (oldest first); inverse of _newest."""
    if not term_major:
        return hist[::-1].reshape(-1)
    out, s = [], 0
    for _, k in _blocks(rt, H):
        out.append(hist[:, s:s + k].reshape(-1)); s += k
    return np.concatenate(out)


def _blocks(rt, H):
    """(offset, width) of each term in a term-major history, from the frame's term widths."""
    widths = [3, 3, 3, 16, 16, 16] + ([3] if rt.has_pose_cmd else [])
    o, res = 0, []
    for k in widths:
        res.append((o, k)); o += H * k
    return res


def histories(frames, epi, L, with_cmd):
    """Stack the last L frames of the same episode; drop the first L-1 steps of each episode."""
    cols = np.r_[0:3, 3:57] if with_cmd else np.r_[3:57]  # pose command (always 0) left out
    f = frames[:, cols]; X, keep = [], []
    for i in range(L - 1, len(f)):
        if epi[i - L + 1] == epi[i]:
            X.append(f[i - L + 1:i + 1].reshape(-1)); keep.append(i)
    return np.array(X, np.float32), np.array(keep)


def fit(out):
    fr, tr, ep = _load(out)
    eps = np.unique(ep); rng = np.random.default_rng(0); test = set(rng.choice(eps, len(eps) // 5, replace=False))
    report = {"samples": int(len(fr)), "episodes": int(len(eps)), "runs": {}}
    for L in (6, 25, 50):
        for with_cmd in (False, True):
            X, keep = histories(fr, ep, L, with_cmd); Y = tr[keep]; is_te = np.array([e in test for e in ep[keep]])
            res = _train_eval(X, Y, is_te, 0, ep[keep])
            for k, r2 in _ridge_r2(X, Y, is_te).items():
                res[k]["ridge_r2"] = r2
            report["runs"][f"L{L}_{'cmd' if with_cmd else 'nocmd'}"] = res
            print(L, with_cmd, {k: round(v["r2"], 2) if v["r2"] is not None else None for k, v in res.items()}, flush=True)
    json.dump(report, open(f"{out}/stage2a_report.json", "w"), indent=1)


# 2b: hand-written physics guesses (Note 7 section 5, 2b) on the same data and the same held-out episodes.
# Frame: 0-2 cmd, 3-5 gyro x0.25, 6-8 gravity, 9-24 q (offset), 25-40 qdot x0.05, 41-56 last action.
KNEE, WHEEL = [2, 6, 10, 14], [3, 7, 11, 15]
R, KP, KD, S_CALF, KD_W, S_W, MASS = 0.086, 40.0, 1.0, 0.25, 0.5, 5.0, 22.9
W_STALL, W_NOLOAD = 14.0, 45.0


def wheel_force(a_w, qd_w):
    """Wheel drive force (N) from the wheel speed loop, capped by the motor: while driving, the torque
    left falls to 0 at the no-load speed; while braking, up to the stall torque."""
    tau = KD_W * (S_W * a_w - qd_w)
    cap = np.where(tau * qd_w > 0, W_STALL * np.clip(1 - np.abs(qd_w) / W_NOLOAD, 0, 1), W_STALL)
    return np.abs(np.clip(tau, -cap, cap)) / R


def physics(out):
    parts = sorted(glob.glob(f"{out}/part_*.npz"))
    fr = np.concatenate([np.load(p)["frames"] for p in parts]); tr = np.concatenate([np.load(p)["truth"] for p in parts])
    ep = np.concatenate([np.load(p)["epi"] for p in parts])
    eps = np.unique(ep); rng = np.random.default_rng(0); test = set(rng.choice(eps, len(eps) // 5, replace=False))
    te = np.array([e in test for e in ep]); col = {k: j for j, k in enumerate(TRUE)}
    q, qd, a = fr[:, 9:25], fr[:, 25:41] / 0.05, fr[:, 41:57]

    def score(guess, truth, mask):
        err = guess[mask] - truth[mask]; var = truth[mask].var()
        return {"rmse": float(np.sqrt((err ** 2).mean())), "r2": float(1 - (err ** 2).mean() / var) if var > 1e-9 else None}

    rep = {"samples": int(len(fr)), "episodes": int(len(eps)), "held_out_episodes": int(len(test))}
    rep["vx_from_wheels"] = score(R * qd[:, WHEEL].mean(1), tr[:, col["vx"]], te)          # right while wheels grip
    pitch = np.degrees(np.arcsin(np.clip(fr[:, 6], -1, 1)))
    rep["slope_from_gravity"] = score(pitch, tr[:, col["slope"]], te)                     # body pitch, legs not removed
    tau = KP * (S_CALF * a[:, KNEE] - q[:, KNEE]) - KD * qd[:, KNEE]                       # PD law, knee torque
    # payload: one number per episode, from the mean knee torque after the first second, linear fit on training episodes
    rows = [(e, np.abs(tau[ep == e][50:]).mean(), tr[ep == e][0, col["payload"]]) for e in eps]
    X = np.array([[1.0, r[1]] for r in rows]); y = np.array([r[2] for r in rows]); m = np.array([r[0] in test for r in rows])
    c = np.linalg.lstsq(X[~m], y[~m], rcond=None)[0]
    rep["payload_from_knee_torque"] = {**score(X @ c, y, m), "fit": [float(v) for v in c]}
    # grip: lower bound = running max of the smoothed wheel force ratio; compare at the end of each episode
    fx = wheel_force(a[:, WHEEL], qd[:, WHEEL])
    lb = []
    for e in eps:
        s, sm = fx[ep == e].max(1), 0.0
        sm_all = [sm := 0.9 * sm + 0.1 * v for v in s]
        lb.append((e, max(sm_all) / (MASS * 9.81 / 4), tr[ep == e][0, col["grip"]]))
    g = np.array([[b, t] for _, b, t in lb])
    rep["grip_lower_bound"] = {"corr_with_grip_scale": float(np.corrcoef(g[:, 0], g[:, 1])[0, 1]),
                               "bound_mean": float(g[:, 0].mean()), "grip_scale_mean": float(g[:, 1].mean())}
    json.dump(rep, open(f"{out}/stage2b_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)


# 2c: design choices on the same data (Note 7 sections 4 and 5, 2c). No command in the input (Note 6 section 2).
# V0 plain 50 frames; V1 layered history (raw 10, every 5th frame to 50, averages ~1 s and ~3 s, grip running max);
# V2 = V1 plus the 2b physics formulas as inputs. Each over 3 seeds; a version counts as better than V0 for a
# truth only when its mean error is lower by more than the larger seed spread.
def _ema(x, ep, alpha):
    out, cut = np.empty_like(x), np.r_[0, np.flatnonzero(np.diff(ep)) + 1, len(ep)]
    for s, e in zip(cut[:-1], cut[1:]):
        m = x[s].copy()
        for t in range(s, e):
            m = (1 - alpha) * m + alpha * x[t]; out[t] = m
    return out


def _running_max(x, ep):
    out, cut = np.empty_like(x), np.r_[0, np.flatnonzero(np.diff(ep)) + 1, len(ep)]
    for s, e in zip(cut[:-1], cut[1:]):
        out[s:e] = np.maximum.accumulate(x[s:e], axis=0)
    return out


def _design_inputs(fr, ep):
    f = fr[:, 3:57]
    keep = np.array([i for i in range(49, len(ep)) if ep[i - 49] == ep[i]])
    q, qd, a = fr[:, 9:25], fr[:, 25:41] / 0.05, fr[:, 41:57]
    ratio = wheel_force(a[:, WHEEL], qd[:, WHEEL]) / (MASS * 9.81 / 4)
    grip_rm = _running_max(_ema(ratio.max(1, keepdims=True), ep, 0.1), ep)
    phys = np.c_[R * qd[:, WHEEL].mean(1), np.arcsin(np.clip(fr[:, 6], -1, 1)),
                 KP * (S_CALF * a[:, KNEE] - q[:, KNEE]) - KD * qd[:, KNEE], ratio].astype(np.float32)
    e1, e3 = _ema(f, ep, 0.04), _ema(f, ep, 0.013)
    raw, thin = keep[:, None] + np.arange(-9, 1), keep[:, None] + np.arange(-49, -9, 5)
    v1 = np.c_[f[raw].reshape(len(keep), -1), f[thin].reshape(len(keep), -1), e1[keep], e3[keep], grip_rm[keep]]
    return keep, {"V0_plain50": f[keep[:, None] + np.arange(-49, 1)].reshape(len(keep), -1),
                  "V1_layered": v1, "V2_layered_physics": np.c_[v1, phys[keep], _ema(phys, ep, 0.04)[keep]]}


def _scaled(X, is_tr):
    """Standardise on training rows, drop columns that never change there, clip to +-10."""
    xm, xs = X[is_tr].mean(0), X[is_tr].std(0)
    use = xs > 1e-4
    return np.clip((X[:, use] - xm[use]) / xs[use], -10, 10).astype(np.float32)


def _train_eval(X, Y, is_te, seed, ep=None, max_epochs=60, patience=8):
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tr_rows = np.where(~is_te)[0]
    if ep is not None:  # hold back 20 % of the training episodes to decide when to stop
        tr_eps = np.unique(ep[tr_rows]); val_eps = set(rng.choice(tr_eps, max(1, len(tr_eps) // 5), replace=False))
        is_val = np.array([e in val_eps for e in ep]) & ~is_te
    else:
        is_val = np.zeros(len(X), bool); is_val[rng.choice(tr_rows, max(1, len(tr_rows) // 10), replace=False)] = True
    is_fit = ~is_te & ~is_val
    Xs = _scaled(X, is_fit)
    ym, ys = Y[is_fit].mean(0), Y[is_fit].std(0) + 1e-6
    Xt, Yt = torch.tensor(Xs), torch.tensor(((Y - ym) / ys).astype(np.float32))
    net = torch.nn.Sequential(torch.nn.Linear(Xs.shape[1], 256), torch.nn.ELU(), torch.nn.Linear(256, 128), torch.nn.ELU(),
                              torch.nn.Linear(128, 2 * Y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    fit_rows, val_rows = np.where(is_fit)[0], np.where(is_val)[0]
    nll = lambda mu, lv, y: torch.nn.functional.gaussian_nll_loss(mu, y, lv.clamp(-10, 10).exp())
    best, best_state, wait = np.inf, None, 0
    for _ in range(max_epochs):
        net.train()
        for b in np.array_split(rng.permutation(fit_rows), max(1, len(fit_rows) // 1024)):
            mu, lv = net(Xt[b]).chunk(2, -1)
            loss = nll(mu, lv, Yt[b]); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            mu, lv = net(Xt[val_rows]).chunk(2, -1); v = float(nll(mu, lv, Yt[val_rows]))
        if v < best - 1e-4:
            best, wait = v, 0; best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    net.load_state_dict(best_state)
    with torch.no_grad():
        mu, lv = net(Xt[is_te]).chunk(2, -1)
    mu = mu.numpy() * ys + ym; sd = np.exp(0.5 * lv.clamp(-10, 10).numpy()) * ys; yt = Y[is_te]
    res = {}
    for j, k in enumerate(TRUE):
        err = mu[:, j] - yt[:, j]; var = yt[:, j].var()
        res[k] = {"rmse": float(np.sqrt((err ** 2).mean())), "r2": float(1 - (err ** 2).mean() / var) if var > 1e-9 else None,
                  "inside_1_spread": float((np.abs(err) <= sd[:, j]).mean())}
        if k in BINARY:
            pred, true = mu[:, j] > 0.5, yt[:, j] > 0.5
            res[k].update(accuracy=float((pred == true).mean()), base_rate=float(true.mean()),
                          hit_rate=float(pred[true].mean()) if true.any() else None,
                          false_alarm=float(pred[~true].mean()) if (~true).any() else None)
    return res


def _ridge_r2(X, Y, is_te, lam=10.0):
    """Straight-line baseline: if the network does worse than this, the network is the problem."""
    Xs = _scaled(X, ~is_te); A = np.c_[np.ones(len(Xs)), Xs]
    tr = ~is_te; G = A[tr].T @ A[tr] + lam * np.eye(A.shape[1])
    W = np.linalg.solve(G, A[tr].T @ Y[tr]); P = A[is_te] @ W; yt = Y[is_te]
    return {k: (float(1 - ((P[:, j] - yt[:, j]) ** 2).mean() / yt[:, j].var()) if yt[:, j].var() > 1e-9 else None)
            for j, k in enumerate(TRUE)}


def design(out, seeds=(0, 1, 2)):
    parts = sorted(glob.glob(f"{out}/part_*.npz"))
    fr = np.concatenate([np.load(p)["frames"] for p in parts]); tr = np.concatenate([np.load(p)["truth"] for p in parts])
    ep = np.concatenate([np.load(p)["epi"] for p in parts])
    eps = np.unique(ep); rng = np.random.default_rng(0); test = set(rng.choice(eps, len(eps) // 5, replace=False))
    keep, variants = _design_inputs(fr, ep)
    Y, is_te = tr[keep], np.array([e in test for e in ep[keep]])
    rep = {"samples": int(len(keep)), "episodes": int(len(eps)), "seeds": list(seeds), "variants": {}}
    for name, X in variants.items():
        runs = [_train_eval(X.astype(np.float32), Y, is_te, s, ep[keep]) for s in seeds]
        rep["variants"][name] = {"inputs": int(X.shape[1]), "truths": {k: {
            "rmse_mean": float(np.mean([r[k]["rmse"] for r in runs])), "rmse_spread": float(np.std([r[k]["rmse"] for r in runs])),
            "inside_1_spread": float(np.mean([r[k]["inside_1_spread"] for r in runs]))} for k in TRUE}}
        print(name, X.shape[1], "inputs done", flush=True)
    base = rep["variants"]["V0_plain50"]["truths"]
    for name, v in rep["variants"].items():
        better = [k for k, t in v["truths"].items()
                  if t["rmse_mean"] < base[k]["rmse_mean"] - max(t["rmse_spread"], base[k]["rmse_spread"])]
        v["better_than_V0"] = better
        print(f"{name:20s} inputs {v['inputs']:5d}  better than V0 on {len(better)} of {len(TRUE)}: {better}", flush=True)
    json.dump(rep, open(f"{out}/stage2c_report.json", "w"), indent=1)


# 2e: train on one data set, test on another (50 frames, no command). clean -> 2e shows whether a guesser
# trained on clean frames stays honest on real-robot frames; 2e -> 2e shows what training with the problems gives.
def _load(out):
    parts = sorted(glob.glob(f"{out}/part_*.npz"))
    return [np.concatenate([np.load(p)[k] for p in parts]) for k in ("frames", "truth", "epi")]


def cross(train_out, test_out, L=50):
    (fa, ta, ea), (fb, tb, eb) = _load(train_out), _load(test_out)
    Xa, ka = histories(fa, ea, L, False); Xb, kb = histories(fb, eb, L, False)
    X, Y = np.r_[Xa, Xb], np.r_[ta[ka], tb[kb]]; is_te = np.r_[np.zeros(len(Xa), bool), np.ones(len(Xb), bool)]
    res = _train_eval(X, Y, is_te, 0, np.r_[ea[ka], eb[kb] + 10 ** 7])
    rep = {"train": train_out, "test": test_out, "history": L, "truths": res}
    name = f"{os.path.basename(os.path.normpath(train_out))}_to_{os.path.basename(os.path.normpath(test_out))}"
    json.dump(rep, open(f"{test_out}/stage2e_{name}.json", "w"), indent=1)
    for k, v in res.items():
        print(f"{k:16s} rmse {v['rmse']:.3f}  inside 1 spread {v['inside_1_spread']:.2f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        org, pol, out, n, w = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
        cases = len(sys.argv) > 7 and sys.argv[7] == "cases"  # 2e: real-robot problems on
        os.makedirs(out, exist_ok=True)
        import multiprocessing as mp
        sys.path.insert(0, org)
        import eval_policy_dhav1w as ev
        scene = str(ev.scenebuild.resolve_scene("flat"))  # written once here: workers writing it at once clash (E2)
        jobs = [(org, pol, out, i, -(-n // w), (5000 if cases else 1000) + i, scene, cases) for i in range(w)]
        with mp.get_context("spawn").Pool(w) as p:
            p.map(collect_worker, jobs)
    elif sys.argv[1] == "physics":
        physics(sys.argv[2])
    elif sys.argv[1] == "design":
        design(sys.argv[2])
    elif sys.argv[1] == "cross":
        cross(sys.argv[2], sys.argv[3])
    else:
        fit(sys.argv[2])
