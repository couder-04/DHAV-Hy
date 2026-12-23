"""Evolution strategies on the fast_aux action head, scored the way the board scores.

Only the last actor layer and the biases before it change; everything else stays frozen.
Each candidate runs a fixed set of commands in the organisers' rollout code. The score is the
mean forward speed after 2.5 s at high commands, with large penalties for any fall or
self-collision and for losing low-speed tracking. Every few generations the current mean
weights get the full board battery, and the best clean result is saved as a TorchScript policy.
"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")

TUNE = ["actor.6.weight", "actor.6.bias", "actor.4.bias", "actor.2.bias"]
TRAIN = [("fwd", (6.5, 0, 0)), ("fwd", (8.0, 0, 0)), ("fwd", (1.0, 0, 0)),
         ("lat", (0, -1.0, 0)), ("yaw", (0, 0, -2.0)), ("yaw", (0, 0, 2.0))]
BOARD = ([("fwd", (v, 0, 0)) for v in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0)]
         + [("lat", (0, v, 0)) for v in (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5)]
         + [("yaw", (0, 0, w)) for w in (-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0)])
G = {}


def init(pol, dep):
    import argparse as ap_, torch
    sys.path.insert(0, "scripts")
    import eval_policy_dhav1w as M
    import _contacts
    torch.set_num_threads(1)
    p = ap_.ArgumentParser(); M.add_actuator_args(p); a = p.parse_args([])
    rt = M.build_runtime("es", pol, dep, False, None, height_min=M.HEIGHT_MIN, actuator_args=a)
    tok = M.terrain_to_token("flat", .08, .06, M.scenebuild.DROP_HEIGHT, None)
    for _ in range(40):
        try:
            model = M.load_model(str(M.scenebuild.resolve_scene(tok)), 0.0, .10); break
        except ValueError:
            time.sleep(np.random.rand() * 2)
    data = M.mujoco.MjData(model); idx = M.index_model(model)
    probe = M.ContactProbe(model, M.drv.FOOT_GEOM_NAMES, None); sc = _contacts.SelfContactProbe(model)
    params = dict(rt.policy.named_parameters()); bufs = dict(rt.policy.named_buffers())
    base = {k: params[k].detach().clone() for k in TUNE}
    cnt = {"n": 0}; orig = M.mujoco.mj_step
    def step(m, d):
        orig(m, d); c, _, _ = sc.read(m, d); cnt["n"] += int(c > 0)
    M.mujoco.mj_step = step
    G.update(M=M, torch=torch, rt=rt, model=model, data=data, idx=idx, probe=probe, params=params, bufs=bufs, base=base, cnt=cnt)


def layout():
    import torch
    sizes = {"actor.6.weight": 16 * 256, "actor.6.bias": 16, "actor.4.bias": 256, "actor.2.bias": 512}
    return sizes


def set_theta(theta):
    torch = G["torch"]; i = 0
    with torch.no_grad():
        for k in TUNE:
            b = G["base"][k]; n = b.numel()
            scale = float(b.std()) if b.numel() > 1 else 0.05
            G["params"][k].copy_(b + torch.as_tensor(theta[i:i + n], dtype=b.dtype).reshape(b.shape) * scale)
            i += n


def run(job):
    theta, ax, cmd = job
    set_theta(theta)
    M, rt = G["M"], G["rt"]
    with G["torch"].no_grad():
        for b in G["bufs"].values():
            b.zero_()
    rt.spawn_yaw = 0.0 if ax != "lat" else float(-np.arctan2(cmd[1], cmd[0]))
    G["cnt"]["n"] = 0
    log = M.rollout(G["model"], G["data"], rt, G["idx"], cmd, 8.0, probe=G["probe"])
    s = M.summarize(log, cmd, G["idx"].mass, G["idx"].wheel_radius, rt.policy_dt, 2.5, rt.spawn_yaw)
    return dict(ax=ax, cmd=cmd, vx=float(s.get("vx_mean", 0.0)), vy=float(s.get("vy_mean", 0.0)),
                wz=float(s.get("yaw_mean", 0.0)), fell=bool(s.get("fell", True)), sc=int(G["cnt"]["n"]))


def fitness(rs):
    hi = [r["vx"] for r in rs if r["ax"] == "fwd" and r["cmd"][0] >= 6]
    lo = [r for r in rs if r["ax"] == "fwd" and r["cmd"][0] < 2][0]
    f = float(np.mean(hi)) - 6.0 * sum(r["fell"] for r in rs) - 6.0 * sum(r["sc"] > 0 for r in rs)
    f -= 2.0 * abs(lo["vx"] - 0.95 * lo["cmd"][0])
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pol"); ap.add_argument("--dep"); ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--sigma", type=float, default=0.03); ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--gens", type=int, default=400); ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--hours", type=float, default=11.0); ap.add_argument("--resume", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    n = sum(layout().values())
    theta = np.load(a.resume) if a.resume else np.zeros(n)
    m = np.zeros(n); v = np.zeros(n); b1, b2 = 0.9, 0.999
    rng = np.random.default_rng(int(time.time()) % 100000)
    best = {"board": -1.0}
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.pol, a.dep)) as pool:
        for g in range(a.gens):
            if time.time() - t0 > a.hours * 3600:
                break
            eps = rng.standard_normal((a.pairs, n))
            cands = [theta + a.sigma * e for e in eps] + [theta - a.sigma * e for e in eps]
            jobs = [(c, ax, cmd) for c in cands for ax, cmd in TRAIN]
            if g % a.val_every == 0:
                jobs += [(theta, ax, cmd) for ax, cmd in BOARD]
            res = pool.map(run, jobs, chunksize=1)
            k = len(TRAIN)
            fits = np.array([fitness(res[i * k:(i + 1) * k]) for i in range(len(cands))])
            ranks = np.empty_like(fits); ranks[np.argsort(fits)] = np.arange(len(fits))
            u = ranks / (len(fits) - 1) - 0.5
            grad = (u[:a.pairs, None] * eps).sum(0) - (u[a.pairs:, None] * eps).sum(0)
            grad /= (2 * a.pairs * a.sigma)
            grad -= 0.001 * theta
            m = b1 * m + (1 - b1) * grad; v = b2 * v + (1 - b2) * grad ** 2
            theta = theta + a.lr * (m / (1 - b1 ** (g + 1))) / (np.sqrt(v / (1 - b2 ** (g + 1))) + 1e-8)
            line = dict(gen=g, t=round(time.time() - t0), fit_mean=round(float(fits.mean()), 3), fit_max=round(float(fits.max()), 3))
            if g % a.val_every == 0:
                br = res[len(cands) * k:]
                falls = sum(r["fell"] for r in br); scs = sum(r["sc"] > 0 for r in br)
                clean = [r["vx"] for r in br if r["ax"] == "fwd" and not r["fell"] and r["sc"] == 0]
                bv = max(clean) if clean and falls == 0 and scs == 0 else -1.0
                line.update(board_vx=round(bv, 3), board_falls=falls, board_sc=scs,
                            board_fwd=[round(r["vx"], 2) for r in br if r["ax"] == "fwd"])
                np.save(f"{a.out}/theta_g{g}.npy", theta)
                if bv > best["board"]:
                    best = dict(board=bv, gen=g)
                    np.save(f"{a.out}/theta_best.npy", theta)
                    pool.apply(export, (theta, f"{a.out}/best_final.pt"))
                line["best"] = best
            print(json.dumps(line), flush=True)
            np.save(f"{a.out}/theta_last.npy", theta)


def export(theta, path):
    set_theta(theta)
    with G["torch"].no_grad():
        for b in G["bufs"].values():
            b.zero_()
    G["rt"].policy.save(path)
    return path


if __name__ == "__main__":
    main()
