"""The Stage 2 run plan as configs (D20, D21, s2-h1v). Writes one JSON per run; runs them where training is allowed.

Studies (each a list of runs on the SAME data and split):
  fades      D21: 4 fixed pairs + B (bank)                                               5 runs
  switches   D20: H2, H4, H5 on/off on the H1 core: "factorial" 8 or "oneoff" 4          (choice open)
  layers     s2-h1v test 1: keep each non-empty subset of {F1, F2, F3}                  7 runs
  rivals     s2-h1v: ridge, trees, MLP act/width/depth one at a time, attention           11 runs
  fill       code choice 1: copies, zeros+count, random+count, random+mask (D23), zeros+mask, learned+mask  6 runs
  command    code choice 2: use_cmd on / off                                              2 runs
  labels     M1 / M2 / M3 for grip and motor                                              3 runs
The fades study runs first; its winner goes into the others ("base" below), unless told otherwise.
Deleted 25 Nov (test plan 15.4 / 20.1 #11): fade method A (theory T*), fade method C and the H3 switch (both on the
legacy SequenceGuesser GRU / EMA path). train.py refuses those configs.

Job 1 (build contract C, graph v2): net_screen() and fade_round() write trainer configs (train.py --pack): every arm
on the same sampler, the same fixed number of updates, the same batch of 8 whole episodes, seeds 0..S-1.

usage: python experiments.py write --out <dir> [--switches factorial|oneoff] [--base-fades 1.0,3.0]
       python experiments.py write --out <dir> --only nets|fades [--seeds 3] [--updates N | --passes 10]
       python experiments.py run --data <collect dir> --plan <dir> --index i [--device cpu]
       python experiments.py run --pack <pack dir> --split <split.json> --plan <dir> --index i [--device cuda]
       python experiments.py compare --runs <run dir A> <run dir B> [--split val|test]   (JSON + a chart)
       python experiments.py study --plan <dir>                          (one chart per study)
"""
import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

H1 = {"model": "nn", "features": {"fill": "random", "use_mask": True}, "fade_method": "fixed",   # D23 start fill
      "net": {"hidden": [256, 128], "act": "elu", "h2_filters": 8, "h5_summary": 16}}   # H1 = core + H2 + H5 (D20)
SWITCH_OFF = {"H2": {"net": {"h2_filters": 0}}, "H4": {}, "H5": {"net": {"h5_summary": 0}}}
SWITCH_ON = {"H2": {}, "H4": {"features": {"physics": True}}, "H5": {}}


def merge(*ds):
    out = {}
    for d in ds:
        for k, v in d.items():
            out[k] = merge(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def plan(base_fades=(1.0, 3.0), switches="factorial"):
    base = merge(H1, {"features": {"fades_s": list(base_fades)}})
    runs = []
    # fades (D21)
    for pair in ((0.5, 1.5), (1.0, 3.0), (0.25, 1.0), (0.5, 3.0)):
        runs.append(merge(H1, {"name": f"fades_pair_{pair[0]}_{pair[1]}", "features": {"fades_s": list(pair)}}))
    runs.append(merge(H1, {"name": "fades_B_bank", "fade_method": "B"}))
    # switches (D20)
    if switches == "factorial":
        combos = itertools.product([0, 1], repeat=3)
    else:                                                   # all on, then each one off
        combos = [(1, 1, 1)] + [tuple(int(j != i) for j in range(3)) for i in range(3)]
    for on in combos:
        flags = dict(zip(("H2", "H4", "H5"), on))
        parts = [SWITCH_ON[k] if v else SWITCH_OFF[k] for k, v in flags.items()]
        tag = "_".join(f"{k}{'on' if v else 'off'}" for k, v in flags.items())
        runs.append(merge(base, *parts, {"name": f"switch_{tag}"}))
    # layers (s2-h1v test 1)
    for r in range(1, 4):
        for keep in itertools.combinations(("F1", "F2", "F3"), r):
            runs.append(merge(base, {"name": f"layers_{'_'.join(keep)}", "features": {"layers": list(keep)}}))
    # rivals (s2-h1v)
    runs.append(merge(base, {"name": "rival_ridge", "model": "ridge"}))
    runs.append(merge(base, {"name": "rival_trees", "model": "trees"}))
    for act in ("relu", "silu", "tanh"):
        runs.append(merge(base, {"name": f"rival_mlp_{act}", "net": {"act": act}}))
    for width in ((128, 64), (512, 256)):
        runs.append(merge(base, {"name": f"rival_mlp_w{width[0]}", "net": {"hidden": list(width)}}))
    for depth in ((256,), (256, 128, 64)):
        runs.append(merge(base, {"name": f"rival_mlp_d{len(depth)}", "net": {"hidden": list(depth)}}))
    runs.append(merge(base, {"name": "rival_attention_layered", "net": {"arch": "attention", "h2_filters": 0, "h5_summary": 0}}))
    runs.append(merge(base, {"name": "rival_attention_raw50", "net": {"arch": "attention", "h2_filters": 0, "h5_summary": 0},
                             "features": {"n_raw": 50, "n_thin": 0, "thin_every": 1}}))
    # start fill (code choice 1, s2-code thread 23 Nov): five fills, judged on the "first_second" slice
    fills = {"copies": {"fill": "copies"}, "zeros_count": {"fill": "zeros", "use_count": True},
             "random_count": {"fill": "random", "use_count": True}, "random_mask": {"fill": "random", "use_mask": True},
             "zeros_mask": {"fill": "zeros", "use_mask": True},
             "learned_mask": {"fill": "zeros", "use_mask": True}}
    for name, f in fills.items():
        extra = {"net": {"learned_fill": True}} if name == "learned_mask" else {}
        runs.append(merge(base, {"name": f"fill_{name}", "features": f}, extra))
    # command in or out (code choice 2)
    for use in (True, False):
        runs.append(merge(base, {"name": f"cmd_{'in' if use else 'out'}", "features": {"use_cmd": use}}))
    # label modes for the often-invisible guesses
    for m in ("M1", "M2", "M3"):
        runs.append(merge(base, {"name": f"labels_{m}", "modes": {"grip": m, "motor": m}}))
    return runs


FADE_PAIRS = ((0.5, 1.5), (1.0, 3.0), (0.25, 1.0), (0.5, 3.0))
# job 1 screen arms (graph v2, M04): the reference H1_noH5, a baseline, the offline ceiling, and the candidates A-D
NETS = {"H1_noH5": "h1", "mlp5": "mlp5", "offline_ref": "attn_full",
        "A_tcn": "tcn", "A_tcn_store": "tcn_store", "B_mtgru": "mtgru", "B_mtgru_spread": "mtgru_spread",
        "C_lru": "lru", "C_lru_wide": "lru_wide", "D_tok": "tok"}
ROLE = {"H1_noH5": "reference", "mlp5": "baseline", "offline_ref": "ceiling"}     # the rest: "candidate"
H1_NET = {"hidden": [256, 128], "act": "elu", "fades_s": [1.0, 3.0]}            # H1 core, no H2 / H5 (trainer h1)


def trainer_run(name, arch, seed, budget, features=None, net=None, train=None, role="candidate", **top):
    """One trainer config (train.py --pack): arch, inputs (the seen frame + features.py groups), fixed budget, seed."""
    tr = {"seed": seed, "batch_episodes": 8, "micro": 8, "precision": "fp32", **budget, **(train or {})}
    return {"name": name, "arch": arch, "role": role, "frame": True,
            "features": dict(features or {}), "guesses": "default", "net": dict(net or {}), "train": tr, **top}


def _budget(updates, passes, frac=1.0):
    """The same number of updates for every run: `updates`, or `passes` over the train episodes (a curve point at
    share f gets passes / f, so it makes the same number of updates on fewer episodes, up to one update of rounding)."""
    if updates:
        return {"updates": int(updates)}
    return {"passes": float(passes) / frac}


def fade_round(seeds=3, curve=(0.25, 0.5), updates=None, passes=10, features=None):
    """The fade study on the reference arm (H1 core as an episode model, trainer h1): the 4 fixed pairs and the bank
    (method B), each x `seeds`, plus the learning curve on the base pair (1.0, 3.0); its 100 % point is
    fades_pair_1.0_3.0. Methods A and C are deleted."""
    runs = []
    for s in range(seeds):
        for pair in FADE_PAIRS:
            runs.append(trainer_run(f"fades_pair_{pair[0]}_{pair[1]}_s{s}", "h1", s, _budget(updates, passes), features,
                                    {**H1_NET, "fades_s": list(pair)}, role="reference"))
        runs.append(trainer_run(f"fades_B_bank_s{s}", "h1", s, _budget(updates, passes), features,
                                {**H1_NET, "fades_s": list(sense_bank())}, role="reference"))
    for f in curve:
        for s in range(seeds):
            runs.append(trainer_run(f"curve_{int(f * 100)}_s{s}", "h1", s, _budget(updates, passes, f), features,
                                    H1_NET, role="reference", train_frac=f))
    return runs


def sense_bank():
    import sense
    return sense.FADE_BANK_S


def net_screen(seeds=3, curve=(0.25, 0.5), updates=None, passes=10, features=None, arms=None):
    """Job 1 screen E1 (graph v2): every arm in NETS x seeds 0..S-1 (M34: 3 complete rounds), all on the trainer's
    shared sampler and budget, plus learning-curve points (seed 0) for every arm. The inputs (`features`) are the
    same for every arm; which groups to switch on is the user's (features.py: all off by default)."""
    arms = arms or list(NETS)
    net = lambda k: H1_NET if NETS[k] == "h1" else {}                     # noqa: E731
    role = lambda k: ROLE.get(k, "candidate")                            # noqa: E731
    runs = [trainer_run(f"{k}_s{s}", NETS[k], s, _budget(updates, passes), features, net(k), role=role(k))
            for s in range(seeds) for k in arms]
    runs += [trainer_run(f"{k}_curve{int(f * 100)}_s0", NETS[k], 0, _budget(updates, passes, f), features, net(k),
                         role=role(k), train_frac=f) for k in arms for f in curve]
    return runs


def write(out, only="all", seeds=3, curve=(0.25, 0.5), updates=None, passes=10, features=None, **kw):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if only == "all":
        runs = plan(**kw)
    elif only == "fades":
        runs = fade_round(seeds, curve, updates, passes, features)
    else:
        runs = net_screen(seeds, curve, updates, passes, features)
    for i, r in enumerate(runs):
        json.dump(r, open(out / f"{i:03d}_{r['name']}.json", "w"), indent=1)
    names = [r["name"] for r in runs]
    if len(set(names)) != len(names):
        raise ValueError("duplicate run names")
    print(f"{len(runs)} runs written to {out}")
    return runs


def run(data, plan_dir, index, device, pack=None, split=None):
    cfgs = sorted(Path(plan_dir).glob("*.json"))
    cfg = cfgs[index]
    out = Path(plan_dir) / "runs" / cfg.stem
    src = ["--pack", pack] + (["--split", split] if split else []) if pack else ["--data", data]
    subprocess.run([sys.executable, str(HERE / "train.py"), *src, "--config", str(cfg),
                    "--out", str(out), "--device", device], check=True)


PRED_KEYS = ("epi", "tick", "t", "guesses", "kinds", "Y", "mu", "sigma", "p", "events", "event_names")   # contract (a)


def load_pred(run_dir, split="val"):
    """One run's {split}_pred.npz, checked against the contract: keys, shapes, unique (epi, tick), finite predictions."""
    path = Path(run_dir) / f"{split}_pred.npz"
    with np.load(path, allow_pickle=False) as z:
        miss = [k for k in PRED_KEYS if k not in z.files]
        if miss:
            raise ValueError(f"{path}: missing keys {miss}")
        d = {k: z[k] for k in z.files}
    d["guesses"], d["kinds"] = [str(x) for x in d["guesses"]], [str(x) for x in d["kinds"]]
    n, names, kinds = len(d["epi"]), d["guesses"], d["kinds"]
    if len(set(names)) != len(names) or len(kinds) != len(names) or set(kinds) - {"gauss", "bern"}:
        raise ValueError(f"{path}: guesses not unique, or kinds do not match guesses")
    kg, kb = kinds.count("gauss"), kinds.count("bern")
    d["event_names"] = [str(x) for x in d["event_names"]]
    ne = len(d["event_names"])
    for k, shape in (("epi", (n,)), ("tick", (n,)), ("t", (n,)), ("Y", (n, len(names))), ("mu", (n, kg)),
                     ("sigma", (n, kg)), ("p", (n, kb)), ("events", (n, ne))):
        if d[k].shape != shape:
            raise ValueError(f"{path}: {k} has shape {d[k].shape}, expected {shape}")
    for k in ("epi", "tick"):                            # whole numbers as stored: no float round trip (2^53)
        if d[k].dtype.kind not in "iu":
            raise ValueError(f"{path}: {k} must be an integer array, got {d[k].dtype}")
    for k in ("t", "Y", "mu", "sigma", "p", "events"):
        if d[k].dtype.kind != "f":
            raise ValueError(f"{path}: {k} must be a float array, got {d[k].dtype}")
    if np.isinf(d["Y"]).any():                           # NaN = no label; an infinite truth is corrupt
        raise ValueError(f"{path}: {int(np.isinf(d['Y']).sum())} infinite truths in Y")
    for k in ("epi", "tick"):
        d[k] = d[k].astype(np.int64)
    if (d["tick"] < 0).any():
        raise ValueError(f"{path}: negative tick")
    keys = np.stack([d["epi"], d["tick"]], 1)
    uk, cnt = np.unique(keys, axis=0, return_counts=True)
    if (cnt > 1).any():
        raise ValueError(f"{path}: {int((cnt > 1).sum())} duplicate (epi, tick) keys, e.g. {uk[cnt > 1][0].tolist()}")
    for k in ("mu", "sigma", "p"):
        bad = ~np.isfinite(d[k])
        if bad.any():
            r, c = np.argwhere(bad)[0]
            raise ValueError(f"{path}: {int(bad.sum())} non-finite {k} values, e.g. row {r} head column {c}")
    if (d["sigma"] <= 0).any() or ((d["p"] < 0) | (d["p"] > 1)).any():
        raise ValueError(f"{path}: sigma <= 0 or p outside [0, 1]")
    d["path"] = str(path)
    return d


def _head_col(d, g):
    """Column of head g in mu/sigma (gauss) or p (bern): its rank among heads of the same kind, config order."""
    j = d["guesses"].index(g)
    return d["kinds"][:j].count(d["kinds"][j])


def compare(a, b, split="val", B=200, seed=0):
    """Win rule between two finished runs (contract g). Rows joined by (epi, tick), heads by NAME.
    Hard error: missing keys, duplicate keys, rows in one file only, truths that differ (> 1e-6) for a shared
    row and head, a head with two kinds, non-finite predictions. Heads in one run only are listed, not scored."""
    import evaluate as EV
    from types import SimpleNamespace
    pa, pb = load_pred(a, split), load_pred(b, split)
    # rows: the same (epi, tick) set in both files; B is reordered to A's row order. Episode ids go to a dense index
    # first, so the packed key (index * span + tick) cannot overflow int64 and alias two different rows
    ids, inv = np.unique(np.r_[pa["epi"], pb["epi"]], return_inverse=True)
    span = int(max(pa["tick"].max(initial=0), pb["tick"].max(initial=0))) + 1
    if len(ids) * span >= 2 ** 62:
        raise ValueError(f"(epi, tick) key space too large: {len(ids)} episodes x {span} ticks")
    ka, kb = inv[:len(pa["epi"])] * span + pa["tick"], inv[len(pa["epi"]):] * span + pb["tick"]
    only_a, only_b = np.setdiff1d(ka, kb), np.setdiff1d(kb, ka)
    if len(only_a) or len(only_b):
        ex = [(int(ids[k // span]), int(k % span)) for k in np.r_[only_a[:3], only_b[:3]]]
        raise ValueError(f"rows differ: {len(only_a)} only in A, {len(only_b)} only in B, e.g. (epi, tick) {ex}")
    order = np.argsort(kb)
    ib = order[np.searchsorted(kb, ka, sorter=order)]
    assert (kb[ib] == ka).all()
    # heads: by name, in A's config order
    common = [g for g in pa["guesses"] if g in pb["guesses"]]
    if not common:
        raise ValueError("no head in common")
    for g in common:
        ja, jb = pa["guesses"].index(g), pb["guesses"].index(g)
        if pa["kinds"][ja] != pb["kinds"][jb]:
            raise ValueError(f"{g}: kind {pa['kinds'][ja]} in A, {pb['kinds'][jb]} in B")
        ya, yb = pa["Y"][:, ja].astype(float), pb["Y"][ib, jb].astype(float)
        fa, fb = np.isfinite(ya), np.isfinite(yb)
        bad = (fa != fb) | (fa & fb & ~(np.abs(np.where(fa & fb, ya - yb, 0)) <= 1e-6))
        if bad.any():
            r = int(np.flatnonzero(bad)[0])
            raise ValueError(f"{g}: truth differs on {int(bad.sum())} rows, e.g. (epi, tick) "
                             f"({int(pa['epi'][r])}, {int(pa['tick'][r])}): A {ya[r]} vs B {yb[r]}")
    kinds = [pa["kinds"][pa["guesses"].index(g)] for g in common]
    gs, bs = [g for g, k in zip(common, kinds) if k == "gauss"], [g for g, k in zip(common, kinds) if k == "bern"]
    take = lambda d, rows, key, heads: d[key][rows][:, [_head_col(d, g) for g in heads]]
    ra = np.arange(len(ka))
    pred_a = {"mu": take(pa, ra, "mu", gs), "sigma": take(pa, ra, "sigma", gs), "p": take(pa, ra, "p", bs)}
    pred_b = {"mu": take(pb, ib, "mu", gs), "sigma": take(pb, ib, "sigma", gs), "p": take(pb, ib, "p", bs)}
    bundle = SimpleNamespace(Y=pa["Y"][:, [pa["guesses"].index(g) for g in common]], guesses=common, kinds=kinds,
                             epi=pa["epi"])
    res = EV.compare(pred_a, pred_b, bundle, B=B, seed=seed)
    params = []
    for r in (a, b):
        rep = Path(r) / "report.json"
        params.append(json.load(open(rep)).get("run", {}).get("n_params") if rep.exists() else None)
    res.update(split=split, samples=int(len(ka)), episodes=int(len(np.unique(pa["epi"]))), params=params,
               runs=[str(a), str(b)], heads_only_a=[g for g in pa["guesses"] if g not in common],
               heads_only_b=[g for g in pb["guesses"] if g not in common],
               note="positive = A better; verdict at 2 SE (episode-block paired bootstrap); "
                    "ties go to the smaller model (win rule, proposal)")
    print(json.dumps(res["tallies"]), res["params"])
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--out", required=True)
    w.add_argument("--switches", default="factorial", choices=["factorial", "oneoff"])
    w.add_argument("--base-fades", default="1.0,3.0")
    w.add_argument("--only", default="all", choices=["all", "fades", "nets"])   # fades: fade runs x seeds + learning curve
    w.add_argument("--seeds", type=int, default=3)
    w.add_argument("--curve", default="0.25,0.5")
    w.add_argument("--updates", type=int, default=None, help="fixed updates per run (nets, fades)")
    w.add_argument("--passes", type=float, default=10, help="else: passes over the train episodes")
    w.add_argument("--features", default=None, help="features.py config as JSON (the same for every arm)")
    r = sub.add_parser("run")
    rs = r.add_mutually_exclusive_group(required=True)
    rs.add_argument("--data")
    rs.add_argument("--pack")
    r.add_argument("--split")
    r.add_argument("--plan", required=True)
    r.add_argument("--index", type=int, required=True)
    r.add_argument("--device", default="cpu")
    c = sub.add_parser("compare")
    c.add_argument("--runs", nargs=2, required=True)
    c.add_argument("--split", default="val", choices=["val", "test", "val_score", "val_heldout"])   # test: --final
    s = sub.add_parser("study")
    s.add_argument("--plan", required=True)
    a = ap.parse_args()
    if a.cmd == "write":
        curve = tuple(float(x) for x in a.curve.split(",")) if a.curve else ()
        extra = {} if a.only != "all" else dict(base_fades=tuple(float(x) for x in a.base_fades.split(",")),
                                                switches=a.switches)
        write(a.out, only=a.only, seeds=a.seeds, curve=curve, updates=a.updates, passes=a.passes,
              features=json.loads(a.features) if a.features else None, **extra)
    elif a.cmd == "run":
        run(a.data, a.plan, a.index, a.device, a.pack, a.split)
    elif a.cmd == "compare":
        import plots
        res = compare(*a.runs, split=a.split)
        na, nb = Path(a.runs[0]).name, Path(a.runs[1]).name
        out = Path(a.runs[0]).parent / f"compare_{a.split}_{na}__vs__{nb}"
        out.mkdir(exist_ok=True)
        json.dump(res, open(out / "compare.json", "w"), indent=1, default=float)
        plots.compare(res, na, nb, out / "compare.png")
    else:
        import plots
        print(plots.study(a.plan))


if __name__ == "__main__":
    main()
