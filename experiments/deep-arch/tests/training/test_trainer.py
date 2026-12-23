"""trainer.py (build contract C): same sampler and budget for every arm, exact accumulation, warm-up + cosine,
atomic two-generation checkpoints with a resume key, kill and resume, corruption, DONE skip, the sealed test shard,
metrics.jsonl, prediction files at 50 Hz, c_k fitted on val_fit and scored on val_score, fill = 0 after scaling,
the h1 reference arm (streaming parity), and train.py's --pack mode and refusals.

usage: python -m tests.training.test_trainer [scratch dir]      or: from tests.training import test_trainer; test_trainer.run(dir)
Data: the fixture in tests/data/test_s2data.py (3 folders, 4 drivers, 60 ticks, packed with a sealed test shard).
A few updates on the CPU with tiny blocks. No simulator, no real data.
"""

import builtins
import io
import json
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np

from deep.data import episodes, labels
from deep.s2 import targets  # noqa: E402
from deep.training import trainer as TRN       # noqa: E402
from deep.training import checkpoint_io, hashing, prediction, preparation, run_config, sampler, schedule, sources

CHECKS = []
GUESSES = ["vx", "payload", "motor", "contact_FL", "push_recent", "fall_h05"]
FEAT = {"age": True, "events": True, "thin_filter": True}
FIX = {}


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


def cfg_of(arch="mlp5", seed=0, updates=8, **train):
    net = {"hidden": [16], "fades_s": [1.0, 3.0]} if arch == "h1" else {"hidden": [16]}
    return {"name": f"t_{arch}_s{seed}", "arch": arch, "guesses": GUESSES, "features": FEAT, "net": net,
            "train": {"updates": updates, "log_every": 2, "seed": seed, "ckpt_every_s": 1e9, "fit_subset": 4,
                      **train}}


def fixture(out):
    """The synthetic fixture pack, a PackedSource and one Prepared (shared by every run: the same inputs and labels)."""
    if FIX.get("out") == out:
        return FIX
    from tests.data import test_s2data as TS
    f = TS.build(out / "s2")
    src = sources.PackedSource(f["pack"], f["split"])
    prep = preparation.prepare(src, cfg_of())
    FIX.clear()
    FIX.update(out=out, f=f, src=src, prep=prep)
    return FIX


def fresh(d):
    d = Path(d)
    if d.exists():
        shutil.rmtree(d)                                  # this test's own scratch run folder only
    return d


def state(run_dir):
    import torch
    return torch.load(Path(run_dir) / "checkpoint" / "final.pt", weights_only=False)["state_dict"]


def max_diff(a, b):
    import torch
    assert a.keys() == b.keys()
    return max(float((a[k].double() - b[k].double()).abs().max()) if a[k].numel() else 0.0 for k in a
               if torch.is_tensor(a[k]))


def bit_equal(a, b):
    import torch
    assert a.keys() == b.keys()
    return [k for k in a if torch.is_tensor(a[k]) and not torch.equal(a[k], b[k])]


# ----------------------------------------------------------------------------- sampler and schedule
@check("sampler: pure function of (train keys, seed, update); every epoch a permutation; seeds differ")
def _(out):
    s1, s2, s3 = sampler.EpisodeSampler(19, 0, 8), sampler.EpisodeSampler(19, 0, 8), sampler.EpisodeSampler(19, 1, 8)
    b1 = np.concatenate([s1.batch_at(u) for u in range(12)])
    b2 = np.concatenate([s2.batch_at(u) for u in reversed(range(12))][::-1])   # any call order, same batches
    assert np.array_equal(b1, b2)
    assert all(sorted(b1[k * 19:(k + 1) * 19]) == list(range(19)) for k in range(5))   # 96 = 5 full epochs + 1
    assert not np.array_equal(b1, np.concatenate([s3.batch_at(u) for u in range(12)]))
    keys = [f"k{i}" for i in range(19)]
    assert s1.receipt(12, keys) == s2.receipt(12, keys) != s3.receipt(12, keys)
    return "12 batches of 8 over 19 episodes: identical in any call order; epochs are permutations"


@check("schedule: linear warm-up over 5 % of the updates, cosine to 0.05 x lr, monotone after the peak")
def _(out):
    U, lr = 1000, 1e-3
    v = np.array([schedule.lr_at(u, U, lr) for u in range(U)])
    assert abs(v[0] - lr / 50) < 1e-15 and abs(v[49] - lr) < 1e-15, (v[0], v[49])
    assert np.all(np.diff(v[:50]) > 0) and np.all(np.diff(v[49:]) <= 1e-18)
    assert abs(schedule.lr_at(U, U, lr) - 0.05 * lr) < 1e-15 and v[-1] > 0.05 * lr
    assert abs(schedule.lr_at(1, 2, lr) - lr) < 1e-15                              # tiny budgets: 1 warm-up update
    return f"lr[0] = {v[0]:.1e}, peak at update 49, last {v[-1]:.2e} (end 5.0e-05)"


# ----------------------------------------------------------------------------- fairness (N6)
@check("N6: arms h1, mlp5, tcn get identical update and tick counts and the same episode stream (receipt)")
def _(out):
    fx = fixture(out)
    done = {}
    for arch in ("h1", "mlp5", "tcn"):
        done[arch] = TRN.run(fx["src"], cfg_of(arch), fresh(out / f"n6_{arch}"), prep=fx["prep"])
    ref = done["h1"]
    for arch, d in done.items():
        for k in ("updates", "ticks", "label_entries", "sampler", "batch_episodes", "n_train"):
            assert d[k] == ref[k], (arch, k, d[k], ref[k])
    other = TRN.run(fx["src"], cfg_of("mlp5", seed=1), fresh(out / "n6_mlp5_s1"), prep=fx["prep"])
    assert other["sampler"] != ref["sampler"] and other["updates"] == ref["updates"]
    assert ref["ticks"] == sum(int(fx["prep"].stores["train"].n_sup[sampler.EpisodeSampler(ref["n_train"], 0, 8).batch_at(u)]
                                   .sum()) for u in range(ref["updates"]))
    params = {a: d["n_params"] for a, d in done.items()}
    return f"{ref['updates']} updates, {ref['ticks']} ticks, {ref['label_entries']} labels for all; params {params}"


@check("exact accumulation: micro-batches 1 / 2 / 4 / 8 give the full-batch gradient (relative 1e-5) and loss")
def _(out):
    import torch
    fx = fixture(out)
    prep = fx["prep"]
    tr = prep.stores["train"]
    notes = []
    for arch in ("tcn", "lru", "h1"):
        torch.manual_seed(0)
        model, _, pw = preparation.build_model(prep, cfg_of(arch))
        mem = sampler.EpisodeSampler(len(tr), 0, 8).batch_at(1)
        grads, losses = {}, {}
        for m in (8, 4, 2, 1):
            model.zero_grad(set_to_none=True)
            ln, lc = TRN.accumulate(model, tr, mem, pw, TRN.AccumulateOptions(micro=m))
            grads[m] = torch.cat([p.grad.flatten() for p in model.parameters()])
            losses[m] = float(ln + lc)
        scale = float(grads[8].abs().max())
        rel = {m: float((grads[8] - grads[m]).abs().max()) / scale for m in (4, 2, 1)}
        assert all(v < 1e-5 for v in rel.values()), (arch, rel)
        assert all(abs(losses[m] - losses[8]) < 1e-5 * abs(losses[8]) for m in (4, 2, 1)), (arch, losses)
        notes.append(f"{arch} {max(rel.values()):.1e}")
        if arch == "tcn":                    # the check can fail: a mean of micro means is not the batch gradient
            model.zero_grad(set_to_none=True)
            L = int(tr.lens[mem].max())
            for i in range(0, 8, 2):
                x, y = tr.gather(mem[i:i + 2], L)
                ns, cs = TRN.loss_sums(model, model(None, x), y, pw)
                sub = mem[i:i + 2]
                (ns / max(tr.cnt_g[sub].sum(), 1) / 4 + cs / max(tr.cnt_b[sub].sum(), 1) / 4).backward()
            wrong = float((torch.cat([p.grad.flatten() for p in model.parameters()]) - grads[8]).abs().max()) / scale
            assert wrong > 1e-3, wrong
            notes.append(f"mean of micro means {wrong:.1e}")
    TRN.run(fx["src"], cfg_of("tcn", updates=3, micro=2), fresh(out / "acc_2"), prep=prep)
    TRN.run(fx["src"], cfg_of("tcn", updates=3, micro=8), fresh(out / "acc_8"), prep=prep)
    d = max_diff(state(out / "acc_8"), state(out / "acc_2"))
    assert d < 1e-4, d                       # 3 AdamW steps at lr 1e-3: float noise only, far below one step
    return f"max relative gradient difference: {', '.join(notes)}; weights after 3 updates {d:.1e}"


@check("no per-batch host sync: device-to-host reads from trainer / nets / guesser code do not grow with updates")
def _(out):
    import torch
    fx = fixture(out)
    files = (
        "trainer.py",
        "losses.py",
        *tuple(path for path in hashing.CODE if path.startswith("s2/networks/")),
    )
    names = ("item", "__float__", "__int__", "__bool__", "cpu", "tolist", "numpy", "__index__")
    real = {n: getattr(torch.Tensor, n) for n in names}
    count = {"n": 0}

    def spy(n):
        f = real[n]

        def wrap(self, *a, **k):
            if sys._getframe(1).f_code.co_filename.endswith(files):
                count["n"] += 1
            return f(self, *a, **k)
        return wrap
    got = {}
    try:
        for n in names:
            setattr(torch.Tensor, n, spy(n))
        for U in (3, 9):
            count["n"] = 0
            TRN.run(fx["src"], cfg_of("tcn", updates=U, log_every=1000), fresh(out / f"sync_{U}"), prep=fx["prep"])
            got[U] = count["n"]
    finally:
        for n, f in real.items():
            setattr(torch.Tensor, n, f)
    assert got[3] == got[9] and got[3] > 0, got
    return f"host reads per run: {got} (one log step, the end checkpoint, calibration and predictions)"


@check("S2-11: masked nonfinite predictions give zero gradients for Gaussian, mixture, and Bernoulli losses")
def _(out):
    import torch

    prep = fixture(out)["prep"]
    for mdn in (0, 2):
        cfg = cfg_of()
        cfg["net"]["mdn"] = mdn
        model, _, pw = preparation.build_model(prep, cfg)
        shapes = {"logit": (len(model.bern_indices),)}
        if mdn:
            shapes.update(
                {k: (len(model.gauss_indices), mdn) for k in ("mu_m", "logsig_m", "logit_pi")}
            )
        else:
            shapes.update({k: (len(model.gauss_indices),) for k in ("mu", "logsig")})
        o = {k: torch.stack((torch.full(shape, float("nan")), torch.zeros(shape))).requires_grad_()
             for k, shape in shapes.items()}
        y = torch.zeros(2, len(prep.guesses))
        y[0] = torch.nan
        parts = TRN.loss_sums(model, o, y, pw)
        ref = TRN.loss_sums(model, {k: v[1:] for k, v in o.items()}, y[1:], pw)
        torch.testing.assert_close(torch.stack(parts), torch.stack(ref), rtol=0, atol=0)
        sum(parts).backward()
        for k, v in o.items():
            assert torch.isfinite(v.grad).all() and torch.count_nonzero(v.grad[0]) == 0, (mdn, k, v.grad)


@check("S2-11: a finite-loss update with a NaN gradient stops before AdamW and preserves the last checkpoint")
def _(out):
    import torch

    fx = fixture(out)
    d = fresh(out / "bad_gradient")
    cfg = cfg_of(updates=2, ckpt_every=1, log_every=100)
    accumulate, opt_step = TRN.accumulate, torch.optim.AdamW.step
    steps = []

    def record_step(opt):
        steps.append(True)
        return opt_step(opt)

    def inject_gradient(model, *args, **kwargs):
        parts = accumulate(model, *args, **kwargs)
        assert all(torch.isfinite(p) for p in parts)
        if len(steps) == 1:
            next(model.parameters()).grad.flatten()[0] = torch.nan
        return parts

    with patch.object(TRN, "accumulate", inject_gradient), patch.object(torch.optim.AdamW, "step", record_step):
        try:
            TRN.run(fx["src"], cfg, d, prep=fx["prep"])
        except RuntimeError as exc:
            assert "nonfinite loss or gradient at update 2" in str(exc), exc
        else:
            raise AssertionError("the run accepted a NaN gradient")
    key = hashing.resume_key(cfg, fx["prep"], run_config.train_cfg(cfg))
    state, slot, rejected = checkpoint_io.load_checkpoint(d / "checkpoint", key)
    assert len(steps) == 1 and slot == "slot0" and state["update"] == 1 and not rejected
    assert all(torch.isfinite(t).all() for t in state["model"].values())
    assert not (d / "checkpoint" / "best.pt").exists() and not (d / "DONE.json").exists()


# ----------------------------------------------------------------------------- checkpoints
@check("S2-11: resume discards an unterminated metrics tail and rejects a corrupt complete record")
def _(out):
    fx = fixture(out)
    d = fresh(out / "torn_metrics")
    cfg = cfg_of(updates=2, ckpt_every=1, log_every=1)
    killed = {**cfg, "train": {**cfg["train"], "_kill_at": 1}}
    try:
        TRN.run(fx["src"], killed, d, prep=fx["prep"])
    except checkpoint_io.Killed:
        pass
    else:
        raise AssertionError("test run did not stop at update 1")
    metrics = d / "metrics.jsonl"
    record = metrics.read_text()
    metrics.write_text(record + '{"update":')
    done = TRN.run(fx["src"], cfg, d, prep=fx["prep"])
    lines = metrics.read_text().splitlines(keepends=True)
    assert done["resumed"] == [1] and lines[0] == record
    assert [json.loads(line)["update"] for line in lines] == [1, 2]
    for corrupt in ('{"update":\n' + "".join(lines), "".join(lines) + '{"update":\n'):
        metrics.write_text(corrupt)
        try:
            checkpoint_io.trim_metrics(metrics, 2)
        except json.JSONDecodeError:
            assert metrics.read_text() == corrupt
        else:
            raise AssertionError("a corrupt complete line was accepted")
    metrics.write_text("".join(lines))


@check("kill and resume: a run killed before update 9 (checkpoints at 3 and 6, log at 8) resumes at 6, ends bit-equal")
def _(out):
    fx = fixture(out)
    base = cfg_of("lru", updates=10, ckpt_every=3)
    ref = TRN.run(fx["src"], base, fresh(out / "kr_ref"), prep=fx["prep"])
    kd = fresh(out / "kr_kill")
    try:
        TRN.run(fx["src"], {**base, "train": {**base["train"], "_kill_at": 8}}, kd, prep=fx["prep"])
    except checkpoint_io.Killed:
        pass
    else:
        raise AssertionError("the kill hook did not fire")
    assert not (kd / "DONE.json").exists() and (kd / "checkpoint" / "slot1.json").exists()
    assert json.load(open(kd / "checkpoint" / "slot1.json"))["update"] == 6
    assert [json.loads(x)["update"] for x in open(kd / "metrics.jsonl")] == [2, 4, 6, 8]   # 8 is redone on resume
    shutil.copytree(kd, out / "kr_kill_copy", dirs_exist_ok=True)
    got = TRN.run(fx["src"], base, kd, prep=fx["prep"])
    assert got["resumed"] == [6], got["resumed"]
    diff = bit_equal(state(out / "kr_ref"), state(kd))
    assert not diff, diff[:5]
    for name in ("val_score_pred.npz", "val_heldout_pred.npz"):
        za, zb = np.load(out / "kr_ref" / name), np.load(kd / name)
        assert all(np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == "f") for k in za.files), name
    la = [json.loads(x) for x in open(out / "kr_ref" / "metrics.jsonl")]
    lb = [json.loads(x) for x in open(kd / "metrics.jsonl")]
    assert [r["update"] for r in la] == [r["update"] for r in lb] == [2, 4, 6, 8, 10]
    for ra, rb in zip(la, lb):
        assert all(ra[k] == rb[k] for k in ("loss", "nll", "ce", "grad_norm", "head_gain", "ticks", "lr")), (ra, rb)
    assert got["ticks"] == ref["ticks"] and got["sampler"] == ref["sampler"]
    return "resumed at 6 (line 8 rewritten once); weights, predictions and metrics lines equal the uninterrupted run"


@check("corruption: a flipped byte skips that generation (older one used, same end); both bad -> error; "
       "another resume key -> error")
def _(out):
    fx = fixture(out)
    base = cfg_of("lru", updates=10, ckpt_every=3)
    src_dir = out / "kr_kill_copy"
    if not src_dir.exists():
        raise AssertionError("needs the kill-and-resume check first")
    d = fresh(out / "corrupt")
    shutil.copytree(src_dir, d)
    p1 = d / "checkpoint" / "slot1.pt"
    b = bytearray(p1.read_bytes())
    b[len(b) // 2] ^= 0xFF
    p1.write_bytes(bytes(b))
    key = hashing.resume_key(base, fx["prep"], run_config.train_cfg(base))
    st, slot, rej = checkpoint_io.load_checkpoint(d / "checkpoint", key)
    assert slot == "slot0" and int(st["update"]) == 3 and rej and rej[0][0] == "slot1" and "SHA-256" in rej[0][1]
    got = TRN.run(fx["src"], base, d, prep=fx["prep"])
    assert got["resumed"] == [3] and got["rejected_checkpoints"][0][0] == "slot1"
    assert not bit_equal(state(out / "kr_ref"), state(d)), "resumed from the older generation, not the same end"
    e = fresh(out / "corrupt2")
    shutil.copytree(src_dir, e)
    for s in ("slot0", "slot1"):
        q = e / "checkpoint" / f"{s}.pt"
        q.write_bytes(q.read_bytes()[:-7])
    try:
        checkpoint_io.load_checkpoint(e / "checkpoint", key)
    except RuntimeError as err:
        assert "corrupt" in str(err)
    else:
        raise AssertionError("two corrupt generations were accepted")
    try:
        checkpoint_io.load_checkpoint(src_dir / "checkpoint", "0" * 64)
    except ValueError as err:
        assert "resume key" in str(err)
    else:
        raise AssertionError("a checkpoint with another resume key was accepted")
    return f"slot1 rejected ({rej[0][1][:40]}...), resumed from slot0 at 3; both bad and wrong key refused"


@check("DONE: a finished run is skipped (no retraining); another config on the same folder is refused")
def _(out):
    fx = fixture(out)
    d = out / "n6_mlp5"
    if not (d / "DONE.json").exists():
        TRN.run(fx["src"], cfg_of("mlp5"), fresh(d), prep=fx["prep"])
    m0 = (d / "metrics.jsonl").stat().st_mtime_ns
    again = TRN.run(fx["src"], cfg_of("mlp5"), d, prep=fx["prep"])
    assert again["status"] == "DONE" and (d / "metrics.jsonl").stat().st_mtime_ns == m0
    other = cfg_of("mlp5", lr=3e-3)
    try:
        TRN.run(fx["src"], other, d, prep=fx["prep"])
    except ValueError as err:
        assert "resume key" in str(err)
    else:
        raise AssertionError("a run with another config reused a finished folder")
    (d / "val_score_pred.npz").write_bytes(b"x")                    # a damaged output: not DONE any more
    assert TRN.done_ok(d) is None
    TRN.run(fx["src"], cfg_of("mlp5"), d, prep=fx["prep"])          # resumes from its end checkpoint, rewrites
    assert TRN.done_ok(d) is not None
    return "skip by DONE + file hashes; other lr refused; a damaged file reopens the run"


# ----------------------------------------------------------------------------- sealed test, outputs
@check("sealed test: PackedSource, prepare and a run open nothing under test_sealed; --pack --final is refused")
def _(out):
    fx = fixture(out)
    from deep.training import train as TR
    sealed = str((Path(fx["f"]["pack"]) / "test_sealed").resolve())
    touched = []
    real = dict(open=builtins.open, io_open=io.open, os_open=os.open, listdir=os.listdir, scandir=os.scandir,
                load=np.load)

    def spy(fn):
        def wrap(p, *a, **k):
            try:
                s = str(Path(os.fspath(p)).resolve()) if isinstance(p, (str, bytes, os.PathLike)) else ""
            except TypeError:
                s = ""
            if s.startswith(sealed):
                touched.append((fn.__name__, s))
            return fn(p, *a, **k)
        return wrap
    episodes._file_hashes.clear()
    builtins.open, io.open, os.open = spy(real["open"]), spy(real["io_open"]), spy(real["os_open"])
    os.listdir, os.scandir, np.load = spy(real["listdir"]), spy(real["scandir"]), spy(real["load"])
    try:
        src = sources.PackedSource(fx["f"]["pack"], fx["f"]["split"])
        prep = preparation.prepare(src, cfg_of())
        TRN.run(src, cfg_of("mlp5", updates=2), fresh(out / "sealed_run"), prep=prep)
    finally:
        builtins.open, io.open, os.open = real["open"], real["io_open"], real["os_open"]
        os.listdir, os.scandir, np.load = real["listdir"], real["scandir"], real["load"]
    assert not touched, touched[:5]
    assert os.path.isdir(sealed) and os.listdir(sealed)                 # the shard is there, just never opened
    if os.geteuid() != 0:
        os.chmod(sealed, 0)
        try:
            episodes._file_hashes.clear()
            TRN.run(sources.PackedSource(fx["f"]["pack"], fx["f"]["split"]), cfg_of("mlp5", updates=2),
                    fresh(out / "sealed_locked"))
        finally:
            os.chmod(sealed, 0o755)
    d = fresh(out / "final_refused")
    d.mkdir(parents=True)
    json.dump(cfg_of("mlp5", updates=2), open(d / "cfg.json", "w"))
    try:
        TR.main(["--pack", str(fx["f"]["pack"]), "--split", str(fx["f"]["split"]), "--config", str(d / "cfg.json"),
                 "--out", str(d), "--final"])
    except SystemExit as err:
        assert "job 2" in str(err)
    else:
        raise AssertionError("--pack --final was accepted")
    return "0 opens under test_sealed (open, io.open, os.open, listdir, scandir, np.load); runs with it locked"


@check("metrics.jsonl and DONE.json: every field present, updates 2, 4, ...; prediction files pass load_pred")
def _(out):
    from deep.training import experiments as XP
    fx = fixture(out)
    d = out / "n6_h1"
    if not (d / "DONE.json").exists():
        TRN.run(fx["src"], cfg_of("h1"), fresh(d), prep=fx["prep"])
    want = {"update", "of", "lr", "loss", "nll", "ce", "grad_norm", "head_gain", "val_fit_score", "updates_per_s",
            "gpu_mem_mb", "ticks", "label_entries", "elapsed_s"}
    recs = [json.loads(x) for x in open(d / "metrics.jsonl")]
    assert [r["update"] for r in recs] == [2, 4, 6, 8]
    for r in recs:
        assert want <= set(r), want - set(r)
        assert set(r["head_gain"]) == set(GUESSES) and np.isfinite(r["loss"]) and r["lr"] > 0
        assert r["val_fit_score"] is not None and r["updates_per_s"] > 0
    assert recs[0]["ticks"] < recs[-1]["ticks"]
    done = json.load(open(d / "DONE.json"))
    for k in ("status", "resume_key", "updates", "ticks", "label_entries", "sampler", "files", "best_val_fit", "c_k",
              "sets", "n_params", "precision", "seed", "select_heads"):
        assert k in done, k
    assert done["select_heads"] == [g for g in GUESSES if g != "motor"]
    assert (d / "checkpoint" / "best.pt").exists() and done["best_val_fit"]["update"] in (2, 4, 6, 8)
    for s in ("val_score", "val_heldout"):
        z = XP.load_pred(d, s)
        assert z["guesses"] == GUESSES and z["event_names"] == labels.EVENT_NAMES
        assert done["sets"][s]["rows"] == len(z["epi"])
    return f"{len(recs)} lines, {len(want)} fields each; DONE has {len(done)} fields; both sets load"


@check("predictions: every supervised tick (50 Hz, before the cut) of val_score and val_heldout; events and "
       "labels as the pack; no other set")
def _(out):
    fx = fixture(out)
    d = out / "n6_h1"
    if not (d / "DONE.json").exists():
        TRN.run(fx["src"], cfg_of("h1"), fresh(d), prep=fx["prep"])
    src = fx["src"]
    v = src.view
    for s in ("val_score", "val_heldout"):
        z = np.load(d / f"{s}_pred.npz")
        assert set(np.unique(z["epi"]).tolist()) == set(src.sets[s]), s
        for e in src.sets[s]:
            a, b = int(v.offsets[e]), int(v.offsets[e + 1])
            ok = src.row_ok[a:b]
            r = z["epi"] == e
            assert np.array_equal(z["tick"][r], np.asarray(v.arrays["tick"][a:b])[ok]), (
                s,
                e,
            )  # all of them, no stride
            assert np.allclose(
                z["events"][r], np.asarray(v.arrays["events"][a:b])[ok], equal_nan=True
            )
            ep = v.episode(e)
            y = labels.labels(
                np.asarray(ep["truth"]), GUESSES, None, np.asarray(ep["t"], np.float64), ep["world"]
            )[ok]
            assert np.allclose(z["Y"][r], y, equal_nan=True), (s, e)
            assert all(str(k) == v.keys[e] for k in z["epi_key"][r])
    assert not list(d.glob("train_pred*")) and not list(d.glob("val_fit_pred*")) and not list(d.glob("test*"))
    n_cut = sum(int((~src.row_ok[int(v.offsets[e]):int(v.offsets[e + 1])]).sum()) for s in prediction.PRED_SETS
                for e in src.sets[s])
    # the train store has falls and blow-up cuts: predict keeps exactly the rows before each cut
    import torch
    st = fx["prep"].stores["train"]
    model, _, _ = preparation.build_model(fx["prep"], cfg_of("h1"))
    model.load_state_dict(torch.load(d / "checkpoint" / "final.pt", weights_only=False)["state_dict"])
    pr = prediction.predict(model, st)
    cut = int(st.lens.sum() - sum(int(np.sum(x)) for x in st.sup))
    assert cut > 0 and len(pr["epi"]) == sum(int(np.sum(x)) for x in st.sup)
    for i, e in enumerate(st.eps):
        assert np.array_equal(pr["tick"][pr["epi"] == e], np.asarray(st.meta[i]["tick"])[np.asarray(st.sup[i])])
    return f"rows = supervised ticks per episode; scored sets have {n_cut} cut rows; train: {cut} cut rows left out"


@check("calibration: c_k = sqrt(mean z^2) on val_fit (independent recompute); scored on val_score, not refitted")
def _(out):
    fx = fixture(out)
    import torch
    d = out / "n6_h1"
    if not (d / "DONE.json").exists():
        TRN.run(fx["src"], cfg_of("h1"), fresh(d), prep=fx["prep"])
    rec = torch.load(d / "checkpoint" / "final.pt", weights_only=False)
    prep = fx["prep"]
    model, _, _ = preparation.build_model(prep, cfg_of("h1"))
    model.load_state_dict(rec["state_dict"])
    pf = prediction.predict(model, prep.stores["val_fit"], prediction.PredictionOptions(is_calibrated=False))
    gauss = [g for g in prep.guesses if targets.HEAD_BY_NAME[g].kind == "gauss"]
    for j, g in enumerate(gauss):
        y = pf["Y"][:, prep.guesses.index(g)]
        f = np.isfinite(y)
        want = np.sqrt(np.mean(((y[f] - pf["mu"][f, j]) / pf["sigma"][f, j]) ** 2)) if f.any() else 1.0
        assert abs(rec["calib"][g] - max(want, 1e-6)) < 1e-4 * max(1.0, want), (g, rec["calib"][g], want)
    cal = json.load(open(d / "calibration.json"))
    assert cal["fit_set"] == "val_fit" and set(cal["sets"]) == {"val_score", "val_heldout"}
    ps = prediction.predict(model, prep.stores["val_score"], prediction.PredictionOptions(is_calibrated=True))
    st = prediction.calib_stats(ps["Y"], ps["mu"], ps["sigma"], model.gauss_indices)
    for g, s in zip(gauss, st):
        a = cal["sets"]["val_score"]["after"][g]
        assert a["rows"] == s["rows"] and (a["mean_z2"] is None or abs(a["mean_z2"] - s["mean_z2"]) < 1e-6)
    z2 = {g: round(cal["sets"]["val_score"]["after"][g]["mean_z2"] or float("nan"), 3) for g in gauss}
    return f"c_k {({g: round(v, 3) for g, v in rec['calib'].items()})}; val_score mean z^2 after {z2}"


# ----------------------------------------------------------------------------- inputs and arms
@check("inputs: fill entries and rows after the cut are 0 after scaling; the NaN frame is held, its row unsupervised")
def _(out):
    import torch
    fx = fixture(out)
    prep, src = fx["prep"], fx["src"]
    model, _, _ = preparation.build_model(prep, cfg_of())
    n_fill = n_after = 0
    for s, st in prep.stores.items():
        assert torch.isfinite(st.x).all(), s
        z = model.normalise_channels(st.x[:-1].unsqueeze(0))[0]
        for i, e in enumerate(st.eps):
            ep = src.episode(s, e)
            _, fill = sources.packed_inputs(cfg_of())[0](ep)
            a, b = int(st.off[i]), int(st.off[i + 1])
            zz = z[a:b]
            assert bool((zz[torch.as_tensor(fill)] == 0).all()), (s, e)
            n_fill += int(fill.sum())
            ok = np.asarray(st.sup[i])
            cut, _ = episodes.first_bad(ep["truth"])
            tail = slice(cut if cut is not None else len(ok), None)
            assert bool((zz[tail] == 0).all())
            n_after += int(zz[tail].shape[0])
    key = fx["f"]["nan_key"]
    e = src.view.keys.index(key)
    s = src.view.set_of(e)
    a = int(src.view.offsets[e])
    assert not src.row_ok[a + 5] and src.row_ok[a + 4], "the NaN frame row is not masked"
    return f"{n_fill} fill entries and {n_after} rows after cuts are exactly 0; NaN frame row in {s} masked"


@check("S2-07: packed and saved-model streaming prefixes survive missing frames and driver metadata changes")
def _(out):
    import torch
    from deep.s2 import features, networks

    fx = fixture(out)
    cfg = cfg_of(updates=1)
    cfg["features"] = {"phys_plus": True, "run_mean": True, "thin_filter": True}
    e = fx["src"].sets["val_score"][0]
    a = int(fx["src"].view.offsets[e])
    driver = fx["src"].view.driver(e)

    def variant(name, cut, kp):
        pack = fresh(out / name)
        shutil.copytree(fx["f"]["pack"], pack)
        manifest = pack / "manifest.json"
        man = json.loads(manifest.read_text())
        seen = np.load(pack / "seen.npy", mmap_mode="r+")
        seen[a:a + 3] = 0.01
        seen[a:a + 3, 0] = [10, np.nan, 3]
        seen[a, 1] = np.inf
        seen.flush()
        truth = np.load(pack / "truth.npy", mmap_mode="r+")
        truth[a : a + 3, targets.RECORDED_COLUMN_BY_NAME["fall"]] = [0, 0, int(cut)]
        truth.flush()
        for name in ("seen", "truth"):
            man["files"][name]["sha256"] = hashing.sha_file(pack / f"{name}.npy")
        man["phys"][driver]["kp_calf"] = kp
        manifest.write_text(json.dumps(man))
        src = sources.PackedSource(pack, fx["f"]["split"])
        return src, preparation.prepare(src, cfg)

    short, long, other_cal = (variant(*spec) for spec in
                              (("prefix_cut", True, 40), ("prefix_full", False, 40), ("prefix_phys", False, 80)))
    src, prep = short
    d = fresh(out / "prefix_model")
    TRN.run(src, cfg, d, prep=prep)
    saved = torch.load(d / "checkpoint" / "final.pt", weights_only=False)
    model = networks.build(networks.GuesserConfig.from_dict(saved["cfg"]), 0)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    ref = prep.stores["val_score"].x[:2]
    assert ref[:, 0].tolist() == [10, 10] and ref[0, 1] == 0, ref[:, :2]
    for src, p in (short, long, other_cal):
        st = p.stores["val_score"]
        assert np.array_equal(p.ch_m, prep.ch_m)
        assert not st.sup[0][:2].any()
        torch.testing.assert_close(st.x[:2], ref, atol=0, rtol=0)
        batch = model.predict(None, st.x[None, :2])
        stream, feature_builder = (
            features.FeatureStream(saved["features"]),
            features.FeatureBuilder(saved["features"]),
        )
        model.reset(1)
        frames = src.episode("val_score", e)["frames"][:2]
        outputs = []
        for frame in frames:
            values, fill = stream.step(frame)
            x = np.concatenate((stream.filled_frame, values))
            fill = np.r_[np.zeros(len(frame), bool), fill]
            outputs.append(model.predict_step(torch.tensor(np.where(fill, p.ch_m, x), dtype=torch.float32)[None]))
        for k in ("mu", "sigma", "p"):
            torch.testing.assert_close(torch.stack([pred[k] for pred in outputs], dim=1), batch[k], atol=1e-5, rtol=1e-6)
        values, fill = feature_builder.batch(frames)
        tv, tf = feature_builder.batch_torch(frames.copy())
        np.testing.assert_allclose(tv.numpy(), values, atol=1e-6)
        np.testing.assert_array_equal(tf.numpy(), fill)
    return "missing prefix channels held identically, prefix predictions agree within 1e-5"


@check("h1 arm: streaming (reset + step) equals forward to 1e-5; causal (a changed suffix moves no earlier output)")
def _(out):
    import torch
    fx = fixture(out)
    torch.manual_seed(0)
    model, _, _ = preparation.build_model(fx["prep"], cfg_of("h1"))
    model.eval()
    x = torch.randn(2, 120, len(fx["prep"].names))
    with torch.no_grad():
        full = model(None, x)
        model.reset(2)
        st = [model.step(x[:, t]) for t in range(x.shape[1])]
        d = max(float((full[k] - torch.stack([s[k] for s in st], 1)).abs().max()) for k in ("mu", "logsig", "logit"))
        x2 = x.clone()
        x2[:, 60:] = torch.randn_like(x2[:, 60:]) * 5
        f2 = model(None, x2)
        c = max(float((full[k][:, :60] - f2[k][:, :60]).abs().max()) for k in ("mu", "logit"))
        moved = max(float((full[k][:, 60:] - f2[k][:, 60:]).abs().max()) for k in ("mu", "logit"))
    assert d < 1e-5 and c == 0.0 and moved > 1e-3, (d, c, moved)
    return f"stream vs forward {d:.1e}; prefix change {c}; suffix moved {moved:.2f}"


@check("precision: bf16 branch runs (autocast forward only), finite loss, same updates and ticks as fp32")
def _(out):
    fx = fixture(out)
    a = TRN.run(fx["src"], cfg_of("tcn", updates=2), fresh(out / "p_fp32"), prep=fx["prep"])
    b = TRN.run(fx["src"], cfg_of("tcn", updates=2, precision="bf16"), fresh(out / "p_bf16"), prep=fx["prep"])
    r = [json.loads(x) for x in open(out / "p_bf16" / "metrics.jsonl")]
    assert np.isfinite(r[-1]["loss"]) and a["ticks"] == b["ticks"] and a["resume_key"] != b["resume_key"]
    return f"bf16 loss {r[-1]['loss']:.3f}; resume keys differ by precision"


@check("train.py --pack runs the trainer (DONE.json); retired paths are refused (fade A, fade C, net.temporal)")
def _(out):
    from deep.training import train as TR
    fx = fixture(out)
    d = fresh(out / "cli_pack")
    d.mkdir(parents=True)
    json.dump(cfg_of("mlp5", updates=2), open(d / "cfg.json", "w"))
    TR.main(["--pack", str(fx["f"]["pack"]), "--split", str(fx["f"]["split"]), "--config", str(d / "cfg.json"),
             "--out", str(d)])
    done = json.load(open(d / "DONE.json"))
    assert done["updates"] == 2 and (d / "val_score_pred.npz").exists()
    msgs = []
    for cfg in ({"fade_method": "A"}, {"fade_method": "C"}, {"net": {"temporal": "gru"}}):
        try:
            TR.resolve(cfg, None, None)
        except ValueError as err:
            msgs.append(str(err)[:30])
        else:
            raise AssertionError(f"{cfg} was accepted")
    from deep.s2.networks import fades

    assert not hasattr(fades, "tstar") and not hasattr(fades, "fade_set")
    return f"DONE with {done['updates']} updates; refused: {msgs}"


@check("experiments: net_screen = 10 arms x 3 seeds (+ curve) as trainer configs, one budget; fade_round on h1")
def _(out):
    from deep.training import experiments as XP
    runs = XP.net_screen(XP.RoundBudget(seeds=3, curve=(), updates=500))
    assert len(runs) == 30 and len({r["name"] for r in runs}) == 30
    assert {r["arch"] for r in runs} == set(XP.NETS.values()) and set(XP.NETS.values()) <= set(preparation.arms())
    assert {r["train"]["updates"] for r in runs} == {500} and {r["train"]["batch_episodes"] for r in runs} == {8}
    assert {r["role"] for r in runs} == {"reference", "baseline", "ceiling", "candidate"}
    for r in runs:
        run_config.train_cfg(r)                                            # every config is a valid trainer config
    cur = XP.net_screen(XP.RoundBudget(seeds=1, curve=(0.25,), passes=10))
    assert {r["train"]["passes"] for r in cur if "train_frac" in r} == {40.0}
    fr = XP.fade_round(XP.RoundBudget(seeds=2, curve=(0.5,), updates=100))
    assert len(fr) == 2 * 5 + 2 and {r["arch"] for r in fr} == {"h1"}
    assert not any("A_theory" in r["name"] or "C_learned" in r["name"] for r in fr + XP.plan())
    return f"{len(runs)} screen runs; fade round {len(fr)} runs; plan() {len(XP.plan())} runs"


@check("S2-14: concurrent screen seeds match their serial checkpoints bit for bit")
def _(out):
    from deep.jobs import screen

    fx = fixture(out)
    cfg = cfg_of(updates=1)
    d = fresh(out / "seed_screen")
    config = out / "seed_screen_config.json"
    config.write_text(json.dumps(cfg))
    serial = []
    for seed in range(3):
        cfg["train"]["seed"] = seed
        p = fresh(out / f"serial_seed_{seed}")
        source = fx["src"].view if seed == 0 else fx["src"]
        TRN.train_run(cfg, source, p)
        serial.append(p)

    build = preparation.build_model
    first, second = Event(), Event()

    def interleave(prep, cfg):
        # When both jobs share this interpreter, seed 1 reseeds before seed 0 builds its model.
        if cfg["train"]["seed"] == 0:
            first.set()
            assert second.wait(10)
        if cfg["train"]["seed"] == 1:
            assert first.wait(10)
            model = build(prep, cfg)
            second.set()
            return model
        return build(prep, cfg)

    args = ["--pack", str(fx["f"]["pack"]), "--split", str(fx["f"]["split"]), "--out", str(d),
            "--config", str(config), "--arms", "mlp5", "--seeds", "3", "--devices", "cpu", "--per-device", "2"]
    with patch.object(TRN, "build_model", interleave):
        assert screen.main(args) == 0
    summary = json.loads((d / "screen_summary.json").read_text())
    assert summary["status"] == {f"mlp5_s{i}": "done" for i in range(3)}, summary
    states = []
    for seed, p in enumerate(serial):
        q = d / "runs" / f"mlp5_s{seed}"
        weights = state(q)
        unequal = bit_equal(weights, state(p))
        assert not unequal, (seed, unequal)
        done, ref = (json.loads((r / "DONE.json").read_text()) for r in (q, p))
        assert done["seed"] == seed and done["sampler"] == ref["sampler"]
        states.append(weights)
    assert bit_equal(states[0], states[1])


@check("S2-18: default packed-store bytes at the two-card screen workload")
def _(out):
    import tracemalloc

    src = fixture(out)["src"]
    tracemalloc.start()
    try:
        prep = preparation.prepare(src, {})
        _, peak = tracemalloc.get_traced_memory()
        other = preparation.prepare(src, {})
    finally:
        tracemalloc.stop()
    st = [prep.stores[s] for s in ("train", src.fit_set)]
    resident_bytes = sum(t.nbytes for s in st for t in (s.x, s.y, s.lens_t, s.off_t))
    resident_rows = sum(s.pad_row for s in st)
    # Seven evenly sized in-domain drivers contribute 64% train, 16% val; one driver is held out.
    rows = 29_000 * 600
    card = resident_bytes / resident_rows * rows * (7 / 8) * 0.72
    pack_bytes = sum(a.nbytes for a in src.view.arrays.values())
    host = (2 * peak + pack_bytes) / src.view.row_count * rows * ((7 / 8) * 0.80 + 1 / 8)
    assert len(prep.names) == 60 and 0 < card < 80e9 and 0 < host < 180e9
    independent = prep.stores["train"].x.data_ptr() != other.stores["train"].x.data_ptr()
    return (f"{resident_bytes} resident bytes for {resident_rows} ticks, independent copies {independent}, "
            f"projected {card / 1e9:.2f} GB/card and {host / 1e9:.2f} GB host")


def run(out=None):
    """Run every check; returns [(name, "pass" | "FAIL", note)]."""
    out = Path(out) if out else Path(tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    FIX.clear()
    res = []
    for name, fn in CHECKS:
        try:
            res.append((name, "pass", fn(out) or ""))
        except Exception as e:                     # noqa: BLE001
            res.append((name, "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"))
    return res


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.WARNING)
    res = run(sys.argv[1] if len(sys.argv) > 1 else None)
    for name, status, msg in res:
        print(f"[{status}] {name}" + (f"\n       {msg}" if msg else ""))
    sys.exit(int(any(s == "FAIL" for _, s, _ in res)))
