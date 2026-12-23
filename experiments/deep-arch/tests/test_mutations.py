"""Mutation checks (test plan 15.2): plant a known bug into a COPY of the code and show the existing checks catch it.

usage: python -m tests.test_mutations [scratch dir]      or: from tests import test_mutations; test_mutations.run(dir)
Each mutant is the module's source with one exact text replaced (the replaced text must occur exactly once, so a
mutation cannot silently miss after an edit), executed as a separate module; the real modules are never changed.
For each: the existing check passes on the real code (control) and fails on the mutant.

  future-frame read  history_features reads frame t+1 at step t   -> run_tests "streaming == batch"
  skipped reset      LayeredHistory.reset keeps the old sums and count  -> run_tests "streaming == batch" (2 episodes)
  dropped row        bundles.features drops each episode's first row    -> test_dataset_p1 "event_tags ..."
  dropped row        train.write_pred drops the last row                -> experiments.compare (rows differ)
  test opened        train guard reads the test labels without --final  -> test_train_p1 "sealed test ..."
"""

import importlib.util
import sys
import tempfile
import traceback
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

MODULE = {
    "history": "deep.s1.history",
    "dataset": "deep.data.bundles",
    "train": "deep.training.train",
    "outputs": "deep.training.legacy.outputs",
}


def mutant(mod, old, new):
    """A copy of module `mod` with `old` replaced by `new` (exactly one site)."""
    path = Path(importlib.util.find_spec(MODULE[mod]).origin)
    src = path.read_text()
    n = src.count(old)
    if n != 1:
        raise AssertionError(f"{mod}.py: mutation site found {n} times, expected 1")
    name = f"mut_{mod}"
    m = types.ModuleType(name)
    m.__file__ = str(path)
    sys.modules[name] = m  # dataclasses look the module up while the class is built
    try:
        exec(compile(src.replace(old, new), f"<mutant of {mod}.py>", "exec"), m.__dict__)
    finally:
        sys.modules.pop(name, None)
    return m


def caught(fn, *args):
    """The exception the check raises, or None if it passes."""
    try:
        fn(*args)
    except Exception as e:  # noqa: BLE001
        return e
    return None


def swapped(owner, attr, value, fn, *args):
    """Run fn with owner.attr = value, then put it back."""
    old = getattr(owner, attr)
    setattr(owner, attr, value)
    try:
        return caught(fn, *args)
    finally:
        setattr(owner, attr, old)


def control_then_mutant(owner, attr, mut, fn, *args):
    """The check passes on the real code and fails on the mutant by one of its asserts (not by a crash)."""
    e = caught(fn, *args)
    if e is not None:
        raise AssertionError(f"control: the check fails on the real code: {e!r}")
    e = swapped(owner, attr, mut, fn, *args)
    if e is None:
        raise AssertionError("the check did NOT catch the mutant")
    if not isinstance(e, AssertionError):
        raise AssertionError(f"the mutant crashed the check instead of failing an assert: {e!r}")
    return f"control passes; mutant caught: {str(e).splitlines()[0][:90] if str(e) else 'assert'}"


def run_tests_module():
    from tests import run_tests as RT  # registers its checks; runs nothing on import

    return RT


CHECKS = []


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


@check("future-frame read in history_features is caught by 'streaming == batch'")
def _(out):
    RT = run_tests_module()
    site = "    rows = (depth - 1) + np.arange(tick_count)[:, None] - frame_ages[None, :]\n"
    mutation = "    rows = np.minimum(rows + 1, len(frames) - 1)\n"
    module = mutant("history", site, site + mutation)
    return control_then_mutant(RT, "history_features", module.history_features, RT.check_streaming)


@check("skipped reset in LayeredHistory.reset is caught by 'streaming == batch' (two episodes)")
def _(out):
    RT = run_tests_module()
    site = (
        "        self.running_sums = np.zeros((len(self._fade_per_tick), self.channel_count))\n"
        "        self.frames_seen = 0\n"
    )
    mutation = "        if self.frames_seen == 0:\n" + "".join(
        "    " + line for line in site.splitlines(keepends=True)
    )
    module = mutant("history", site, mutation)
    return control_then_mutant(RT, "LayeredHistory", module.LayeredHistory, RT.check_streaming)


@check("dropped row in bundles.features is caught by test_dataset_p1 'event_tags ...'")
def _(out):
    from tests.data import test_dataset_p1 as TD

    fn = next(f for n, f in TD.CHECKS if n.startswith("event_tags"))
    mut = mutant(
        "dataset",
        "    kept_ticks = np.arange(0, len(episode.frames), config.stride)\n",
        "    kept_ticks = np.arange(0, len(episode.frames), config.stride)[1:]\n",
    )
    return control_then_mutant(TD, "bundles", mut, fn, Path(out) / "dataset")


@check("dropped row in train.write_pred is caught by experiments.compare (rows differ)")
def _(out):
    from deep.training import experiments as X
    from deep.training import train as TR

    rng = np.random.default_rng(0)
    epi, tick = np.repeat(np.arange(6), 10), np.tile(np.arange(0, 40, 4), 6)
    guesses, kinds = ["vx", "contact_FL"], ["gauss", "bern"]
    Y = np.c_[rng.normal(size=60), rng.random(60) < 0.3]
    b = SimpleNamespace(
        epi=epi,
        tick=tick,
        t=tick * 0.02,
        guesses=guesses,
        kinds=kinds,
        Y=Y,
        events=np.zeros((60, 4)),
        event_names=["t_since_start", "slip_seen", "sat_seen", "t_to_fall"],
    )
    pred = {"mu": Y[:, :1] + 0.1, "sigma": np.ones((60, 1)), "p": np.full((60, 1), 0.3)}
    out = Path(out) / "write_pred"

    def write_and_compare(tr_mod):
        for r, mod in (("A", TR), ("B", tr_mod)):
            (out / r).mkdir(parents=True, exist_ok=True)
            mod.write_pred(out / r / "val_pred.npz", pred, b)
        X.compare(out / "A", out / "B", "val", bootstrap_count=10)

    site = (
        "    np.savez_compressed(\n        path,\n        epi=np.asarray(bundle.epi, np.int64),\n"
    )
    mut = mutant(
        "outputs",
        site,
        "    bundle = SimpleNamespace(**{k: (v[:-1] if k in ('epi', 'tick', 't', 'Y', 'events') else v)\n"
        "                              for k, v in vars(bundle).items()})\n"
        "    pred = {k: v[:-1] for k, v in pred.items()}\n" + site,
    )
    mut.SimpleNamespace = SimpleNamespace
    if caught(write_and_compare, TR) is not None:
        raise AssertionError("control: compare fails on two intact files")
    try:
        write_and_compare(mut)
    except ValueError as e:
        assert "rows differ" in str(e), e
        return f"caught: {str(e)[:80]}"
    raise AssertionError("compare did NOT catch the dropped row")


@check("test labels read without --final (old guard) is caught by test_train_p1 'sealed test ...'")
def _(out):
    from tests.training import test_train_p1 as TT

    fn = next(f for n, f in TT.CHECKS if n.startswith("sealed test"))
    mut = mutant(
        "train",
        'guard(data, split_ids, cfg, splits=SPLITS + (("test",) if arguments.final else ()))',
        'guard(data, split_ids, cfg, splits=SPLITS + ("test",))',
    )
    return control_then_mutant(TT, "TR", mut, fn, Path(out) / "train")


def run(out=None):
    """Run every mutation check; returns [(name, "pass" | "FAIL", note)]."""
    out = Path(out) if out else Path(tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for name, fn in CHECKS:
        try:
            res.append((name, "pass", fn(out) or ""))
        except Exception as e:  # noqa: BLE001
            res.append((name, "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"))
    return res


if __name__ == "__main__":
    res = run(sys.argv[1] if len(sys.argv) > 1 else None)
    for name, status, msg in res:
        print(f"[{status}] {name}" + (f"\n       {msg}" if msg else ""))
    sys.exit(int(any(s == "FAIL" for _, s, _ in res)))
