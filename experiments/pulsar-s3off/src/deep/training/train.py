"""Phase 2 of Stage 2: one run = one config -> a checkpoint, validation predictions, the report.

Never run on the laptop: training runs where the user has OK'd it (Kaggle / PARAM).

usage: python -m deep.training.train --data <collect dir>[,<dir>...] --config <run.json>
           --out <run dir> [--device cpu] [--final]
       python -m deep.training.train --pack <pack dir> --split <split.json> --config <run.json>
           --out <run dir> [--device cuda]

--pack (job 1, build contract C): the run goes to trainer.run on the data pack (same sampler, fixed
updates, checkpoints with a resume key, val_score / val_heldout predictions at 50 Hz, DONE.json).
The test shard is never opened; --final is refused there (the final training is job 2).
--data (Phase 1 collect folders): the H1 and rival feature path; episode arms train through
trainer.fit on the same folders (LegacySource), scored on the feature path's rows.

The test split stays shut unless --final (test plan 15.1 L0): without it no test bundle is built and
no test label is read (guard included); the run writes val_pred.npz and report.json (validation).
--final (frozen picks only) adds test_pred.npz and report_test.json. Prediction files (contract
a): epi, tick, t, guesses, kinds (config order), Y (N, K), mu, sigma (N, Kg), p (N, Kb, honest),
events (N, E) and event_names.

The checkpoint holds everything needed to reuse it (s2-h1c): weights, input and target scalers,
c_k, logit_shift (state dict), feature config, guesses, label modes, sigma floors, selection heads.
The names guard, resolve, train_prior and write_pred are read from this module by the tests.
"""

import argparse
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from deep.data import episodes, split
from deep.s2 import evaluation
from deep.training import sources, trainer
from deep.training.legacy.net_training import train_nn
from deep.training.legacy.outputs import guard, write_pred
from deep.training.legacy.rivals import train_rival
from deep.training.legacy.rows import train_prior
from deep.training.legacy.run_inputs import LegacyRun
from deep.training.legacy.settings import SPLITS, resolve

__all__ = ["SPLITS", "guard", "main", "resolve", "train_prior", "write_pred"]
LOG = logging.getLogger("s2.train")
TRAIN_FRACTION_SEED_OFFSET = 1000
FINAL_FILES = ("test_pred.npz", "report_test.json")


def parse(argv: list[str] | None) -> argparse.Namespace:
    """Return the parsed command line."""
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="Phase 1 collect folders, comma separated")
    source.add_argument("--pack", help="data pack folder (job 1): the run goes to trainer.run")
    parser.add_argument(
        "--split", help="split.json the pack was built from (checked against the pack manifest)"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--final", action="store_true", help="open the test split: test_pred.npz + report_test.json"
    )
    parser.add_argument("--no-plots", action="store_true", help="skip the figures (tests)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run one config: --pack through the trainer, --data through the legacy feature path."""
    arguments = parse(argv)
    with open(arguments.config) as file:
        cfg = json.load(file)
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    stale = [name for name in FINAL_FILES if (out / name).exists()]
    if stale and not arguments.final:  # a non-final rerun must not sit next to old test files
        raise SystemExit(f"{out} holds {stale} from an earlier --final run: use a fresh --out")
    root = logging.getLogger()  # per call (not basicConfig), so tests can run main() twice
    handlers = [logging.FileHandler(out / "run.log"), logging.StreamHandler()]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
        root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        if arguments.pack:
            run_pack(arguments, cfg, out)
        else:
            run_folders(arguments, cfg, out)
    finally:
        for handler in handlers:
            root.removeHandler(handler)
            handler.close()


def run_pack(arguments: argparse.Namespace, cfg: dict[str, Any], out: Path) -> None:
    """Job 1: one trainer run on the pack. The test shard is not opened; --final is job 2's."""
    if arguments.final:
        raise SystemExit(
            "--final with --pack: the sealed test shard is for the final training (job 2), "
            "not job 1"
        )
    LOG.info("run %s (trainer) config %s", cfg.get("name"), json.dumps(cfg))
    source = sources.PackedSource(
        arguments.pack, arguments.split, train_frac=cfg.get("train_frac", 1.0)
    )
    done = trainer.run(source, cfg, out, arguments.device)
    summary = {
        "run": cfg.get("name"),
        "out": str(out),
        "updates": done["updates"],
        "ticks": done["ticks"],
        "sets": done["sets"],
    }
    print(json.dumps(summary))


def episode_split(data: Any, cfg: dict[str, Any]) -> dict[str, set]:  # noqa: ANN401
    """Return {split: episode ids}; a train_frac below 1 keeps a nested subset of train."""
    split_ids = split.split_episode_ids(data.epi, seed=cfg.get("split_seed", 0))
    if cfg.get("train_frac", 1.0) < 1.0:  # learning curve: nested subsets (25 % in 50 %)
        train_ids = np.array(sorted(split_ids["train"]))
        seed = cfg.get("split_seed", 0) + TRAIN_FRACTION_SEED_OFFSET
        np.random.default_rng(seed).shuffle(train_ids)
        kept_count = max(1, int(cfg["train_frac"] * len(train_ids)))
        split_ids["train"] = set(train_ids[:kept_count].tolist())
    return split_ids


def git_commit() -> str:
    """Return the code's commit: git HEAD, else the COMMIT stamp of a copy without .git."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent,
            check=False,
        ).stdout.strip()
    except OSError:
        commit = ""
    stamp = Path(__file__).resolve().parents[2] / "COMMIT"  # code copied with git archive
    if not commit and stamp.exists():
        commit = stamp.read_text().strip()
    return commit


def write_reports(
    results: dict, run_record: dict, data: Any, prior: dict, out: Path  # noqa: ANN401
) -> dict[str, dict]:
    """Write the prediction files first (a failing diagnostic cannot lose them), then reports."""
    from deep.training import experiments  # noqa: PLC0415 - imports deep.experiments (job graph)

    for split_name, (predictions, bundle, _) in results.items():
        write_pred(out / f"{split_name}_pred.npz", predictions, bundle)
        experiments.load_pred(out, split_name)  # the comparator's checks: a bad file fails here
    reports = {}
    for split_name, (predictions, bundle, extra) in results.items():
        report = evaluation.build_report(predictions, bundle, data, prior)
        report["split"], report["run"], report["layer_tests"] = split_name, run_record, extra
        report_name = "report.json" if split_name == "val" else f"report_{split_name}.json"
        evaluation.save_report(report, out / report_name)
        reports[split_name] = report
    return reports


def run_folders(arguments: argparse.Namespace, cfg: dict[str, Any], out: Path) -> None:
    """Run the legacy feature path (or an episode arm) on Phase 1 collect folders."""
    LOG.info("run %s config %s final %s", cfg.get("name"), json.dumps(cfg), arguments.final)
    dirs = arguments.data.split(",")
    data = episodes.load(dirs)
    split_ids = episode_split(data, cfg)
    LOG.info(
        "data %s: %d steps, %d episodes (train %d / val %d / test %d)",
        data.digest, len(data.epi), len(np.unique(data.epi)),
        len(split_ids["train"]), len(split_ids["val"]), len(split_ids["test"]),
    )  # fmt: skip
    # tests/test_mutations.py edits the next line by text.
    guard(data, split_ids, cfg, splits=SPLITS + (("test",) if arguments.final else ()))
    fc, guesses, info = resolve(cfg, data, split_ids)
    fades = info.get("fades_s", fc.fades_s)
    LOG.info("features %s; %d guesses; fades %s", fc.to_dict(), len(guesses), fades)
    start_s = time.time()
    run = LegacyRun(cfg, fc, guesses, data, split_ids, dirs, arguments.final)
    if cfg.get("model", "nn") == "nn":
        results, n_params, history = train_nn(run, out, arguments.device)
    else:
        results, n_params, history = train_rival(run)
    prior = train_prior(data, split_ids, guesses, cfg.get("modes"), fc.drop_after_fall)
    run_record = {
        "name": cfg.get("name"),
        "config": cfg,
        "features": fc.to_dict(),
        "fades": info,
        "n_params": n_params,
        "data_digest": data.digest,
        "git_commit": git_commit(),
        "split_seed": cfg.get("split_seed", 0),
        "train_s": time.time() - start_s,
        "final": arguments.final,
    }
    reports = write_reports(results, run_record, data, prior, out)
    figures = []
    if not arguments.no_plots:
        from deep.s2 import plots  # noqa: PLC0415 - matplotlib loads for the figures only

        figures = plots.plot_run(reports["val"], history, out)
    report_path = out / "report.json"
    LOG.info("report %s; %d figures; %.0f s", report_path, len(figures), time.time() - start_s)
    summary = {
        "run": cfg.get("name"),
        "n_params": n_params,
        "out": str(out),
        "splits": list(results),
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
