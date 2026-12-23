"""Golden fingerprints for Stage 2 scoring and graphics on synthetic rows."""

import hashlib
import json
import traceback
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from deep.data.bundles import Bundle
from deep.data.episodes import Data
from deep.s2 import baselines, evaluation, importance, networks, rivals, targets
from deep.s2.evaluation.mixing import mixing
from tests.golden.s2c_figures import figure_hashes

GOLDEN_PATH = Path(__file__).with_name("s2c.json")
GUESS_NAMES = ["vx", "payload", "contact_FL"]
KINDS = ["gauss", "gauss", "bern"]
SEED = 431


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fingerprint(value):
    if isinstance(value, dict):
        return {name: fingerprint(field) for name, field in value.items()}
    if isinstance(value, np.ndarray | np.generic):
        array = np.asarray(value)
        return [str(array.dtype), list(array.shape), hashlib.sha256(array.tobytes()).hexdigest()]
    return value


def _metric_hashes(dtype):
    rng = np.random.default_rng(SEED)
    truths = rng.normal(size=(84, 3)).astype(dtype)
    errors = rng.normal(0, 0.6, truths.shape).astype(dtype)
    labels = truths[:, 0]
    means = labels + errors[:, 0]
    sigmas = np.abs(errors[:, 1]) + dtype(0.2)
    scores = np.round(rng.random(len(labels)), 1).astype(dtype)
    is_positive = labels > 0.15
    episode_ids = np.repeat(np.arange(4), 21)
    times_s = np.tile(np.arange(21) * 0.2, 4)
    results = {
        "roc_auc_score": evaluation.roc_auc_score(is_positive, scores),
        "average_precision_score": evaluation.average_precision_score(is_positive, scores),
        "mutual_info": evaluation.mutual_info(labels, means, 9),
        "continuous": evaluation.continuous(labels, means, sigmas, (0.5, 1.5)),
        "crps_gauss": evaluation.crps_gauss(labels, means, sigmas),
        "calibration_curve": evaluation.calibration_curve(errors[:, 0]),
        "kl_hist_vs_normal": evaluation.kl_hist_vs_normal(errors[:, 0], 12, 2.5),
        "binary": evaluation.binary(is_positive, scores),
        "mixing": mixing(
            errors,
            truths,
            evaluation.MixingColumns(["alpha", "beta", "gamma"], ["one", "two", "three"]),
            max_rows=61,
            seed=SEED,
        ),
        "partial_corr": evaluation.partial_corr(labels, means, truths[:, 1:]),
        "mahalanobis": evaluation.mahalanobis(errors),
        "mahalanobis_sigma": evaluation.mahalanobis(errors, np.abs(truths) + dtype(0.1)),
        "shift": evaluation.shift(truths, truths + errors),
        "settle_time": evaluation.settle_time(
            labels, means, times_s, episode_ids, evaluation.SettlingThresholds(0.5, 0.7)
        ),
        "detection_delay": evaluation.detection_delay(is_positive, scores, times_s, episode_ids),
        "lag": evaluation.lag(labels, means, episode_ids, max_lag_ticks=5),
        "bootstrap": evaluation.bootstrap(
            lambda indices: evaluation.r2(labels[indices], means[indices]),
            episode_ids,
            draw_count=20,
            seed=SEED,
        ),
        "r2": evaluation.r2(labels, means),
        "r2_se_formula": evaluation.r2_se_formula(0.65, 4),
    }
    return {name: json_hash(fingerprint(result)) for name, result in results.items()}


def _synthetic_data():
    rng = np.random.default_rng(SEED)
    episode_count, tick_count = 12, 24
    episode_ids = np.repeat(np.arange(episode_count), tick_count)
    times_s = np.tile(np.arange(tick_count) * 0.4, episode_count)
    row_count = len(episode_ids)
    frames = rng.normal(0, 0.009, size=(row_count, 60)).astype(np.float32)
    frames[::11, 0] = 0.4
    truth_columns = targets.RECORDED_COLUMN_BY_NAME
    truths = np.zeros((row_count, max(truth_columns.values()) + 1), dtype=np.float32)
    truths[:, truth_columns["vx"]] = 2 + 300 * frames[:, 28]
    truths[:, truth_columns["vx_com"]] = 2 + 310 * frames[:, 28]
    truths[:, truth_columns["payload"]] = 4 + 130 * frames[:, 11]
    truths[:, truth_columns["contact_FL"]] = frames[:, 0] > 0
    truths[22::tick_count, truth_columns["fall"]] = 1
    truths[8::tick_count, truth_columns["event_slip"]] = 1
    world_names = [
        "errors_on",
        "soil_on",
        "slope_deg",
        "surf_mu",
        "payload_kg",
        "kt",
        "voltage",
        "surf_c_r",
        "surf_sink_m",
        "driver",
    ]
    worlds = rng.normal(size=(episode_count, len(world_names)))
    worlds[:, -1] = np.arange(episode_count) % 2
    return Data(
        seen=frames,
        clean=frames,
        sent=frames[:, :16],
        truth=truths,
        t=times_s,
        epi=episode_ids,
        worlds=worlds,
        world_names=world_names,
        world_epi=np.arange(episode_count),
        phys={1: {"kp_calf": 42.0}},
    )


def _synthetic_bundle(data):
    rng = np.random.default_rng(SEED)
    features = rng.normal(size=(len(data.epi), 12)).astype(np.float32)
    truths = data.truth[:, [targets.RECORDED_COLUMN_BY_NAME[name] for name in GUESS_NAMES]].copy()
    truths[::31, 1] = np.nan
    truths[::37, 2] = np.nan
    events = np.column_stack((data.t > 1.5, data.t > 4, 8.8 - data.t, data.t))
    return Bundle(
        X=features,
        Y=truths,
        nxt=features[:, :2],
        act=data.sent,
        has_nxt=data.t < 8,
        epi=data.epi,
        t=data.t,
        events=events,
        guesses=GUESS_NAMES,
        kinds=KINDS,
        layer_cols={"F1": [0, 1, 2, 3], "F2": [4, 5, 6, 7], "F3": [8, 9, 10, 11]},
        event_names=["slip_seen", "sat_seen", "t_to_fall", "t_since_start"],
    )


def _prediction(features):
    means = features[:, :2] * np.float32(0.4) + [2, 4]
    return {
        "mu": means.astype(np.float32),
        "sigma": np.abs(features[:, 4:6]) + np.float32(1),
        "p": 1 / (1 + np.exp(-features[:, 8:9])),
    }


def _evaluate_hashes(output_dir):
    data = _synthetic_data()
    bundle = _synthetic_bundle(data)
    predictions = _prediction(bundle.X)
    prior = {"vx": (2.0, 2.0), "payload": (4.0, 1.0)}
    config = networks.GuesserConfig(n_in=12, n_ch=2, kinds=KINDS, slices={}, hidden=(6,))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = networks.Guesser(config).eval()
        memory = evaluation.memory_profile(
            model, bundle, evaluation.MemoryProfileOptions(2, 2, 2, sample_count=36, seed=SEED)
        )
    permutation = evaluation.layer_permutation(_prediction, bundle, seed=SEED)
    report = evaluation.build_report(predictions, bundle, data, prior, draw_count=20)
    report["layer_tests"] = {"permutation": permutation, "memory": memory}
    report["run"] = {"name": "synthetic", "n_params": 6}
    rival_predictions = _prediction(bundle.X[:, ::-1])
    paired = evaluation.compare_predictions(
        predictions, rival_predictions, bundle, draw_count=20, seed=SEED
    )
    path = output_dir / "report.json"
    evaluation.save_report(report, path)
    masks = evaluation.slice_masks(data, bundle)
    results = {
        "slice_masks": json_hash(fingerprint(masks)),
        "report": json_hash(report),
        "nll_per_guess": json_hash(evaluation.nll_per_guess(predictions, bundle)),
        "permutation": json_hash(permutation),
        "memory": json_hash(memory),
        "compare": json_hash(paired),
        "compare_missing": json_hash(
            evaluation.compare_predictions(
                predictions, {"mu": rival_predictions["mu"]}, bundle, draw_count=0, seed=SEED
            )
        ),
        "save": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return results, report, paired, data


def _rival_hashes():
    data = _synthetic_data()
    bundle = _synthetic_bundle(data)
    train_features, validation_features = bundle.X[:144], bundle.X[144:]
    train_truths, validation_truths = bundle.Y[:144], bundle.Y[144:].copy()
    validation_truths[:, 1] = np.nan
    results = {}
    for rival_class in (rivals.Ridge, rivals.Trees):
        model = rival_class().fit(
            rivals.RivalDataset(
                train_features,
                train_truths,
                validation_features,
                validation_truths,
                bundle.epi[144:],
            ),
            KINDS,
            rivals.RivalFitOptions(max_rows=133, seed=SEED),
        )
        results[rival_class.__name__] = {
            "predict": fingerprint(model.predict(validation_features)),
            "predict_validation": fingerprint(
                model.predict(validation_features, is_validation=True)
            ),
            "parameter_count": model.n_params(),
        }
    observed = np.isfinite(train_truths[:, 2])
    logistic = rivals.LogisticRegression(
        rivals.LogisticFitOptions(regularization=0.5, max_rows=110, seed=SEED)
    ).fit(
        train_features[observed],
        train_truths[observed, 2] > 0.5,
    )
    results["LogisticRegression"] = fingerprint(logistic.predict_proba(validation_features))
    log_weight = rivals.balance_log_w(0.14)
    results["balance_log_w"] = log_weight
    results["honest"] = fingerprint(
        rivals.honest(np.linspace(0, 1, 30, dtype=np.float32), log_weight)
    )
    return results


def _importance_hashes():
    bundle = _synthetic_bundle(_synthetic_data())
    groups = {"history": [0, 1, 2], "fades": [8, 9, 10]}
    results = importance.score_importance(
        importance.ImportanceDataset(bundle.X, bundle.Y, KINDS, bundle.epi),
        groups,
        selection=importance.ImportanceSelection(
            guess_names=GUESS_NAMES,
            episode_ids=range(10),
            row_mask=bundle.t < 8,
            base_group="history",
        ),
        options=importance.ImportanceOptions(
            fold_count=3, chunk_rows=43, max_fit_rows=82, seed=SEED
        ),
    )
    return {
        "importance": json_hash(results),
        "to_rows": json_hash(importance.to_rows(results)),
        "folds_of": json_hash(importance.folds_of(bundle.epi, 3, SEED)),
    }


def _baseline_hashes():
    data = _synthetic_data()
    frames = data.seen[:24]
    speed = baselines.estimate_leg_speed(frames)
    return {
        "ema": fingerprint(baselines.exponential_average(frames[:, 0])),
        "leg_speed": fingerprint(speed),
        "knee_load": fingerprint(baselines.estimate_knee_load(frames, {"kp_calf": 42.0})),
        "r2": baselines.baseline_r2(speed, speed + 0.15),
        "run": json_hash(baselines.score_baselines(data, seed=SEED)),
        "run_final": json_hash(baselines.score_baselines(data, seed=SEED, is_final=True)),
    }


def capture(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        evaluation_hashes, report, paired, data = _evaluate_hashes(output_dir)
        return {
            "metrics_float32": _metric_hashes(np.float32),
            "metrics_float64": _metric_hashes(np.float64),
            "evaluation": evaluation_hashes,
            "rivals": _rival_hashes(),
            "importance": _importance_hashes(),
            "baselines": _baseline_hashes(),
            "plots": figure_hashes(output_dir, report, paired, data),
        }


def run(output_dir):
    with GOLDEN_PATH.open(encoding="utf-8") as golden_file:
        expected = json.load(golden_file)
    try:
        actual = capture(output_dir)
    except Exception:
        return [("s2c fixtures", "FAIL", traceback.format_exc())]
    results = []
    for name in sorted(expected.keys() | actual.keys()):
        golden_section = expected.get(name, {})
        actual_section = actual.get(name, {})
        differences = sorted(
            field
            for field in golden_section.keys() | actual_section.keys()
            if golden_section.get(field) != actual_section.get(field)
        )
        status = "FAIL" if differences else "pass"
        results.append((name, status, ", ".join(differences)))
    return results
