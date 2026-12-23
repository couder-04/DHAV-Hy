"""Win rule across arms (s4-plan-rule): gate first, then the D77 score by more than 2 SE.

D109 Q8 (``CompareRules.win_rule`` "per_seed_bootstrap"; default "both_reported"): per
seed i, the SE of score_i(challenger) - score_i(reference) comes from resampling that
seed's high-command episodes; the arm wins only if every seed's difference exceeds k
of its SE. With D109 Q29 scores (mean speed) a non-win whose mean speeds are within
k SE goes to the top speed (tie-break, reported). Two further SE definitions are
reported, labelled; they do not decide under the D109 rule:

- ``across_seeds``: Welch SE of the difference of arm means over the
  per-seed D77 scores (sample variance, ddof 1);
- ``bootstrap_episodes``: SD of the score difference when every arm's
  high-command episodes (pooled over its seeds) are resampled with
  replacement within each command.
"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np

from deep.s4.battery.config import HIGH_COMMAND_START_M_S, CompareRules, ScoreRules
from deep.s4.battery.score import speed_by_command, speed_score, speed_terms
from deep.s4.battery.wheel_cap_score import WHEEL_CAP_SPEED_KINDS

GroupExtractor = Callable[["ArmResults"], dict[float, dict[str, list[float]]]]


@dataclass(frozen=True)
class ArmResults:
    """Battery results of one arm: one entry per training seed (a battery JSON each)."""

    arm: str
    seed_results: tuple[dict, ...]

    @property
    def is_gate_pass(self) -> bool:
        """Return whether no seed falls or hits a leg anywhere."""
        return all(result["d77"]["gate_pass"] for result in self.seed_results)

    @property
    def is_eligible(self) -> bool:
        """Return whether every seed passes the gate and every floor with a score."""
        return all(result["d77"]["score"] is not None for result in self.seed_results)

    def seed_scores(self) -> list[float]:
        """Return the per-seed D77 speed scores (eligible arms only)."""
        return [float(result["d77"]["score"]) for result in self.seed_results]

    def pooled_groups(self) -> dict[float, dict[str, list[float]]]:
        """Return the high-command peak / mean vx lists pooled over seeds."""
        return speed_by_command(
            [record for result in self.seed_results for record in result["runs"]]
        )


def group_arms(results: list[dict]) -> list[ArmResults]:
    """Group battery JSONs by their ``arm`` label (order of first appearance)."""
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for result in results:
        by_arm[result["arm"]].append(result)
    return [ArmResults(arm, tuple(seed_results)) for arm, seed_results in by_arm.items()]


def se_across_seeds(first: list[float], second: list[float]) -> float | None:
    """Return the Welch SE of mean(first) - mean(second); None with fewer than 2 seeds."""
    if len(first) < 2 or len(second) < 2:
        return None
    return float(np.sqrt(np.var(first, ddof=1) / len(first) + np.var(second, ddof=1) / len(second)))


def _resampled_score(groups: dict, rng: np.random.Generator, rules: ScoreRules) -> float:
    resampled = {}
    for command, group in groups.items():
        picks = rng.integers(0, len(group["peak"]), len(group["peak"]))
        resampled[command] = {
            "peak": [group["peak"][pick] for pick in picks],
            "mean": [group["mean"][pick] for pick in picks],
        }
    score = speed_score(*speed_terms(resampled), rules)
    if score is None:
        raise ValueError("bootstrap needs high-command runs in both arms")
    return score


def se_bootstrap_episodes(
    first: ArmResults,
    second: ArmResults,
    score_rules: ScoreRules,
    compare_rules: CompareRules,
    groups_fn: GroupExtractor | None = None,
) -> float | None:
    """Return bootstrap SD, or None when neither arm has a resampleable command."""
    rng = np.random.default_rng(compare_rules.bootstrap_seed)
    extractor = ArmResults.pooled_groups if groups_fn is None else groups_fn
    first_groups, second_groups = extractor(first), extractor(second)
    groups = (*first_groups.values(), *second_groups.values())
    if (
        not first_groups
        or not second_groups
        or not any(len(group["peak"]) >= 2 for group in groups)
    ):
        return None
    differences = [
        _resampled_score(first_groups, rng, score_rules)
        - _resampled_score(second_groups, rng, score_rules)
        for _ in range(compare_rules.bootstrap_count)
    ]
    return float(np.std(differences, ddof=1))


def per_seed_bootstrap(
    challenger: ArmResults, reference: ArmResults, rules: tuple[ScoreRules, CompareRules]
) -> list[dict]:
    """Return per paired seed (by seed order) the score difference and its bootstrap SE."""
    score_rules, compare_rules = rules
    rows = []
    pairs = zip(challenger.seed_results, reference.seed_results, strict=False)
    for seed_index, (first, second) in enumerate(pairs):
        first_arm = ArmResults(challenger.arm, (first,))
        second_arm = ArmResults(reference.arm, (second,))
        difference = float(first["d77"]["score"]) - float(second["d77"]["score"])
        standard_error = se_bootstrap_episodes(first_arm, second_arm, score_rules, compare_rules)
        rows.append(
            {"seed_index": seed_index, "difference": difference, "se_bootstrap": standard_error}
        )
    return rows


def per_seed_verdict(seed_rows: list[dict], seed_count: tuple[int, int], multiple: float) -> str:
    """Return "wins" only if every paired seed beats the reference by > ``multiple`` SE."""
    if seed_count[0] != seed_count[1] or not seed_rows:
        return "undecided (needs the same seeds in both arms)"
    if any(row["se_bootstrap"] is None for row in seed_rows):
        return "undecided (needs repeated episodes at a command)"
    is_win = all(row["difference"] > multiple * row["se_bootstrap"] for row in seed_rows)
    return "wins" if is_win else "no win"


def _top_speed_tie_break(challenger: ArmResults, reference: ArmResults) -> dict:
    """D109 Q29: report the top-speed difference used when mean speeds tie."""
    challenger_top = np.mean([r["d77"]["top_speed_m_s"] for r in challenger.seed_results])
    reference_top = np.mean([r["d77"]["top_speed_m_s"] for r in reference.seed_results])
    return {"tie_break_top_speed_difference_m_s": float(challenger_top - reference_top)}


def _per_seed_row(
    challenger: ArmResults, best: ArmResults, rules: tuple[ScoreRules, CompareRules]
) -> dict:
    multiple = rules[1].standard_errors
    seed_rows = per_seed_bootstrap(challenger, best, rules)
    counts = (len(challenger.seed_results), len(best.seed_results))
    verdict = per_seed_verdict(seed_rows, counts, multiple)
    row = {"per_seed": seed_rows, "verdict_per_seed_bootstrap": verdict}
    if rules[0].score_order == "mean_speed_then_top_speed" and verdict == "no win":
        is_tie = all(
            row["se_bootstrap"] is not None
            and abs(row["difference"]) <= multiple * row["se_bootstrap"]
            for row in seed_rows
        )
        if is_tie:
            tie_break = _top_speed_tie_break(challenger, best)
            better = tie_break["tie_break_top_speed_difference_m_s"] > 0
            verdict = "tie on mean speed: " + (
                "wins on top speed" if better else "no win on top speed"
            )
            row |= tie_break
    return row | {"verdict": verdict}


def _verdict(difference: float, standard_error: float | None, multiple: float) -> str:
    if standard_error is None:
        return "undecided (needs >= 2 seeds per arm)"
    return "wins" if difference > multiple * standard_error else "no win"


def compare_arms(
    challenger: ArmResults, best: ArmResults, score_rules: ScoreRules, compare_rules: CompareRules
) -> dict:
    """Apply the win rule: gate, then eligibility (floors), then > k SE under both definitions."""
    row = {"arm": challenger.arm, "reference": best.arm, "seeds": len(challenger.seed_results)}
    if not challenger.is_gate_pass:
        return row | {"verdict": "loses: gate (a seed falls or hits a leg)"}
    if not challenger.is_eligible:
        return row | {"verdict": "loses: a floor is broken or no speed score"}
    if not best.is_eligible:
        return row | {"verdict": "wins: reference fails the gate or a floor"}
    challenger_scores, best_scores = challenger.seed_scores(), best.seed_scores()
    difference = float(np.mean(challenger_scores) - np.mean(best_scores))
    seeds_se = se_across_seeds(challenger_scores, best_scores)
    bootstrap_se = se_bootstrap_episodes(challenger, best, score_rules, compare_rules)
    multiple = compare_rules.standard_errors
    if compare_rules.win_rule == "per_seed_bootstrap":
        row |= _per_seed_row(challenger, best, (score_rules, compare_rules))
    else:
        row["verdict"] = "speed compared (see both SE verdicts; ties go to the simpler arm)"
    return row | {
        "score": float(np.mean(challenger_scores)),
        "reference_score": float(np.mean(best_scores)),
        "difference": difference,
        "se_across_seeds": seeds_se,
        "se_bootstrap_episodes": bootstrap_se,
        "verdict_across_seeds": _verdict(difference, seeds_se, multiple),
        "verdict_bootstrap_episodes": (
            "undecided (needs repeated episodes at a command)"
            if bootstrap_se is None
            else _verdict(difference, bootstrap_se, multiple)
        ),
        "se_label": (
            "across-seed and pooled-episode SE are reported only (D109 Q8)"
            if compare_rules.win_rule == "per_seed_bootstrap"
            else "both SE decide"
        ),
    }


def comparison_table(
    results: list[dict], reference_arm: str, score_rules: ScoreRules, compare_rules: CompareRules
) -> list[dict]:
    """Return one win-rule row per arm against ``reference_arm``, plus per-arm summaries."""
    arms = group_arms(results)
    by_name = {arm.arm: arm for arm in arms}
    if reference_arm not in by_name:
        raise KeyError(f"reference arm {reference_arm!r} not among {sorted(by_name)}")
    best = by_name[reference_arm]
    rows = []
    for arm in arms:
        summary = {
            "gate_pass": arm.is_gate_pass,
            "eligible": arm.is_eligible,
            "seed_scores": [result["d77"]["score"] for result in arm.seed_results],
            "top_speed_m_s": [result["d77"]["top_speed_m_s"] for result in arm.seed_results],
            "mean_speed_m_s": [result["d77"]["mean_speed_m_s"] for result in arm.seed_results],
        }
        if arm.arm == reference_arm:
            rows.append({"arm": arm.arm, "reference": arm.arm, "verdict": "reference"} | summary)
            continue
        rows.append(compare_arms(arm, best, score_rules, compare_rules) | summary)
    return rows


def _wheel_cap_groups(arm: ArmResults, cap_rad_s: float) -> dict[float, dict[str, list[float]]]:
    groups: dict[float, dict[str, list[float]]] = defaultdict(lambda: {"peak": [], "mean": []})
    for result in arm.seed_results:
        for record in result["runs"]:
            cap = record.get("wheel_speed_cap_rad_s")
            is_clean = (
                not record.get("fell")
                and not record.get("harness_fall_events")
                and not record.get("organiser_fell")
            )
            if (
                cap is None
                or abs(float(cap) - cap_rad_s) >= 1e-9
                or not is_clean
                or record.get("kind") not in WHEEL_CAP_SPEED_KINDS
                or float(record.get("command_m_s", 0.0)) < HIGH_COMMAND_START_M_S
                or record.get("mean_vx_m_s") is None
                or record.get("peak_vx_m_s") is None
            ):
                continue
            command_m_s = float(record["command_m_s"])
            groups[command_m_s]["peak"].append(float(record["peak_vx_m_s"]))
            groups[command_m_s]["mean"].append(float(record["mean_vx_m_s"]))
    return dict(groups)


def _cap_seed_summary(result: dict, cap_rad_s: float) -> dict:
    return result.get("wheel_cap", {}).get("by_cap", {}).get(f"{cap_rad_s:g}", {})


def _cap_seed_score(result: dict, cap_rad_s: float, score_rules: ScoreRules) -> float | None:
    entry = _cap_seed_summary(result, cap_rad_s)
    return speed_score(entry.get("top_speed_m_s"), entry.get("mean_speed_high_m_s"), score_rules)


def _compare_wheel_cap_arm(
    challenger: ArmResults,
    reference: ArmResults,
    cap_rad_s: float,
    score_rules: ScoreRules,
    compare_rules: CompareRules,
) -> dict:
    row = {
        "arm": challenger.arm,
        "reference": reference.arm,
        "cap_rad_s": cap_rad_s,
        "seeds": len(challenger.seed_results),
    }
    challenger_scores = [
        _cap_seed_score(res, cap_rad_s, score_rules) for res in challenger.seed_results
    ]
    reference_scores = [
        _cap_seed_score(res, cap_rad_s, score_rules) for res in reference.seed_results
    ]
    is_challenger_gate = all(
        bool(_cap_seed_summary(res, cap_rad_s).get("gate_pass")) for res in challenger.seed_results
    )
    is_reference_gate = all(
        bool(_cap_seed_summary(res, cap_rad_s).get("gate_pass")) for res in reference.seed_results
    )
    if not is_challenger_gate:
        return row | {"verdict": "loses: wheel-cap gate failed"}
    if any(score is None for score in challenger_scores):
        return row | {"verdict": "loses: no wheel-cap speed score"}
    if not is_reference_gate or any(score is None for score in reference_scores):
        return row | {"verdict": "wins: reference fails wheel-cap gate or score"}
    challenger_vals = [float(score) for score in challenger_scores if score is not None]
    reference_vals = [float(score) for score in reference_scores if score is not None]
    groups_fn: GroupExtractor = partial(_wheel_cap_groups, cap_rad_s=cap_rad_s)
    difference = float(np.mean(challenger_vals) - np.mean(reference_vals))
    seeds_se = se_across_seeds(challenger_vals, reference_vals)
    bootstrap_se = se_bootstrap_episodes(
        challenger, reference, score_rules, compare_rules, groups_fn
    )
    multiple = compare_rules.standard_errors
    if compare_rules.win_rule == "per_seed_bootstrap":
        seed_rows = []
        pairs = zip(challenger.seed_results, reference.seed_results, strict=False)
        for seed_index, (first_res, second_res) in enumerate(pairs):
            seed_diff = float(challenger_vals[seed_index]) - float(reference_vals[seed_index])
            seed_se = se_bootstrap_episodes(
                ArmResults(challenger.arm, (first_res,)),
                ArmResults(reference.arm, (second_res,)),
                score_rules,
                compare_rules,
                groups_fn,
            )
            seed_rows.append(
                {"seed_index": seed_index, "difference": seed_diff, "se_bootstrap": seed_se}
            )
        counts = (len(challenger.seed_results), len(reference.seed_results))
        verdict = per_seed_verdict(seed_rows, counts, multiple)
        row |= {"per_seed": seed_rows, "verdict_per_seed_bootstrap": verdict, "verdict": verdict}
    else:
        row["verdict"] = "speed compared (see both SE verdicts; ties go to the simpler arm)"
    return row | {
        "score": float(np.mean(challenger_vals)),
        "reference_score": float(np.mean(reference_vals)),
        "difference": difference,
        "se_across_seeds": seeds_se,
        "se_bootstrap_episodes": bootstrap_se,
        "verdict_across_seeds": _verdict(difference, seeds_se, multiple),
        "verdict_bootstrap_episodes": (
            "undecided (needs repeated episodes at a command)"
            if bootstrap_se is None
            else _verdict(difference, bootstrap_se, multiple)
        ),
    }


def wheel_cap_comparison_table(
    results: list[dict],
    reference_arm: str,
    cap_rad_s: float,
    score_rules: ScoreRules,
    compare_rules: CompareRules,
) -> list[dict]:
    """Compare arms at one wheel speed cap using high-command ``cap_band``/``cap_dash`` runs.

    Parameters
    ----------
    results : list[dict]
        Battery result dicts containing ``wheel_cap`` summaries and run records.
    reference_arm : str
        Arm label used as the comparison reference.
    cap_rad_s : float
        Wheel speed cap (rad/s) to evaluate (e.g. 33.0, 34.0, 35.0, or 45.0).
    score_rules : ScoreRules
        Scoring order and weights.
    compare_rules : CompareRules
        Bootstrap and win-rule settings.

    Returns
    -------
    list[dict]
        One comparison row per arm in order of first appearance.
    """
    arms = group_arms(results)
    by_name = {arm.arm: arm for arm in arms}
    if reference_arm not in by_name:
        raise KeyError(f"reference arm {reference_arm!r} not among {sorted(by_name)}")
    reference = by_name[reference_arm]
    rows = []
    for arm in arms:
        entries = [_cap_seed_summary(res, cap_rad_s) for res in arm.seed_results]
        scores = [_cap_seed_score(res, cap_rad_s, score_rules) for res in arm.seed_results]
        is_gate_pass = all(bool(entry.get("gate_pass")) for entry in entries)
        summary = {
            "cap_rad_s": cap_rad_s,
            "gate_pass": is_gate_pass,
            "eligible": is_gate_pass and all(score is not None for score in scores),
            "seed_scores": scores,
            "top_speed_m_s": [entry.get("top_speed_m_s") for entry in entries],
            "mean_speed_m_s": [entry.get("mean_speed_high_m_s") for entry in entries],
            "peak_wheel_speed_rad_s": [entry.get("peak_wheel_speed_rad_s") for entry in entries],
        }
        if arm.arm == reference_arm:
            rows.append({"arm": arm.arm, "reference": arm.arm, "verdict": "reference"} | summary)
            continue
        rows.append(
            _compare_wheel_cap_arm(arm, reference, cap_rad_s, score_rules, compare_rules) | summary
        )
    return rows
