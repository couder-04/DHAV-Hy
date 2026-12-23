"""Win rule across arms (s4-plan-rule): gate first, then the D77 score by more than 2 SE.

Two standard-error definitions are computed and labelled:

- ``across_seeds``: Welch SE of the difference of arm means over the
  per-seed D77 scores (sample variance, ddof 1);
- ``bootstrap_episodes``: SD of the score difference when every arm's
  high-command episodes (pooled over its seeds) are resampled with
  replacement within each command.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from deep.s4.battery.config import CompareRules, ScoreRules
from deep.s4.battery.score import speed_by_command, speed_score, speed_terms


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
    first: ArmResults, second: ArmResults, score_rules: ScoreRules, compare_rules: CompareRules
) -> float:
    """Return the bootstrap SD of score(first) - score(second) over resampled episodes."""
    rng = np.random.default_rng(compare_rules.bootstrap_seed)
    first_groups, second_groups = first.pooled_groups(), second.pooled_groups()
    differences = [
        _resampled_score(first_groups, rng, score_rules)
        - _resampled_score(second_groups, rng, score_rules)
        for _ in range(compare_rules.bootstrap_count)
    ]
    return float(np.std(differences, ddof=1))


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
    return row | {
        "score": float(np.mean(challenger_scores)),
        "reference_score": float(np.mean(best_scores)),
        "difference": difference,
        "se_across_seeds": seeds_se,
        "se_bootstrap_episodes": bootstrap_se,
        "verdict_across_seeds": _verdict(difference, seeds_se, multiple),
        "verdict_bootstrap_episodes": _verdict(difference, bootstrap_se, multiple),
        "verdict": "speed compared (see both SE verdicts; ties go to the simpler arm)",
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
