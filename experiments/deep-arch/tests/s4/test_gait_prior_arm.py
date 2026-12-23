"""Unit tests for wiring arms.gait_prior and gait_reference_path into S4 robot training."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from deep.s4 import robot_train
from deep.s4.fading import FadeSchedule
from deep.s4.observations.layout import ActorObservationLayout
from deep.s4.references.gait_cycle import JOINT_NAMES
from deep.s4.references.joint_reference import GaitReference
from deep.s4.references.priors import GAIT_PRIOR_TERM_NAME, GaitPriorConfig, GaitReferencePrior
from deep.s4.robot_anchor import attach_robot_anchor, load_robot_arms
from deep.s4.robot_config import load_robot_config
from deep.s4.robot_learner import _learner, build_constraint, robot_learner_spec
from deep.s4.state import FIELD_SHAPES, S4StepState
from deep.s4.terms import REWARD_TERM_NAMES


def _sample_gait_ref(speeds: tuple[str, ...] = ("4.0", "6.0")) -> dict:
    bins = 16
    hip_row = [-0.08, 0.0, -1.2, 0.08, 0.0, -1.2, 0.14, 0.0, -1.2, -0.14, 0.0, -1.2]
    cycles = {speed: [list(hip_row) for _ in range(bins)] for speed in speeds}
    rhythm = {speed: {"frequency_hz": 2.9} for speed in speeds}
    return {"joint_order": list(JOINT_NAMES), "g1_mean_cycle_rad": cycles, "g2_rhythm": rhythm}


def _dummy_step_state(env_count: int = 2, vx_cmd: float = 6.0) -> S4StepState:
    kwargs: dict[str, torch.Tensor] = {}
    for name, shape in FIELD_SHAPES.items():
        dtype = (
            torch.bool
            if name
            in (
                "is_command_ramping",
                "wheel_contacts",
                "wheel_is_first_contact",
                "wheel_is_first_air",
                "leg_floor_contacts",
            )
            else (
                torch.int64
                if name in ("self_contact_counts", "speed_band_index")
                else torch.float32
            )
        )
        kwargs[name] = torch.zeros((env_count, *shape), dtype=dtype)
    kwargs["velocity_commands"][:, 0] = vx_cmd
    return S4StepState(**kwargs)


def _sample_config_json(directory: Path, *, ref_file: str | None) -> Path:
    template = Path(robot_train.__file__).with_name("configs") / "b0.example.json"
    values = json.loads(template.read_text())
    values.update(
        seed=0,
        device="cpu",
        updates=10,
        checkpoint_every=5,
        output_dir="out",
        world_pool_size=8,
        mirror=True,
        wheel_terrain_height=False,
    )
    values["robot"].update(
        robot_xml_path="unused.xml",
        default_joint_positions_rad=[0.0] * 16,
        leg_action_bound=4.0,
    )
    values["backend"].update(
        joint_reset_noise_rad=0.0,
        always_delay=False,
        belief_include_commands=True,
        belief_include_physics=False,
    )
    values["environment"]["region_top_m_s"] = 10.0
    values["world"].update(grip_split_share=0.2, grip_split_ratio_range=[0.5, 2.0])
    values["commands"].update(
        top_speed_m_s=10.0,
        band_weights=[1.0 / 6.0] * 6,
        kind_shares={"forward": 1.0, "reverse": 0.0, "standstill": 0.0},
        sideways_share=0.0,
        turn_share=0.0,
        pose_share=0.0,
        pose_margin_fraction=0.0,
        resample_interval_s=[1.0, 2.0],
        ramp_share=0.0,
        ramp_rate_m_s2=1.0,
        is_capped_by_world=True,
    )
    values["stages"].update(limiter_path="unused.pt", spike_values=[0.0] * 12)
    values["rewards"] = dict.fromkeys(values["rewards"], 1.0)
    values["costs"] = dict.fromkeys(values["costs"], 0.1)
    values["actor"].update(initial_action_std=1.0, action_std_floor=0.01, hidden_sizes=[8])
    values["critic"].update(popart_statistics_step=0.01, popart_std_floor=0.001, hidden_sizes=[8])
    constraint = values["constraint"]
    constraint["budgets"] = dict.fromkeys(constraint["budgets"], 1.0)
    constraint["parameters"]["weights"] = dict.fromkeys(constraint["budgets"], 1.0)
    values["ppo"].update(
        env_count=4,
        steps_per_update=2,
        epoch_count=1,
        minibatch_count=1,
        head_discounts={},
        value_loss_weight=0.5,
        value_clip=0.2,
        max_grad_norm=1.0,
        reward_weights=dict.fromkeys(REWARD_TERM_NAMES, 1.0),
    )
    values["ppo"]["entropy"].update(end_fraction=1.0, shape="linear")
    values["ppo"]["spread_caps"].update(
        leg_start_cap=1.0,
        wheel_start_cap=1.0,
        end_cap=0.2,
        end_fraction=1.0,
        shape="linear",
    )
    values["ppo"]["reward_weights"][GAIT_PRIOR_TERM_NAME] = 2.0
    values["arms"] = {
        "anchor": {"distance": "kl", "fade": {"start_weight": 0.05}},
        "gait_prior": {
            "kernel_width_rad": 0.45,
            "minimum_forward_command_m_s": 3.5,
            "lookup_mode": "state_nearest",
            "fade": {"start_weight": 1.0, "fade_start_fraction": 0.3, "fade_end_fraction": 0.7},
        },
    }
    values["gait_reference_path"] = ref_file
    cfg_path = directory / "cfg.json"
    cfg_path.write_text(json.dumps(values))
    return cfg_path


class TestGaitPriorArm(unittest.TestCase):
    def test_load_robot_arms_parses_anchor_and_gait_prior(self) -> None:
        arms = load_robot_arms(
            {
                "anchor": True,
                "gait_prior": {
                    "kernel_width_rad": 0.45,
                    "minimum_forward_command_m_s": 3.5,
                    "lookup_mode": "state_nearest",
                    "fade": {"fade_end_fraction": 0.7},
                },
            }
        )
        self.assertIsNotNone(arms.anchor)
        self.assertIsNotNone(arms.gait_prior)
        assert arms.gait_prior is not None
        self.assertEqual(arms.gait_prior.lookup_mode, "state_nearest")
        self.assertEqual(arms.gait_prior.fade.fade_end_fraction, 0.7)
        with self.assertRaises(ValueError):
            load_robot_arms({"unknown_arm": True})
        with self.assertRaises(ValueError):
            load_robot_arms({"gait_prior": {"bad_field": 1.0}})

    def test_load_robot_config_and_attach_anchor_with_gait_prior(self) -> None:
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            ref_path = root / "ref.json"
            ref_path.write_text(json.dumps(_sample_gait_ref()))
            cfg_path = _sample_config_json(root, ref_file="ref.json")
            config = load_robot_config(cfg_path)
            self.assertEqual(config.reward_term_names[-1], GAIT_PRIOR_TERM_NAME)
            self.assertEqual(config.gait_reference_path, ref_path.resolve())

            spec = robot_learner_spec(config, ActorObservationLayout().size)
            constraint = build_constraint(config.constraint, "cpu")
            learner = _learner(config, spec, constraint)
            anchor = attach_robot_anchor(config.arms, learner, 0, config.updates, None)
            self.assertIsNotNone(anchor)
            self.assertEqual(len(learner.extra_losses), 1)

            # Missing gait_reference_path must fail validation
            bad_path = _sample_config_json(root, ref_file=None)
            with self.assertRaises(ValueError):
                load_robot_config(bad_path)

    def test_gait_prior_evaluates_and_fades_to_zero(self) -> None:
        ref = GaitReference(_sample_gait_ref())
        cfg = GaitPriorConfig(
            kernel_width_rad=0.45,
            minimum_forward_command_m_s=3.5,
            lookup_mode="state_nearest",
            fade=FadeSchedule(
                start_weight=1.0, fade_start_fraction=0.3, fade_end_fraction=0.7, shape="linear"
            ),
        )
        prior = GaitReferencePrior(ref, cfg)
        state_fast = _dummy_step_state(2, vx_cmd=6.0)
        state_slow = _dummy_step_state(2, vx_cmd=2.0)
        prior.weight.set_training_fraction(0.0)
        self.assertTrue((prior(state_fast) > 0.0).all())
        self.assertTrue((prior(state_slow) == 0.0).all())
        prior.weight.set_training_fraction(0.7)
        self.assertTrue((prior(state_fast) == 0.0).all())


if __name__ == "__main__":
    unittest.main()
