"""Train one adaptation method on the stack's base task.

Registers ``<base task>[-<Recipe>]-<AdaptMethod>`` (the base env, optionally
reshaped by a recipe from ``adapt.recipes``; the method's actor and algorithm;
the stack runner wrapped by ``adapt.runner``) and hands over to the stack's own
trainer, so logging, deploy.yaml and warm start behave exactly as for a stock
run.

The stack is named only by environment variables (see
script/adapt_matrix.sh), never in this repo:

    PULSAR_STACK_DIR    checkout of the training stack
    PULSAR_TASK_MODULE  module whose import registers the stack's tasks
    PULSAR_BASE_TASK    task id to derive the method variants from

Usage:
    python script/adapt_train.py --method him [--recipe target_s2r --vx_max 3.0] \
        [--vy_max 0.5] [--skip_parts act_delay,rolling] [--add_parts imu_bias] \
        [--vx_curriculum] [--history 25] [stack trainer args...]

    # terrain specialists (privileged), then DAgger into one blind student
    python script/adapt_train.py --method mpc_expert --recipe target --terrains slopes ...
    python script/adapt_train.py --method dagger_mpc --recipe target \
        --experts flat=A.pt,rough=B.pt,slopes=C.pt,obstacles=D.pt ...

Methods that learn from privileged signals outside the critic get their
observation group added here (``adapt.privileged``): the estimator's contact
and clearance targets, RMA's environment parameters. ``--history`` sets the
actor history length (frames at 50 Hz); RMA's adaptation module reads 0.5 s,
i.e. ``--history 25``, which changes the deploy contract of that run.

``--terrains`` keeps only some terrain families (``adapt.recipes.TERRAIN_GROUPS``),
which is how each DAgger expert is specialised. ``--experts family=checkpoint,...``
gives a DAgger student its teachers; each env is labelled by the expert of its
terrain family, and families without an expert fall back to the first one.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HISTORY_ENV = os.environ.get("PULSAR_HISTORY_ENV", "")


def _env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        raise SystemExit(f"[adapt] {name} is not set (source your stack config first)")
    return val


def record_video(task_id: str, ckpt: Path, steps: int, vx: float) -> None:
    """Roll the policy out headless in the play env and save an mp4 next to ``ckpt``.

    The play env has no randomization; the forward command is pinned to ``vx``
    with zero lateral and yaw command. Output: <ckpt dir>/videos/<ckpt stem>/.
    """
    from dataclasses import asdict

    import torch

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.wrappers import VideoRecorder

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env_cfg = load_env_cfg(task_id, play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.commands["twist"].ranges.lin_vel_x = (vx, vx)
    env_cfg.viewer.width, env_cfg.viewer.height = 640, 480
    agent_cfg = load_rl_cfg(task_id)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
    out = ckpt.parent / "videos" / ckpt.stem
    env = VideoRecorder(env, video_folder=out, step_trigger=lambda step: step == 0,
                        video_length=steps, disable_logger=True)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = load_runner_cls(task_id)(env, asdict(agent_cfg), device=device)
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(steps + 1):
            obs, *_ = env.step(policy(obs))
    env.close()
    print(f"[adapt] video -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True)
    ap.add_argument("--recipe", default="stock")
    ap.add_argument("--vx_max", type=float, default=3.0, help="forward-speed ceiling (recipe target)")
    ap.add_argument("--vy_max", type=float, default=1.5, help="lateral command range (recipe target)")
    ap.add_argument("--history", type=int, default=0,
                    help="actor history length in frames (0 = the stack default, 6)")
    ap.add_argument("--skip_parts", default="", help="comma-separated recipe parts to leave out")
    ap.add_argument("--add_parts", default="", help="comma-separated extra parts, e.g. imu_bias,power_cap")
    ap.add_argument("--vx_curriculum", action="store_true",
                    help="grid-adaptive (vx, wz) command curriculum (adapt/curriculum.py)")
    ap.add_argument("--terrains", default="",
                    help="comma-separated terrain families to keep: flat,rough,slopes,obstacles")
    ap.add_argument("--experts", default="", metavar="FAMILY=CKPT,...",
                    help="DAgger teachers: one expert checkpoint per terrain family")
    ap.add_argument("--video", default="", metavar="CKPT",
                    help="record a headless video of this checkpoint instead of training")
    ap.add_argument("--video_steps", type=int, default=500, help="policy steps (50 Hz)")
    ap.add_argument("--video_vx", type=float, default=2.0, help="forward command in the video")
    args, rest = ap.parse_known_args()
    if args.video:
        args.video = str(Path(args.video).expanduser().resolve())
        os.environ.setdefault("MUJOCO_GL", "egl")  # must precede the first mujoco import

    if args.history > 0:
        if not HISTORY_ENV:
            raise SystemExit("[adapt] --history needs PULSAR_HISTORY_ENV (the stack's history variable)")
        os.environ[HISTORY_ENV] = str(args.history)  # read when the stack builds its cfgs

    stack = Path(_env("PULSAR_STACK_DIR")).resolve()
    task_module = _env("PULSAR_TASK_MODULE")
    base_task = _env("PULSAR_BASE_TASK")

    # Paths given relative to the caller's cwd must survive the chdir below.
    for i, arg in enumerate(rest[:-1]):
        if arg == "--warm_start":
            rest[i + 1] = str(Path(rest[i + 1]).expanduser().resolve())
    experts = []
    for item in (x for x in args.experts.split(",") if x):
        family, _, ckpt = item.partition("=")
        experts.append((family.strip(), str(Path(ckpt).expanduser().resolve())))

    # The stack trainer resolves logs/ relative to the cwd; `adapt` must stay
    # importable because rsl_rl resolves our class_name strings by import.
    os.chdir(stack)
    sys.path[:0] = [str(REPO), str(stack)]

    importlib.import_module("mjlab.tasks")
    importlib.import_module(task_module)
    from mjlab.tasks.registry import (
        list_tasks,
        load_env_cfg,
        load_rl_cfg,
        load_runner_cls,
        register_mjlab_task,
    )

    from adapt.methods import DAGGER_TEACHER, apply_method, task_suffix
    from adapt.metrics import add_metrics
    from adapt.privileged import add_groups
    from adapt.recipes import (apply_recipe, recipe_suffix, restrict_terrains, terrain_columns,
                               terrain_names)
    from adapt.runner import make_runner_cls

    if base_task not in list_tasks():
        raise SystemExit(f"[adapt] base task {base_task!r} is not registered by {task_module}")

    families = tuple(t for t in args.terrains.split(",") if t)
    terr = "Terr" + "".join(f.capitalize() for f in families) if families else ""
    parts = [base_task, recipe_suffix(args.recipe, args.vx_curriculum) + terr, task_suffix(args.method)]
    task_id = "-".join(p for p in parts if p)
    skip = tuple(p for p in args.skip_parts.split(",") if p)
    add = tuple(p for p in args.add_parts.split(",") if p)
    env_cfg = apply_recipe(load_env_cfg(base_task), args.recipe, args.vx_max, skip, args.vx_curriculum,
                           add, args.vy_max)
    if families:
        restrict_terrains(env_cfg, families)
    add_metrics(env_cfg)  # logging only; rewards and dynamics unchanged
    add_groups(env_cfg, args.method)  # privileged signals the method learns from
    play_cfg = load_env_cfg(base_task, play=True)
    add_groups(play_cfg, args.method)  # the video's policy reads the same groups

    rl_cfg = apply_method(load_rl_cfg(base_task), args.method)
    if args.method in DAGGER_TEACHER:
        if not experts and not args.video:
            raise SystemExit(f"[adapt] {args.method} needs --experts family=checkpoint,...")
        rl_cfg.algorithm.dagger = {
            "experts": [{"ckpt": c, "method": DAGGER_TEACHER[args.method],
                         "terrains": list(terrain_names([f]))} for f, c in experts],
            "terrain_columns": terrain_columns(env_cfg),
        }
    register_mjlab_task(
        task_id=task_id,
        env_cfg=env_cfg,
        play_env_cfg=play_cfg,
        rl_cfg=rl_cfg,
        runner_cls=make_runner_cls(load_runner_cls(base_task)),
    )
    print(f"[adapt] registered {task_id}")

    if args.video:
        record_video(task_id, Path(args.video), args.video_steps, args.video_vx)
        return

    spec = importlib.util.spec_from_file_location("stack_train", stack / "scripts" / "mjlab" / "train.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer._parity_main(["--task", task_id, *rest])


if __name__ == "__main__":
    main()
