"""What a person must hand over before training: train_card.yaml in the experiment folder.

Any trainer can be used. With ``entry`` set, xfarm runs that script instead of its own PPO loop,
so a new method does not have to fit xfarm's structure. Both paths get the same docs, plots and
saturation checks, as long as the script writes metrics.jsonl (see templates/train_card.yaml).
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

CARD = "train_card.yaml"
SIMULATORS = ("mjlab", "mujoco", "isaac")
BUILT_IN = ("mjlab",)       # simulators xfarm can train on without an entry script
SMOKE_MAX_BOTS = 64
REQUIRED_TEXT = ("policy_name", "summary", "architecture", "rewards", "losses", "hyperparameters")


def load_card(exp_dir) -> dict:
    p = Path(exp_dir) / CARD
    if not p.is_file():
        return {}
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _text(card_value, exp_dir) -> str:
    """A card field holds the text itself, or the name of a file in the experiment folder."""
    if isinstance(card_value, (dict, list)):
        return yaml.safe_dump(card_value, sort_keys=False)
    value = str(card_value or "").strip()
    if value and "\n" not in value and len(value) < 200:
        p = Path(exp_dir) / value
        if p.is_file():
            return p.read_text(encoding="utf-8")
    return value


def _generator(env_cfg):
    terrain = getattr(getattr(env_cfg, "scene", None), "terrain", None)
    return getattr(terrain, "terrain_generator", None)


# Farm courses as training terrains: (terrain the task already has, or the bump height to build).
COURSE_TERRAINS = {"course_flat": "flat", "course_marble": "flat", "course_grass": 0.015, "course_bumps_5cm": 0.05, "course_bumps_10cm": 0.10}


def _add_course_terrains(gen, dist: dict) -> list[str]:
    """Let a person name farm_speed's courses in bot_distribution. A training tile is only metres long, so it
    carries a course's ground, not its 100 m length. Returns notes on anything that can't carry over."""
    warn = []
    for name, target in COURSE_TERRAINS.items():
        if name not in dist:
            continue
        if isinstance(target, str):
            if target not in gen.sub_terrains:
                continue
            gen.sub_terrains[name] = copy.deepcopy(gen.sub_terrains[target])
        else:
            import mjlab.terrains as t
            gen.sub_terrains[name] = t.HfRandomUniformTerrainCfg(proportion=1.0, noise_range=(0.005, target), noise_step=0.005,
                                                                 downsampled_scale=0.2, horizontal_scale=0.2)
        if name == "course_marble":
            warn.append("bot_distribution: course_marble trains on flat ground, because low friction comes from the task's randomisation")
    return warn


def apply_bot_distribution(env_cfg, exp: dict) -> list[str]:
    """How many bots train on which terrain. Nothing given: the task's own split stays.
    Values are shares (adding up to 1) or bot counts; a terrain left out gets no bots."""
    dist = exp.get("bot_distribution")
    if not dist:
        return []
    gen = _generator(env_cfg)
    if gen is None or not getattr(gen, "sub_terrains", None):
        raise ValueError("bot_distribution: this task has no terrains to share bots between")
    warn = _add_course_terrains(gen, dist)
    unknown = sorted(set(dist) - set(gen.sub_terrains))
    if unknown:
        raise ValueError(f"bot_distribution: unknown terrain {unknown}; this task has {sorted(gen.sub_terrains)}")
    total = sum(float(v) for v in dist.values())
    gen.sub_terrains = {k: v for k, v in gen.sub_terrains.items() if float(dist.get(k) or 0) > 0}
    for name, sub in gen.sub_terrains.items():
        sub.proportion = float(dist[name]) / total
    n = env_cfg.scene.num_envs
    split = ", ".join(f"{k} {round(v.proportion * n)}" for k, v in gen.sub_terrains.items())
    print(f"[xfarm] bots per terrain: {split}", flush=True)
    if not getattr(gen, "curriculum", False):
        warn.append("bot_distribution: this task has no terrain curriculum, so shares weight the patches, not exact bot counts")
    return warn


def terrain_table(env_cfg, exp: dict | None = None) -> list[tuple[str, int]]:
    """The terrains a task offers and how many bots each gets now."""
    gen = _generator(env_cfg)
    subs = getattr(gen, "sub_terrains", None) or {}
    total = sum(s.proportion for s in subs.values()) or 1.0
    n = int(env_cfg.scene.num_envs)
    return [(k, round(s.proportion / total * n)) for k, s in subs.items()]


def validate_card(exp_dir) -> list[str]:
    """Every missing item, so a person can fix them in one go."""
    if not (Path(exp_dir) / CARD).is_file():
        return [f"{CARD} is missing. Copy xfarm/templates/{CARD} into the experiment folder and fill it in."]
    card, errors = load_card(exp_dir), []
    for field in REQUIRED_TEXT:
        if not _text(card.get(field), exp_dir):
            errors.append(f"{field}: required")
    papers = card.get("papers")
    if papers in (None, "", []):
        errors.append("papers: give the links, or write `papers: none`")
    elif papers != "none":
        for link in papers if isinstance(papers, list) else [papers]:
            if not str(link).startswith(("http://", "https://")):
                errors.append(f"papers: not a link: {link}")
    sim = card.get("simulator")
    if sim not in SIMULATORS:
        errors.append(f"simulator: one of {', '.join(SIMULATORS)}")
    entry = card.get("entry")
    if entry and not (Path(exp_dir) / str(entry)).is_file():
        errors.append(f"entry: no such file in the experiment folder: {entry}")
    if sim in SIMULATORS and sim not in BUILT_IN and not entry:
        errors.append(f"entry: {sim} has no built-in trainer, so give your own training script")
    bots = card.get("bots")
    if bots != "auto" and (not isinstance(bots, int) or bots <= 0):
        errors.append("bots: auto, or a positive number")
    its = card.get("iterations")
    if its is not None and (not isinstance(its, int) or its <= 0):
        errors.append("iterations: a positive number")
    dist = card.get("bot_distribution")
    if dist:
        try:
            if not isinstance(dist, dict) or any(float(v) < 0 for v in dist.values()):
                raise ValueError
            total = sum(float(v) for v in dist.values())
        except (TypeError, ValueError):
            errors.append("bot_distribution: a number for each terrain")
        else:
            if abs(total - 1) > 1e-6 and total != bots:
                want = "use shares adding up to 1, since bots is auto" if bots == "auto" else f"must add up to 1 (shares) or to bots = {bots} (counts)"
                errors.append(f"bot_distribution: {want}, got {total:g}")
    return errors


def apply_card(exp: dict, card: dict) -> dict:
    """Carry the card's choices into the experiment settings."""
    current = (exp.get("task") or {}).get("num_envs") or 0
    bots = card.get("bots")
    if bots == "auto":      # the GPU runner chose it from free memory; without it, the config's value stays
        bots = os.environ.get("XTERRA_BOTS") or None
    if bots and current >= SMOKE_MAX_BOTS:     # a smoke run keeps its small count
        exp.setdefault("task", {})["num_envs"] = int(bots)
    if card.get("iterations") and current >= SMOKE_MAX_BOTS:
        exp.setdefault("algo", {})["max_iterations"] = int(card["iterations"])
    if card.get("bot_distribution"):
        exp["bot_distribution"] = dict(card["bot_distribution"])
    every = (card.get("checkpoints") or {}).get("every_iterations")
    if every:
        exp.setdefault("overrides", {}).setdefault("agent", {})["save_interval"] = int(every)
    return exp


def saturation_settings(card: dict) -> dict:
    ck = card.get("checkpoints") or {}
    s = {"save": bool(ck.get("on_saturation", True))}
    s.update(card.get("saturation") or {})
    return s


def write_docs(exp_dir, out_dir) -> Path:
    """One readable record of the run's method, stored with the run."""
    exp_dir, docs = Path(exp_dir), Path(out_dir) / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    card = load_card(exp_dir)
    (docs / CARD).write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")
    (docs / "LOSSES_AND_REWARDS.md").write_text(
        f"# {card.get('policy_name', '')}: losses and rewards\n\n## Rewards\n\n{_text(card.get('rewards'), exp_dir)}\n\n"
        f"## Losses\n\n{_text(card.get('losses'), exp_dir)}\n", encoding="utf-8")
    papers = card.get("papers")
    links = "\n".join(f"- {p}" for p in (papers if isinstance(papers, list) else [papers]))
    (docs / "ARCHITECTURE.md").write_text(
        f"# {card.get('policy_name', '')}: architecture\n\n{card.get('summary', '')}\n\n{_text(card.get('architecture'), exp_dir)}\n\n"
        f"## Hyperparameters\n\n{_text(card.get('hyperparameters'), exp_dir)}\n\n## Papers\n\n{links}\n", encoding="utf-8")
    return docs


def finish_run(out_dir) -> dict:
    """Graphs and the saturation report from whatever metrics.jsonl the run wrote."""
    from .saturation import analyse
    out_dir = Path(out_dir)
    found = sorted(out_dir.rglob("metrics.jsonl"))
    if not found:
        return {"plots": [], "flags": [], "note": "no metrics.jsonl, so no graphs"}
    report = analyse(found[0])
    (out_dir / "saturation_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    plots = []
    try:
        from .trainplots import make_plots
        plots = [p.name for p in make_plots(found[0], out_dir / "plots", report["flags"])]
    except ImportError as e:
        report["note"] = f"no graphs: {e}"
    for f in report["flags"]:
        print(f"[xfarm][saturation] {f['metric']} flat at iteration {f['iteration']}", flush=True)
    return {"plots": plots, **report}


def run_entry(exp_dir, out_dir, card: dict) -> int:
    """Run the person's own training script, with its log going to the terminal as it runs."""
    exp_dir, out_dir = Path(exp_dir).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, XFARM_OUT=str(out_dir), XFARM_CARD=str(exp_dir / CARD), XFARM_BOTS=os.environ.get("XTERRA_BOTS", "") if card.get("bots") == "auto" else str(card.get("bots") or ""),
               XFARM_SIMULATOR=str(card.get("simulator") or ""),
               XFARM_BOT_DISTRIBUTION=json.dumps(card.get("bot_distribution") or {}))
    return subprocess.call([sys.executable, str(exp_dir / card["entry"])], cwd=exp_dir, env=env)
