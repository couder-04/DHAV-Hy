"""Rudra nodes have two GPUs, and a job chooses how many to reserve: one or both (`gpus: 1` or `gpus: 2` on the card).

Both: the job must use both. The person decides how with `gpu_mode`:
  parallel  one pipeline sees both GPUs (CUDA_VISIBLE_DEVICES=0,1, XTERRA_NUM_GPUS=2) and trains across them
  pair      two pipelines side by side, `command` on the first GPU and `command2` on the second
One: nothing more is needed, and `gpu_mode` is an error because there is nothing to split.

Note on the spare GPU of a one-GPU job: Rudra's Slurm gives every job all of a node's memory (DefMemPerNode is unlimited and each
node declares 1 MB), so Slurm will not start a second job on that node. The spare GPU stays idle unless the bridge itself
puts a second pipeline of ours on it, which is what `pair` does inside one job.
"""
MODES = ("parallel", "pair")


def gpus_for(card, srv=None) -> int:
    return int(card.get("gpus", 1) or 0)


def card_problems(card) -> list[str]:
    errors = []
    gpus, mode = gpus_for(card), card.get("gpu_mode")
    if mode is not None and mode not in MODES:
        errors.append(f"gpu_mode: {' or '.join(MODES)}, not {mode!r}")
    if gpus >= 2 and mode is None:
        errors.append("gpus: 2 reserves both GPUs of a node, and both must be used: set gpu_mode: parallel or pair")
    if gpus < 2 and mode is not None:
        errors.append("gpu_mode only applies when the job reserves both GPUs (gpus: 2); with one GPU there is nothing to split")
    if mode == "pair" and not card.get("command2"):
        errors.append("gpu_mode: pair needs command2, the second pipeline that runs on the second GPU")
    if card.get("command2") and mode != "pair":
        errors.append("command2 only makes sense with gpu_mode: pair")
    return errors
