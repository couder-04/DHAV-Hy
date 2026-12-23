"""A Rudra job reserves one GPU or both. With both, both must be used. Other servers are untouched."""
import json
import os
import subprocess
import textwrap
from pathlib import Path

import pytest

from gpu_runner import jobs as J, plan as P, runner as R, slots as S
from gpu_runner.twogpu import gpus_for

RUDRA = {"name": "rudra", "kind": "slurm", "root": "r", "partition": "gpu", "vram_gib": 80, "speed": 1.0, "margin_gib": 2.0,
         "min_disk_gib": 50, "max_hours": 96, "mem": "0", "cpus_per_gpu": 22}
A100 = {"name": "a100", "kind": "direct", "root": "r", "vram_gib": 40, "speed": 1.0, "margin_gib": 2.0, "min_disk_gib": 50}


def card(**kw):
    return {"goal": "g", "submitter": "t", "code": "c", "command": "echo hi", "est_hours": 1, "gpus": 1, "bots": 64, "est_vram_gib": 4, **kw}


def two(**kw):
    return card(gpus=2, **kw)


def slot(node="rpgpu014", units=2, server="rudra"):
    return S.Slot(server, node, "A100", 80.0, 80.0, units, idle=True)


# ---- the planner ----------------------------------------------------------------------------------------------------

def test_reserving_both_gpus_means_saying_how_they_are_used():
    table = P.rows(two(), {"rudra": [slot()]}, {"rudra": RUDRA}, 4.0)
    assert not table[0].ok and "gpu_mode: parallel or pair" in table[0].why


@pytest.mark.parametrize("mode", ["parallel", "pair"])
def test_with_a_mode_a_node_with_both_gpus_free_is_a_fit(mode):
    table = P.rows(two(gpu_mode=mode), {"rudra": [slot()]}, {"rudra": RUDRA}, 4.0)
    assert table[0].ok and table[0].slot == "rpgpu014"


def test_a_node_with_only_one_free_gpu_cannot_take_a_two_gpu_job():
    table = P.rows(two(gpu_mode="pair"), {"rudra": [slot(units=1)]}, {"rudra": RUDRA}, 4.0)
    assert not table[0].ok


@pytest.mark.parametrize("units", [1, 2])
def test_a_one_gpu_job_needs_no_mode_and_fits_a_node_with_a_free_gpu(units):
    table = P.rows(card(), {"rudra": [slot(units=units)]}, {"rudra": RUDRA}, 4.0)
    assert table[0].ok


def test_a_two_gpu_job_goes_only_to_rudra_never_to_a_server_that_gives_one_gpu():
    servers = {"a100": A100, "rudra": RUDRA}
    table = P.rows(two(gpu_mode="pair", command2="x"), {"a100": [S.Slot("a100", "0", "A100", 40, 30, 1, idle=True)], "rudra": [slot()]}, servers, 4.0)
    assert P.recommend(table).server == "rudra"
    a100 = next(r for r in table if r.server == "a100")
    assert not a100.ok and "one GPU per job" in a100.why


def test_the_gpu_count_is_what_the_card_says_everywhere():
    assert gpus_for(card(), RUDRA) == 1 and gpus_for(two(), RUDRA) == 2 and gpus_for(card(gpus=0), RUDRA) == 0


# ---- the card ---------------------------------------------------------------------------------------------------------

def problems(c):
    return [e for e in J.check_card({**c, "code": None}, ".") if "gpu" in e or "command2" in e]


def test_card_checks_for_the_mode_fields():
    assert problems(card()) == []
    assert any("both GPUs" in e and "gpu_mode" in e for e in problems(two()))                     # two GPUs, no mode
    assert any("only applies when the job reserves both" in e for e in problems(card(gpu_mode="pair", command2="x")))   # a mode on one GPU
    assert any("gpu_mode:" in e for e in problems(two(gpu_mode="both")))
    assert any("command2" in e for e in problems(two(gpu_mode="pair")))
    assert any("command2" in e for e in problems(two(gpu_mode="parallel", command2="x")))
    assert problems(two(gpu_mode="pair", command2="x")) == [] and problems(two(gpu_mode="parallel")) == []


# ---- the job script ---------------------------------------------------------------------------------------------------

def test_a_two_gpu_job_asks_slurm_for_both_gpus_and_the_whole_node():
    text = R.render_sbatch({"id": "xterra_1", "card": two(gpu_mode="pair", command2="y")}, RUDRA, slot())
    assert "--gres=gpu:2" in text and "--exclusive" in text and "--nodelist=rpgpu014" in text and "--mem=0" in text
    assert "--cpus-per-task=22" in text or "--cpus-per-task=44" in text


def test_a_one_gpu_job_asks_for_one_gpu_and_no_exclusive_flag():
    text = R.render_sbatch({"id": "xterra_1", "card": card()}, RUDRA, slot())
    assert "--gres=gpu:1" in text and "--exclusive" not in text and "--nodelist=rpgpu014" in text


def run_script(tmp_path, job_card, smi_lines, **env):
    """Render a Rudra job's run.sh, run it for real in bash with a fake nvidia-smi, and return its folder."""
    home = tmp_path / "home"
    ws = home / "r" / "xterra_9"
    (ws / "code").mkdir(parents=True)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text("#!/bin/sh\ncat <<'EOF'\n" + smi_lines + "\nEOF\n")
    (bin_ / "nvidia-smi").chmod(0o755)
    (ws / "run.sh").write_text(R.render_run({"id": "xterra_9", "card": job_card}, RUDRA))
    result = subprocess.run(["bash", str(ws / "run.sh")], capture_output=True, text=True, timeout=60,
                            env={"HOME": str(home), "PATH": f"{bin_}:{os.environ['PATH']}", "CUDA_VISIBLE_DEVICES": "0,1",
                                 "XTERRA_MERGE_EVERY": "1", "XTERRA_SAMPLE_EVERY": "1", "XTERRA_GPU_EVERY": "1", "XTERRA_GPU_GRACE": "0", "XTERRA_GPU_IDLE_SAMPLES": "2", **env})
    return ws, result


def test_pair_runs_two_pipelines_each_on_its_own_gpu_with_its_own_output(tmp_path):
    c = two(gpu_mode="pair", command="echo A-gpu=$CUDA_VISIBLE_DEVICES-out=$(basename $XTERRA_OUT); sleep 3",
             command2="echo B-gpu=$CUDA_VISIBLE_DEVICES-out=$(basename $XTERRA_OUT); sleep 3")
    ws, r = run_script(tmp_path, c, "0, 90, 1000\n1, 85, 900")
    assert r.returncode == 0, r.stderr
    log = (ws / "train.log").read_text()
    assert "[a] A-gpu=0-out=pipe_a" in log and "[b] B-gpu=1-out=pipe_b" in log
    assert (ws / "out" / "pipe_a").is_dir() and (ws / "out" / "pipe_b").is_dir()
    result = json.loads((ws / "result.json").read_text())
    assert result["exit"] == 0 and set(result["gpu_util"]) == {"0", "1"}


def test_pair_fails_if_either_pipeline_fails(tmp_path):
    c = two(gpu_mode="pair", command="exit 0", command2="exit 3")
    ws, r = run_script(tmp_path, c, "0, 90, 1000\n1, 85, 900")
    assert json.loads((ws / "result.json").read_text())["exit"] == 3


def test_parallel_gives_one_pipeline_both_gpus_and_says_so(tmp_path):
    c = two(gpu_mode="parallel", command="echo n=$XTERRA_NUM_GPUS mode=$XTERRA_GPU_MODE ids=$XTERRA_GPU_IDS vis=$CUDA_VISIBLE_DEVICES; sleep 3")
    ws, r = run_script(tmp_path, c, "0, 90, 1000\n1, 85, 900")
    assert r.returncode == 0, r.stderr
    assert "n=2 mode=parallel ids=0,1 vis=0,1" in (ws / "train.log").read_text()


def test_an_idle_second_gpu_is_flagged_in_the_log(tmp_path):
    c = two(gpu_mode="parallel", command="sleep 6")
    ws, r = run_script(tmp_path, c, "0, 95, 1000\n1, 2, 10")
    assert "GPU 1 has been idle" in (ws / "train.log").read_text() and (ws / "gpu_idle").exists()
    assert "GPU 0 has been idle" not in (ws / "train.log").read_text()


def test_two_busy_gpus_raise_no_flag(tmp_path):
    c = two(gpu_mode="parallel", command="sleep 5")
    ws, r = run_script(tmp_path, c, "0, 95, 1000\n1, 80, 900")
    assert not (ws / "gpu_idle").exists()


def test_a_one_gpu_job_is_not_asked_to_use_a_second_gpu(tmp_path):
    ws, r = run_script(tmp_path, card(command="echo n=$XTERRA_NUM_GPUS; sleep 3"), "0, 90, 1000\n1, 0, 0")
    assert r.returncode == 0, r.stderr
    log = (ws / "train.log").read_text()
    assert "n=1" in log and "has been idle" not in log and not (ws / "gpu_idle").exists() and not (ws / "gpu_usage.csv").exists()


def test_the_node_table_says_when_a_one_gpu_job_leaves_the_other_gpu_idle():
    out = ("ME=teamlogin\n"
           "NodeName=rpgpu014 CPUAlloc=24 CPUTot=48 Gres=gpu:2 GresUsed=gpu:1 AllocMem=1 State=MIXED Partitions=gpu \n"
           "NodeName=rpgpu015 CPUAlloc=32 CPUTot=48 Gres=gpu:2 GresUsed=gpu:2 AllocMem=1 State=MIXED Partitions=gpu \n"
           "@@@\nrpgpu014|teamlogin|801|a_job\nrpgpu015|teamlogin|802|b_job\n")
    rows = {r["node"]: r for r in S.slurm_nodes(out, RUDRA)}
    assert "1 of 2 GPUs reserved" in rows["rpgpu014"]["note"] and "cannot be given to another Slurm job" in rows["rpgpu014"]["note"]
    assert "GPUs reserved" not in rows["rpgpu015"]["note"]
