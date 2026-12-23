"""CPU jobs: gpus: 0 gets a CPU partition script with no GPU request."""
from paramfarm import slurm


def part(gpus):
    job = {"job_id": "j1", "gpus": gpus, "attempt": 1}
    return {"job": job, "release_dir": "/r", "job_dir": "/j", "out_dir": "/o"}


CFG = {"partition": "gpu", "cpus_per_gpu": 22, "mem_per_gpu_gb": 0, "job_prefix": "team_", "python": "/py", "R": "/r", "farm": "/f", "torch_home": "/t"}


def test_cpu_script_has_no_gpu_request():
    text = slurm.render([part(0)], pcfg={**CFG, "cpu_partition": "cpu", "cpu_exclude": "n1"}, time_s=600,
                        log_path="/l", use_reservation=False, gpus=0, cpus=8)
    assert "--partition=cpu" in text and "--gres" not in text and "--cpus-per-task=8" in text
    assert "--exclude=n1" in text and "--job-name=team_j1" in text


def test_gpu_script_still_asks_for_gpus():
    text = slurm.render([part(1)], pcfg={**CFG, "cpu_exclude": "n1"}, time_s=600, log_path="/l", gpus=1, cpus=22)
    assert "--partition=gpu" in text and "--gres=gpu:1" in text and "--exclude" not in text
