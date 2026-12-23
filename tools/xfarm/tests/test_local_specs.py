"""Local train/eval spec gate (xfarm/specs.py) with simulated machines: no real GPU needed."""

import json

import pytest

from xfarm import cli, safe_eval, specs
from xfarm.experiment import load, scaffold
from xfarm.runners.base import RunnerError
from xfarm.runners.local import LocalRunner

from .test_eval_isolation import _fake_train, job_env  # noqa: F401 - fixture


def machine(os="Linux", vram=None, cores=8, ram=32.0, disk=100.0, mps=False, torch_cuda=True):
    gpus = [{"name": "NVIDIA Test GPU", "vram_gb": vram, "driver": "550"}] if vram else []
    return {"os": os, "os_release": "x", "machine": "x86_64", "python": "3.12", "cpu_cores": cores,
            "ram_gb": ram, "ram_available_gb": ram, "disk_free_gb": disk, "disk_path": ".",
            "gpus": gpus, "cuda": "12.4" if gpus else None, "cuda_available": bool(gpus) and torch_cuda,
            "torch": "2.5", "mps": mps}


# ---- train: per OS

def test_train_linux_cuda_passes():
    v = specs.verdict(machine(vram=24), "train", num_envs=4096)
    assert v["ok"] and v["num_envs"] == 4096 and not v["reasons"]


def test_train_mac_mps_refused():
    v = specs.verdict(machine("Darwin", mps=True), "train", 4096)
    assert not v["ok"] and "MPS is not supported" in v["reasons"][0] and "kaggle" in v["hint"]


def test_train_windows_refused_even_with_gpu():
    v = specs.verdict(machine("Windows", vram=24), "train", 4096)
    assert not v["ok"] and "Linux" in v["reasons"][0]


def test_train_no_gpu_refused():
    v = specs.verdict(machine(), "train", 4096)
    assert not v["ok"] and any("no CUDA GPU" in r for r in v["reasons"])


def test_train_gpu_but_torch_without_cuda_refused():
    assert not specs.verdict(machine(vram=24, torch_cuda=False), "train", 4096)["ok"]


# ---- train: VRAM tiers

@pytest.mark.parametrize("vram,ok,envs", [(4, False, None), (6, False, None), (8, True, 2048),
                                          (12, True, 3072), (16, True, 4096), (24, True, 4096), (80, True, 4096)])
def test_vram_tiers(vram, ok, envs):
    v = specs.verdict(machine(vram=vram), "train", 4096)
    assert v["ok"] is ok
    if ok:
        assert v["num_envs"] == envs
        assert any("num_envs" in w for w in v["warnings"]) == (envs != 4096)


def test_scale_num_envs_floor_and_step():
    assert specs.scale_num_envs(4096, 9) == 2304  # 4096*9/16 = 2304, a multiple of 256
    assert specs.scale_num_envs(600, 8) == 512    # never below the minimum
    assert specs.scale_num_envs(256, 8) == 256    # nor above what was asked
    assert specs.scale_num_envs(1000, 8) % 256 == 0


def test_train_low_ram_disk():
    assert not specs.verdict(machine(vram=24, ram=4), "train", 4096)["ok"]
    assert not specs.verdict(machine(vram=24, disk=2), "train", 4096)["ok"]
    v = specs.verdict(machine(vram=24, ram=12, disk=10, cores=2), "train", 4096)
    assert v["ok"] and len(v["warnings"]) == 3


# ---- gate + force

def test_gate_refuses_and_force_overrides(capsys):
    with pytest.raises(RuntimeError, match="can't train locally.*--force"):
        specs.gate("train", num_envs=4096, specs=machine("Darwin", mps=True))
    v = specs.gate("train", force=True, num_envs=4096, specs=machine("Darwin", mps=True))
    assert v["forced"] and not v["ok"]
    assert "--force" in capsys.readouterr().out


def test_gate_passes_with_warning(capsys):
    v = specs.gate("train", num_envs=4096, specs=machine(vram=8))
    assert v["ok"] and not v["forced"] and v["num_envs"] == 2048
    assert "num_envs 4096 -> 2048" in capsys.readouterr().out


# ---- eval: any OS

@pytest.mark.parametrize("os", ["Linux", "Darwin", "Windows"])
def test_eval_passes_on_every_os(os):
    v = specs.verdict(machine(os, mps=os == "Darwin"), "eval")
    assert v["ok"] and v["workers"] == 7 and not v["warnings"]


def test_eval_low_resources():
    assert not specs.verdict(machine(ram=1.5), "eval")["ok"]
    assert not specs.verdict(machine(disk=0.5), "eval")["ok"]
    v = specs.verdict(machine(ram=4, disk=3, cores=2), "eval")
    assert v["ok"] and any("--no-video" in w for w in v["warnings"]) and any("worker" in w for w in v["warnings"])


@pytest.mark.parametrize("cores,ram,workers", [(1, 32, 1), (2, 32, 1), (8, 32, 7), (16, 4, 2), (32, 2.5, 1)])
def test_eval_workers(cores, ram, workers):
    assert specs.eval_workers(machine(cores=cores, ram=ram)) == workers


# ---- local train job / runner / execute

def test_local_train_job_scales_and_records(repo):
    scaffold(repo, "demo")
    n = load(repo, "demo")[0]["task"]["num_envs"]
    job = cli.local_train_job(repo, "demo", specs=machine(vram=8), budget_h=2)
    assert job["target"] == "local" and job["budget_h"] == 2.0
    assert job["num_envs"] == specs.scale_num_envs(n, 8) < n
    assert job["local_specs"]["ok"] and job["local_specs"]["vram_gb"] == 8
    with pytest.raises(RuntimeError):
        cli.local_train_job(repo, "demo", specs=machine("Windows"))


def test_local_runner_spec_gate(repo):
    scaffold(repo, "demo")
    _exp, files = load(repo, "demo")
    job = {"id": "j1", "experiment": "demo", "target": "local", "profile": "default", "files": files}
    r = LocalRunner(repo)
    with pytest.raises(RunnerError, match="can't train locally"):  # the worker marks the job failed
        r.spec_gate(job, specs=machine("Darwin", mps=True))
    forced = r.spec_gate({**job, "force_specs": True}, specs=machine("Darwin", mps=True))
    assert forced["local_specs"]["forced"]
    ok = r.spec_gate(job, specs=machine(vram=24))
    assert ok["local_specs"]["ok"] and "num_envs" not in ok


def test_execute_applies_num_envs_and_records_specs(job_env, tmp_path, monkeypatch):  # noqa: F811
    import xfarm.train
    from xfarm.runjob import execute
    cfg, job = job_env
    seen = {}

    def train(cfg, exp, *a, **k):
        seen["num_envs"] = exp["task"]["num_envs"]
        return _fake_train(cfg, exp, *a, **k)
    monkeypatch.setattr(xfarm.train, "train", train)
    monkeypatch.setattr(safe_eval, "run_isolated", lambda *a, **k: {"eval_status": "failed", "results": None,
                                                                     "attempts": [], "error": "x"})
    ls = {"ok": True, "forced": False, "reasons": [], "warnings": ["num_envs 4096 -> 2048"], "vram_gb": 8.0,
          "num_envs": 2048, "gpus": [], "os": "Linux"}
    execute(cfg, {**job, "num_envs": 2048, "local_specs": ls}, tmp_path / "out")
    jr = json.loads((tmp_path / "out" / "job_result.json").read_text(encoding="utf-8"))
    assert seen["num_envs"] == 2048
    assert jr["local_specs"]["vram_gb"] == 8.0 and "num_envs 4096 -> 2048" in jr["warnings"]


# ---- CLI

def test_cli_flags():
    p = cli.build_parser()
    a = p.parse_args(["train", "demo", "--local", "--force", "--budget-h", "2"])
    assert a.local and a.force and a.budget_h == 2.0
    a = p.parse_args(["eval", "runs/x/y", "--local", "--force", "--time-limit-min", "30"])
    assert a.local and a.force and a.time_limit_min == 30
    assert p.parse_args(["submit", "demo", "--target", "local", "--force"]).force
    assert p.parse_args(["specs", "--json"]).json


def test_specs_report(capsys):
    specs.report(machine(vram=12), num_envs=4096)
    out = capsys.readouterr().out
    assert "[ok  ] local train" in out and "[ok  ] local eval" in out and "NVIDIA Test GPU" in out
    specs.report(machine("Darwin", mps=True), as_json=True)
    d = json.loads(capsys.readouterr().out)
    train, ev = d["verdicts"]
    assert train["ok"] is False and ev["ok"] is True and d["specs"]["mps"] is True


def test_doctor_rows_never_fail():
    rows = specs.doctor_rows(machine("Windows"))
    assert rows and all(ok is not False for _n, ok, _d in rows)
