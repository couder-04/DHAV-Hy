"""PARAM queue: cards, SLURM parsing, the dispatcher end to end on a fake cluster, and the bridge against a local
git remote. No PARAM, no GPU, no network."""
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import io
from pathlib import Path

import pytest
import yaml

from paramfarm.kit import score
from paramfarm import cards as C
from paramfarm import collect, config, master, pilot, slurm
from paramfarm.dispatcher import Dispatcher
from paramfarm.util import dir_content_hash, redactor, tar_content_hash

ROOT = Path(__file__).resolve().parent.parent
FT_SETS = ["thermal_pack", "v3_index", "v3_frames", "v3_maps", "eval_images"]

NODE_LINE = ("NodeName=rpgpu015 Arch=x86_64 CoresPerSocket=24 CPUAlloc=0 CPUTot=48 CPULoad=0.10 AvailableFeatures=(null) "
             "Gres=gpu:2(S:0-1) NodeAddr=rpgpu015 RealMemory=1 AllocMem=0 FreeMem=170000 State=IDLE+RESERVED "
             "Partitions=gpu CfgTRES=cpu=48,mem=1M,billing=216,gres/gpu=2 AllocTRES=")


def card(**over):
    c = dict(id="FT-T", family="test", target="coarse_retrieval", goal="g", hypothesis="h", gain_pts=0.02,
             gain_source="test", pass_rule=dict(metric="R@1", threshold=0.02, seeds=2, eval_set="test"),
             config={}, seeds=[0, 1], est_gpu_h=1.0, code_release="fake", datasets=FT_SETS, priority=1,
             submitter="worker-01", status="proposed")
    c.update(over)
    return c


# ---------- cards ----------
def test_sweep_and_arms_names():
    c = card(sweep={"lr": [1e-4, 3e-4], "train.r": [8]})
    cfgs = C.arm_configs(c)
    assert list(cfgs) == ["lr00001_r8", "lr00003_r8"] or all("r8" in k for k in cfgs)
    assert cfgs[next(iter(cfgs))]["train"] == {"r": 8}
    c2 = card(arms={"a": {"x": 1}, "b": {"x": 2}}, sweep={"y": [1, 2]})
    assert len(C.arm_configs(c2)) == 4 and all(k.startswith(("a_", "b_")) for k in C.arm_configs(c2))


def test_sweep_names_ignore_key_order():
    a = card(sweep={"steps": [100, 300], "lr": [1e-5]})
    b = card(sweep={"lr": [1e-5], "steps": [100, 300]})   # how a card comes back from the state file (sorted keys)
    assert list(C.arm_configs(a)) == list(C.arm_configs(b)) == ["lr1em05_steps100", "lr1em05_steps300"]


def test_fingerprint():
    c = card()
    assert C.fingerprint(c, {"lr": 1}) == C.fingerprint(dict(c, seeds=[5]), {"lr": 1})      # seed is not part of it
    assert C.fingerprint(c, {}) != C.fingerprint(dict(c, code_release="other"), {})



def test_stages_and_expand():
    c = card(arms={"a": {}, "b": {"lr": 1}}, seeds=[0, 1, 2], pass_rule=dict(metric="R@1", threshold=0.0, seeds=3, eval_set="test"))
    assert C.next_stage(c, "smoke") == "screen" and C.next_stage(c, "screen") == "confirm" and C.next_stage(c, "confirm") is None
    smoke = C.expand(c, "smoke")
    assert len(smoke) == 1 and smoke[0]["config"]["max_steps"] == C.SMOKE_STEPS and smoke[0]["job_id"].startswith("p-ft-t-smoke")
    assert len(C.expand(c, "screen")) == 2
    conf = C.expand(c, "confirm", ["b"])
    assert [j["seed"] for j in conf] == [1, 2] and all(j["arm"] == "b" for j in conf)
    assert C.first_stage(card(skip_smoke=True)) == "screen"
    assert C.next_stage(card(stop_after="screen"), "screen") is None


def test_check_card(tmp_path):
    app = make_app(tmp_path)
    assert C.check_card(card(), app) == []
    assert C.check_card(card(parent_id="kaggle:FT-1"), app) == []
    assert any("parent" in e for e in C.check_card(card(parent_id="NOPE"), app))
    bad = C.check_card(card(datasets=["nope"], est_gpu_h=99, gpus=3), app)
    assert any("nope" in e for e in bad) or any("est_gpu_h" in e for e in bad)
    assert "missing field: goal" in C.check_card({k: v for k, v in card().items() if k != "goal"}, app)
    reg = [{"config_hash": C.fingerprint(card(), {}), "card_id": "OTHER"}]
    assert any("already tried" in e for e in C.check_card(card(), app, registry=reg))
    assert C.check_card(card(), app, registry=[{**reg[0], "card_id": "FT-T"}]) == []


def test_template_card_is_valid_once_filled():
    text = (ROOT / "templates" / "card.yaml").read_text().replace("CARD_ID", "X1")
    c = yaml.safe_load(text)
    c.update(family="f", goal="g", hypothesis="h", gain_source="s", submitter="worker-01")
    errors = C.check_card(c, ROOT, registry=[])
    assert errors == [] or all("code release" in e for e in errors)  # r5-ft is registered once committed


# ---------- slurm ----------
def test_parse_param_node():
    n = slurm.parse_node(NODE_LINE)
    assert n["gpus"] == 2 and n["gpus_free"] == 2 and n["cpus_free"] == 48 and n["healthy"]
    busy = slurm.parse_node(NODE_LINE.replace("AllocTRES=", "AllocTRES=cpu=22,gres/gpu=1").replace("CPUAlloc=0", "CPUAlloc=22"))
    assert busy["gpus_free"] == 1 and busy["cpus_free"] == 26
    assert not slurm.parse_node(NODE_LINE.replace("IDLE+RESERVED", "DOWN+DRAIN"))["healthy"]


def test_sacct_and_squeue_parse():
    run = lambda a: (0, "794446|CANCELLED by 10001|0:0|rpgpu014|1118|2026-10-30T12:39:27|2026-10-30T12:58:05\n", "")
    assert slurm.sacct(["794446"], run)["794446"]["state"] == "CANCELLED"
    run = lambda a: (0, "123|RUNNING|rpgpu015|None|1-02:03:04\n", "")
    assert slurm.squeue(["123"], run)["123"]["elapsed_s"] == 86400 + 2 * 3600 + 3 * 60 + 4
    assert slurm.expand_nodelist("rpgpu[014-015],rpgpu020") == ["rpgpu014", "rpgpu015", "rpgpu020"]
    assert slurm.fmt_time(3600 * 25 + 61) == "1-01:01:01"


def test_render_script():
    pcfg = dict(config.PARAM_DEFAULTS, farm="/F", R="/R", python="/R/env/bin/python", reservation="resv")
    parts = [{"job": {"job_id": f"p-x-screen-{a}-s0", "gpus": 1}, "release_dir": "/F/releases/r",
              "job_dir": f"/F/jobs/{a}", "out_dir": f"/F/results/{a}"} for a in ("a", "b")]
    s = slurm.render(parts, pcfg=pcfg, time_s=4000, log_path="/F/logs/slurm/%j.out", node="rpgpu015")
    assert "#SBATCH --mem=0" in s and "--reservation=resv" in s and "--nodelist=rpgpu015" in s and "--gres=gpu:2" in s
    assert "--cpus-per-task=44" in s and "#SBATCH --output=/F/logs/slurm/%j.out" in s
    assert "https_proxy=http://127.0.0.1:9" in s and "HF_HUB_OFFLINE=1" in s and "TORCH_HOME=/F/torch_home" in s
    assert "CUDA_VISIBLE_DEVICES=${GPUS[0]}" in s and "CUDA_VISIBLE_DEVICES=${GPUS[1]}" in s
    assert "run.py --config /F/jobs/b/job.json --out /F/results/b" in s and "echo $p1 > /F/results/b/pid" in s
    assert s.count("== exit") == 2


# ---------- util ----------
def test_content_hash_matches_tar(tmp_path):
    d = tmp_path / "rel"
    (d / "sub").mkdir(parents=True)
    (d / "run.py").write_text("print(1)\n")
    (d / "sub" / "x.py").write_text("y = 2\n")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        t.add(d, arcname=".")
    assert tar_content_hash(buf.getvalue()) == dir_content_hash(d)


def test_redactor():
    r = redactor([("/scratch/alice.xyz", "$SCRATCH"), ("alice.xyz", "<user>")])
    assert r("/scratch/alice.xyz/f and alice.xyz") == "$SCRATCH/f and <user>"


# ---------- the dispatcher on a fake cluster ----------
FAKE_RUN = r'''
import json, math, os, sys, time
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
job = json.load(open(a["--config"])); out = a["--out"]; os.makedirs(out, exist_ok=True)
if job["target"] in ("sat2drone", "benchmark"):          # these runs measure themselves
    if job["target"] == "benchmark":                     # a normal run: report what it was handed
        dl = job.get("download_paths") or {}
        metrics = {"acc": job["config"].get("acc", 0.5),
                   "downloads_ok": float(all(os.path.exists(p) for p in dl.values()) and len(dl)),
                   "first_bytes": float(len(open(dl["w.bin"], "rb").read())) if "w.bin" in dl else 0.0}
    else:
        metrics = {"realfake_cnn": job["config"].get("cnn", 0.95), "realfake_features": 0.97,
                   "ipd_gap": job["config"].get("ipd_gap", -0.05)}
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"))
    r = {k: job[k] for k in ("job_id", "card_id", "target", "stage", "seed", "config_hash", "code_release", "datasets")}
    r.update(status="ok", gpu_name="NVIDIA A100 80GB PCIe", gpu_hours=0.01, wall_s=1.0, peak_vram_gib=2.0)
    json.dump(r, open(os.path.join(out, "result.json"), "w"))
    sys.exit(0)
if job["target"] == "fine_matching":                     # matcher benchmark on the development frames: measures itself
    json.dump({"dev_acc": job["config"].get("acc", 0.6), "dev_acc_lo": 0.5, "dev_acc_hi": 0.7, "wrong": 1, "s_per_frame": 0.4},
              open(os.path.join(out, "metrics.json"), "w"))
    r = {k: job[k] for k in ("job_id", "card_id", "target", "stage", "seed", "config_hash", "code_release", "datasets")}
    r.update(status="ok", gpu_name="NVIDIA A100 80GB PCIe", gpu_hours=0.01, wall_s=1.0, peak_vram_gib=2.0)
    json.dump(r, open(os.path.join(out, "result.json"), "w"))
    sys.exit(0)
kit = json.load(open(os.environ["FAKE_KIT"]))           # test only: real runs never see the true positions
tiles = json.load(open(os.path.join(job["dataset_paths"]["thermal_pack"], "data", "tiles_ir_256", "tiles.json")))
def m(a, b):
    c = math.cos(math.radians(a[0])); return math.hypot((a[0]-b[0])*111320, (a[1]-b[1])*111320*c)
mode = job["config"].get("mode", "prior")
if mode == "crash":
    raise KeyError("unknown recipe setting 'lrr'")
work = job["machine"]["work_dir"]; os.makedirs(work, exist_ok=True)
with open(os.path.join(work, "train_log.jsonl"), "w") as f:
    for s in range(3): f.write(json.dumps({"step": s, "loss": 1.0 / (s + 1), "batch_top1": 0.1 * s}) + "\n")
topk = {}
for q, v in job["eval_queries"].items():
    target = kit["queries"][q]["gt"] if mode == "oracle" else v["prior"]
    cand = [t for t, tv in tiles.items() if tv["region"] == v["region"]]
    cand.sort(key=lambda t: m((tiles[t]["lat_min"], tiles[t]["lon_min"]), target))
    topk[q] = cand[:20]
json.dump(topk, open(os.path.join(out, "topk.json"), "w"))
if job.get("dev_kit"):                                   # the development frames: answer from the prior or (test only) the truth
    import csv
    dk = job["dev_kit"]
    truth = {"dev_" + r["filename"].rsplit(".", 1)[0]: (float(r["lat_gtruth"]), float(r["lon_gtruth"]))
             for r in csv.DictReader(open(os.environ["FAKE_DEV_CSV"]))}
    dmode = job["config"].get("dev_mode", mode)
    dtop = {}
    for q, v in dk["queries"].items():
        target = truth[q] if dmode == "oracle" else v["prior"]
        dtop[q] = sorted(dk["tiles"], key=lambda t: m(dk["tiles"][t][:2], target))[:20]
    json.dump(dtop, open(os.path.join(out, "dev_topk.json"), "w"))
r = {k: job[k] for k in ("job_id", "card_id", "target", "stage", "seed", "config_hash", "code_release", "datasets")}
r.update(status="ok", gpu_name="NVIDIA A100 80GB PCIe", s_per_query=0.01, gpu_hours=0.01, train_gpu_h=0.005,
         eval_gpu_h=0.005, wall_s=1.0, peak_vram_gib=1.0, tile_embed_s=0.1, kernel_slug=job["kernel_slug"],
         kernel_version=job["kernel_version"], outputs=[], val={"boson_real": {"R1": 0.5, "R5": 0.7, "n": 10}})
json.dump(r, open(os.path.join(out, "result.json"), "w"))
print("fake run done", os.environ.get("PARAMFARM_JOB"))
'''


class FakeSlurm:
    """sbatch runs the batch script at once with bash; accounting then reports it ended."""

    def __init__(self, env):
        self.env, self.acct, self.n, self.timeout_once, self.calls, self.allocs = env, {}, 1000, set(), [], {}
        self.pilots, self.home, self.node_busy = {}, None, set()

    def __call__(self, args):
        self.calls.append(args)
        cmd = args[0]
        if cmd == "sbatch" and "--job-name=hif_pf_pilot" in Path(args[-1]).read_text():
            self.n += 1
            self.pilots[str(self.n)] = Path(args[-1]).read_text()   # stays RUNNING until the dispatcher writes STOP
            return 0, f"{self.n}\n", ""
        if cmd == "sbatch":
            self.n += 1
            sid = str(self.n)
            script = Path(args[-1]).read_text()
            alloc_log = Path(re.search(r"#SBATCH --output=(\S+)", script).group(1).replace("%j", sid))
            alloc_log.parent.mkdir(parents=True, exist_ok=True)
            jids = re.findall(r"PARAMFARM_JOB=(\S+)", script)
            self.allocs[sid] = jids
            if self.timeout_once & set(jids):
                self.timeout_once -= set(jids)
                alloc_log.write_text("slurmstepd: *** JOB CANCELLED AT 2026 DUE TO TIME LIMIT ***\n")
                self.acct[sid] = "TIMEOUT"
                return 0, f"{sid}\n", ""
            p = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                               env={**os.environ, **self.env, "SLURM_JOB_ID": sid, "CUDA_VISIBLE_DEVICES": "0,1"})
            alloc_log.write_text(p.stdout + p.stderr)
            self.acct[sid] = "COMPLETED" if p.returncode == 0 else "FAILED"
            return 0, f"{sid}\n", ""
        if cmd == "squeue":
            ids = args[args.index("-j") + 1].split(",")
            live = [i for i in ids if i in self.pilots and not (self.home / "pilots" / i / "STOP").exists()]
            return 0, "".join(f"{i}|RUNNING|rpgpu015|None|0:05:00\n" for i in live), ""
        if cmd == "sacct":
            ids = args[args.index("-j") + 1].split(",")
            acct = {**self.acct, **{i: "COMPLETED" for i in self.pilots if (self.home / "pilots" / i / "STOP").exists()}}
            return 0, "".join(f"{i}|{acct[i]}|0:0|rpgpu015|5|2026-10-30T10:00:00|2026-10-30T10:00:05\n"
                              for i in ids if i in acct), ""
        if cmd == "scontrol" and args[1] == "show" and args[2] == "node":
            busy = NODE_LINE.replace("AllocTRES=", "AllocTRES=cpu=48,gres/gpu=2").replace("CPUAlloc=0", "CPUAlloc=48")
            return 0, "".join((busy if n in self.node_busy else NODE_LINE).replace("rpgpu015", n) + "\n"
                              for n in args[-1].split(",")), ""
        if cmd == "scontrol" and args[2] == "reservation":
            return 0, "ReservationName=testresv StartTime=2026-10-29T12:14:20 EndTime=2099-11-15T18:00:00 Nodes=rpgpu[014-015]\n", ""
        if cmd == "scancel":
            return 0, "", ""
        if cmd == "srun" and "nvidia-smi" in args and getattr(self, "gpu_mem", None) is not None:
            return 0, "".join(f"{i}, {u}, 81920\n" for i, u in enumerate(self.gpu_mem)), ""
        return 1, "", "not faked"


def make_app(tmp_path, release="fake"):
    app = tmp_path / "app"
    (app / "queue").mkdir(parents=True, exist_ok=True)
    for d in ("eval",):
        if not (app / d).exists():
            (app / d).symlink_to(ROOT / d)
    farm = tmp_path / "farm"
    sets = {n: {"path": f"$FARM/data/{n}", "about": n} for n in FT_SETS}
    (app / "datasets.yaml").write_text(yaml.safe_dump(sets))
    (app / "releases.yaml").write_text(yaml.safe_dump({release: {"entrypoint": "run.py", "content_hash": "x", "scores_dev": True},
                                                        "old": {"entrypoint": "run.py", "content_hash": "y"}}))
    (app / "baseline.yaml").write_text("coarse_retrieval: {}\n")
    kit = score.load_kit(ROOT)
    tp = farm / "data" / "thermal_pack" / "data" / "tiles_ir_256"
    tp.mkdir(parents=True, exist_ok=True)
    (tp / "tiles.json").write_text(json.dumps({t: dict(lat_min=v[0], lat_max=v[0], lon_min=v[1], lon_max=v[1],
                                                       region=kit["regions"][v[2]]) for t, v in kit["tiles"].items()}))
    for n in FT_SETS[1:]:
        (farm / "data" / n).mkdir(parents=True, exist_ok=True)
    return app


@pytest.fixture
def farm(tmp_path):
    app = make_app(tmp_path)
    home = tmp_path / "farm"
    cfg = dict(config.PARAM_DEFAULTS, farm=str(home), R=str(tmp_path / "R"), python=sys.executable, user="testuser.inst",
               reservation="testresv", nodes=["rpgpu015"], max_gpus=2, min_free_gb=1, pilot=False,
               auto_approve_idle=False, pack_by_memory=False)
    fake = FakeSlurm({"FAKE_KIT": str(ROOT / "eval" / "coarse_retrieval_v1.json")})
    d = Dispatcher(home, app_root=app, run=fake, cfg=cfg, disk=lambda: {"used_gb": 10, "limit_gb": 768, "free_gb": 758},
                   notify=lambda text: None)
    # ship a release the way the bridge does: a tar plus its content hash
    rel = tmp_path / "relsrc"
    rel.mkdir()
    (rel / "run.py").write_text(FAKE_RUN)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        t.add(rel, arcname=".")
    (home / "inbox" / "releases" / "fake.tar").write_bytes(buf.getvalue())
    (home / "inbox" / "releases" / "fake.json").write_text(json.dumps({"content_hash": dir_content_hash(rel), "entrypoint": "run.py"}))
    d.fake = fake
    fake.home = home
    return d


def drop_card(d, c):
    (d.home / "inbox" / "cards" / f"{c['id']}.yaml").write_text(yaml.safe_dump(c))


def run_until_idle(d, passes=12):
    for _ in range(passes):
        d.step()
        busy = [j for j in d.jobs().values() if j["state"] not in master.TERMINAL]
        moving = [c for c in d.cards().values() if c["status"] == "active" and "approval" not in (c.get("message") or "")]
        if not busy and not moving:
            break


def test_dispatcher_end_to_end(farm):
    d = farm
    drop_card(d, card(id="BASE", config={"mode": "prior"}, seeds=[0], pass_rule=dict(metric="R@1", threshold=0.0, seeds=1, eval_set="test"),
                      status="approved", approved_by="worker-01"))
    run_until_idle(d)
    assert (d.home / "releases" / "fake" / "run.py").exists()
    jobs = d.jobs()
    assert jobs["p-base-smoke-base-s0"]["state"] == "done" and jobs["p-base-screen-base-s0"]["state"] == "done"
    assert d.cards()["BASE"]["status"] == "done"
    # the PARAM baseline is now the prior-only screen run
    (d.app / "baseline.yaml").write_text("coarse_retrieval: {site: param, job: p-base-screen-base-s0}\n")

    # an arm with exactly the baseline's settings is refused as already tried
    drop_card(d, card(id="DUP", config={"mode": "prior"}))
    d.ingest_cards()
    assert d.cards()["DUP"]["status"] == "rejected" and "already tried" in d.cards()["DUP"]["errors"][0]

    drop_card(d, card(id="ARMS", arms={"good": {"mode": "oracle"}, "bad": {"mode": "prior", "tag": "b"}}, seeds=[0, 1],
                      status="approved", approved_by="worker-02", priority=5))
    d.fake.timeout_once.add("p-arms-screen-good-s0")
    run_until_idle(d, 20)
    jobs, c = d.jobs(), d.cards()["ARMS"]
    good = jobs["p-arms-screen-good-s0"]
    assert good["state"] == "done" and good["attempt"] == 2          # hit the time limit once, ran again
    assert any("time limit" in (h[2] or "") for h in good["history"])
    assert c["verdicts"]["screen"]["good"][0] == "pass" and c["verdicts"]["screen"]["bad"][0] == "fail"
    assert "p-arms-confirm-good-s1" in jobs and "p-arms-confirm-bad-s1" not in jobs   # only the passing arm confirms
    assert c["status"] == "done" and c["verdicts"]["confirm"]["good"][0] == "pass"
    assert good["summary"]["comparable"] is True
    bad = jobs["p-arms-screen-bad-s0"]
    assert bad["slurm_id"] == good["slurm_id"] and sorted(bad["bundle"]) == sorted([bad["job_id"], good["job_id"]])
    assert sorted([bad["gpu_idx"], good["gpu_idx"]]) == [[0], [1]]
    assert (d.home / "results" / good["job_id"] / "summary.json").exists()

    text = (d.home / "MASTER.md").read_text()
    assert "## Leaderboard" in text and "p-arms-screen-good-s0" in text and "hidden" in text  # judge hidden for screens
    reg = [json.loads(x) for x in (d.home / "registry.jsonl").read_text().splitlines()]
    assert {r["card_id"] for r in reg} == {"BASE", "ARMS"} and not any(r["stage"] == "smoke" for r in reg)

    # nothing private in what the bridge would publish
    for f in (d.home / "public").rglob("*"):
        if f.is_file() and f.suffix in (".md", ".json", ".txt", ".jsonl", ".csv", ".yaml"):
            t = f.read_text()
            assert str(d.home) not in t and "testuser.inst" not in t and "testresv" not in t, f
    assert (d.home / "public" / "results" / good["job_id"] / "summary.json").exists()


def test_rejudge_recovers_a_lost_screen_verdict(farm):
    d = farm
    drop_card(d, card(id="BASE", config={"mode": "prior"}, seeds=[0], pass_rule=dict(metric="R@1", threshold=0.0, seeds=1, eval_set="test"),
                      status="approved", approved_by="worker-01"))
    run_until_idle(d)
    (d.app / "baseline.yaml").write_text("coarse_retrieval: {site: param, job: p-base-screen-base-s0}\n")
    drop_card(d, card(id="RJ", arms={"good": {"mode": "oracle"}, "bad": {"mode": "prior", "tag": "b"}}, seeds=[0, 1],
                      status="approved", approved_by="worker-02"))
    run_until_idle(d, 20)
    assert d.cards()["RJ"]["verdicts"]["confirm"]["good"][0] == "pass"
    # put the card back as the old arm-name mismatch left it: screen done, every arm no-result, no confirm jobs
    for p in (d.home / "state" / "jobs").glob("p-rj-confirm-*.json"):
        p.unlink()
    c = d.cards()["RJ"]
    c.update(arms=["old_good", "old_bad"], stage="screen", status="done", message="no arm passed its screen",
             verdicts={"screen": {"old_good": ["no-result", None], "old_bad": ["no-result", None]}})
    c.pop("confirm_arms", None)
    d.save_card(c)
    assert "not judged" in d.control({"action": "rejudge", "card": "BASE", "by": "worker-01"})   # only for the screen case
    assert "confirm runs queued" in d.control({"action": "rejudge", "card": "RJ", "by": "worker-01"})
    run_until_idle(d, 20)
    c, jobs = d.cards()["RJ"], d.jobs()
    assert c["verdicts"]["screen"]["good"][0] == "pass" and c["verdicts"]["screen"]["bad"][0] == "fail"
    assert "p-rj-confirm-good-s1" in jobs and "p-rj-confirm-bad-s1" not in jobs
    assert c["status"] == "done" and c["verdicts"]["confirm"]["good"][0] == "pass"


def test_pilot_keeps_every_slot_busy(farm, monkeypatch):
    from paramfarm import pilot
    d = farm
    d.cfg.update(pilot=True, jobs_per_gpu=2, pilot_idle_min=0)
    monkeypatch.setenv("FAKE_KIT", str(ROOT / "eval" / "coarse_retrieval_v1.json"))
    drop_card(d, card(id="SIX", arms={f"a{i}": {"mode": "prior", "tag": i} for i in range(6)}, skip_smoke=True,
                      stop_after="screen", status="approved", approved_by="worker-01"))
    d.step()                                                    # accepts the card, starts one pilot (2 GPUs x 2 slots)
    pilots = json.loads((d.home / "state" / "pilots.json").read_text())
    assert len(pilots) == 1 and next(iter(pilots.values()))["slots"] == 4
    sid = next(iter(pilots))
    assert "--gres=gpu:2" in next(iter(d.fake.pilots.values())) and "--slot 3 --gpu \"${GPUS[1]}\"" in next(iter(d.fake.pilots.values()))
    d.step()                                                    # four jobs go to the four slots
    jobs = d.jobs()
    on = sorted((j["slot"], j["gpu_idx"][0]) for j in jobs.values() if j["state"] == "submitted")
    assert on == [(0, 0), (1, 0), (2, 1), (3, 1)]
    assert all(j["slurm_id"] == sid for j in jobs.values() if j["state"] == "submitted")
    for k in range(4):                                          # the runners execute them
        assert pilot.run_once(d.home, sid, k, gpu=k // 2, poll_s=0.1)
    d.step()                                                    # collected; the two left start in freed slots at once
    jobs = d.jobs()
    assert sum(j["state"] == "done" for j in jobs.values()) == 4
    assert sorted(j["slot"] for j in jobs.values() if j["state"] == "submitted") == [0, 1]
    for k in (0, 1):
        pilot.run_once(d.home, sid, k, gpu=0, poll_s=0.1)
    d.step()
    d.step()                                                    # nothing left: the pilot is told to stop
    assert all(j["state"] == "done" for j in d.jobs().values()) and len(d.jobs()) == 6
    assert (d.home / "pilots" / sid / "STOP").exists()
    assert "test R@1" in d.jobs()["p-six-screen-a0-s0"]["note"]


def test_pilot_borrows_an_idle_node_only_past_its_own(farm, monkeypatch):
    from paramfarm import pilot
    d = farm
    d.cfg.update(pilot=True, jobs_per_gpu=1, pilot_idle_min=0, borrow_nodes=["rpgpu014"])
    monkeypatch.setenv("FAKE_KIT", str(ROOT / "eval" / "coarse_retrieval_v1.json"))
    drop_card(d, card(id="SIX", arms={f"a{i}": {"mode": "prior", "tag": i} for i in range(6)}, skip_smoke=True,
                      stop_after="screen", status="approved", approved_by="worker-01"))
    d.step()                                     # own node first, although rpgpu014 sorts before it
    pilots = json.loads((d.home / "state" / "pilots.json").read_text())
    assert [p["node"] for p in pilots.values()] == ["rpgpu015"] and not any(p["borrowed"] for p in pilots.values())
    d.step()                                     # 2 jobs run, 4 wait: the GPU limit (2) keeps rpgpu014 free
    d.step()
    assert len(json.loads((d.home / "state" / "pilots.json").read_text())) == 1
    assert sum(j["state"] == "submitted" for j in d.jobs().values()) == 2
    d.fake.node_busy = {"rpgpu014"}              # the other team is on it: never taken, whatever the limit
    d.cfg["max_gpus"] = 4
    d.step()
    assert len(json.loads((d.home / "state" / "pilots.json").read_text())) == 1
    d.fake.node_busy = set()                     # idle again: a second pilot on it
    d.step()
    pilots = json.loads((d.home / "state" / "pilots.json").read_text())
    assert sorted(p["node"] for p in pilots.values()) == ["rpgpu014", "rpgpu015"]
    borrowed = next(s for s, p in pilots.items() if p["borrowed"])
    own = next(s for s, p in pilots.items() if not p["borrowed"])
    d.step()                                     # its two GPUs get the next two jobs
    jobs = d.jobs()
    assert sorted(j["node"] for j in jobs.values() if j["state"] == "submitted") == ["rpgpu014", "rpgpu014", "rpgpu015", "rpgpu015"]
    assert len(json.loads((d.home / "state" / "pilots.json").read_text())) == 2   # no third pilot
    for sid in (own, borrowed):
        for k in range(2):
            assert pilot.run_once(d.home, sid, k, gpu=k, poll_s=0.1)
    d.step()                                     # the last two go to the own node's freed slots first
    assert sorted(j["node"] for j in d.jobs().values() if j["state"] == "submitted") == ["rpgpu015", "rpgpu015"]
    d.step()                                     # nothing waits and rpgpu014 is empty: it is given back
    assert (d.home / "pilots" / borrowed / "STOP").exists()
    assert not (d.home / "pilots" / own / "STOP").exists()


def test_pilot_gpu_limit_counts_every_pilot(farm, monkeypatch):
    d = farm
    d.cfg.update(pilot=True, jobs_per_gpu=1, borrow_nodes=["rpgpu014"], max_gpus=3)
    monkeypatch.setenv("FAKE_KIT", str(ROOT / "eval" / "coarse_retrieval_v1.json"))
    drop_card(d, card(id="SIX", arms={f"a{i}": {"mode": "prior", "tag": i} for i in range(6)}, skip_smoke=True,
                      stop_after="screen", status="approved", approved_by="worker-01"))
    for _ in range(4):
        d.step()
    pilots = json.loads((d.home / "state" / "pilots.json").read_text())
    assert sorted((p["node"], p["gpus"]) for p in pilots.values()) == [("rpgpu014", 1), ("rpgpu015", 2)]
    assert sum(j["state"] == "submitted" for j in d.jobs().values()) == 3
    d.cfg["max_gpus"] = 2                        # lowered live: the borrowed GPU takes no new job
    for sid, p in pilots.items():
        from paramfarm import pilot
        for k in range(p["slots"]):
            pilot.run_once(d.home, sid, k, gpu=k, poll_s=0.1)
    d.step()
    assert sorted(j["node"] for j in d.jobs().values() if j["state"] == "submitted") == ["rpgpu015", "rpgpu015"]


def test_empty_pilot_outside_the_gpu_limit_is_released(farm, monkeypatch):
    d = farm
    d.cfg.update(pilot=True, jobs_per_gpu=1, pilot_idle_min=0, borrow_nodes=["rpgpu014"], max_gpus=4)
    monkeypatch.setenv("FAKE_KIT", str(ROOT / "eval" / "coarse_retrieval_v1.json"))
    drop_card(d, card(id="SIX", arms={f"a{i}": {"mode": "prior", "tag": i} for i in range(6)}, skip_smoke=True,
                      stop_after="screen", status="approved", approved_by="worker-01"))
    d.step()                                     # pilot on rpgpu015
    d.step()                                     # its 2 slots filled, 4 wait: pilot on rpgpu014
    pilots = json.loads((d.home / "state" / "pilots.json").read_text())
    borrowed = next(s for s, p in pilots.items() if p["borrowed"])
    own = next(s for s, p in pilots.items() if not p["borrowed"])
    d.cfg["max_gpus"] = 2                        # lowered before the borrowed pilot got a job: work waits, but never for it
    d.step()
    assert (d.home / "pilots" / borrowed / "STOP").exists()
    assert not (d.home / "pilots" / own / "STOP").exists()      # busy own pilot is kept


def test_pilot_cancel_and_time_limit(farm, monkeypatch):
    from paramfarm import pilot
    d = farm
    d.cfg.update(pilot=True, jobs_per_gpu=1)
    drop_card(d, card(id="SLOW", arms={"x": {"mode": "prior", "tag": "s"}}, skip_smoke=True, stop_after="screen",
                      status="approved", approved_by="worker-01"))
    d.step()
    d.step()
    j = next(iter(d.jobs().values()))
    sdir = pilot.slot_dir(d.home, j["pilot"], j["slot"])
    a = json.loads((sdir / "assign.json").read_text())
    a.update(cmd=[sys.executable, "-c", "import time; time.sleep(60)"], limit_s=1)   # a job that overruns its limit
    (sdir / "assign.json").write_text(json.dumps(a))
    pilot.run_once(d.home, j["pilot"], j["slot"], gpu=0, poll_s=0.2)
    assert "== exit 124" in (d.home / "results" / j["job_id"] / "train.log").read_text()
    d.step()
    j2 = d.jobs()[j["job_id"]]
    assert any("time limit" in (h[2] or "") for h in j2["history"])          # requeued after overrunning ...
    assert j2["state"] == "submitted" and j2["attempt"] == 2                # ... and back in the free slot at once


def test_two_jobs_per_gpu(farm):
    d = farm
    d.cfg["jobs_per_gpu"] = 2
    drop_card(d, card(id="FOUR", arms={f"a{i}": {"mode": "prior", "tag": i} for i in range(4)}, skip_smoke=True,
                      stop_after="screen", status="approved", approved_by="worker-01"))
    d.ingest_releases()
    d.ingest_cards()
    d.advance()
    d.schedule(d.cluster())
    jobs = [j for j in d.jobs().values() if j["card_id"] == "FOUR"]
    assert len({j["slurm_id"] for j in jobs}) == 1                      # four jobs, one allocation
    assert sorted(j["gpu_idx"][0] for j in jobs) == [0, 0, 1, 1]        # two per A100
    script = (d.home / "jobs" / jobs[0]["job_id"] / "job.sbatch").read_text()
    assert "--gres=gpu:2" in script and "--cpus-per-task=44" in script and script.count("CUDA_VISIBLE_DEVICES=${GPUS[0]}") == 2
    spec = json.loads((d.home / "jobs" / jobs[0]["job_id"] / "job.json").read_text())
    assert spec["machine"]["workers"] == 9                              # 44 CPUs split over 4 jobs, minus 2


def test_shared_allocation_judges_each_job(farm):
    d = farm
    drop_card(d, card(id="MIX", arms={"ok": {"mode": "prior", "tag": "m"}, "crash": {"mode": "crash"}}, skip_smoke=True,
                      stop_after="screen", status="approved", approved_by="worker-01"))
    run_until_idle(d)
    jobs = d.jobs()
    ok, bad = jobs["p-mix-screen-ok-s0"], jobs["p-mix-screen-crash-s0"]
    assert ok["slurm_id"] == bad["slurm_id"]                      # one allocation, two GPUs
    assert ok["state"] == "done" and bad["state"] == "broken" and "KeyError" in bad["note"]
    assert (d.home / "results" / ok["job_id"] / "pid").exists()


def test_rejects_edits_and_controls(farm):
    d = farm
    drop_card(d, card(id="BAD", datasets=["nope"]))
    drop_card(d, card(id="WAIT"))                      # not approved: smoke runs, screen waits
    d.step()
    assert d.cards()["BAD"]["status"] == "rejected"
    run_until_idle(d)
    c = d.cards()["WAIT"]
    assert c["stage"] == "screen" and "approval" in (c["message"] or "")
    assert "card **BAD** rejected" in (d.home / "MASTER.md").read_text()
    # new farm code that knows the dataset: the same card is accepted without being sent again
    sets = yaml.safe_load((d.app / "datasets.yaml").read_text())
    (d.app / "datasets.yaml").write_text(yaml.safe_dump({**sets, "nope": {"path": "$FARM/data/v3_index"}}))
    (d.app / "VERSION").write_text("v2\n")
    d.ingest_cards()
    assert d.cards()["BAD"]["status"] == "active"
    # an edit to settings is ignored, priority and approval are applied
    edited = card(id="WAIT", config={"lr": 9}, priority=7, status="approved", approved_by="worker-03")
    drop_card(d, edited)
    d.ingest_cards()
    c = d.cards()["WAIT"]
    assert c["card"]["priority"] == 7 and c["card"]["approved_by"] == "worker-03" and c["card"]["config"] == {}
    assert "ignored" in c["message"]
    d.advance()
    queued = [j for j in d.jobs().values() if j["card_id"] == "WAIT" and j["stage"] == "screen"]
    assert queued and queued[0]["state"] == "queued"
    (d.home / "inbox" / "control" / "c1.yaml").write_text(yaml.safe_dump({"action": "cancel", "job": queued[0]["job_id"], "by": "worker-01"}))
    d.ingest_control()
    assert d.jobs()[queued[0]["job_id"]]["state"] == "killed"
    assert "c1.yaml" in json.loads((d.home / "state" / "control_seen.json").read_text())


def test_holds_launches(farm):
    d = farm
    d.disk_fn = lambda: {"used_gb": 760, "limit_gb": 768, "free_gb": 8}
    d.cfg["min_free_gb"] = 80
    drop_card(d, card(id="DISK"))
    d.step()
    j = next(iter(d.jobs().values()))
    assert j["state"] == "queued" and "disk" in j["reason"]
    d.disk_fn = lambda: {"free_gb": 500}
    d.cfg["max_gpus"] = 0
    d.step()
    assert "budget" in d.jobs()[j["job_id"]]["reason"]


def test_failure_kinds():
    assert collect.failure_kind("RuntimeError: CUDA out of memory. Tried to allocate") == "oom"
    assert collect.failure_kind("KeyError: 'unknown recipe setting'") == "broken"
    assert "KeyError" in collect.hint("broken", "Traceback\nKeyError: 'unknown recipe setting lrr'\n")


# ---------- the bridge ----------
def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True).stdout


@pytest.fixture
def origin(tmp_path):
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(bare)], check=True)
    work = tmp_path / "seed"
    subprocess.run(["git", "clone", "-q", str(bare), str(work)], check=True)
    for d in ("paramfarm", "eval"):
        shutil.copytree(ROOT / d, work / d, ignore=shutil.ignore_patterns("__pycache__"))
    (work / "queue").mkdir(parents=True)
    (work / "control").mkdir()
    (work / "templates").mkdir()
    (work / "release-src" / "fake").mkdir(parents=True)
    (work / "release-src" / "fake" / "run.py").write_text("print('fake')\n")
    (work / "datasets.yaml").write_text("{}\n")
    (work / "baseline.yaml").write_text("coarse_retrieval: {}\n")
    (work / "queue" / "C1.yaml").write_text(yaml.safe_dump(card(id="C1")))
    (work / "control" / "x-cancel.yaml").write_text("action: cancel\njob: j1\nby: worker-01\n")
    git(work, "add", "-A")
    git(work, "-c", "user.name=t", "-c", "user.email=t@users.noreply.github.com", "commit", "-qm", "seed")
    commit = git(work, "rev-parse", "HEAD").strip()
    tar = subprocess.run(["git", "-C", str(work), "archive", "--format=tar", f"{commit}:release-src/fake"], capture_output=True).stdout
    (work / "releases.yaml").write_text(yaml.safe_dump({"fake": {"source": "release-src/fake", "commit": commit,
                                                                           "content_hash": tar_content_hash(tar), "entrypoint": "run.py"}}))
    git(work, "add", "-A")
    git(work, "-c", "user.name=t", "-c", "user.email=t@users.noreply.github.com", "commit", "-qm", "release")
    git(work, "push", "-q", "origin", "main")
    return bare


def test_bridge_round_trip(tmp_path, origin, monkeypatch):
    from paramfarm.bridge import Bridge
    from paramfarm.remote import Local
    monkeypatch.setattr("paramfarm.kit.scrub.load_terms", lambda *a, **k: [])
    farm_dir = tmp_path / "PARAM" / "paramfarm"
    (farm_dir / "public").mkdir(parents=True)
    mac = config.load_mac(tmp_path / "none.yaml")
    mac.update(repo_url=str(origin), bridge_repo=str(tmp_path / "mac" / "repo"),
               ssh={"host": "param.example", "user": "acct.inst", "port": 22, "control_path": "x"})
    mac["param"].update(farm=str(farm_dir), user="acct.inst", reservation="resvname")
    r = Local()
    b = Bridge(mac, r, log=lambda s: None)
    out = b.pass_once()
    assert out["ok"] and out["app"] and (farm_dir / "app" / "current" / "VERSION").read_text().strip() == out["app"]
    assert (farm_dir / "app" / "current" / "paramfarm" / "dispatcher.py").exists()
    assert out["cards"] == ["C1"] and (farm_dir / "inbox" / "cards" / "C1.yaml").exists()
    assert out["releases"] == ["fake"] and (farm_dir / "inbox" / "releases" / "fake.tar").exists()
    assert out["control"] == ["x-cancel.yaml"]
    assert b.pass_once()["cards"] == [] and b.pass_once()["app"] is None   # nothing is sent twice

    # the dispatcher published results: one clean, one that leaks the account name
    pub = farm_dir / "public"
    (pub / "results" / "p-c1-screen-base-s0").mkdir(parents=True)
    (pub / "results" / "p-c1-screen-base-s0" / "summary.json").write_text('{"recall": {}}')
    (pub / "results" / "p-c1-screen-base-s0" / "train.log.tail.txt").write_text("path /scratch/acct.inst/x\n")
    (pub / "MASTER.md").write_text("# PARAM experiment queue\n")
    (pub / "status.json").write_text(json.dumps({"cards": {"C1": {"seen_sha": C.card_sha((tmp_path / "mac" / "repo" / "queue" / "C1.yaml").read_bytes())}},
                                                 "control_seen": ["x-cancel.yaml"], "releases": {"fake": "h"}}))
    import time as _t
    (pub / "heartbeat.json").write_text(json.dumps({"ts": _t.time()}))
    out = b.pass_once()
    assert out["committed"] and out["dispatcher"] == "ok"
    check = tmp_path / "check"
    subprocess.run(["git", "clone", "-q", str(origin), str(check)], check=True)
    assert (check / "results" / "p-c1-screen-base-s0" / "summary.json").exists()
    assert not (check / "results" / "p-c1-screen-base-s0" / "train.log.tail.txt").exists()  # blocked
    assert (check / "MASTER.md").exists()
    assert "param bridge" in git(check, "log", "-1", "--format=%s") and "param-bridge" in git(check, "log", "-1", "--format=%an")


def test_bridge_ships_rebased_release(tmp_path, origin, monkeypatch):
    """A release whose registered commit was rewritten by a rebase is still shipped, found by its content."""
    from paramfarm.bridge import Bridge
    from paramfarm.remote import Local
    monkeypatch.setattr("paramfarm.kit.scrub.load_terms", lambda *a, **k: [])
    work = tmp_path / "w2"
    subprocess.run(["git", "clone", "-q", str(origin), str(work)], check=True)
    rel = yaml.safe_load((work / "releases.yaml").read_text())
    rel["fake"]["commit"] = "0" * 40                       # gone, as after a rebase
    (work / "releases.yaml").write_text(yaml.safe_dump(rel))
    git(work, "-c", "user.name=t", "-c", "user.email=t@users.noreply.github.com", "commit", "-qam", "rebased")
    git(work, "push", "-q", "origin", "main")
    farm_dir = tmp_path / "P" / "paramfarm"
    (farm_dir / "public").mkdir(parents=True)
    mac = config.load_mac(tmp_path / "none.yaml")
    mac.update(repo_url=str(origin), bridge_repo=str(tmp_path / "mac2" / "repo"))
    mac["param"].update(farm=str(farm_dir))
    out = Bridge(mac, Local(), log=lambda s: None).pass_once()
    assert out["releases"] == ["fake"] and (farm_dir / "inbox" / "releases" / "fake.tar").exists()


def test_bridge_waits_without_socket(tmp_path):
    from paramfarm.bridge import Bridge
    from paramfarm.remote import Local
    mac = config.load_mac(tmp_path / "none.yaml")
    mac["param"]["farm"] = str(tmp_path / "f")
    mac["bridge_repo"] = str(tmp_path / "repo")
    out = Bridge(mac, Local(live=False), log=lambda s: None).pass_once()
    assert out["ok"] is False and "log in" in out["why"]


# ---------- kit-safe split ----------
def test_kitsafe_drops_scoring_ground(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    pytest.importorskip("pyarrow")
    from paramfarm.setup_param import Setup
    kit = score.load_kit(ROOT)
    q = next(v for v in kit["queries"].values() if v["set"] == "test")
    j = next(v for v in kit["queries"].values() if v["set"] == "judge")
    R = tmp_path / "R"
    v2 = R / "datasets" / "final" / "v2"
    (v2 / "shards").mkdir(parents=True)
    (v2 / "shards" / "s.h5").write_bytes(b"")     # v2's manifest names shards relative to the data checkout
    rows = []
    for i, (lat, lon, role) in enumerate([(q["gt"][0], q["gt"][1], "train"), (q["gt"][0] + 0.05, q["gt"][1], "train"),
                                          (j["gt"][0] + 0.01, j["gt"][1], "val"), (q["gt"][0], q["gt"][1], "test_real")]):
        rows.append(dict(uid=f"u{i}", shard="datasets/final/v2/shards/s.h5", shard_index=i, region_id="cs_x", crs="EPSG:4326", x=0.0, y=0.0, lat=lat,
                         lon=lon, yaw_deg=0.0, px_gsd_m=0.5, gsd_ps=0.5, h_equiv_m=100.0, agl_m=100.0, variant="thermal_uav",
                         time_of_day="day", bin=0, status="ok", role=role, contract="v2_real", flight_id="f", bit_depth=8,
                         sigma_m=8.0, shared_ground=False, modality="tir"))
    pd.DataFrame(rows).to_parquet(v2 / "manifest.parquet")
    home = tmp_path / "farm"
    (home / "data" / "eval_images").mkdir(parents=True)
    meta = {k: dict(agl_m=300, fov_deg=35.4, width=1280, height=1024) for k in kit["queries"]}
    (home / "data" / "eval_images" / "query_meta.json").write_text(json.dumps(meta))
    (home / "config.yaml").write_text(yaml.safe_dump({"R": str(R), "python": sys.executable}))
    Setup(home, app=ROOT).kitsafe()
    m = pd.read_parquet(home / "data" / "v2_kitsafe" / "manifest.parquet").set_index("uid")
    assert m.loc["u0", "role_v3"] == "drop:overlaps_eval_ground"   # on a test photo's ground
    assert m.loc["u1", "role_v3"] == "train"                       # 5.5 km away
    assert m.loc["u2", "role_v3"] == "drop:judge_place"            # 1.1 km from a judge photo
    assert m.loc["u3", "role_v3"] == "test"                        # test rows are not training data: kept
    assert (m["shard"] == str(R / "datasets/final/v2/shards/s.h5")).all()   # absolute: both loaders find it
    from paramfarm.setup_param import absolute_shards
    assert absolute_shards(pd.Series(["shards/s.h5"]), R, v2)[0] == str(v2 / "shards" / "s.h5")   # v2-relative too


def test_export_balance():
    pd = pytest.importorskip("pandas")
    from paramfarm.export import plan, water_fill
    assert water_fill({"a": 5, "b": 100, "c": 100}, 105) == {"a": 5, "b": 50, "c": 50}
    assert sum(water_fill({"a": 3, "b": 4}, 100).values()) == 7          # never more than there is
    rows = []
    for var, n in (("big", 4000), ("mid", 900), ("tiny", 60)):
        for i in range(n):
            rows.append(dict(uid=f"{var}{i}", role_v3="train" if i % 5 else "test", variant=var, bin=i % 3,
                             time_of_day=("day", "night")[i % 2]))
    ks = pd.DataFrame(rows)
    sel = plan(ks, budget={"train": 1500, "test": 300}, seed=0)
    tr = sel[sel.split == "train"].variant.value_counts().to_dict()
    assert tr["tiny"] == 48 and tr["mid"] == 720 and tr["big"] == 732    # tiny gives all, the rest is shared
    assert len(sel[sel.split == "test"]) == 300 and not set(sel[sel.split == "test"].uid) & set(sel[sel.split == "train"].uid)
    big = sel[(sel.split == "train") & (sel.variant == "big")]
    assert big.groupby(["bin", "time_of_day"]).size().max() - big.groupby(["bin", "time_of_day"]).size().min() <= 1
    assert (sel.groupby("shard_file").size() <= 1000).all() and plan(ks, {"train": 1500, "test": 300}).equals(sel)


def test_pilot_job_cancelled_while_running_frees_its_slot(farm, monkeypatch):
    """A job killed while running in a pilot slot exits by signal (rc -15). The dispatcher must still read that exit,
    mark the job killed and give the slot to the next job (on PARAM, four slots stayed booked for hours otherwise)."""
    from paramfarm import pilot
    d = farm
    d.cfg.update(pilot=True, jobs_per_gpu=1)
    drop_card(d, card(id="KILLME", arms={"x": {"mode": "prior", "tag": "k"}}, skip_smoke=True, stop_after="screen",
                      status="approved", approved_by="worker-01"))
    d.step()
    d.step()
    j = next(iter(d.jobs().values()))
    sdir = pilot.slot_dir(d.home, j["pilot"], j["slot"])
    a = json.loads((sdir / "assign.json").read_text())
    a.update(cmd=[sys.executable, "-c", "import time; time.sleep(60)"])
    (sdir / "assign.json").write_text(json.dumps(a))
    (d.home / "inbox" / "control").mkdir(parents=True, exist_ok=True)
    (d.home / "inbox" / "control" / "k1.yaml").write_text(
        yaml.safe_dump({"action": "cancel", "job": j["job_id"], "by": "worker-01"}))
    d.step()                                                    # the dispatcher asks the slot to stop the job
    assert (sdir / "cancel").exists()
    pilot.run_once(d.home, j["pilot"], j["slot"], gpu=0, poll_s=0.2)
    assert "== exit -15" in (d.home / "results" / j["job_id"] / "train.log").read_text()
    d.step()
    assert d.jobs()[j["job_id"]]["state"] == "killed"


def test_sat2drone_card_validation(tmp_path):
    app = make_app(tmp_path)
    ok = card(id="S2D-T", target="sat2drone", pass_rule=dict(metric="realfake_cnn", threshold=0.9, seeds=1, eval_set="dev"),
              seeds=[0])
    assert C.check_card(ok, app) == []
    bad = dict(ok, pass_rule=dict(metric="R@1", threshold=0.9, seeds=1, eval_set="test"))
    errs = C.check_card(bad, app)
    assert any("pass_rule.metric" in e for e in errs) and any("pass_rule.eval_set" in e for e in errs)


def test_sat2drone_runs_are_judged_on_their_own_metrics(farm):
    """A sat2drone run writes metrics.json (share of fakes a detector spots: lower is better) instead of topk.json;
    an arm passes when it is at most the threshold, and retrieval's leaderboard does not list it."""
    d = farm
    drop_card(d, card(id="S2D", target="sat2drone", arms={"good": {"cnn": 0.85}, "bad": {"cnn": 0.97}},
                      pass_rule=dict(metric="realfake_cnn", threshold=0.9, seeds=1, eval_set="dev"), seeds=[0],
                      skip_smoke=True, stop_after="screen", status="approved", approved_by="worker-01"))
    run_until_idle(d)
    c = d.cards()["S2D"]
    assert c["status"] == "done"
    assert c["verdicts"]["screen"]["good"] == ["pass", 0.85] and c["verdicts"]["screen"]["bad"] == ["fail", 0.97]
    jobs = d.jobs()
    good = jobs["p-s2d-screen-good-s0"]
    assert good["state"] == "done" and good["summary"]["metrics"]["realfake_cnn"] == 0.85
    assert "real-vs-fake detected: cnn 0.850" in good["note"] and "ipd gap -0.050" in good["note"]
    assert "p-s2d-screen-good-s0" not in (d.home / "MASTER.md").read_text().split("## Leaderboard")[-1].split("##")[0]


def test_fine_matching_card_validation(tmp_path):
    app = make_app(tmp_path)
    ok = card(id="FM-T", target="fine_matching", pass_rule=dict(metric="dev_acc", threshold=0.5, seeds=1, eval_set="dev"),
              seeds=[0])
    assert C.check_card(ok, app) == []
    bad = dict(ok, pass_rule=dict(metric="realfake_cnn", threshold=0.5, seeds=1, eval_set="test"))
    errs = C.check_card(bad, app)
    assert any("pass_rule.metric" in e for e in errs) and any("pass_rule.eval_set" in e for e in errs)


def test_fine_matching_runs_are_judged_on_their_own_metrics(farm):
    """A fine_matching run writes metrics.json (development-set accuracy: higher is better) instead of topk.json;
    an arm passes when it reaches the threshold, and retrieval's leaderboard does not list it."""
    d = farm
    drop_card(d, card(id="FM", target="fine_matching", arms={"good": {"acc": 0.8}, "bad": {"acc": 0.4}},
                      pass_rule=dict(metric="dev_acc", threshold=0.6, seeds=1, eval_set="dev"), seeds=[0],
                      skip_smoke=True, stop_after="screen", status="approved", approved_by="worker-01"))
    run_until_idle(d)
    c = d.cards()["FM"]
    assert c["status"] == "done"
    assert c["verdicts"]["screen"]["good"] == ["pass", 0.8] and c["verdicts"]["screen"]["bad"] == ["fail", 0.4]
    good = d.jobs()["p-fm-screen-good-s0"]
    assert good["state"] == "done" and good["summary"]["metrics"]["dev_acc"] == 0.8
    assert "dev acc 0.800" in good["note"] and "wrong 1" in good["note"]
    assert "p-fm-screen-good-s0" not in (d.home / "MASTER.md").read_text().split("## Leaderboard")[-1].split("##")[0]


def test_self_scored_targets_agree():
    """record's list of self-scored targets and the card rules name the same targets."""
    from paramfarm.kit import record
    assert set(record.SELF_SCORED_TARGETS) <= set(C.TARGET_RULES) and "coarse_retrieval" not in record.SELF_SCORED_TARGETS


def test_sat2drone_ipd_gap_is_higher_is_better(farm):
    """ipd_gap = synthetic minus real success: an arm passes when its mean is at least the threshold (-0.10 = at most
    10 points worse than real); the realfake metrics keep their lower-is-better rule."""
    d = farm
    drop_card(d, card(id="S2D-I", target="sat2drone",
                      arms={"close": {"ipd_gap": -0.04}, "edge": {"ipd_gap": -0.10}, "far": {"ipd_gap": -0.25},
                            "better": {"ipd_gap": 0.03}},
                      pass_rule=dict(metric="ipd_gap", threshold=-0.10, seeds=1, eval_set="dev"), seeds=[0],
                      skip_smoke=True, stop_after="screen", status="approved", approved_by="worker-01"))
    run_until_idle(d)
    v = d.cards()["S2D-I"]["verdicts"]["screen"]
    assert v["close"] == ["pass", -0.04] and v["edge"] == ["pass", -0.1]
    assert v["far"] == ["fail", -0.25] and v["better"] == ["pass", 0.03]
    assert C.lower_is_better("sat2drone", "realfake_cnn") and not C.lower_is_better("sat2drone", "ipd_gap")
    assert not C.lower_is_better("coarse_retrieval", "R@1")


def test_sat2drone_verdict_directions():
    from paramfarm import collect
    s = lambda **m: {"metrics": m}
    assert collect.verdict([s(ipd_gap=-0.2)], dict(metric="ipd_gap", threshold=-0.1, eval_set="dev"))[0] == "fail"
    assert collect.verdict([s(ipd_gap=-0.1)], dict(metric="ipd_gap", threshold=-0.1, eval_set="dev"))[0] == "pass"
    assert collect.verdict([s(realfake_cnn=0.8)], dict(metric="realfake_cnn", threshold=0.9, eval_set="dev"))[0] == "pass"
    assert collect.verdict([s(realfake_cnn=0.95)], dict(metric="realfake_cnn", threshold=0.9, eval_set="dev"))[0] == "fail"
    assert collect.verdict([s(realfake_cnn=0.95)], dict(metric="ipd_gap", threshold=-0.1, eval_set="dev"))[0] == "no-result"


def test_s2d_r13_release_helpers():
    """Relative bank / real_stats paths resolve against s2d_dev; IPD aggregation; night-map selection."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("s2d_r13_run", ROOT / "release-src" / "sat2drone-r13" / "run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)                      # no pipeline runs on import
    gen = {"fda": {"p": 1.0, "bank": "fda_bank.npz", "band": "lowmid"},
           "select": {"n": 4, "real_stats": "sub/real_stats.json"}, "detail": {"p": 1.0, "gain": [0.2, 0.5]},
           "other": {"bank": "/abs/bank.npz"}}
    r = m.resolve_paths(gen, "/dev")
    assert r["fda"]["bank"] == "/dev/fda_bank.npz" and r["fda"]["band"] == "lowmid"
    assert r["select"]["real_stats"] == "/dev/sub/real_stats.json" and r["select"]["n"] == 4
    assert r["detail"] == gen["detail"] and r["other"]["bank"] == "/abs/bank.npz"
    assert gen["fda"]["bank"] == "fda_bank.npz"     # input untouched
    assert m.has_night({"day": ["x"], "night": ["bosonplus_night"]}) and not m.has_night({"day": ["day"], "night": []})
    maps = {"tg:bosonplus_day": [{"path": "/d.tif", "time_of_day": "day"}],
            "tg:bosonplus_night": [{"path": "/n.tif", "time_of_day": "night"}]}
    assert m.night_map_paths(maps) == {"tg:bosonplus_night": "/n.tif"}
    reps = [{"synth": {"tg": dict(n=200, success_real=0.8, success_synth=0.7, gap=-0.1, gap_ci95=[-0.2, 0])},
             "control": {"gap": 0.01}},
            {"synth": {"tg": dict(n=100, success_real=0.6, success_synth=0.6, gap=0.0, gap_ci95=[-0.1, 0.1])},
             "control": {"gap": -0.01}}]
    agg = m.aggregate_ipd([m.flight_result(x, "tg") for x in reps])
    assert agg == {"ipd_gap": -0.05, "ipd_success_synth": 0.65, "ipd_success_real": 0.7, "ipd_control_gap": 0.0,
                   "ipd_n": 300}
    assert m.aggregate_ipd([])["ipd_gap"] is None
    assert m.parse_smi("40960, 87\n") == (40960.0, 87.0) and m.parse_smi("N/A") is None


def _load_r14():
    import importlib.util
    spec = importlib.util.spec_from_file_location("s2d_r14_run", ROOT / "release-src" / "sat2drone-r14" / "run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_s2d_r14_shards_cover_every_frame_once():
    m = _load_r14()
    cmds = m.shard_cmds("py", "generate.py", "gen.json", 1000, "out", 4)
    assert [c[-1] for c in cmds] == ["0/4", "1/4", "2/4", "3/4"] and all(c[:6] == ["py", "generate.py", "gen.json", "--n", 1000, "--out"] for c in cmds)
    # generate.py: shard k of m makes the indices with i % m == k, so the shards partition the run
    idx = [i for c in cmds for i in range(1000) if i % int(c[-1].split("/")[1]) == int(c[-1].split("/")[0])]
    assert sorted(idx) == list(range(1000))
    assert len(m.shard_cmds("py", "g", "c", 5, "o", 0)) == 1            # never zero shards


def test_s2d_r14_run_parallel_is_concurrent_and_fails_loudly(tmp_path):
    import subprocess
    import time
    m = _load_r14()
    py = sys.executable
    sleeper = [py, "-c", "import time; time.sleep(1.0); print('done')"]
    t0 = time.time()
    m.run_parallel([sleeper, sleeper, sleeper], dict(os.environ), logs=[tmp_path / f"{i}.log" for i in range(3)])
    assert time.time() - t0 < 2.4                                        # ~1 s, not 3 s
    assert all((tmp_path / f"{i}.log").read_text().strip() == "done" for i in range(3))
    bad = [py, "-c", "import sys; sys.exit(3)"]
    with pytest.raises(subprocess.CalledProcessError) as e:
        m.run_parallel([sleeper, bad], dict(os.environ))
    assert e.value.returncode == 3


# ---------- normal runs (normal/) and downloads ----------
def normal_card(**over):
    c = dict(id="NB-T", goal="time the fake model", config={"acc": 0.7}, est_gpu_h=0.2, code_release="fake",
             submitter="worker-01")
    c.update(over)
    return c


def drop_normal(d, c):
    (d.home / "inbox" / "normal" / f"{c['id']}.yaml").write_text(yaml.safe_dump(c))


def test_normal_card_defaults_and_lanes(tmp_path):
    app = make_app(tmp_path)
    (app / "normal").mkdir()
    nb = normal_card()
    assert C.check_card(nb, app, path=app / "normal" / "NB-T.yaml") == []          # six fields are enough
    full = C.normal_defaults(nb)
    assert full["lane"] == "normal" and full["status"] == "approved" and full["approved_by"] == "worker-01"
    assert C.first_stage(full) == "screen" and C.next_stage(full, "screen") is None
    assert len(C.expand(dict(full, seeds=[0, 1, 2]), "screen")) == 3                 # every seed, no confirm stage
    assert C.expand(full, "screen")[0]["lane"] == "normal"
    # the same six fields are not a fine-tuning card, and a normal card does not belong in queue/
    assert any("missing field" in e for e in C.check_card(nb, app, path=app / "queue" / "NB-T.yaml"))
    assert any("belongs in normal/" in e for e in C.check_card(full, app, path=app / "queue" / "NB-T.yaml"))
    assert C.check_card(nb, app, lane_name="normal", registry=[{"config_hash": C.fingerprint(full, nb["config"]),
                                                                 "card_id": "OTHER"}]) == []   # re-running is fine
    assert C.check_card(normal_card(target="benchmark", pass_rule=dict(metric="acc", threshold=0.5, seeds=1,
                                                                       eval_set="own")), app, lane_name="normal") == []


def test_download_entries_are_checked():
    ok = [{"hub": "amaralibey/bag-of-queries", "fn": "get_trained_boq", "kwargs": {"output_dim": 12288}},
          {"hf": "facebook/dinov2-base"}, {"pip": "timm==1.0.9"},
          {"url": "https://example.org/w.pth", "sha256": "a" * 64}, {"url": "https://example.org/b.zip", "unpack": True}]
    assert C.check_downloads(ok) == [] and C.check_downloads([]) == []
    assert [C.download_name(e) for e in ok] == ["amaralibey_bag-of-queries", "facebook_dinov2-base", "timm", "w.pth", "b.zip"]
    bad = C.check_downloads([{"hub": "x/y"}, {"url": "ftp://h/f"}, {"url": "https://h/f", "sha256": "zz"},
                             {"pip": "--index-url=evil"}, {"hf": "a/b", "url": "https://h/g"}, {"hf": "a/b", "type": "space"},
                             {"url": "https://h/same", "name": "n"}, {"url": "https://h/other", "name": "n"}])
    for frag in ("needs fn", "url must start", "sha256 must", "not options", "exactly one", "type must", "used twice"):
        assert any(frag in e for e in bad), frag


def test_normal_runs_go_before_finetuning(farm):
    """A normal run waiting next to a fine-tuning card with a higher priority still takes the only GPU first."""
    d = farm
    d.cfg.update(max_gpus=1, jobs_per_gpu=1)
    drop_card(d, card(id="FT-HI", priority=9, skip_smoke=True, stop_after="screen", seeds=[0],
                      pass_rule=dict(metric="R@1", threshold=0.0, seeds=1, eval_set="test"),
                      status="approved", approved_by="worker-01"))
    drop_normal(d, normal_card())
    d.step()
    jobs = d.jobs()
    nb, ft = jobs["p-nb-t-screen-base-s0"], jobs["p-ft-hi-screen-base-s0"]
    assert nb["state"] == "submitted" and ft["state"] == "queued"
    assert master.queue_key(nb) < master.queue_key(ft)
    run_until_idle(d)
    nb, c = d.jobs()["p-nb-t-screen-base-s0"], d.cards()["NB-T"]
    assert nb["state"] == "done" and nb["summary"]["metrics"]["acc"] == 0.7 and "acc 0.7" in nb["note"]
    assert c["status"] == "done" and c["verdicts"]["screen"]["base"] == ["recorded", None] and not c.get("message")
    text = (d.home / "MASTER.md").read_text()
    normal = text.split("## Normal runs")[1].split("\n## ")[0]
    assert "p-nb-t-screen-base-s0" in normal and "acc 0.7" in normal
    assert "p-nb-t-screen-base-s0" not in text.split("## Leaderboard")[1].split("\n## ")[0]


def test_downloads_are_fetched_on_the_login_node_first(farm, tmp_path):
    import hashlib
    import time
    d = farm
    blob = tmp_path / "w.bin"
    blob.write_bytes(b"weights!" * 16)
    sha = hashlib.sha256(blob.read_bytes()).hexdigest()
    drop_normal(d, normal_card(id="NB-DL", downloads=[{"url": blob.as_uri(), "name": "w.bin", "sha256": sha}]))
    d.step()
    j = d.jobs()["p-nb-dl-screen-base-s0"]
    assert j["state"] == "queued" and "downloading" in j["reason"]      # held until the files are there
    for _ in range(60):
        d.step()
        if d.jobs()["p-nb-dl-screen-base-s0"]["state"] in master.TERMINAL:
            break
        time.sleep(0.2)
    j = d.jobs()["p-nb-dl-screen-base-s0"]
    assert j["state"] == "done", j.get("note")
    assert j["summary"]["metrics"]["downloads_ok"] == 1.0 and j["summary"]["metrics"]["first_bytes"] == 128.0
    spec = json.loads((d.home / "jobs" / j["job_id"] / "job.json").read_text())
    assert spec["download_paths"]["w.bin"].endswith("downloads/NB-DL/files/w.bin")

    # a download that does not match its sha256 fails the card's waiting jobs instead of running them
    drop_normal(d, normal_card(id="NB-BAD", downloads=[{"url": blob.as_uri(), "name": "w.bin", "sha256": "0" * 64}]))
    for _ in range(60):
        d.step()
        if d.jobs().get("p-nb-bad-screen-base-s0", {}).get("state") in master.TERMINAL:
            break
        time.sleep(0.2)
    bad = d.jobs()["p-nb-bad-screen-base-s0"]
    assert bad["state"] == "broken" and "sha256 does not match" in bad["note"]
    assert "p-nb-bad-screen-base-s0" in (d.home / "MASTER.md").read_text().split("## Needs attention")[1].split("\n## ")[0]


# ---------- idle auto-approve and the live GPU limit ----------
def control(d, name, **req):
    (d.home / "inbox" / "control").mkdir(parents=True, exist_ok=True)
    (d.home / "inbox" / "control" / f"{name}.yaml").write_text(yaml.safe_dump(dict(by="worker-01", **req)))


def test_idle_farm_approves_the_best_waiting_card(farm):
    """Smoke tests run without approval; then each time the farm goes idle it approves one card, best first.
    A card that opts out, or whose next stage is over the GPU-hour cap, keeps waiting for a person."""
    d = farm
    d.cfg.update(auto_approve_idle=True, auto_approve_max_gpu_h=12)
    rule = dict(metric="R@1", threshold=0.0, seeds=1, eval_set="test")
    drop_card(d, card(id="LOW", priority=1, seeds=[0], stop_after="screen", pass_rule=rule))
    drop_card(d, card(id="HIGH", priority=5, seeds=[0], stop_after="screen", pass_rule=rule))
    drop_card(d, card(id="OPTOUT", priority=9, seeds=[0], stop_after="screen", pass_rule=rule, auto_approve=False))
    drop_card(d, card(id="BIG", priority=9, seeds=[0], stop_after="screen", pass_rule=rule, est_gpu_h=20))
    for _ in range(20):
        d.step()
    events = [json.loads(x) for x in (d.home / "events.jsonl").read_text().splitlines()]
    assert [e["card"] for e in events if e["event"] == "auto_approve"] == ["HIGH", "LOW"]
    approved = [i for i, e in enumerate(events) if e["event"] == "auto_approve"]
    smoke_done = [i for i, e in enumerate(events) if e["event"] == "job" and e.get("state") == "done" and "-smoke-" in e["job"]]
    high_screen = [i for i, e in enumerate(events) if e["event"] == "job" and e.get("job") == "p-high-screen-base-s0"
                   and e.get("state") == "done"]
    assert len(smoke_done) == 4 and approved[0] > max(smoke_done)        # only once every smoke test was done
    assert high_screen and approved[1] > high_screen[0]                  # LOW waited until HIGH's screen ended
    cards = d.cards()
    assert cards["HIGH"]["card"]["approved_by"] == "auto-idle" and cards["HIGH"]["status"] == "done"
    assert cards["LOW"]["card"]["approved_by"] == "auto-idle" and cards["LOW"]["status"] == "done"
    for c in ("OPTOUT", "BIG"):
        assert cards[c]["card"].get("status") != "approved" and "approval" in cards[c]["message"]


def test_auto_approve_waits_while_paused_or_busy(farm):
    d = farm
    d.cfg.update(auto_approve_idle=True)
    rule = dict(metric="R@1", threshold=0.0, seeds=1, eval_set="test")
    drop_card(d, card(id="W", seeds=[0], stop_after="screen", pass_rule=rule))
    (d.home / "PAUSE").write_text("")
    for _ in range(3):
        d.step()
    assert d.cards()["W"]["card"].get("status") != "approved"
    (d.home / "PAUSE").unlink()
    for _ in range(3):
        d.step()
    assert d.cards()["W"]["card"]["approved_by"] == "auto-idle"


def test_gpu_limit_is_live_and_keeps_slots_on_the_other_gpu_free(farm, monkeypatch):
    from paramfarm import pilot
    d = farm
    d.cfg.update(pilot=True, jobs_per_gpu=2, pilot_idle_min=0)
    monkeypatch.setenv("FAKE_KIT", str(ROOT / "eval" / "coarse_retrieval_v1.json"))
    drop_card(d, card(id="SIX", arms={f"a{i}": {"mode": "prior", "tag": i} for i in range(6)}, skip_smoke=True,
                      stop_after="screen", status="approved", approved_by="worker-01"))
    control(d, "g1", action="gpus", value=1)
    d.step()                                  # limit applied before the pilot starts
    assert json.loads((d.home / "state" / "limits.json").read_text())["gpus"] == 1
    sid = next(iter(json.loads((d.home / "state" / "pilots.json").read_text())))
    assert "--gres=gpu:1" in next(iter(d.fake.pilots.values()))
    d.step()
    on = sorted(j["gpu_idx"][0] for j in d.jobs().values() if j["state"] == "submitted")
    assert on == [0, 0]                       # only GPU 0's two slots
    assert "GPU limit | 1" in (d.home / "MASTER.md").read_text()
    control(d, "g0", action="gpus", value=0)
    for k in (0, 1):
        pilot.run_once(d.home, sid, k, gpu=0, poll_s=0.1)
    d.step()
    jobs = d.jobs()
    assert sum(j["state"] == "done" for j in jobs.values()) == 2 and not any(j["state"] == "submitted" for j in jobs.values())
    assert all("0 GPUs" in j["reason"] for j in jobs.values() if j["state"] == "queued")
    control(d, "bad", action="gpus", value="lots")
    d.step()
    assert json.loads((d.home / "state" / "limits.json").read_text())["gpus"] == 0
    control(d, "g2", action="gpus", value=2)
    d.step()
    assert sum(j["state"] == "submitted" for j in d.jobs().values()) == 2   # the 1-GPU pilot's slots again


def test_pilot_packs_jobs_by_gpu_memory_up_to_the_per_gpu_limit(farm, monkeypatch):
    """No fixed jobs-per-GPU: an empty GPU first, then another job on a GPU while its memory is under half used and
    no job started on it in the last pack_settle_min (1 min here); never more than max_parallel jobs on ONE GPU (3 here, so 6 in all)."""
    d = farm
    d.cfg.update(pilot=True, pack_by_memory=True, pack_mem_frac=0.5, max_parallel=3, pack_settle_min=1, pilot_idle_min=0)
    monkeypatch.setenv("FAKE_KIT", str(ROOT / "eval" / "coarse_retrieval_v1.json"))
    now = [1_000_000.0]
    d.clock = lambda: now[0]
    drop_card(d, card(id="TEN", arms={f"a{i}": {"mode": "prior", "tag": i} for i in range(10)}, skip_smoke=True,
                      stop_after="screen", status="approved", approved_by="worker-01"))
    d.fake.gpu_mem = [0, 0]
    d.step()                                         # accepts the card and starts a pilot: 2 GPUs x 3 runner slots
    p = next(iter(json.loads((d.home / "state" / "pilots.json").read_text()).values()))
    assert p["slots"] == 6 and p["jpg"] == 3
    d.step()                                         # one job on each empty GPU, nothing stacked yet
    gpus = lambda: sorted(j["gpu_idx"][0] for j in d.jobs().values() if j["state"] == "submitted")
    assert gpus() == [0, 1]
    now[0] += 30
    d.step()
    assert gpus() == [0, 1]                          # just started: memory is not trusted yet
    assert any("just started" in (j.get("reason") or "") for j in d.jobs().values() if j["state"] == "queued")
    now[0] += 70
    d.fake.gpu_mem = [30000, 50000]                  # GPU 0 at 37%, GPU 1 at 61%
    d.step()
    assert gpus() == [0, 0, 1]
    now[0] += 70
    d.fake.gpu_mem = [45000, 50000]                  # both at least half full now
    d.step()
    assert gpus() == [0, 0, 1]
    assert any("at least 50% full" in (j.get("reason") or "") for j in d.jobs().values() if j["state"] == "queued")
    now[0] += 70
    d.fake.gpu_mem = [35000, 20000]                  # both under half: each GPU takes one more (one per GPU per pass)
    d.step()
    assert gpus() == [0, 0, 0, 1, 1]                 # GPU 0 is at its limit of 3
    now[0] += 70
    d.fake.gpu_mem = [10000, 10000]
    d.step()
    assert gpus() == [0, 0, 0, 1, 1, 1]              # GPU 1 reaches 3: 6 in all, 3 on each GPU
    now[0] += 70
    d.step()
    assert gpus() == [0, 0, 0, 1, 1, 1]              # memory is free, but each GPU is at its own limit
    assert any("free GPU slot" in (j.get("reason") or "") for j in d.jobs().values() if j["state"] == "queued")

    assert "Packing | another job on a GPU while its memory is under 50% used; at most 3 jobs at once on each GPU" in (d.home / "MASTER.md").read_text()
    env = (d.home / "results" / "p-ten-screen-a0-s0" / "env.txt").read_text()
    assert f"data workers {d.cfg['cpus_per_gpu'] // 3 - 2}" in env      # a GPU's CPUs shared by its 3 slots


def test_packing_without_a_memory_reading_keeps_one_job_per_gpu(farm, monkeypatch):
    d = farm
    d.cfg.update(pilot=True, pack_by_memory=True, max_parallel=5, pack_settle_min=0)
    monkeypatch.setenv("FAKE_KIT", str(ROOT / "eval" / "coarse_retrieval_v1.json"))
    drop_card(d, card(id="SIX", arms={f"a{i}": {"mode": "prior", "tag": i} for i in range(6)}, skip_smoke=True,
                      stop_after="screen", status="approved", approved_by="worker-01"))
    for _ in range(4):
        d.step()                                     # srun nvidia-smi is not faked: no reading
    on = [j for j in d.jobs().values() if j["state"] == "submitted"]
    assert sorted(j["gpu_idx"][0] for j in on) == [0, 1]
    assert any("could not be read" in (j.get("reason") or "") for j in d.jobs().values() if j["state"] == "queued")


CROWDED_OOM = ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB. GPU 0 has a total capacity of 79.14 GiB "
               "of which 2.84 GiB is free. Process 3195619 has 55.11 GiB memory in use. Including non-PyTorch memory, this "
               "process has 21.18 GiB memory in use. Of the allocated memory 14.64 GiB is allocated by PyTorch")


def test_crowded_oom_reads_who_held_the_memory():
    assert collect.crowded_oom(CROWDED_OOM) == (55.1, 21.18)
    own = CROWDED_OOM.replace("Process 3195619 has 55.11", "Process 3195619 has 5.11")
    assert collect.crowded_oom(own) is None                       # the job itself was the big one
    assert collect.crowded_oom("RuntimeError: CUDA out of memory. Tried to allocate 2 GiB") is None


def _pilot_job(d, jid, state, **kw):
    j = dict(job_id=jid, card_id="C", stage="screen", arm=jid, seed=0, state=state, attempt=1, pilot="P1", slot=0,
             gpu_idx=[0], submitted_at=100.0, started_at=100.0, history=[], **kw)
    d.save_job(j)
    return j


def test_oom_caused_by_a_neighbour_on_the_gpu_runs_again_on_a_gpu_of_its_own(farm):
    d = farm
    d.clock = lambda: 1000.0
    _pilot_job(d, "big", "running")
    j = _pilot_job(d, "small", "running")
    out = d.home / "results" / "small"
    out.mkdir(parents=True)
    (out / "train.log").write_text(f"== paramfarm small attempt 1 x\n{CROWDED_OOM}\n== exit 1\n")
    d.ended(j, {"state": "FAILED"})
    assert j["state"] == "queued" and j["solo"] is True
    assert "big on the same GPU held 55.1 GiB" in j["note"] and "GPU of its own" in j["note"]
    # already alone and out of memory again: it is the job's own fault now
    j.update(state="running", attempt=2, pilot="P1", gpu_idx=[0], started_at=1000.0)
    (out / "train.log").write_text(f"== paramfarm small attempt 2 x\n{CROWDED_OOM}\n== exit 1\n")
    d.ended(j, {"state": "FAILED"})
    assert j["state"] == "oom"
    # no other farm job on that GPU (the other processes were the job's own workers): oom as before
    k = _pilot_job(d, "lonely", "running", )
    k["gpu_idx"] = [1]
    out = d.home / "results" / "lonely"
    out.mkdir(parents=True)
    (out / "train.log").write_text(f"== paramfarm lonely attempt 1 x\n{CROWDED_OOM}\n== exit 1\n")
    d.ended(k, {"state": "FAILED"})
    assert k["state"] == "oom" and not k.get("solo")


SELF_OOM = ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 30.43 GiB. GPU 0 has a total capacity of 79.14 GiB "
            "of which 24.51 GiB is free. Including non-PyTorch memory, this process has 40.47 GiB memory in use. Process 3907 "
            "has 8.21 GiB memory in use. Of the allocated memory 14.64 GiB is allocated by PyTorch")


def test_own_oom_need_is_what_the_job_held_plus_what_it_asked_for():
    assert collect.own_oom_need(SELF_OOM) == 70.9
    assert collect.own_oom_need("RuntimeError: CUDA out of memory") is None


def test_oom_the_job_caused_itself_runs_again_alone_with_the_memory_it_asked_for(farm):
    d = farm
    d.clock = lambda: 1000.0
    j = _pilot_job(d, "grower", "running")
    out = d.home / "results" / "grower"
    out.mkdir(parents=True)
    (out / "train.log").write_text(f"== paramfarm grower attempt 1 x\n{SELF_OOM}\n== exit 1\n")
    d.ended(j, {"state": "FAILED"})
    assert j["state"] == "queued" and j["solo"] is True and j["oom_need_gib"] == 72.4
    assert "on its own" in j["note"] and d.predict_gib(j, {}) == 72.4
    j.update(state="running", attempt=2, pilot="P1", gpu_idx=[0], started_at=1000.0)
    d.ended(j, {"state": "FAILED"})                  # again: a real oom, no endless retries
    assert j["state"] == "oom"
    # more than a whole GPU: no retry
    k = _pilot_job(d, "huge", "running")
    out = d.home / "results" / "huge"
    out.mkdir(parents=True)
    (out / "train.log").write_text(f"== x\n{SELF_OOM.replace('30.43', '60.43')}\n== exit 1\n")
    d.ended(k, {"state": "FAILED"})
    assert k["state"] == "oom"


def test_a_solo_job_gets_an_empty_gpu_and_nothing_joins_it(farm, monkeypatch):
    d = farm
    d.cfg.update(pilot=True, pack_by_memory=True, pack_mem_frac=0.5, max_parallel=5, pack_settle_min=1, pilot_idle_min=0)
    monkeypatch.setenv("FAKE_KIT", str(ROOT / "eval" / "coarse_retrieval_v1.json"))
    now = [1_000_000.0]
    d.clock = lambda: now[0]
    drop_card(d, card(id="SOLO", arms={f"a{i}": {"mode": "prior", "tag": i} for i in range(4)}, skip_smoke=True,
                      stop_after="screen", status="approved", approved_by="worker-01"))
    d.fake.gpu_mem = [0, 0]
    d.step()                                         # accept, queue, start the pilot
    first = sorted(d.jobs().values(), key=master.queue_key)[0]
    first["solo"] = True
    d.save_job(first)
    d.step()
    on = lambda: {j["job_id"]: j["gpu_idx"][0] for j in d.jobs().values() if j["state"] == "submitted"}
    assert len(on()) == 2 and first["job_id"] in on()
    solo_gpu = on()[first["job_id"]]
    now[0] += 120
    d.fake.gpu_mem = [10000, 10000]                  # both GPUs nearly empty: only the other one takes more jobs
    d.step()
    now[0] += 120
    d.step()
    assert list(on().values()).count(solo_gpu) == 1 and len(on()) == 4


def test_ckpt_sweep_removes_only_short_finished_runs(farm):
    d = farm
    now = 100_000.0
    d.clock = lambda: now
    def mk(jid, state, secs, ended=now - 3600):
        j = _pilot_job(d, jid, state)
        j.update(started_at=ended - secs, ended_at=ended)
        d.save_job(j)
        (d.home / "ckpt" / jid).mkdir(parents=True, exist_ok=True)
        (d.home / "ckpt" / jid / "w.pt").write_text("x")
    mk("short-done", "done", 1800)
    mk("short-broken", "broken", 600)
    mk("long-done", "done", 6 * 3600)
    mk("short-oom", "oom", 600)
    mk("just-ended", "done", 600, ended=now - 60)
    mk("short-running", "running", 600)
    assert d.sweep_ckpt() == 2
    gone = lambda jid: not (d.home / "ckpt" / jid).exists()
    assert gone("short-done") and gone("short-broken")
    assert not any(gone(x) for x in ("long-done", "short-oom", "just-ended", "short-running"))
    assert d.sweep_ckpt() == 0                        # at most once in 10 minutes
    d.cfg["ckpt_sweep_max_h"] = 0
    d._last_sweep = 0
    assert d.sweep_ckpt() == 0


def test_dismiss_takes_a_replaced_failure_off_needs_attention(farm):
    d = farm
    _pilot_job(d, "old-crash", "broken", note="crashed: ImportError: cannot import name 'helper'")
    _pilot_job(d, "still-running", "running")
    d.publish({})
    assert "old-crash" in (d.home / "MASTER.md").read_text().split("## Running now")[0]
    control(d, "c1", action="dismiss", job="still-running")
    control(d, "c2", action="dismiss", job="old-crash")
    d.ingest_control()
    assert not d.jobs()["still-running"].get("dismissed")
    assert d.jobs()["old-crash"]["dismissed"]["by"] == "worker-01"
    d.publish({})
    assert "old-crash" not in (d.home / "MASTER.md").read_text().split("## Running now")[0]


def _dev_frames(d, n=24):
    """A fake week1_d1: metadata.csv of n frames spread over ~3 km, and an (empty) devcomp_map folder."""
    import random
    root = d.home / "data" / "week1_d1" / "images"
    root.mkdir(parents=True)
    rng = random.Random(0)
    cols = ["filename", "lat_gtruth", "lon_gtruth", "alt", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx", "cam_cy",
            "cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3"]
    rows = [",".join(cols)] + [",".join([f"{i:06d}.png", f"{19.03 + rng.uniform(0, 0.03):.7f}", f"{73.02 + rng.uniform(0, 0.03):.7f}",
                                         "250", "10", "0", "0", "200", "200", "160", "128", "-0.26", "0", "0", "0", "0"])
                                for i in range(n)]
    (root / "metadata.csv").write_text("\n".join(rows) + "\n")
    (d.home / "data" / "devcomp_map").mkdir(parents=True)
    sets = yaml.safe_load((d.app / "datasets.yaml").read_text())
    sets.update(week1_d1={"path": "$FARM/data/week1_d1", "about": "dev"}, devcomp_map={"path": "$FARM/data/devcomp_map", "about": "map"})
    (d.app / "datasets.yaml").write_text(yaml.safe_dump(sets))
    d.fake.env["FAKE_DEV_CSV"] = str(root / "metadata.csv")
    return root / "metadata.csv"


def test_dev_kit_keeps_the_truth_on_the_farm(tmp_path):
    from paramfarm.kit import devset
    rules = score.load_kit(ROOT)["rules"]
    rows = [dict(filename=f"{i}.png", lat_gtruth=19.03 + i * 1e-3, lon_gtruth=73.02, **{k: 1.0 for k in devset.CAMERA})
            for i in range(10)]
    dev = devset.build(rows, rules)
    assert devset.build(rows, rules) == dev                       # the priors are fixed
    for q in dev["queries"].values():
        assert 0 < score.metres(q["gt"], q["prior"]) <= rules["candidate_radius_m"]
        near = min(score.metres(v[:2], q["gt"]) for v in dev["tiles"].values())
        assert near <= rules["tile_size_m"] / 2 ** 0.5 + 1      # the grid always has a hit tile
    pub = json.dumps(devset.public(dev))
    assert "gt" not in pub and str(rows[3]["lat_gtruth"]) not in pub
    both = devset.merged(score.load_kit(ROOT), dev)
    assert len(both["queries"]) == 808 + 10 and both["regions"][-1] == "devcomp"


def test_dev_frames_gate_the_verdict(farm):
    """A card with pass_rule.dev passes only if it also gains on the development frames; the dev baseline is the
    baseline.yaml dev_job run."""
    d = farm
    _dev_frames(d)
    sets = FT_SETS + ["week1_d1", "devcomp_map"]
    drop_card(d, card(id="BASE", config={"mode": "prior"}, seeds=[0], datasets=sets, skip_smoke=True, stop_after="screen",
                      pass_rule=dict(metric="R@1", threshold=-1.0, seeds=1, eval_set="test"), status="approved", approved_by="worker-01"))
    run_until_idle(d)
    base = d.jobs()["p-base-screen-base-s0"]
    assert base["summary"]["recall"]["dev"]["n"] == 24 and json.loads((d.home / "jobs" / base["job_id"] / "job.json").read_text())["dev_kit"]
    assert "dev R@1" in base["note"]
    job = json.loads((d.home / "jobs" / base["job_id"] / "job.json").read_text())
    assert all("gt" not in q for q in job["dev_kit"]["queries"].values())
    (d.app / "baseline.yaml").write_text("coarse_retrieval: {site: param, job: p-base-screen-base-s0, dev_job: p-base-screen-base-s0}\n")

    rule = dict(metric="R@1", threshold=0.02, seeds=1, eval_set="test", dev={"metric": "R@1", "threshold": 0.02})
    drop_card(d, card(id="GATE", arms={"both": {"mode": "oracle"}, "test_only": {"mode": "oracle", "dev_mode": "prior"}},
                      seeds=[0], datasets=sets, skip_smoke=True, stop_after="screen", pass_rule=rule, status="approved", approved_by="worker-01"))
    drop_card(d, card(id="NODEV", config={"mode": "oracle", "tag": 2}, seeds=[0], skip_smoke=True, stop_after="screen",
                      pass_rule=rule, status="approved", approved_by="worker-01"))
    run_until_idle(d)
    assert d.cards()["NODEV"]["status"] == "rejected" and "needs datasets week1_d1" in d.cards()["NODEV"]["errors"][0]
    drop_card(d, card(id="OLDREL", config={"mode": "oracle", "tag": 3}, seeds=[0], datasets=sets, code_release="old",
                      skip_smoke=True, stop_after="screen", pass_rule=rule, status="approved", approved_by="worker-01"))
    d.ingest_cards()
    assert d.cards()["OLDREL"]["status"] == "rejected" and "old does not" in " ".join(d.cards()["OLDREL"]["errors"])
    v = d.cards()["GATE"]["verdicts"]["screen"]
    assert v["both"][0] == "pass" and v["both"][2] > 0.02
    assert v["test_only"][0] == "fail" and v["test_only"][1] > 0.02 and v["test_only"][2] == 0.0   # test gained, dev did not
    text = (d.home / "MASTER.md").read_text()
    assert "Dev R@1" in text and "test_only fail (+" in text and ", dev +0.000)" in text


def test_dev_rule_without_dev_scores_says_so():
    rule = dict(metric="R@1", threshold=0.0, seeds=1, eval_set="test", dev={"metric": "R@1", "threshold": 0.0})
    s = {"recall": {"test": {"R@1": 0.5}}, "delta_vs_baseline": {"R@1": {"test": {"mean": 0.1}}}}
    assert collect.verdict([s], rule) == ("no-dev-result", 0.1, None)
    s["recall"]["dev"] = {"R@1": 0.2}
    assert collect.verdict([s], rule)[0] == "no-dev-baseline"
    s["delta_vs_baseline"]["R@1"]["dev"] = {"mean": -0.01}
    assert collect.verdict([s], rule) == ("fail", 0.1, -0.01)
    assert collect.verdict([s], {**rule, "dev": {"metric": "R@1", "threshold": -0.02}}) == ("pass", 0.1, -0.01)


def test_packing_by_predicted_memory_fills_a_gpu_without_waiting(farm, monkeypatch):
    """A card whose earlier runs recorded their peak memory is packed by that prediction: jobs join a GPU at once (no settle
    wait, several per pass) until the predicted memory would pass pack_fit_frac of the GPU; max_parallel still caps it."""
    d = farm
    d.cfg.update(pilot=True, pack_by_memory=True, max_parallel=5, pack_settle_min=5, pilot_idle_min=0, pack_fit_frac=0.9)
    monkeypatch.setenv("FAKE_KIT", str(ROOT / "eval" / "coarse_retrieval_v1.json"))
    need = {"v": 20.0}                               # predicted GiB per job; the fake GPUs have 80 GiB (72 usable)
    monkeypatch.setattr(d, "predict_gib", lambda j, jobs=None: need["v"])
    drop_card(d, card(id="TEN", arms={f"a{i}": {"mode": "prior", "tag": i} for i in range(12)}, skip_smoke=True,
                      stop_after="screen", status="approved", approved_by="worker-01"))
    d.fake.gpu_mem = [0, 0]
    d.step()
    d.step()
    gpus = lambda: sorted(j["gpu_idx"][0] for j in d.jobs().values() if j["state"] == "submitted")
    assert gpus().count(0) == 3 and gpus().count(1) == 3      # 3 x 20 GiB fits 72, a 4th would not
    assert any("memory is full" in (j.get("reason") or "") for j in d.jobs().values() if j["state"] == "queued")
    need["v"] = 10.0                                  # smaller jobs: 7 would fit, so the limit of 5 per GPU decides
    d.step()
    assert gpus().count(0) == 5 and gpus().count(1) == 5


def test_card_estimates_memory_and_the_board_logs_submitter_time_and_memory(farm):
    d = farm
    ok = card(id="VR", est_vram_gib=12, submitter="worker-07")
    assert C.check_card(ok, d.app) == []
    assert any("est_vram_gib" in e for e in C.check_card(dict(ok, est_vram_gib=90), d.app))
    drop_card(d, dict(ok, skip_smoke=True, stop_after="screen", status="approved", approved_by="worker-01", est_gpu_h=0.5))
    d.cfg.update(pilot=True, pack_by_memory=False, max_gpus=0)         # nothing starts: the job stays in the waiting list
    d.step()
    j = next(iter(d.jobs().values()))
    assert j["est_vram_gib"] == 12 and j["submitter"] == "worker-07"
    assert j["pred_vram_gib"] == round(12 * 1.3 + 1.5, 1)
    text = (d.home / "MASTER.md").read_text()
    assert "by worker-07, about 0.5 A100-hours, about 17 GB on an A100 80GB" in text
    header, row = (d.home / "master.csv").read_text().splitlines()[:2]
    assert "submitter" in header and "pred_vram_gib" in header and "worker-07" in row


def test_without_a_job_time_limit_a_job_runs_until_its_pilot_ends(farm, monkeypatch):
    d = farm
    d.cfg.update(pilot=True, pack_by_memory=False, job_time_limit=False)
    monkeypatch.setenv("FAKE_KIT", str(ROOT / "eval" / "coarse_retrieval_v1.json"))
    drop_card(d, card(id="NL", skip_smoke=True, stop_after="screen", status="approved", approved_by="worker-01", est_gpu_h=0.5))
    d.step()
    d.step()
    j = next(iter(d.jobs().values()))
    p = next(iter(json.loads((d.home / "state" / "pilots.json").read_text()).values()))
    assert j["time_limit_s"] >= p["end_ts"] - d.clock() - 130 and j["time_limit_s"] > 0.5 * 3 * 3600 + 900
    spec = json.loads((d.home / "jobs" / j["job_id"] / "job.json").read_text())
    assert spec["est_gpu_h"] >= j["time_limit_s"] / 3600 - 0.01 and j["est_gpu_h"] == 0.5      # the release may train until the pilot ends


def test_retry_runs_again_a_finished_job_that_stopped_on_its_time_budget(farm):
    d = farm
    drop_card(d, card(id="CUT", skip_smoke=True, stop_after="screen", status="approved", approved_by="worker-01"))
    d.step()
    j = next(iter(d.jobs().values()))
    j["state"] = "done"
    j["summary"] = {"throughput": {"stopped": "budget", "steps_done": 219, "steps_planned": 300}}
    d.save_job(j)
    assert d.control({"action": "retry", "job": j["job_id"], "by": "worker-01"}) == "queued again"
    assert d.jobs()[j["job_id"]]["state"] == "queued"
    j = d.jobs()[j["job_id"]]
    j["state"] = "done"
    j["rerun_done"] = True                         # the farm queued it once on its own already; no second automatic run
    j["summary"] = {"throughput": {"stopped": "plan", "steps_done": 300, "steps_planned": 300}}
    d.save_job(j)
    assert "stopped early" in d.control({"action": "retry", "job": j["job_id"], "by": "worker-01"})   # a full run is left alone


def test_a_run_cut_short_by_its_time_budget_is_queued_again_once_on_its_own(farm):
    d = farm
    drop_card(d, card(id="AUTO", skip_smoke=True, stop_after="screen", status="approved", approved_by="worker-01"))
    d.step()
    j = next(iter(d.jobs().values()))
    j["state"] = "done"
    j["summary"] = {"throughput": {"stopped": "budget", "steps_done": 219, "steps_planned": 300}}
    j["ended_at"] = d.clock() - 20 * 3600            # ended long ago: old history is left alone
    d.save_job(j)
    d.advance()
    assert d.jobs()[j["job_id"]]["state"] == "done"
    j["ended_at"] = d.clock() - 3600
    d.save_job(j)
    d.advance()
    j = d.jobs()[j["job_id"]]
    assert j["state"] == "queued" and j["rerun_done"] is True
    j["state"] = "done"
    j["summary"] = {"throughput": {"stopped": "budget", "steps_done": 250, "steps_planned": 300}}
    j["ended_at"] = d.clock() - 60
    d.save_job(j)
    d.advance()
    assert d.jobs()[j["job_id"]]["state"] == "done"      # only once


@pytest.mark.parametrize("pilot_mode", [False, True])
def test_a_card_on_hold_starts_nothing_and_shows_in_its_own_board_section(farm, monkeypatch, pilot_mode):
    d = farm
    d.cfg.update(pilot=pilot_mode, pack_by_memory=False, max_gpus=0)          # nothing launches yet
    monkeypatch.setenv("FAKE_KIT", str(ROOT / "eval" / "coarse_retrieval_v1.json"))
    drop_card(d, card(id="HOLDME", arms={"a": {"mode": "prior", "tag": 1}, "b": {"mode": "prior", "tag": 2}}, skip_smoke=True,
                      stop_after="screen", status="approved", approved_by="worker-01", submitter="worker-07"))
    d.step()
    assert {j["state"] for j in d.jobs().values()} == {"queued"}
    assert d.control({"action": "hold", "card": "HOLDME", "value": "uses the six-band map", "by": "worker-01"}) == "on hold"
    d.cfg["max_gpus"] = 2
    for _ in range(3):
        d.step()
    assert {j["state"] for j in d.jobs().values()} == {"queued"}              # held: nothing started
    assert all("raise an issue" in (j.get("reason") or "") for j in d.jobs().values())
    text = (d.home / "MASTER.md").read_text()
    assert "## On hold due to PS change (1)" in text and "uses the six-band map" in text
    assert "| HOLDME | worker-07 | 2 | 0 | 0 |" in text
    assert "## Waiting (0)" in text                                           # held jobs are not in the waiting list
    assert d.control({"action": "unhold", "card": "HOLDME", "by": "worker-01"}) == "off hold"
    assert d.control({"action": "unhold", "card": "HOLDME", "by": "worker-01"}) == "card is not on hold"
    for _ in range(3):
        d.step()
    assert any(j["state"] != "queued" for j in d.jobs().values())             # off hold: jobs start
    assert "## On hold" not in (d.home / "MASTER.md").read_text()


def test_a_long_log_still_shows_how_the_attempt_ended(farm):
    """The attempt's header line may be thousands of lines up in a long train.log; the exit code is still found,
    from the pilot slot's done.json or from the whole log."""
    d = farm
    j = {"job_id": "p-long-screen-a-s0", "attempt": 1}
    out = d.home / "results" / j["job_id"]
    out.mkdir(parents=True)
    body = "\n".join(f"{{'step': {i}}}" for i in range(2000))
    (out / "train.log").write_text(f"== paramfarm {j['job_id']} attempt 1 on n GPU 0 (pilot 9 slot 1) at t\n{body}\n== exit 0 at t\n")
    assert d.own_exit(j) == 0
    j.update(pilot="9", slot=1)
    slot = pilot.slot_dir(d.home, "9", 1)
    slot.mkdir(parents=True)
    (slot / "done.json").write_text(json.dumps({"token": d.token(j), "rc": 3}))
    assert d.own_exit(j) == 3                        # the slot's record comes first
