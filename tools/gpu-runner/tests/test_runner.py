"""No servers, GPUs or network: outputs below are copied from the real servers."""
import pytest
import yaml

from gpu_runner import jobs as J, plan as P, runner as R, service as V, slots as S
from gpu_runner.bridge import Bridge

A100 = {"name": "a100", "kind": "direct", "root": "IITM15/xterra", "speed": 1.0, "margin_gib": 3.0, "min_disk_gib": 50}
H100 = {"name": "h100", "kind": "slurm", "root": "IITM15/xterra", "partition": "gpu", "speed": 1.0, "margin_gib": 2.0, "min_disk_gib": 50,
        "max_hours": 36, "mem": "64G", "slices": {"10gb": {"vram_gib": 10, "speed": 0.2}, "20gb": {"vram_gib": 20, "speed": 0.4},
                                                  "40gb": {"vram_gib": 40, "speed": 0.6}}}
RUDRA = {"name": "rudra", "kind": "slurm", "root": "IITM15/xterra", "partition": "gpu", "vram_gib": 80, "speed": 1.0, "margin_gib": 2.0,
         "min_disk_gib": 50, "max_hours": 96, "mem": "0", "cpus_per_gpu": 22}
KAGGLE = {"name": "kaggle", "kind": "estimate", "vram_gib": 15, "speed": 0.2, "max_hours": 1}

SMI = "0, NVIDIA A100-PCIE-40GB, 40960, 27383, 99\n3, NVIDIA A100-PCIE-40GB, 40960, 3646, 100\n"
H100_NODE = ("NodeName=resaisrv CPUAlloc=92 CPUTot=192 Gres=mig:20gb:5,mig:40gb:1,mig:10gb:1 GresDrain=N/A "
             "GresUsed=gpu:0,mig:20gb:5(IDX:0-4),mig:40gb:1(IDX:5),mig:10gb:0(IDX:N/A) State=MIXED Partitions=gpu ")
RUDRA_NODES = (
    "NodeName=rpgpu005 CPUAlloc=0 CPUTot=48 Gres=gpu:2 GresUsed=gpu:0 OS=Linux 4.18 #1 SMP State=IDLE Partitions=gpu \n"
    "NodeName=rpgpu008 CPUAlloc=8 CPUTot=48 Gres=gpu:2 GresUsed=gpu:1 State=MIXED Partitions=gpu \n"
    "NodeName=rpgpu014 CPUAlloc=48 CPUTot=48 Gres=gpu:2 GresUsed=gpu:2 State=ALLOCATED Partitions=gpu \n"
    "NodeName=rpgpu006 CPUAlloc=0 CPUTot=48 Gres=gpu:2 GresUsed=gpu:0 State=IDLE+RESERVED Partitions=gpu \n"
    "NodeName=rpgpu001 CPUAlloc=0 CPUTot=48 Gres=gpu:2 GresUsed=gpu:0 State=IDLE+DRAIN Partitions=gpu \n"
    "NodeName=rpcn001 CPUAlloc=0 CPUTot=48 Gres=(null) GresUsed= State=IDLE Partitions=cpu \n")


def card(**kw):
    return {"goal": "g", "submitter": "w", "code": "code", "command": "python run.py", "est_hours": 1.0, "est_vram_gib": 8, **kw}


class FakeT:
    """Stands in for one server: answers by matching the script, and records what was done."""

    def __init__(self, gpu_out="", launch_rc=0):
        self.gpu_out, self.launch_rc = gpu_out, launch_rc
        self.scripts, self.files, self.up = [], {}, []

    def sh(self, script, timeout=120):
        self.scripts.append(script)
        if script.startswith("nvidia-smi") or script.startswith("scontrol"):
            return 0, self.gpu_out, ""
        if "df -BG" in script:
            return 0, "667G\n", ""
        if "flock" in script:
            return (self.launch_rc, "4242\n" if self.launch_rc == 0 else "free=1 held=0", "")
        if "sbatch --parsable" in script:
            return 0, "9001\n", ""
        return 0, "", ""

    def put(self, path, data):
        self.files[path] = data.decode()

    def upload(self, local, remote):
        self.up.append((str(local), remote))

    def download(self, remote, local, excludes=None, max_size=None):
        pass


def test_a100_reports_free_vram_and_lowers_speed_when_busy():
    slots = S.parse_nvidia(SMI, A100)
    assert [s.slot for s in slots] == ["0", "3"]
    assert slots[0].free_gib == 26.7 and slots[0].util == 99 and slots[0].speed == pytest.approx(0.41, abs=0.01)


def test_h100_counts_free_mig_slices_only():
    slots = S.slurm_slots(H100_NODE, H100)
    assert [(s.slot, s.units, s.free_gib) for s in slots] == [("mig:10gb", 1, 10.0)]


MIG_TABLE = """
|  0    3   0   0  |           17901MiB / 20096MiB    | 30      0 |  2   0    2    0    2 |
|                  |                 2MiB / 32767MiB  |           |                       |
|  0   13   0   3  |            7083MiB /  9984MiB    | 14      0 |  1   0    1    0    1 |
|  1    1   0   0  |           34227MiB / 40448MiB    | 46      0 |  3   0    3    0    3 |
"""


def test_a_slice_slurm_calls_free_can_hold_a_program_started_outside_slurm():
    assert S.parse_mig_table(MIG_TABLE) == [(17901, 20096), (7083, 9984), (34227, 40448)]
    slots = S.apply_real_memory(S.slurm_slots(H100_NODE, H100), S.parse_mig_table(MIG_TABLE), H100)
    assert slots[0].slot == "mig:10gb" and slots[0].free_gib == 2.8 and not slots[0].idle
    table = P.rows(card(est_vram_gib=2), {"h100": slots}, {"h100": H100}, 2)
    assert not table[0].ok and "best free is 2.8" in table[0].why


def test_rudra_skips_reserved_drained_full_and_cpu_nodes_and_puts_idle_first():
    slots = S.slurm_slots(RUDRA_NODES, RUDRA)
    assert [(s.slot, s.units, s.idle) for s in slots] == [("rpgpu005", 2, True), ("rpgpu008", 1, False)]


def test_quota_counts_not_the_size_of_the_shared_disk():
    assert S.parse_lfs_quota("/scratch 900000000 1073741824 1073741824 - 5 0 0 -") == pytest.approx(165.7, abs=0.05)
    assert S.parse_lfs_quota("/scratch 900000000* 1073741824 1073741824 - 5 0 0 -") == pytest.approx(165.7, abs=0.05)
    assert S.parse_lfs_quota("") is None
    assert S.parse_lfs_quota("/scratch 100 0 0 - 5 0 0 -") is None


def test_plan_refuses_what_cannot_fit_and_says_how_many_bots_can():
    c = card(est_vram_gib=None, bots=8192, vram_per_bot_mib=2, vram_base_gib=2)
    need = P.vram_need(c)
    assert need == pytest.approx(18)
    scan = {"a100": S.parse_nvidia("3, A100, 40960, 3646, 100\n", A100)}
    table = P.rows(c, scan, {"a100": A100}, need)
    assert not table[0].ok and P.recommend(table) is None
    text = P.explain_refusal(c, table, need)
    assert "bots: " not in text or "Set `bots:" not in text  # 3.6 GiB free - 2 margin - 2 base: no bot count fits
    assert "no bot count fits" in text
    scan = {"a100": S.parse_nvidia("0, A100, 40960, 16384, 0\n", A100)}
    table = P.rows(c, scan, {"a100": A100}, need)
    assert "Set `bots: 4096`" in P.explain_refusal(c, table, need)


def test_a_cpu_job_that_cannot_start_is_told_about_cores_not_vram():
    row = type("R", (), {"runnable": True, "server": "a100", "why": "needs 8 free CPU cores, has 0", "free_gib": None})
    text = P.explain_refusal({"gpus": 0, "cpus": 8}, [row], None)
    assert "lower cpus" in text and "est_vram_gib" not in text


def test_plan_recommends_the_fastest_and_marks_kaggle_estimate_only():
    scan = {"a100": S.parse_nvidia(SMI, A100), "rudra": S.slurm_slots(RUDRA_NODES, RUDRA), "h100": S.slurm_slots(H100_NODE, H100)}
    servers = {"a100": A100, "rudra": RUDRA, "h100": H100, "kaggle": KAGGLE}
    table = P.rows(card(est_hours=2), scan, servers, 8)
    assert P.recommend(table).server == "rudra"
    k = [r for r in table if r.server == "kaggle"][0]
    assert not k.runnable and "avoid" in k.why


def test_account_at_its_job_limit_waits_instead_of_failing(tmp_path):
    srv = {**RUDRA, "max_jobs": 10}
    t = FakeT(gpu_out=RUDRA_NODES)
    inner = t.sh
    t.sh = lambda s, timeout=120: (0, "10\n", "") if "squeue" in s else inner(s, timeout)
    with pytest.raises(S.AtJobLimit):
        S.discover(srv, t)
    svc = _svc(tmp_path, {"rudra": srv}, {"rudra": t})
    job = svc.ledger.add(card())
    assert not svc.start(job, {"rudra": S.AtJobLimit("account has 10 of 10 allowed jobs")})
    assert job["state"] == "queued" and "10 of 10" in job["note"] and "unreachable" not in job["note"]
    t.sh = lambda s, timeout=120: (0, "9\n", "") if "squeue" in s else inner(s, timeout)
    assert S.discover(srv, t)


def test_unreachable_server_is_reported_not_fatal():
    table = P.rows(card(), {"rudra": RuntimeError("not connected")}, {"rudra": RUDRA}, 8)
    assert "unreachable" in table[0].why


def test_sbatch_uses_job_name_slice_and_node():
    job = {"id": "xterra_1001", "card": card()}
    mig = R.render_sbatch(job, H100, S.Slot("h100", "mig:20gb", "H100", 20, 20))
    assert "--job-name=xterra_1001" in mig and "--gres=mig:20gb:1" in mig and "--mem=64G" in mig and "nodelist" not in mig
    gpu = R.render_sbatch(job, RUDRA, S.Slot("rudra", "rpgpu005", "A100", 80, 80))
    assert "--gres=gpu:1" in gpu and "--nodelist=rpgpu005" in gpu and "--mem=0" in gpu
    assert "--time=03:15:00" in gpu


def test_time_limit_stays_within_the_server_limit():
    assert R.time_limit({"est_hours": 100}, H100) == "36:00:00"


def test_run_script_stays_in_its_folder_and_catches_oom():
    text = R.render_run({"id": "xterra_1001", "card": card(setup="uv sync")}, A100, "export CUDA_VISIBLE_DEVICES=2")
    assert 'WS="$HOME/IITM15/xterra/xterra_1001"' in text and 'TMPDIR="$WS/tmp"' in text
    assert "CUDA_VISIBLE_DEVICES=2" in text and "uv sync && python run.py" in text and "OutOfMemoryError" in text


def test_card_without_memory_is_refused(tmp_path):
    (tmp_path / "code").mkdir()
    assert any("memory" in e for e in J.check_card(card(est_vram_gib=None), tmp_path))
    assert J.check_card(card(), tmp_path) == []
    assert J.check_card(card(est_vram_gib=None, bots=10, vram_per_bot_mib=1), tmp_path) == []


def test_jobs_are_numbered_and_survive_a_restart(tmp_path):
    l = J.Ledger(tmp_path / "j.json")
    assert l.add(card())["id"] == "xterra_1001" and l.add(card())["id"] == "xterra_1002"
    assert J.Ledger(tmp_path / "j.json").add(card())["id"] == "xterra_1003"


def test_two_processes_do_not_lose_each_others_jobs_or_states(tmp_path):
    a, b = J.Ledger(tmp_path / "j.json"), J.Ledger(tmp_path / "j.json")
    ja = a.add(card())
    jb = b.add(card())
    assert (ja["id"], jb["id"]) == ("xterra_1001", "xterra_1002")   # b sees a's number even though it loaded first
    a.set(ja, state="done")
    b.set(jb, state="running")      # b has an old copy of a's job and must not undo "done"
    a.set(ja, note="x")
    fresh = J.Ledger(tmp_path / "j.json")
    assert fresh.jobs["xterra_1001"]["state"] == "done" and fresh.jobs["xterra_1002"]["state"] == "running"
    assert fresh.jobs["xterra_1001"]["note"] == "x"
    b.set(jb, state="done")
    assert a.seen(None, "nope") is False


def _svc(tmp_path, servers, ts):
    (tmp_path / "code").mkdir(exist_ok=True)
    return V.Service(servers=servers, ledger=J.Ledger(tmp_path / "j.json"), transports=ts, repo=tmp_path)


def test_gpu_conflict_moves_on_to_the_next_gpu(tmp_path):
    t = FakeT(gpu_out="0, A100, 40960, 30000, 0\n1, A100, 40960, 20000, 0\n")
    calls = []

    def sh(script, timeout=120, inner=t.sh):
        if "flock" in script:
            calls.append(script)
            return (R.CONFLICT, "free=1 held=0", "") if len(calls) == 1 else (0, "4242\n", "")
        return inner(script, timeout)

    t.sh = sh
    svc = _svc(tmp_path, {"a100": A100}, {"a100": t})
    job = svc.ledger.add(card())
    assert svc.start(job) and job["state"] == "running" and job["pid"] == "4242" and job["slot"] == "1"
    assert len(calls) == 2


def test_a_job_nothing_can_take_stays_queued_with_the_reason(tmp_path):
    t = FakeT(gpu_out="0, A100, 40960, 3000, 0\n")
    svc = _svc(tmp_path, {"a100": A100}, {"a100": t})
    job = svc.ledger.add(card())
    assert not svc.start(job) and job["state"] == "queued" and "Nothing can take" in job["note"]
    assert not t.up


def test_oom_result_is_reported_as_oom(tmp_path):
    t = FakeT()
    t.sh = lambda s, timeout=120: (0, '{"exit": 1, "reason": "oom", "wall_s": 5, "peak_vram_gib": 7}', "")
    got = R.poll({"id": "xterra_1", "state": "running", "pid": "1"}, A100, t)
    assert got["state"] == "oom" and "fewer bots" in got["note"]


def test_slurm_success_with_a_late_result_file_is_not_a_failure():
    t = FakeT()
    answers = {"sacct": "COMPLETED|0:0|None\n"}
    t.sh = lambda s, timeout=120: (0, answers["sacct"] if "sacct" in s else "", "")
    job = {"id": "xterra_1", "state": "running", "slurm_id": "5"}
    assert R.poll(job, RUDRA, t)["state"] == "done"
    answers["sacct"] = "FAILED|1:0|None\n"
    got = R.poll(job, RUDRA, t)
    assert got["state"] == "failed" and "FAILED" in got["note"]


def test_measured_peak_replaces_the_guess(tmp_path):
    l = J.Ledger(tmp_path / "j.json")
    j = l.add(card())
    l.set(j, result={"peak_vram_gib": 21.0}, state="done")
    assert P.vram_need(card(), l.prior_peak(card())) == 21.0


def test_bridge_takes_each_card_once_and_refuses_a_bad_one(tmp_path):
    (tmp_path / "jobs").mkdir()
    (tmp_path / "control").mkdir()
    (tmp_path / "jobs" / "good.yaml").write_text(yaml.safe_dump(card()))
    (tmp_path / "jobs" / "bad.yaml").write_text(yaml.safe_dump({"goal": "x"}))
    t = FakeT(gpu_out="0, A100, 40960, 30000, 0\n")
    svc = _svc(tmp_path, {"a100": A100}, {"a100": t})
    b = Bridge(svc, use_git=False)
    b.step()
    b.step()
    states = sorted(j["state"] for j in svc.ledger.jobs.values())
    assert states == ["refused", "running"] and len(svc.ledger.jobs) == 2
    board = (tmp_path / "BOARD.md").read_text()
    assert "xterra_1001" in board and "26" not in board.split("## Jobs")[0].split("\n")[0]


def test_nothing_private_in_published_text(tmp_path):
    srv = {**A100, "ssh": {"user": "someone", "host": "10.0.0.1"}, "private_words": ["my.login"]}
    svc = V.Service(servers={"a100": srv}, ledger=object(), transports={})
    assert "someone" not in svc.redact("/DATA/someone/x on 10.0.0.1") and "10.0.0.1" not in svc.redact("10.0.0.1")
    (tmp_path / "out").mkdir()
    (tmp_path / "job.slurm.log").write_text("error in /home/my.login/x\n")
    (tmp_path / "out" / "w.bin").write_bytes(b"\xff\xfe my.login")
    svc.redact_tree(tmp_path)
    assert "my.login" not in (tmp_path / "job.slurm.log").read_text()


def test_only_a_finished_run_s_memory_peak_counts(tmp_path):
    l = J.Ledger(tmp_path / "j.json")
    sized = card(bots=512)
    l.set(l.add(sized), state="failed", result={"exit": 1, "peak_vram_gib": 0.4})
    assert l.prior_peak(sized) is None
    l.set(l.add(sized), state="done", result={"exit": 0, "peak_vram_gib": 6.0})
    l.set(l.add(sized), state="done", result={"exit": 0, "peak_vram_gib": 0.0})
    assert l.prior_peak(sized) == 6.0


def test_a_peak_can_t_lower_the_figure_of_a_card_with_no_bot_count():
    assert P.vram_need({"est_vram_gib": 25}, 0.4) == 25.0
    assert P.vram_need({"est_vram_gib": 8}, 21.0) == 21.0
    assert P.vram_need({"est_vram_gib": 25, "bots": 512}, 6.0) == 6.0


MEMORY_BLOCKED = (
    "NodeName=rpgpu008 CPUAlloc=1 CPUTot=48 Gres=gpu:2 GresUsed=gpu:1 AllocMem=1 RealMemory=1 State=MIXED Partitions=gpu \n"
    "NodeName=rpgpu009 CPUAlloc=0 CPUTot=48 Gres=gpu:2 GresUsed=gpu:0 AllocMem=0 RealMemory=1 State=IDLE Partitions=gpu \n")


def test_a_node_whose_memory_is_taken_is_not_free_when_our_jobs_want_all_of_it():
    """Someone's --mem=0 job fills a node, so its second GPU looks free but nothing can start there."""
    names = [s.slot for s in S.slurm_slots(MEMORY_BLOCKED, RUDRA)]
    assert names == ["rpgpu009"]


def test_memory_in_use_does_not_matter_when_our_jobs_ask_for_a_fixed_amount():
    names = [s.slot for s in S.slurm_slots(MEMORY_BLOCKED, {**RUDRA, "mem": "32G"})]
    assert sorted(names) == ["rpgpu008", "rpgpu009"]


RESERVED_NODES = (
    "NodeName=rpgpu014 CPUAlloc=0 CPUTot=48 Gres=gpu:2 GresUsed=gpu:0 AllocMem=0 RealMemory=1 State=IDLE+RESERVED Partitions=gpu ReservationName=iitp \n"
    "NodeName=rpgpu015 CPUAlloc=24 CPUTot=48 Gres=gpu:2 GresUsed=gpu:1 AllocMem=1 RealMemory=1 State=MIXED+RESERVED Partitions=gpu ReservationName=iitp \n"
    "NodeName=rpgpu013 CPUAlloc=0 CPUTot=48 Gres=gpu:2 GresUsed=gpu:0 AllocMem=0 RealMemory=1 State=IDLE+RESERVED Partitions=gpu ReservationName=sanjknii \n"
    "NodeName=rpgpu005 CPUAlloc=0 CPUTot=48 Gres=gpu:2 GresUsed=gpu:0 AllocMem=0 RealMemory=1 State=IDLE Partitions=gpu \n")


def test_with_a_reservation_its_nodes_count_alongside_the_ordinary_free_ones():
    names = sorted(s.slot for s in S.slurm_slots(RESERVED_NODES, {**RUDRA, "reservation": "iitp"}))
    assert names == ["rpgpu005", "rpgpu014"]      # 015 has its memory taken; 013 is another group's reservation, so it stays off limits


def test_without_a_reservation_setting_reserved_nodes_stay_off_limits():
    names = [s.slot for s in S.slurm_slots(RESERVED_NODES, RUDRA)]
    assert names == ["rpgpu005"]


def test_only_jobs_on_the_reserved_nodes_ask_for_the_reservation():
    job = {"id": "xterra_1001", "card": card()}
    srv = {**RUDRA, "reservation": "iitp", "reservation_nodes": ["rpgpu014", "rpgpu015"]}
    assert "--reservation=iitp" in R.render_sbatch(job, srv, S.Slot("rudra", "rpgpu014", "A100", 80, 80))
    assert "--reservation" not in R.render_sbatch(job, srv, S.Slot("rudra", "rpgpu005", "A100", 80, 80))
    assert "--reservation" not in R.render_sbatch(job, srv, S.Slot("rudra", "cpu", "CPU", 0, 0))
    assert "--reservation" not in R.render_sbatch(job, RUDRA, S.Slot("rudra", "rpgpu014", "A100", 80, 80))


NODES_OUT = (
    "ME=teamlogin\n"
    "NodeName=rpgpu014 CPUAlloc=24 CPUTot=48 Gres=gpu:2 GresUsed=gpu:1 AllocMem=1 State=MIXED+RESERVED Partitions=gpu ReservationName=iitp \n"
    "NodeName=rpgpu015 CPUAlloc=0 CPUTot=48 Gres=gpu:2 GresUsed=gpu:0 AllocMem=0 State=IDLE+RESERVED Partitions=gpu ReservationName=iitp \n"
    "NodeName=rpgpu013 CPUAlloc=0 CPUTot=48 Gres=gpu:2 GresUsed=gpu:0 AllocMem=0 State=IDLE+RESERVED Partitions=gpu ReservationName=someoneelse \n"
    "NodeName=rpgpu008 CPUAlloc=1 CPUTot=48 Gres=gpu:2 GresUsed=gpu:1 AllocMem=1 State=MIXED Partitions=gpu \n"
    "NodeName=rpgpu005 CPUAlloc=0 CPUTot=48 Gres=gpu:2 GresUsed=gpu:0 AllocMem=0 State=IDLE Partitions=gpu \n"
    "NodeName=rpgpu001 CPUAlloc=0 CPUTot=48 Gres=gpu:0 GresUsed=gpu:0 AllocMem=0 State=DOWN+DRAIN+NOT_RESPONDING Partitions=gpu \n"
    "NodeName=rpgpu026 CPUAlloc=44 CPUTot=48 Gres=gpu:2 GresUsed=gpu:2 AllocMem=1 State=MIXED Partitions=gpu \n"
    "@@@\n"
    "rpgpu014|teamlogin|801046|ideaforge_train\n"
    "rpgpu008|strangeruser|801999|their_secret_job\n"
    "rpgpu026|teamlogin|801191|xterra_1054\n")
IITP = {**RUDRA, "reservation": "iitp", "reservation_nodes": ["rpgpu014", "rpgpu015"]}


def test_every_node_gets_a_row_with_what_it_is_doing():
    rows = {r["node"]: r for r in S.slurm_nodes(NODES_OUT, IITP)}
    assert len(rows) == 7
    assert rows["rpgpu015"]["status"] == "free" and rows["rpgpu015"]["usable"] and rows["rpgpu015"]["ours"]
    assert rows["rpgpu005"]["status"] == "free" and rows["rpgpu005"]["usable"] and not rows["rpgpu005"]["ours"]
    assert rows["rpgpu014"]["status"] == "ours, busy" and "ideaforge_train" in rows["rpgpu014"]["note"] and not rows["rpgpu014"]["usable"]
    assert rows["rpgpu026"]["status"] == "ours, busy" and rows["rpgpu008"]["status"] == "other user"
    assert rows["rpgpu013"]["status"] == "reserved" and rows["rpgpu001"]["status"] == "down"
    assert [r["node"] for r in rows.values() if r["usable"]] == ["rpgpu015", "rpgpu005"] or sorted(n for n, r in rows.items() if r["usable"]) == ["rpgpu005", "rpgpu015"]


def test_the_published_node_table_names_no_one_else():
    text = repr(S.slurm_nodes(NODES_OUT, IITP))
    for private in ("strangeruser", "their_secret_job", "someoneelse"):
        assert private not in text


def test_the_teams_reserved_nodes_are_preferred_over_ordinary_free_ones():
    free = "".join(f"NodeName={n} CPUAlloc=0 CPUTot=48 Gres=gpu:2 GresUsed=gpu:0 AllocMem=0 State=IDLE{r} Partitions=gpu {h}\n"
                   for n, r, h in (("rpgpu005", "", ""), ("rpgpu015", "+RESERVED", "ReservationName=iitp")))
    speeds = {s.slot: s.speed for s in S.slurm_slots(free, IITP)}
    assert speeds["rpgpu015"] > speeds["rpgpu005"]


def test_the_node_table_prints_all_nodes_with_a_summary():
    from gpu_runner.bench import render_nodes
    text = "\n".join(render_nodes({"rudra": S.slurm_nodes(NODES_OUT, IITP)}))
    assert "RUDRA NODES (7): 2 usable now" in text and "rpgpu001" in text and "rpgpu026" in text and "down" in text
    assert render_nodes(None) == []
