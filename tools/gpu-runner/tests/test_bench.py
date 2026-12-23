from gpu_runner.bench import render

NOW = 10000.0
DATA = {"time": NOW - 120, "servers": {
    "a100": [{"server": "a100", "slot": "1", "gpu": "A100", "total_gib": 40.0, "free_gib": 20.5, "units": 1, "util": 95.0, "speed": 0.4, "idle": False}],
    "rudra": {"error": "account has 10 of 10 allowed jobs", "limit": True},
    "h100": {"error": "timed out", "limit": False}},
    "jobs": [
        {"id": "xterra_1001", "state": "running", "server": "a100", "slot": "1", "bots": 4096, "submitter": "emin", "goal": "fast", "started": NOW - 3600, "est_hours": 3},
        {"id": "xterra_1002", "state": "queued", "wanted": "rudra", "submitter": "sai", "note": "account has 10 of 10\nmore"},
        {"id": "xterra_1003", "state": "queued", "wanted": "auto", "submitter": "x", "note": ""},
        {"id": "xterra_1000", "state": "oom", "server": "h100", "note": "ran out of GPU memory", "result": {"peak_vram_gib": 9.1, "wall_s": 600}}]}


def test_all_four_sections_show_with_their_details():
    out = render(DATA, now=NOW)
    for word in ("FREE GPUS", "RUNNING", "QUEUED", "FINISHED RECENTLY", "published 2m ago"):
        assert word in out
    assert "20.5" in out and "95%" in out
    assert "1h00m" in out and "2h00m" in out and "4096" in out      # elapsed, time left, bots


def test_servers_with_a_problem_say_which_kind():
    out = render(DATA, now=NOW)
    assert "at its job limit" in out and "unreachable" in out


def test_queue_positions_and_reasons():
    lines = [l for l in render(DATA, now=NOW).splitlines() if "xterra_1002" in l or "xterra_1003" in l]
    assert " 1 " in lines[0] and "account has 10 of 10" in lines[0] and "more" not in lines[0]
    assert " 2 " in lines[1] and "first check pending" in lines[1]


def test_finished_jobs_show_peak_memory_and_wall_time():
    line = [l for l in render(DATA, now=NOW).splitlines() if "xterra_1000" in l][0]
    assert "oom" in line and "9.1" in line and "10m" in line


def test_an_empty_system_reads_sensibly():
    out = render({"time": NOW, "servers": {}, "jobs": []}, now=NOW)
    assert out.count("none") == 4


def test_time_left_never_goes_negative():
    data = {"time": NOW, "servers": {}, "jobs": [{"id": "x", "state": "running", "started": NOW - 99999, "est_hours": 1}]}
    assert "-" not in [l for l in render(data, now=NOW).splitlines() if l.startswith("  x")][0].split()[-1]


from gpu_runner.bench import render_cpu

CPU_DATA = {"time": NOW - 60, "servers": {}, "cpu": {
    "a100": [{"server": "a100", "slot": "cpu", "gpu": "CPU", "total_gib": 0.0, "free_gib": 0.0, "units": 12, "util": None, "speed": 1.0, "idle": True}],
    "rudra": {"error": "not connected", "limit": False}},
    "jobs": [
        {"id": "xterra_2001", "state": "running", "server": "a100", "slot": "cpu", "cpus": 16, "gpus": 0, "submitter": "emin", "goal": "score", "started": NOW - 600, "est_hours": 1},
        {"id": "xterra_2002", "state": "queued", "gpus": 0, "cpus": 16, "wanted": "auto", "submitter": "sai", "note": ""},
        {"id": "xterra_2003", "state": "done", "gpus": 0, "cpus": 8, "server": "a100", "result": {"wall_s": 1200}},
        {"id": "xterra_1001", "state": "running", "gpus": 1, "server": "a100", "slot": "1"}]}


def test_cpu_bench_shows_cores_and_only_cpu_jobs():
    out = render_cpu(CPU_DATA, now=NOW)
    for word in ("FREE CPU CORES", "RUNNING", "QUEUED", "FINISHED RECENTLY", "published 1m ago", "12 cores free", "unreachable"):
        assert word in out
    assert "xterra_2001" in out and "xterra_2002" in out and "xterra_2003" in out and "xterra_1001" not in out
    assert "50m" in out and "20m" in out      # time left, wall time


def test_cpu_bench_from_an_older_publish_says_cores_are_missing():
    out = render_cpu({"time": NOW, "servers": {}, "jobs": []}, now=NOW)
    assert "not published yet" in out


def test_every_must_be_one_second_or_more(capsys):
    import pytest as _pytest
    from gpu_runner import cli
    for command in ("gpu_bench", "cpu_bench"):
        for bad in ("0", "-5", "abc"):
            with _pytest.raises(SystemExit):
                cli.main([command, "--every", bad])


def test_a_submit_works_with_uncommitted_local_edits(tmp_path, monkeypatch):
    """git pull --rebase refuses a dirty tree; --autostash lets the push go through."""
    import subprocess
    from gpu_runner import cli, service

    def git(*a, cwd):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=cwd, check=True, capture_output=True, text=True)

    remote = tmp_path / "remote.git"
    git("init", "-q", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    work = tmp_path / "work"
    git("clone", "-q", str(remote), str(work), cwd=tmp_path)
    git("checkout", "-q", "-b", "main", cwd=work)
    (work / "tracked.txt").write_text("one")
    git("add", ".", cwd=work)
    git("commit", "-q", "-m", "start", cwd=work)
    git("push", "-q", "-u", "origin", "main", cwd=work)
    (work / "tracked.txt").write_text("two, not committed")
    (work / "card.yaml").write_text("goal: x")
    monkeypatch.setattr(cli.V, "ROOT", work)
    monkeypatch.setattr(cli, "ROOT", work)
    monkeypatch.setattr(service, "git", lambda repo, *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(repo), *a], capture_output=True, text=True))
    cli._commit_and_push(["card.yaml"], "job: x")
    assert "job: x" in git("log", "-1", "--format=%s", cwd=remote).stdout
    assert (work / "tracked.txt").read_text() == "two, not committed"
