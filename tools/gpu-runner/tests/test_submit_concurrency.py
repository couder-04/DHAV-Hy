"""Several submits at the same moment, in one clone and in different clones, while the bridge keeps pushing."""
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from gpu_runner import service

ROOT = Path(__file__).resolve().parent.parent
CLIENT = textwrap.dedent("""
    import sys
    sys.path.insert(0, sys.argv[1])
    from pathlib import Path
    from gpu_runner import cli
    root = Path(sys.argv[2]); cli.ROOT = root; cli.V.ROOT = root
    name = sys.argv[3]
    (root / "jobs" / f"{name}.yaml").write_text(f"goal: {name}\\n")
    (root / "README").write_text("an uncommitted local edit")
    cli._commit_and_push([f"jobs/{name}.yaml"], f"job: {name}")
""")


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=cwd, check=True, capture_output=True, text=True)


def test_simultaneous_submits_in_one_clone_and_in_two_all_land(tmp_path):
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    seed = tmp_path / "seed"
    git(tmp_path, "clone", "-q", str(origin), str(seed))
    git(seed, "checkout", "-q", "-b", "main")
    (seed / "README").write_text("start")
    (seed / "jobs").mkdir()
    (seed / "jobs" / ".keep").write_text("")
    git(seed, "add", ".")
    git(seed, "commit", "-q", "-m", "start")
    git(seed, "push", "-q", "origin", "main")
    clones = {}
    for name in ("c1", "c2", "bridge"):
        git(tmp_path, "clone", "-q", str(origin), str(tmp_path / name))
        clones[name] = tmp_path / name
    stop = threading.Event()

    def bridge():       # pushes a board file again and again, as the real bridge does every minute
        n = 0
        while not stop.is_set():
            n += 1
            (clones["bridge"] / "BOARD.md").write_text(str(n))
            subprocess.run("git pull -q --rebase --autostash; git add BOARD.md; git commit -qm board; git push -q",
                           shell=True, cwd=clones["bridge"], capture_output=True,
                           env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e.com", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@e.com", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"})
            time.sleep(0.6)      # far busier than the real bridge (once a minute), but not a flood

    t = threading.Thread(target=bridge, daemon=True)
    t.start()
    for name in ("c1", "c2"):
        git(clones[name], "config", "user.name", "t")
        git(clones[name], "config", "user.email", "t@example.com")
    procs = [subprocess.Popen([sys.executable, "-c", CLIENT, str(ROOT), str(clones[c]), f"{c}_{k}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for c in ("c1", "c2") for k in "abc"]
    outputs = [p.communicate(timeout=120)[0] for p in procs]
    stop.set()
    t.join(timeout=10)
    assert [p.returncode for p in procs] == [0] * 6, outputs
    check = tmp_path / "check"
    git(tmp_path, "clone", "-q", str(origin), str(check))
    assert sorted(p.name for p in (check / "jobs").glob("*.yaml")) == sorted(f"{c}_{k}.yaml" for c in ("c1", "c2") for k in "abc")


def test_a_second_holder_waits_and_then_gives_up_with_a_clear_message(tmp_path):
    (tmp_path / ".git").mkdir()
    ready, release = threading.Event(), threading.Event()

    def holder():
        with service.clone_lock(tmp_path):
            ready.set()
            release.wait(10)

    t = threading.Thread(target=holder)
    t.start()
    ready.wait(5)
    with pytest.raises(SystemExit, match="held the git lock"):
        with service.clone_lock(tmp_path, timeout=0.6):
            pass
    release.set()
    t.join()
    with service.clone_lock(tmp_path, timeout=1):      # free again once the holder is done
        pass


def test_a_card_and_a_whole_bundle_folder_are_committed_together(tmp_path, monkeypatch):
    """A real submit commits the job card and its release-src/<bundle>/ folder, with a file already modified elsewhere."""
    from gpu_runner import cli
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    work = tmp_path / "work"
    git(tmp_path, "clone", "-q", str(origin), str(work))
    git(work, "checkout", "-q", "-b", "main")
    (work / "README").write_text("start")
    git(work, "add", ".")
    git(work, "commit", "-q", "-m", "start")
    git(work, "push", "-q", "origin", "main")
    git(work, "config", "user.name", "t")
    git(work, "config", "user.email", "t@example.com")
    (work / "jobs").mkdir()
    (work / "jobs" / "c.yaml").write_text("goal: x\n")
    (work / "release-src" / "b" / "sub").mkdir(parents=True)
    (work / "release-src" / "b" / "final.pt").write_bytes(b"x")
    (work / "release-src" / "b" / "sub" / "deploy.yaml").write_text("y: 1\n")
    (work / "README").write_text("modified but not part of the job")
    monkeypatch.setattr(cli, "ROOT", work)
    monkeypatch.setattr(cli.V, "ROOT", work)
    cli._commit_and_push(["jobs/c.yaml", "release-src/b"], "job: c")
    check = tmp_path / "check"
    git(tmp_path, "clone", "-q", str(origin), str(check))
    assert (check / "jobs" / "c.yaml").is_file() and (check / "release-src" / "b" / "sub" / "deploy.yaml").is_file()
    assert (check / "README").read_text() == "start"              # the unrelated edit stayed local
    assert (work / "README").read_text() == "modified but not part of the job"
