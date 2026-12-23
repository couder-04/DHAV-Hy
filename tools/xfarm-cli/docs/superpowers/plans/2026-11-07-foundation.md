# xfarm-cli Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure safe defaults on the 3 servers, create the `xterra` command and team setup, and run the bridge on the A100, so a job pushed to GitHub runs on any server with no laptop involved.

**Architecture:** `xfarm-cli` finds the 5 sibling repos and calls them. `GPU_Runner`'s existing runner gains a local transport so it can run on the A100 itself, where the bridge lives.

**Tech Stack:** Python 3.12, PyYAML, pytest, git, ssh, rsync, tmux, cron.

**Spec:** `docs/superpowers/specs/2026-11-07-xfarm-cli-design.md`

## Global Constraints

- No commits or pushes by the agent. All work stays in the local repos for the owner to push.
- Ask the owner before any new system design choice.
- Only write inside `~/IITM15/xterra` and `~/.xterra` on servers. Never touch other people's jobs.
- Passwords and keys only in `~/.xterra`, never in a repo.
- Job names are `xterra_####`.
- A local test on `GPU_Runner` runs with: `../xfarm/.venv/bin/python -m pytest -q tests`.

## Review Focus

1. A repo missing or on the wrong commit: `xterra doctor` names it and the fix, and no module starts.
2. Measuring on a GPU with too little free VRAM: the measurement skips that size, records why, and never risks filling a shared GPU.
3. Bridge restart with jobs already running: it resumes following them and starts no duplicates.
4. Rudra or H100 unreachable from the bridge: other servers carry on, and the board shows which is down.
5. A card pushed twice, or a push rejected while results publish: one job only, and results reach GitHub on retry.

---

### Task 1: Measure safe default bots and iterations

**Files:**
- Create: `GPU_Runner/examples/measure-defaults/run.py`, `card.yaml`
- Create: `GPU_Runner/gpu_runner/defaults.py`
- Test: `GPU_Runner/tests/test_defaults.py`

**Interfaces:**
- Produces: `fit_vram(points: list[tuple[int, float]]) -> tuple[float, float]` returning base GiB and MiB per bot; `safe_bots(base_gib, per_bot_mib, vram_gib, margin_gib) -> int`, rounded down to a power of two; `safe_iterations(s_per_iter, max_hours, buffer=3.0) -> int`. Writes `templates/defaults.yaml`.

- [ ] **Step 1: Write failing tests**

```python
def test_fit_finds_base_and_per_bot():
    base, per = fit_vram([(256, 2.5), (1024, 4.0)])
    assert round(base, 2) == 2.0 and round(per, 2) == 2.0
def test_safe_bots_rounds_down_and_keeps_the_margin():
    assert safe_bots(2.0, 2.0, 40.0, 3.0) == 16384
def test_safe_iterations_leaves_a_buffer():
    assert safe_iterations(36.0, 36, buffer=3.0) == 1200
```

- [ ] **Step 2: Run them; expect FAIL (no module)**
- [ ] **Step 3: Implement `defaults.py`, with a straight-line fit over 2 or more points**
- [ ] **Step 4: Run them; expect PASS**
- [ ] **Step 5: Write `run.py`.** Run `dark`'s `scripts/mjlab/train.py` for 12 iterations at 256, 1024, then 4096 bots, on the high-speed task. Sample this job's GPU memory each 2 s and time iterations after the first few. Before each size, predict memory from the earlier sizes, and skip it with a recorded reason if it would not fit in free VRAM minus margin. Write `$XTERRA_OUT/measured.json`.
- [ ] **Step 6: Run the job on each server.** Run: `gpu-runner run examples/measure-defaults/card.yaml --server <name> --follow` for `a100`, `h100`, `rudra`. Expected: `done`, with `measured.json` holding at least 2 sizes. If an H100 slice has too little room, report that to the owner rather than forcing it.
- [ ] **Step 7: Write `templates/defaults.yaml` and show the owner the numbers.** Per server: safe bots at full GPU, per-bot MiB, seconds per iteration, safe iterations. The single team default bots and iterations is the owner's call.

### Task 2: `xfarm-cli` base: setup, doctor, repo connections

**Files:**
- Create: `xfarm-cli/pyproject.toml`, `repos.lock`, `bootstrap.py`, `README.md`, `.gitignore`
- Create: `xfarm-cli/xfarm_cli/__init__.py`, `repos.py`, `doctor.py`, `cli.py`
- Test: `xfarm-cli/tests/test_repos.py`, `tests/test_doctor.py`, `tests/test_cli.py`

**Interfaces:**
- Produces: `find_repos(root: Path) -> dict[str, Path]`; `check_repos(root, lock: dict) -> list[RepoIssue]`, where `RepoIssue` has `repo`, `problem`, `fix`; `run_doctor(root) -> list[Check]`, where `Check` has `name`, `ok`, `fix`; console script `xterra`, with `doctor` working and placeholders `test`, `train`, `simulate`, `ship`, `gpu_bench`, `farm` that say which build step adds them. No arguments opens a numbered menu.

- [ ] **Step 1: Write failing tests**

```python
def test_missing_repo_names_the_fix(tmp_path):
    (tmp_path / "dark").mkdir()
    issues = check_repos(tmp_path, {"dark": "abc", "xfarm": "def"})
    assert any(i.repo == "xfarm" and "git clone" in i.fix for i in issues)
def test_wrong_commit_is_reported(git_repo):
    issues = check_repos(git_repo.parent, {git_repo.name: "0" * 40})
    assert issues[0].problem.startswith("on commit")
def test_placeholder_module_says_when_it_arrives(capsys):
    assert main(["ship"]) == 2
    assert "not built yet" in capsys.readouterr().out
```

- [ ] **Step 2: Run them; expect FAIL**
- [ ] **Step 3: Implement.** `repos.lock` maps each repo to its Git URL and commit. Being on a different commit is a warning, not a failure, so owners can develop. `bootstrap.py` uses only the standard library so it works on a clean machine on macOS, Windows and Linux: clone what is missing next to `xfarm-cli`, create `.venv`, install `xfarm-cli`, then run `xterra doctor`. Replaces the spec's `python setup.py`, a name `setuptools` treats specially.
- [ ] **Step 4: Run them; expect PASS**
- [ ] **Step 5: Try it on a clean folder.** Run `python bootstrap.py` from a fresh copy in a temporary folder. Expected: `xterra doctor` reports each repo and GitHub access. Note it needs the owner's GitHub access to the private repos.

### Task 3: Bridge on the A100, with Rudra's key

**Files:**
- Modify: `GPU_Runner/gpu_runner/transport.py`, `service.py`, `config.py`
- Modify: `GPU_Runner/README.md`
- Create: `GPU_Runner/gpu_runner/deploy.py`, `GPU_Runner/templates/bridge-watchdog.sh`
- Test: `GPU_Runner/tests/test_runner.py`, `tests/test_transport.py`

**Interfaces:**
- Consumes: `SSH` interface `sh`, `put`, `upload`, `download`, `stream`, `alive`, `connect`.
- Produces: `Local(server)` with the same interface, used when `kind`'s server has `ssh: {local: true}`; `make_transport(server) -> SSH | Local`; `gpu-runner deploy-bridge`.

- [ ] **Step 1: Write failing tests**

```python
def test_local_transport_runs_and_copies(tmp_path):
    t = Local({"name": "a100", "ssh": {"local": True}})
    assert t.sh("echo hi")[1] == "hi\n"
def test_restart_follows_running_jobs_and_starts_no_duplicate(tmp_path):
    # a job in "running" state plus its unchanged card: one more bridge step
    # polls it and adds no job
def test_one_unreachable_server_does_not_stop_the_others(tmp_path):
    # rudra raises NotConnected; a queued job still starts on a100 and the
    # board says rudra is unreachable
def test_publish_retries_a_rejected_push(bare_remote, tmp_path):
    # two clones: a rejected push is rebased and pushed again; results arrive
```

- [ ] **Step 2: Run them; expect FAIL**
- [ ] **Step 3: Implement `Local` and `make_transport`, and use the factory in `Service.t`.** `Local.sh` runs a login `bash`; `upload` and `download` use plain `rsync`.
- [ ] **Step 4: Run them; expect PASS**
- [ ] **Step 5: Implement `deploy-bridge` and the watchdog.** It copies `gpu_runner` and the server settings to `~/.xterra/bridge/` on the A100, with `chmod 600` on secrets. Watchdog: run the bridge in `tmux` session `xterra-bridge`; cron every 5 minutes restarts it if missing and a lock ensures only one bridge runs. If the A100 refuses cron, tell the owner.
- [ ] **Step 6: Set up Rudra's key.** Create `~/.xterra/rudra_key` on the A100. With the owner's fingerprint approval, append its public key to Rudra's `authorized_keys`, restricted with `from=` to the address Rudra sees from the A100. Expected: from the A100, `ssh rudra hostname` works, and from elsewhere that key is refused.
- [ ] **Step 7: Owner steps.** Ask for: a push of `GPU_Runner`, and a GitHub token limited to that repo for the A100. Do not continue without them.
- [ ] **Step 8: Full route test.** On a teammate-style clone, `gpu-runner submit` the check card for each server. Expected: `BOARD.md` on GitHub shows `done` for all 3 within minutes, with a closed laptop, and a scan of the published results finds no name from the private list.

---

## Later plans, one at a time

Each gets its own short plan, and I ask the owner about its design choices first.

| Step | Module | First question for the owner |
|---|---|---|
| 4 | Core farms and versioned scoring | How `farm_speed`'s times across courses combine, and which courses |
| 5 | `gpu_bench` | None expected |
| 6 | Test | Which stress levels the GPU screen uses to stop a policy |
| 7 | Train | Team default bots and iterations, from Task 1 |
| 8 | Ship | Whether `dark`'s scripts can apply the 250 N push |
| 9 | Simulate | Pi model and its login, and the network protocol for the live loop |
