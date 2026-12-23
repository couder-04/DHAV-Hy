"""Kaggle job: Stage 2 data collection (CPU MuJoCo on every core of the session's VM).

Pushed as a PRIVATE script kernel (kernel-metadata.json: is_private true), as a plain CPU session: MuJoCo needs
CPU cores, not an accelerator. The log prints the core count; several sessions run side by side for volume.
Everything private comes from Kaggle Secrets, never from this file:

    GH_TOKEN            read access to PULSAR_REPO (and the stack, unless STACK_TOKEN is set)
    STACK_TOKEN         optional: token for the stack repo when it has another owner
    DRIVER_TOKEN        optional: token for the driver repos (drivers.json) when they have another owner
    PULSAR_REPO         owner/name of the repository containing this code at its root
    STACK_REPO          owner/name of the private stack copy (the user's own copy)
    PULSAR_EVAL_SCRIPT  the stack's evaluation wrapper, relative to the stack; its folder holds the rollout code

Repos and drivers are cloned to /tmp/src (not saved). Only /kaggle/working is kept.

Modes:
    falltest  each driver on the plain nominal world (no soil, sensor errors or drop deck), one command per
              episode; once through our wrapper and once straight on the rollout. Prints falls per driver,
              the core count and episodes per minute. Answers: do the falls come from our wrapper or the worlds?
    collect   the full Worlds standard, in chunks (each chunk saved as it finishes, so a stopped session
              keeps every finished chunk), until JOB["episodes"] or the time budget.

Edit JOB below, then run the notebook (Save & Run All).
"""
import base64
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# --- JOB ---
JOB = {
    "mode": "falltest",          # falltest | collect
    "episodes": 40,              # falltest: per arm (spread round robin over the 8 drivers); collect: total
    "cmd_modes": ["independent", "uniform", "driver"],   # falltest: current mix, option A, option B (23 Nov)
    "arms": ["wrapper", "raw"],  # falltest: which arms to run (raw only = rerun the no-wrapper control)
    "cmd_mode": "driver",        # collect: command draw (DECIDED 23 Nov after the fall test: B, the driver's range)
    "budget": 16,                # collect: difficulty budget K (DECIDED 23 Nov); 0 = the old draw
    "delays_always": True,       # collect: delays always on, outside the budget (DECIDED 23 Nov)
    "actuator": "measured",      # collect: leg limits from the organisers' measured curve (DECIDED 23 Nov) | "sim"
    "chunk": 0,                  # collect: episodes per chunk (0 = 4 per core)
    "seed": 7000,                # collect: base seed; session s, chunk k uses seed + 1000 s + k (never reuse a seed)
    "session": 0,                # collect: 0, 1, 2, ... one number per parallel session (each its own kernel copy)
    "duration_s": 12.0,
    "time_budget_h": 11.0,       # stop starting chunks before Kaggle's 12 h limit
    "gl": "glfw",                # MUJOCO_GL for the stack's imports (no rendering is done)
    "pulsar_ref": "design/redesign",
    "stack_ref": "main",
}
WORK = Path("/kaggle/working")
SRC = Path("/tmp/src")


# --- HELPERS ---
def secret(name, required=True):
    from kaggle_secrets import UserSecretsClient
    try:
        return UserSecretsClient().get_secret(name).strip()
    except Exception:
        if required:
            sys.exit(f"[job] Kaggle secret {name} is not attached to this kernel")
        return ""


def header(token):
    # the token goes in a header, never in a URL, so it is not stored in .git/config
    return "http.extraHeader=Authorization: Basic " + base64.b64encode(f"x-access-token:{token}".encode()).decode()


def git(token, *args, cwd=None):
    subprocess.run(["git", "-c", header(token), *args], check=True, cwd=cwd,
                   env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})


def sh(cmd, **kw):
    print("[job] $", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def install_uv():
    found = shutil.which("uv")
    if found:
        return found
    sh(["bash", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
    for cand in (Path.home() / ".local/bin/uv", Path.home() / ".cargo/bin/uv"):
        if cand.exists():
            return str(cand)
    sys.exit("[job] uv install failed")


def fetch_drivers(pulsar, token):
    """The 8 pinned drivers from drivers.json; the 'branch' one comes from this repo's own checkout."""
    out, names = SRC / "drivers", []
    out.mkdir(parents=True, exist_ok=True)
    for d in json.load(open(pulsar / "deep/data/drivers.json"))["drivers"]:
        dest = out / d["name"]
        if d["commit"] == "branch":
            shutil.copytree(pulsar / d["path"], dest)
        else:
            tmp = SRC / f"git_{d['name']}"
            git(token, "clone", "-q", "--filter=blob:none", "--no-checkout", f"https://github.com/{d['repo']}.git", str(tmp))
            try:
                git(token, "fetch", "-q", "origin", d["commit"], cwd=tmp)
            except subprocess.CalledProcessError:
                git(token, "fetch", "-q", "origin", cwd=tmp)
            git(token, "checkout", "-q", d["commit"], "--", d["path"], cwd=tmp)
            shutil.copytree(tmp / d["path"], dest)
        if not ((dest / "deploy.yaml").exists() and glob.glob(str(dest / "*.pt"))):
            sys.exit(f"[job] driver {d['name']} has no deploy.yaml / .pt")
        print(f"[job] driver ok: {d['name']} ({d['repo']}@{d['commit'][:8]})", flush=True)
        names.append(str(dest))
    return names


def collect(py, pulsar, scripts, drivers, out, episodes, seed, workers, extra=()):
    pythonpath = os.pathsep.join(filter(None, (str(pulsar), os.environ.get("PYTHONPATH"))))
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1",
           "MUJOCO_GL": JOB["gl"], "XFARM_GL": JOB["gl"], "PYTHONPATH": pythonpath}
    t0 = time.time()
    with open(f"{out}.log", "w") as log:
        rc = subprocess.run([str(py), "-m", "deep.data.collect", "--scripts", scripts, "--drivers", ",".join(drivers),
                             "--out", str(out), "--episodes", str(episodes), "--workers", str(min(workers, episodes)),
                             "--seed", str(seed), "--duration", str(JOB["duration_s"]), *extra],
                            cwd=pulsar, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    minutes = (time.time() - t0) / 60
    print(f"[job] {out.name}: {episodes} episodes in {minutes:.1f} min ({episodes / max(minutes, 1e-9):.1f}/min), rc {rc}",
          flush=True)
    if rc:
        print(open(f"{out}.log").read()[-3000:], flush=True)
    return rc, minutes


def falls_wrapper(out, drivers):
    """Per driver: episodes and falls in the wrapper arm, measured like the raw arm: tilt > 1 rad at the end,
    from the last clean frame's projected gravity (frame columns 6:9)."""
    import numpy as np
    w = np.load(out / "worlds.npz")
    drv_col = list(w["names"]).index("driver")
    res = {}
    for p in sorted(out.glob("part_*.npz")):
        z = np.load(p)
        for e in np.unique(z["epi"]):
            g = z["clean"][z["epi"] == e][-1, 6:9]
            fell = bool(np.arccos(np.clip(-g[2] / max(np.linalg.norm(g), 1e-9), -1, 1)) > 1.0)
            k = Path(drivers[int(w["worlds"][int(e), drv_col])]).name
            n, f = res.get(k, (0, 0))
            res[k] = (n + 1, f + fell)
    return res


def falls_raw(out, drivers):
    import numpy as np
    w = np.load(out / "worlds.npz")
    drv_col = list(w["names"]).index("driver")
    res = {}
    for p in sorted(out.glob("part_*.json")):
        for m in json.load(open(p))["episodes"]:
            if "error" in m:
                continue
            k = Path(drivers[int(w["worlds"][int(m["episode"]), drv_col])]).name
            n, f = res.get(k, (0, 0))
            res[k] = (n + 1, f + bool(m["fell"]))
    return res


def main():
    t_start = time.time()
    token = secret("GH_TOKEN")
    pulsar, stack = SRC / "pulsar", SRC / "stack"
    SRC.mkdir(parents=True, exist_ok=True)
    git(token, "clone", "--depth", "1", "--branch", JOB["pulsar_ref"], f"https://github.com/{secret('PULSAR_REPO')}.git", str(pulsar))
    git(secret("STACK_TOKEN", False) or token, "clone", "--depth", "1", "--branch", JOB["stack_ref"],
        f"https://github.com/{secret('STACK_REPO')}.git", str(stack))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=pulsar, capture_output=True, text=True).stdout.strip()
    (pulsar / "COMMIT").write_text(commit)
    scripts = str(stack / os.path.dirname(secret("PULSAR_EVAL_SCRIPT")))
    drivers = fetch_drivers(pulsar, secret("DRIVER_TOKEN", False) or token)
    uv = install_uv()
    sh([uv, "sync", "--frozen", "--extra", "collect"], cwd=pulsar)
    py = pulsar / ".venv/bin/python"
    cores = os.cpu_count() or 4
    print(f"[job] cores {cores}, pulsar {commit[:10]}, mode {JOB['mode']}", flush=True)
    summary = {"job": JOB, "cores": cores, "pulsar_commit": commit}

    if JOB["mode"] == "falltest":
        plain = ["--nominal-share", "1", "--soil-share", "0", "--errors-share", "0", "--drop-share", "0", "--fixed-cmd"]
        for cm in JOB["cmd_modes"]:                  # same seed: every mode and arm gets the same worlds
            for arm, extra in (("wrapper", plain), ("raw", plain + ["--raw"])):
                if arm not in JOB["arms"]:
                    continue
                key = f"{cm}_{arm}"
                out = WORK / f"falltest_{key}"
                rc, minutes = collect(py, pulsar, scripts, drivers, out, JOB["episodes"], JOB["seed"], cores,
                                      extra + ["--cmd-mode", cm])
                table = (falls_raw if arm == "raw" else falls_wrapper)(out, drivers) if rc == 0 else {}
                summary[key] = {"rc": rc, "minutes": minutes, "episodes_per_min": JOB["episodes"] / max(minutes, 1e-9),
                                "falls": {k: {"episodes": n, "fell": f} for k, (n, f) in sorted(table.items())}}
                (WORK / "summary.json").write_text(json.dumps(summary, indent=2))
        keys = [f"{cm}_{arm}" for cm in JOB["cmd_modes"] for arm in ("wrapper", "raw") if arm in JOB["arms"]]
        print("[job] fell / episodes, per driver:", flush=True)
        print("[job] " + f"{'driver':26s}" + "".join(f"{k:>20s}" for k in keys), flush=True)
        names = sorted(set().union(*(summary[k]["falls"] for k in keys)))
        for d in names + ["ALL"]:
            cells = []
            for k in keys:
                fl = summary[k]["falls"]
                n = sum(v["episodes"] for v in fl.values()) if d == "ALL" else fl.get(d, {}).get("episodes", 0)
                f = sum(v["fell"] for v in fl.values()) if d == "ALL" else fl.get(d, {}).get("fell", 0)
                cells.append(f"{f}/{n}")
            print("[job] " + f"{d:26s}" + "".join(f"{c:>20s}" for c in cells), flush=True)
    else:
        chunk = JOB["chunk"] or 4 * cores
        done, k, parts = 0, 0, []
        while done < JOB["episodes"]:
            if time.time() - t_start > JOB["time_budget_h"] * 3600:
                print("[job] time budget reached: no new chunk", flush=True)
                break
            n = min(chunk, JOB["episodes"] - done)
            seed = JOB["seed"] + 1000 * JOB["session"] + k
            out = WORK / "collect" / f"s{JOB['session']:02d}_part{k:03d}"
            extra = ["--cmd-mode", JOB["cmd_mode"], "--budget", str(JOB["budget"])]
            extra += ["--delays-always"] if JOB["delays_always"] else []
            extra += ["--actuator", JOB["actuator"]]
            rc, minutes = collect(py, pulsar, scripts, drivers, out, n, seed, cores, extra)
            parts.append({"dir": out.name, "episodes": n, "seed": seed, "rc": rc, "minutes": minutes})
            done, k = done + n, k + 1
            summary["chunks"] = parts
            (WORK / "summary.json").write_text(json.dumps(summary, indent=2))
        summary["episodes_done"] = done
    summary["minutes"] = (time.time() - t_start) / 60
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
