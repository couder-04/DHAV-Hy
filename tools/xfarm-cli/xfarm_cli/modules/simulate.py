"""xterra simulate: a CPU smoke test here, then the policy on the Pi with the USB gamepad, and live MuJoCo frames here."""
import argparse
import hashlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

from . import common as C

REMOTE_DIR = "xterra_pi"
PORT = 7641


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pi_settings(a) -> dict:
    """Host and login stay on each person's machine, in ~/.xterra/pi.yaml, or come from --pi."""
    if a.pi:
        return {"dest": a.pi}
    path = Path.home() / ".xterra" / "pi.yaml"
    if not path.is_file():
        raise SystemExit("No Pi set. Give --pi user@host, or put `dest: user@host` in ~/.xterra/pi.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def host_of(dest: str, run=subprocess.run) -> str:
    """The address to connect to. `dest` may be an SSH shortcut such as `rpi`, so ask SSH what it means."""
    try:
        out = run(["ssh", "-G", dest], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if line.startswith("hostname "):
                return line.split(None, 1)[1].strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return dest.split("@")[-1]


def history_of(deploy: Path) -> int:
    data = yaml.safe_load(Path(deploy).read_text(encoding="utf-8")) or {}
    for key in ("history_size", "obs_history_length", "history_length"):    # history_size is the frame count
        if data.get(key):
            return int(data[key])
    for item in data.get("observations") or []:
        for key in ("history_length", "history"):
            if item.get(key):
                return int(item[key])
    raise SystemExit(f"{deploy} doesn't say the observation history length")


def _sim_python() -> list[str]:
    """macOS needs mjpython for the viewer."""
    mj = shutil.which("mjpython") or str(Path(sys.executable).with_name("mjpython"))
    return [mj] if sys.platform == "darwin" and Path(mj).exists() else [sys.executable]


def smoke(policy, deploy, env, farm, root=None) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        return C.run_tool(["environments"], ["envsuite", "run", "--policy", str(policy), "--deploy", str(deploy), "--farm", farm,
                                             "--scenarios", env, "--episodes", "1", "--no-video", "--no-step-logs", "--plots", "none",
                                             "--out", tmp], root)


def copy_to_pi(dest: str, policy: Path, deploy: Path, run=subprocess.run) -> None:
    agent = Path(__file__).with_name("pi_agent.py")
    run(["ssh", dest, f"mkdir -p {REMOTE_DIR}"], check=True)
    run(["scp", "-q", str(policy), str(deploy), str(agent), f"{dest}:{REMOTE_DIR}/"], check=True)
    out = run(["ssh", dest, f"cd {REMOTE_DIR} && sha256sum {shlex.quote(policy.name)} {shlex.quote(deploy.name)}"],
              check=True, capture_output=True, text=True).stdout
    remote = dict(reversed(line.split()) for line in out.splitlines() if line.strip())
    for path in (policy, deploy):
        if remote.get(path.name) != sha256(path):
            raise SystemExit(f"FAIL: {path.name} changed while copying to the Pi")
    print("Copied to the Pi, and the checksums match.")


def start_agent(dest, policy_name, history, port=PORT, python="python3"):
    args = f"cd {REMOTE_DIR} && {python} pi_agent.py --policy {shlex.quote(policy_name)} --history {history} --port {port}"
    p = subprocess.Popen(["ssh", "-tt", dest, args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        lines.append(line.rstrip())
        if "READY" in line:
            return p
    raise SystemExit("FAIL: the Pi could not start the policy:\n" + "\n".join(lines[-12:]))


def cmd_run(a, root=None) -> int:
    policy = Path(a.policy or C.ask("Policy file (final.pt)"))
    if not policy.is_file():
        raise SystemExit(f"No such policy file: {policy}")
    deploy = Path(a.deploy) if a.deploy else policy.parent / "deploy.yaml"
    if not deploy.is_file():
        raise SystemExit(f"No deploy.yaml next to the policy. Give it with --deploy. Looked at: {deploy}")
    history = history_of(deploy)      # fail on a bad deploy.yaml now, not after the smoke test and the copy
    farms = C.farm_names(root)
    farm = a.farm or C.ask("Farm", "farm_base", farms)
    if farm not in farms:
        raise SystemExit(f"Unknown farm {farm}. Choose from: {', '.join(farms)}")
    known = C.env_names(farm, root)
    if not known:
        raise SystemExit(f"{farm} has no environments yet. Add them with: xterra farm new-env {farm} NAME")
    env = a.env or C.ask("Environment", known[0], known)
    if env not in known:
        raise SystemExit(f"{farm} has no {env}. It has: {', '.join(known)}")
    pi = None if a.smoke_only else pi_settings(a)      # no Pi set is known now: don't make people wait for the smoke test first
    if not a.no_smoke:
        print("Smoke test on this machine's CPU...", flush=True)
        if smoke(policy, deploy, env, farm, root) != 0:
            raise SystemExit("FAIL: the smoke test failed, so nothing was sent to the Pi.")
    if a.smoke_only:
        print("Smoke test passed.")
        return 0
    try:
        if not a.no_copy:
            copy_to_pi(pi["dest"], policy, deploy)
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"FAIL: could not copy to the Pi at {pi['dest']} ({' '.join(map(str, e.cmd[:2]))} exited {e.returncode}). "
                         "Check that `ssh " + pi["dest"] + "` works without a password prompt.")
    agent = start_agent(pi["dest"], policy.name, history, python=pi.get("python", "python3"))
    try:
        code = subprocess.call(
            [*_sim_python(), "-m", "xfarm_cli.modules.pi_client", "--policy", str(policy), "--deploy", str(deploy), "--env", env,
             "--host", pi.get("host") or host_of(pi["dest"]), "--port", str(PORT), "--seconds", str(a.seconds), "--delay-ms", str(a.delay_ms), "--viewer"],
            env=_env_with_paths(root))
    finally:
        time.sleep(0.5)
        agent.terminate()
    return code


def _env_with_paths(root=None) -> dict:
    import os
    paths = [str(C.repo("xfarm", root)), str(C.repo("environments", root)), str(C.ROOT)]
    return dict(os.environ, PYTHONPATH=os.pathsep.join(paths), DHAV_ASSETS_DIR=C.assets_dir(root))


def _positive(text):
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be above 0")
    return value


def _not_negative(text):
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError("can't be negative")
    return value


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="xterra simulate", description=__doc__)
    ap.add_argument("--policy")
    ap.add_argument("--deploy")
    ap.add_argument("--farm")
    ap.add_argument("--env")
    ap.add_argument("--no-smoke", action="store_true", help="skip the CPU smoke test and go straight to the Pi")
    ap.add_argument("--no-copy", action="store_true", help="the files are already on the Pi: don't copy them again")
    ap.add_argument("--pi", help="user@host. Or set it once in ~/.xterra/pi.yaml")
    ap.add_argument("--seconds", type=_positive, default=60.0)
    ap.add_argument("--delay-ms", type=_not_negative, default=0.0, help="controlled delay, added in the simulator")
    ap.add_argument("--smoke-only", action="store_true")
    return cmd_run(ap.parse_args(argv))
