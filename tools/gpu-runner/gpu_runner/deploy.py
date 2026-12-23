"""Put the bridge on the A100, and give it its own Rudra key. Run from the owner's Mac."""
import shlex
import subprocess

from . import config

TOOLS = "$HOME/IITM15/xterra/tools"
BRIDGE_DIR = "$HOME/.xterra/bridge"
REPO_URL = "https://github.com/energy-dust/GPU_Runner.git"
CRON_MARK = "# xterra-bridge"

GITCONFIG = """[user]
\tname = xterra-bridge
\temail = xterra-bridge@users.noreply.github.com
[credential]
\thelper = store --file={home}/.xterra/git-credentials
"""

# Runs inside tmux. The lock means a second copy exits at once: never two bridges.
RUN = """#!/bin/bash
exec 9>"$HOME/.xterra/bridge.lock"
flock -n 9 || exit 0
export GIT_CONFIG_GLOBAL="$HOME/.xterra/gitconfig" XTERRA_HOME="$HOME/.xterra"
export PATH="$HOME/IITM15/xterra/tools/mamba/envs/tools/bin:$PATH"
cd "$HOME/.xterra/bridge/GPU_Runner" || exit 1
git pull -q --rebase --autostash
exec env PYTHONPATH=. "$HOME/IITM15/xterra/tools/envs/train/bin/python" -m gpu_runner.cli bridge --interval 60 >> "$HOME/.xterra/bridge.log" 2>&1
"""

WATCHDOG = """#!/bin/bash
T="$HOME/IITM15/xterra/tools/mamba/envs/tools/bin/tmux"
"$T" -L xterra has-session -t bridge 2>/dev/null || "$T" -L xterra new-session -d -s bridge "bash $HOME/.xterra/bridge-run.sh"
"""


def _require(rc_out_err, what):
    rc, out, err = rc_out_err
    if rc != 0:
        raise SystemExit(f"{what} failed: {(err or out).strip()[-400:]}")
    return out


def bridge_servers(servers: dict, home: str, rudra_login: dict) -> dict:
    """Server settings as seen from the A100: itself is local, and Rudra uses the bridge's key."""
    out = {}
    for name, s in servers.items():
        s = {k: v for k, v in s.items() if k != "name"}
        if name == "a100":
            # The bridge runs here with no login, so name what must still be hidden from anything it publishes.
            login = s.get("ssh") or {}
            s["private_words"] = sorted({*(s.get("private_words") or []), *(str(login[k]) for k in ("user", "host") if login.get(k))})
            s["ssh"] = {"local": True}
        elif name == "rudra":
            s["ssh"] = {"host": rudra_login["host"], "port": rudra_login["port"], "user": rudra_login["user"],
                        "auth": "key", "identity_file": "~/.xterra/rudra_key"}
        elif (s.get("ssh") or {}).get("auth") == "password":
            s["ssh"] = {**s["ssh"], "password_file": f"~/.xterra/{name}.pw"}
        out[name] = s
    return {"servers": out}


def rudra_login() -> dict:
    """Host, port and account behind the `rudra` alias in the owner's ~/.ssh/config."""
    out = subprocess.run(["ssh", "-G", "rudra"], capture_output=True, text=True, check=True).stdout
    kv = dict(line.split(" ", 1) for line in out.splitlines() if " " in line)
    return {"host": kv["hostname"], "port": int(kv["port"]), "user": kv["user"]}


def authorized_line(public_key: str, source_ip: str) -> str:
    return f'from="{source_ip}",no-agent-forwarding,no-X11-forwarding {public_key.strip()} xterra-bridge'


def setup_rudra_key(svc, source_ip: str) -> None:
    a100, rudra = svc.t("a100"), svc.t("rudra")
    pub = _require(a100.sh('umask 077; mkdir -p ~/.xterra; [ -f ~/.xterra/rudra_key ] || '
                           'ssh-keygen -q -t ed25519 -N "" -C xterra-bridge -f ~/.xterra/rudra_key; cat ~/.xterra/rudra_key.pub'),
                   "Creating the key").strip().splitlines()[-1]
    key = " ".join(pub.split()[:2])
    line = authorized_line(key, source_ip)
    _require(rudra.sh(f'umask 077; mkdir -p ~/.ssh; touch ~/.ssh/authorized_keys; grep -qF {shlex.quote(key)} ~/.ssh/authorized_keys '
                      f'|| printf "%s\\n" {shlex.quote(line)} >> ~/.ssh/authorized_keys'), "Adding the key on Rudra")
    login = rudra_login()
    out = _require(a100.sh(f'ssh -i ~/.xterra/rudra_key -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=20 '
                           f'-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=~/.xterra/known_hosts -p {login["port"]} '
                           f'{login["user"]}@{login["host"]} hostname'), "Logging in to Rudra with the key")
    print(f"Rudra key works from the A100: {out.strip()}")


def deploy_bridge(svc, repo) -> None:
    import yaml
    a100 = svc.t("a100")
    home = _require(a100.sh("echo $HOME"), "Reading the A100").strip()
    has_token = a100.sh("test -s ~/.xterra/git-credentials")[0] == 0
    if not has_token:
        raise SystemExit("The GitHub token isn't on the A100 yet (~/.xterra/git-credentials).")
    a100.put(".xterra/gitconfig", GITCONFIG.format(home=home).encode())
    git = f'GIT_CONFIG_GLOBAL="$HOME/.xterra/gitconfig" {TOOLS}/mamba/envs/tools/bin/git'
    _require(a100.sh(f'mkdir -p {BRIDGE_DIR}; [ -d {BRIDGE_DIR}/GPU_Runner/.git ] || {git} clone -q {REPO_URL} {BRIDGE_DIR}/GPU_Runner; '
                     f'test -d {BRIDGE_DIR}/GPU_Runner/gpu_runner', timeout=300),
             "Cloning GPU_Runner (has it been pushed?)")
    settings = bridge_servers(svc.servers, home, rudra_login())
    a100.put(".xterra/servers.yaml", yaml.safe_dump(settings, sort_keys=False).encode())
    a100.put(".xterra/redact.txt", ("\n".join(svc.names) + "\n").encode())
    a100.put(".xterra/bridge-run.sh", RUN.encode())
    a100.put(".xterra/bridge-watchdog.sh", WATCHDOG.encode())
    pw = config.home() / "h100.pw"
    a100.put(".xterra/h100.pw", pw.read_bytes())
    cron = f"*/5 * * * * bash $HOME/.xterra/bridge-watchdog.sh {CRON_MARK}"
    # Directories need the execute bit to be entered; chmod 600 on * would lock bridge/.
    _require(a100.sh('find ~/.xterra -type d -exec chmod 700 {} \\; ; find ~/.xterra -type f -exec chmod 600 {} \\; ; '
                     'chmod 700 ~/.xterra/askpass.sh ~/.xterra/bridge-run.sh ~/.xterra/bridge-watchdog.sh 2>/dev/null; '
                     f'[ -x ~/.xterra/askpass.sh ] || {{ printf "#!/bin/sh\\ncat \\"\\$XTERRA_PW_FILE\\"\\n" > ~/.xterra/askpass.sh; chmod 700 ~/.xterra/askpass.sh; }}; '
                     f'( crontab -l 2>/dev/null | grep -vF {shlex.quote(CRON_MARK)}; echo {shlex.quote(cron)} ) | crontab -; '
                     'bash ~/.xterra/bridge-watchdog.sh; sleep 3; '
                     f'{TOOLS}/mamba/envs/tools/bin/tmux -L xterra has-session -t bridge && echo running'), "Starting the bridge")
    print("Bridge running on the A100. It restarts by itself through cron.")
