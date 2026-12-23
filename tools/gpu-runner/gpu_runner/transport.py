"""SSH to one server over a shared connection, so a login happens once and not per command.

Password servers log in by themselves from the password file. Servers that need a person
(Rudra's fingerprint) fail fast with NotConnected until `gpu-runner connect <name>` is run.
"""
import collections
import os
import random
import shlex
import subprocess
import time
from pathlib import Path

from . import config

MARK = "___XTERRA_OUTPUT___"
PERSIST = "8h"
UPLOAD_SKIP = (".git", "__pycache__", ".venv", "*.pyc", ".DS_Store")
# Into git: results and docs. Logs per step, videos and interim checkpoints go to Drive and stay on the server.
DOWNLOAD_SKIP = ("code", "tmp", "*.npz", "*.mp4", "events.out*", "model_*.pt", "saturated_*.pt", "wandb", "logs/**/*.pt")
MAX_FETCH = "50m"       # larger files stay on the server: they do not belong in git


class NotConnected(RuntimeError):
    pass


def _run(args, data=None, timeout=120, env=None):
    try:
        p = subprocess.run(args, input=data, capture_output=True, timeout=timeout, env=env)
    except (OSError, subprocess.TimeoutExpired) as e:
        return 255, "", str(e)
    return p.returncode, p.stdout.decode(errors="replace"), p.stderr.decode(errors="replace")


BACKOFF_FIRST = 30              # seconds before trying a server again after a whole round of failed logins
BACKOFF_MAX = 900               # the wait doubles each round, up to 15 minutes. A blocked or rate-limiting login service must not be hammered
CONNECT_ATTEMPTS = 6            # a login node that refuses or times out is the usual case on Rudra: try again, land elsewhere
COMMAND_ATTEMPTS = 3
CONN_ERRORS = ("connection", "closed by", "timed out", "refused", "reset", "broken pipe", "no route", "control socket",
               "mux_client", "permission denied", "banner", "kex_exchange", "network is unreachable")


def _now() -> float:
    return time.time()


def port_unreachable(why) -> bool:
    """The network said nothing (no answer, no route). Another try cannot land on another login node, so it is not worth repeating.
    A refusal or a banner timeout is different: that is one flaky login node, and the next try may reach a good one."""
    w = (why or "").lower()
    return "connect to host" in w and "banner" not in w and any(k in w for k in ("timed out", "no route", "unreachable"))


def connection_failed(rc, err) -> bool:
    """ssh itself failed (rc 255 with a network or login message), as opposed to the remote command failing."""
    return rc == 255 and any(w in (err or "").lower() for w in CONN_ERRORS)


class SSH:
    """One server over a small pool of shared connections.

    Several master connections are kept to different login nodes (Rudra has ten behind one address, and any one of them
    may refuse or time out). A command uses the first healthy master; if its connection fails it moves to the next and
    tries again, and a lost master is re-opened in the background of later calls."""

    def __init__(self, server: dict):
        self.name = server["name"]
        s = server["ssh"]
        self.dest = s.get("alias") or f"{s['user']}@{s['host']}"
        self.auth = s.get("auth", "agent")
        self.port = s.get("port")
        self.identity = os.path.expanduser(s.get("identity_file") or "")
        self.password_file = os.path.expanduser(s.get("password_file") or "")
        n = int(s.get("pool") or (2 if self.auth == "key" else 1))
        self.sockets = [str(config.home() / (f"cm-{self.name}" if i == 0 else f"cm-{self.name}-{i + 1}")) for i in range(n)]
        self.active = 0
        self.nodes = {}                                  # socket -> the login node it reached
        self.log = collections.deque(maxlen=50)          # (time, ok, error) of recent operations
        self._checked = {}                               # socket -> time it was last seen alive
        self._topped = 0.0
        self._top_gap = 60.0                             # seconds between best-effort top-ups; doubles while they fail
        self._fails = 0                                  # rounds of logins that all failed, in a row
        self._retry_at = 0.0                             # no new login before this time

    @property
    def socket(self):
        return self.sockets[self.active]

    def _base(self, sock=None):
        o = ["-o", f"ControlPath={sock or self.socket}", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30",
             "-o", "LogLevel=ERROR"]
        if self.port:
            o += ["-p", str(self.port)]
        if self.auth == "key":      # the bridge's own key. No one is there to answer a prompt, so it must never wait for one
            o += ["-i", self.identity, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
                  "-o", f"UserKnownHostsFile={config.home() / 'known_hosts'}"]
        if self.auth == "password":
            o += ["-o", "PubkeyAuthentication=no", "-o", "PreferredAuthentications=password,keyboard-interactive",
                  "-o", "NumberOfPasswordPrompts=1", "-o", "StrictHostKeyChecking=accept-new",
                  "-o", f"UserKnownHostsFile={config.home() / 'known_hosts'}"]
        return o

    def _env(self):
        env = dict(os.environ)
        if self.auth == "password":
            env.update(XTERRA_PW_FILE=self.password_file, SSH_ASKPASS=str(_askpass()),
                       SSH_ASKPASS_REQUIRE="force", DISPLAY=env.get("DISPLAY", ":0"))
        return env

    # ---- health ------------------------------------------------------------------------------------------------------
    def _note(self, ok, err=""):
        self.log.append((time.time(), ok, err))

    def _round(self, ok):
        """One round of logins ended. A success clears the wait; a failure doubles it (30 s, 1 min, 2, 4, ... 15 min, with jitter)."""
        if ok:
            self._fails, self._retry_at = 0, 0.0
            return
        self._fails += 1
        wait = min(BACKOFF_FIRST * 2 ** (self._fails - 1), BACKOFF_MAX) * (0.8 + 0.4 * random.random())
        self._retry_at = _now() + wait

    def cooling(self) -> float:
        """Seconds until a new login may be tried (0 when it may be tried now)."""
        return max(0.0, self._retry_at - _now())

    def health_info(self) -> dict:
        recent = list(self.log)[-20:]
        oks = [t for t, ok, _ in recent if ok]
        streak = 0
        for _, ok, _ in reversed(recent):
            if ok:
                break
            streak += 1
        return {"ok": sum(1 for _, ok, _ in recent if ok), "total": len(recent), "last_ok": max(oks) if oks else None,
                "failing_streak": streak, "last_error": next((e for _, ok, e in reversed(recent) if not ok), ""),
                "nodes": sorted(set(self.nodes.values())), "retry_in": int(self.cooling()), "masters_alive": sum(1 for s in self.sockets if self._check(s))}

    # ---- the pool ----------------------------------------------------------------------------------------------------
    def _check(self, sock, fresh=False):
        if not fresh and time.time() - self._checked.get(sock, 0) < 5:
            return True
        ok = _run(["ssh", "-O", "check", "-o", f"ControlPath={sock}", self.dest], timeout=20)[0] == 0
        if ok:
            self._checked[sock] = time.time()
        else:
            self._checked.pop(sock, None)
        return ok

    def alive(self):
        return any(self._check(s) for s in self.sockets)

    def _pick(self):
        """Make the first healthy master the active one."""
        for k in range(len(self.sockets)):
            i = (self.active + k) % len(self.sockets)
            if self._check(self.sockets[i]):
                self.active = i
                return True
        return False

    def _drop(self, sock):
        _run(["ssh", "-O", "exit", "-o", f"ControlPath={sock}", self.dest], timeout=10)
        self._checked.pop(sock, None)
        self.nodes.pop(sock, None)

    def _open(self, sock, timeout=60):
        """Open one master. Returns (ok, why not)."""
        args = ["ssh", "-fN", *self._base(sock), "-o", "ControlMaster=yes", "-o", f"ControlPersist={PERSIST}", self.dest]
        stdin = None if self.auth == "agent" else subprocess.DEVNULL     # a person may approve the agent login (fingerprint)
        try:
            p = subprocess.run(args, env=self._env(), stdin=stdin, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               timeout=180 if self.auth == "agent" else timeout)
        except (subprocess.TimeoutExpired, OSError) as e:
            return False, f"login timed out ({e})"
        if p.returncode != 0 or not self._check(sock, fresh=True):
            return False, (p.stderr.decode(errors="replace").strip().splitlines() or ["could not log in"])[-1][-120:]
        rc, out, _ = _run(["ssh", "-T", *self._base(sock), "-o", "ControlMaster=no", "-o", "BatchMode=yes", self.dest, "hostname"], timeout=20)
        if rc == 0 and out.strip():
            self.nodes[sock] = out.strip().splitlines()[-1]
        return True, ""

    def connect(self):
        """Open the shared connection, trying again (each try may land on another login node). Rudra asks for the fingerprint here."""
        if self.alive():
            self._pick()
            self._top_up(force=True)
            return
        tries = 1 if self.auth == "agent" else CONNECT_ATTEMPTS
        why, made, silent = "", 0, 0
        for attempt in range(tries):
            ok, why = self._open(self.sockets[0])
            made += 1
            if ok:
                self.active = 0
                self._note(True)
                self._round(True)
                self._top_up(force=True)
                return
            self._note(False, why)
            silent = silent + 1 if port_unreachable(why) else 0
            if silent >= 2:
                break                   # the network does not answer: more tries would only knock on a closed door
            if attempt + 1 < tries:
                time.sleep(min(1 + attempt, 4) * (0.5 + random.random()))
        self._round(False)
        raise NotConnected(f"{self.name}: could not log in after {made} tr{'y' if made == 1 else 'ies'} ({why}); "
                           f"next try in {int(self.cooling())} s")

    def reset(self):
        """Close every master, so the next call logs in again. For tests of a flaky login, and for a clean start."""
        for sock in self.sockets:
            self._drop(sock)

    def _top_up(self, force=False):
        """Best effort: keep the other masters open, on login nodes different from the ones already in use."""
        if self.auth == "agent" or len(self.sockets) < 2 or (not force and time.time() - self._topped < self._top_gap):
            return
        self._topped = time.time()
        for sock in self.sockets:
            if self._check(sock):
                continue
            for _ in range(3):
                ok, why = self._open(sock)
                self._top_gap = 60.0 if ok else min(self._top_gap * 2, BACKOFF_MAX)     # a spare that cannot open is tried less and less often
                if not ok:
                    break
                others = {n for s2, n in self.nodes.items() if s2 != sock}
                if self.nodes.get(sock) not in others:
                    break                       # a login node not yet in the pool
                self._drop(sock)                # the same node again: try for another

    def _ready(self):
        if self._pick():
            self._top_up()
            return
        if self.auth == "agent":
            raise NotConnected(f"{self.name}: not connected. Run: gpu-runner connect {self.name}")
        wait = self.cooling()
        if wait > 0:        # the last round of logins failed: do not knock again yet. `gpu-runner connect` still tries at once
            raise NotConnected(f"{self.name}: not trying to log in again for {int(wait)} s (the last {self._fails} "
                               f"round{'s' if self._fails != 1 else ''} failed)")
        self.connect()

    def _cmd(self):
        return ["ssh", "-T", *self._base(), "-o", "ControlMaster=no", "-o", "BatchMode=yes", self.dest]

    # ---- operations --------------------------------------------------------------------------------------------------
    def sh(self, script, timeout=120, retry=True):
        """Run a script in a login shell. Anything the shell's profile prints is dropped.
        If the connection fails (not the script), the next master is tried, up to three times. A script that must not
        run twice (it has side effects and no way to tell) passes retry=False."""
        rc, out, err = 255, "", ""
        for attempt in range(COMMAND_ATTEMPTS if retry else 1):
            self._ready()
            rc, out, err = _run([*self._cmd(), "bash -ls"], f"echo {MARK}\n{script}\n".encode(), timeout, self._env())
            if not connection_failed(rc, err):
                self._note(True)
                return rc, out.split(MARK + "\n", 1)[-1], err
            self._note(False, err.strip()[-120:])
            self._drop(self.socket)
        return rc, out.split(MARK + "\n", 1)[-1], err

    def _retrying(self, make_args, data=None, timeout=60):
        rc, out, err = 255, "", ""
        for attempt in range(COMMAND_ATTEMPTS):
            self._ready()
            rc, out, err = _run(make_args(), data, timeout, self._env())
            if not connection_failed(rc, err):
                self._note(True)
                return rc, out, err
            self._note(False, err.strip()[-120:])
            self._drop(self.socket)
        return rc, out, err

    def put(self, path, data: bytes):
        q = shlex.quote(path)
        rc, _, err = self._retrying(lambda: [*self._cmd(), f"cat > {q}.part && mv -f {q}.part {q}"], data, 60)
        if rc != 0:
            raise RuntimeError(f"{self.name}: could not write {path}: {err.strip()}")

    def _rsync(self, *args, timeout=900):
        def make():
            shell = " ".join(shlex.quote(a) for a in ["ssh", *self._base(), "-o", "ControlMaster=no", "-o", "BatchMode=yes"])
            return ["rsync", "-a", "--no-owner", "--no-group", "-e", shell, *args]
        rc, _, err = self._retrying(make, None, timeout)
        if rc != 0:
            raise RuntimeError(f"{self.name}: rsync failed: {err.strip()[-300:]}")

    def upload(self, local, remote, excludes=UPLOAD_SKIP):
        self._rsync(*[f"--exclude={e}" for e in excludes], f"{str(local).rstrip('/')}/", f"{self.dest}:{remote}/")

    def download(self, remote, local, excludes=DOWNLOAD_SKIP, max_size=MAX_FETCH):
        Path(local).mkdir(parents=True, exist_ok=True)
        size = [f"--max-size={max_size}"] if max_size else []
        self._rsync(*size, *[f"--exclude={e}" for e in excludes], f"{self.dest}:{remote}/", f"{local}/", timeout=3600)

    def stream(self, script):
        self._ready()
        return subprocess.call([*self._cmd(), script], env=self._env())


class Local:
    """The server this code runs on (the bridge on the A100). Same calls as SSH, with no network."""

    def __init__(self, server: dict):
        self.name = server["name"]

    def alive(self):
        return True

    def connect(self):
        pass

    def health_info(self) -> dict:
        return {"ok": 1, "total": 1, "last_ok": time.time(), "failing_streak": 0, "last_error": "", "nodes": ["local"], "masters_alive": 1}

    def sh(self, script, timeout=120, retry=True):
        rc, out, err = _run(["bash", "-ls"], f"cd \"$HOME\"\necho {MARK}\n{script}\n".encode(), timeout)
        return rc, out.split(MARK + "\n", 1)[-1], err

    def put(self, path, data: bytes):
        target = Path.home() / path
        part = target.with_name(target.name + ".part")
        part.write_bytes(data)
        os.replace(part, target)

    def _rsync(self, *args, timeout=900):
        rc, _, err = _run(["rsync", "-a", *args], timeout=timeout)
        if rc != 0:
            raise RuntimeError(f"{self.name}: rsync failed: {err.strip()[-300:]}")

    def upload(self, local, remote, excludes=UPLOAD_SKIP):
        (Path.home() / remote).mkdir(parents=True, exist_ok=True)
        self._rsync(*[f"--exclude={e}" for e in excludes], f"{str(local).rstrip('/')}/", f"{Path.home() / remote}/")

    def download(self, remote, local, excludes=DOWNLOAD_SKIP, max_size=MAX_FETCH):
        Path(local).mkdir(parents=True, exist_ok=True)
        size = [f"--max-size={max_size}"] if max_size else []
        self._rsync(*size, *[f"--exclude={e}" for e in excludes], f"{Path.home() / remote}/", f"{local}/", timeout=3600)

    def stream(self, script):
        return subprocess.call(["bash", "-lc", script], cwd=Path.home())


def make_transport(server: dict):
    return Local(server) if (server.get("ssh") or {}).get("local") else SSH(server)


def _askpass() -> Path:
    p = config.home() / "askpass.sh"
    if not p.exists():
        p.write_text('#!/bin/sh\ncat "$XTERRA_PW_FILE"\n', encoding="utf-8")
        p.chmod(0o700)
    return p
