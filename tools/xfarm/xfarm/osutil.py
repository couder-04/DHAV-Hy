"""OS-specific bits in one place: MuJoCo GL backends, process groups, killing a process tree,
liveness checks, symlink-or-copy. Everything else in xfarm uses pathlib and argv lists only.

Training (mjlab) is Linux + CUDA only and runs remotely (Kaggle / Colab / HPC); every local
command (queue, status, fetch, publish, render, CPU eval, leaderboard, pool check) works on
macOS, Windows and Linux through these helpers.
"""

from __future__ import annotations

import os
import platform
import shutil
import signal
import subprocess
from pathlib import Path

# MuJoCo accepts these MUJOCO_GL values per OS (mujoco/rendering/classic/gl_context.py).
# glfw works everywhere (on macOS MuJoCo always uses CGL offscreen, on Windows WGL via GLFW).
_GL = {"Darwin": ("glfw", "cgl"), "Windows": ("glfw", "wgl"), "Linux": ("egl", "osmesa")}
_VALID = {"Darwin": {"glfw", "cgl"}, "Windows": {"glfw", "wgl"}, "Linux": {"egl", "osmesa", "glfw", "glx"}}


def system(name: str | None = None) -> str:
    """``Darwin`` / ``Windows`` / ``Linux`` (unknown POSIX systems are treated as Linux)."""
    s = name or platform.system()
    return s if s in _GL else ("Windows" if s.lower().startswith(("win", "cygwin", "msys")) else "Linux")


def is_windows(name: str | None = None) -> bool:
    return system(name) == "Windows"


def gl_backends(name: str | None = None) -> tuple[str, ...]:
    """Offscreen MuJoCo GL backends to try, in order, on this OS."""
    return _GL[system(name)]


def gl_valid(gl: str | None, name: str | None = None) -> bool:
    return bool(gl) and gl.lower() in _VALID[system(name)]


def gl_env(env: dict, gl: str) -> dict:
    """``env`` with ``MUJOCO_GL=gl``; ``PYOPENGL_PLATFORM`` only for the Linux headless backends
    (PyOpenGL has no 'glfw'/'cgl'/'wgl' platform; a stale value from the parent is dropped)."""
    out = {**env, "MUJOCO_GL": gl}
    if gl in ("egl", "osmesa"):
        out["PYOPENGL_PLATFORM"] = gl
    else:
        out.pop("PYOPENGL_PLATFORM", None)
    return out


def group_kwargs(name: str | None = None) -> dict:
    """``Popen`` kwargs that put the child in its own process group / session, so the whole
    tree (the child and its eval workers) can be stopped together."""
    if is_windows(name):
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)}
    return {"start_new_session": True}


def kill_tree(pid: int, hard: bool = True, name: str | None = None, run=subprocess.run) -> str:
    """Stop ``pid`` and its children. POSIX: signal its process group (SIGKILL or SIGTERM).
    Windows: ``taskkill /T`` (``/F`` when hard); there is no SIGKILL / killpg there.
    Returns how it was done; never raises for an already-gone process."""
    pid = int(pid)
    if is_windows(name):
        argv = ["taskkill", "/PID", str(pid), "/T"] + (["/F"] if hard else [])
        try:
            run(argv, capture_output=True, timeout=30, check=False)
            return "taskkill " + " ".join(argv[1:])
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            os.kill(pid, signal.SIGTERM)  # TerminateProcess on Windows (this process only)
        except OSError:
            pass
        return "TerminateProcess"
    sig = signal.SIGKILL if hard else signal.SIGTERM
    try:
        os.killpg(os.getpgid(pid), sig)
        return f"killpg {sig.name}"
    except (OSError, AttributeError):
        try:
            os.kill(pid, sig)
        except OSError:
            pass
        return f"kill {sig.name}"


def kill_popen(p: subprocess.Popen, hard: bool = True) -> None:
    """``kill_tree`` for a Popen started with ``group_kwargs()``; falls back to ``p.kill()``."""
    try:
        kill_tree(p.pid, hard=hard)
    except Exception:  # noqa: BLE001
        pass
    try:
        if p.poll() is None:
            p.kill()
    except OSError:
        pass


def pid_alive(pid, name: str | None = None) -> bool:
    """True if ``pid`` runs (or cannot be checked). Never signals on Windows: ``os.kill(pid, 0)``
    there is TerminateProcess, i.e. it would kill the job it is asking about."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return True
    if is_windows(name):
        return _win_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    try:  # a zombie (exited, not yet reaped) counts as gone (Linux /proc only)
        st = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split(") ")[-1].split()[0]
        return st != "Z"
    except OSError:
        return True


def _win_alive(pid: int) -> bool:
    try:
        import ctypes
        k = ctypes.windll.kernel32  # type: ignore[attr-defined]
        h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return k.GetLastError() == 5  # access denied: exists
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return not ok or code.value == 259  # STILL_ACTIVE
    except Exception:  # noqa: BLE001
        return True


def link_or_copy(src: Path, dest: Path) -> str:
    """Symlink ``dest`` -> ``src``; copy when symlinks are not allowed (Windows without
    Developer Mode / admin, some network or FAT drives)."""
    try:
        os.symlink(Path(src).resolve(), dest)
        return "symlink"
    except (OSError, NotImplementedError):
        shutil.copy2(src, dest)
        return "copy"


def shell_script_argv(script: Path, *args: str) -> list[str] | None:
    """argv to run a ``.sh`` script with bash (never ``shell=True``, never the shebang directly).
    None when no bash is found (plain Windows without Git Bash / WSL on PATH)."""
    bash = shutil.which("bash")
    if bash is None:
        return None
    s = str(script)
    if is_windows():
        s = Path(script).as_posix()  # Git Bash understands C:/x/y.sh
    return [bash, s, *args]


def utf8_stream(stream):
    """Make a text stream (stdout/stderr) write UTF-8 and never fail on odd characters
    (Windows consoles default to a legacy code page)."""
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):  # pytest capture, already-wrapped streams
        pass
    return stream


def sync_tree(root: Path) -> int:
    """fsync every file under ``root`` (and the folders on POSIX) so a hard exit right after
    cannot leave half-written outputs. Returns the number of files synced; never raises."""
    n = 0
    root = Path(root)
    if not root.exists():
        return 0
    for p in ([root] if root.is_file() else [root, *root.rglob("*")]):
        try:
            if p.is_file():
                with open(p, "rb+") as f:
                    os.fsync(f.fileno())
                n += 1
            elif p.is_dir() and os.name != "nt":  # Windows cannot open a folder for fsync
                fd = os.open(str(p), os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        except OSError:
            pass
    return n


def hard_exit(code: int = 0, sync: Path | None = None, _exit=os._exit) -> None:
    """Flush stdout/stderr, fsync ``sync`` (a folder), then leave with ``os._exit``: no atexit
    hooks, no destructors, no simulator/GL/CUDA teardown that can hang or segfault."""
    import sys
    if sync is not None:
        sync_tree(Path(sync))
    for s in (sys.stdout, sys.stderr):
        try:
            s.flush()
        except Exception:  # noqa: BLE001 - closed / replaced streams
            pass
    _exit(int(code))


def call_with_timeout(fn, timeout_s: float) -> tuple[bool, BaseException | None]:
    """Run ``fn()`` in a daemon thread for at most ``timeout_s`` seconds.

    Returns ``(finished, error)``. On timeout the thread is left behind (it is a daemon: it
    never blocks the interpreter from leaving) and ``(False, None)`` comes back."""
    import threading
    box: dict = {}

    def run():
        try:
            fn()
        except BaseException as e:  # noqa: BLE001
            box["err"] = e

    t = threading.Thread(target=run, name="xfarm-timeout-call", daemon=True)
    t.start()
    t.join(max(0.0, float(timeout_s)))
    if t.is_alive():
        return False, None
    return True, box.get("err")
