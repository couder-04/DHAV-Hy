"""OS-agnostic helpers, with macOS / Windows / Linux simulated (platform.system monkeypatched)."""

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from xfarm import osutil, safe_eval
from xfarm.runners import local


@pytest.fixture(params=["Linux", "Darwin", "Windows"])
def osname(request, monkeypatch):
    monkeypatch.setattr(osutil.platform, "system", lambda: request.param)
    return request.param


def test_gl_backends_per_os(osname):
    want = {"Linux": ("egl", "osmesa"), "Darwin": ("glfw", "cgl"), "Windows": ("glfw", "wgl")}[osname]
    assert osutil.gl_backends() == want
    assert osutil.system("win32") == "Windows" and osutil.system("FreeBSD") == "Linux"
    assert osutil.gl_valid(want[1]) and not osutil.gl_valid("bogus")
    assert osutil.gl_valid("egl") == (osname == "Linux")  # MuJoCo rejects egl on macOS/Windows


def test_gl_order_follows_this_os_and_env_override(osname, monkeypatch):
    monkeypatch.setattr(safe_eval, "GL_BACKENDS", osutil.gl_backends())
    first, second = osutil.gl_backends()
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    assert safe_eval.gl_order() == [first, second]
    monkeypatch.setenv("MUJOCO_GL", second)
    assert safe_eval.gl_order() == [second, first]
    monkeypatch.setenv("MUJOCO_GL", "egl" if osname != "Linux" else "cgl")  # not valid here: ignored
    assert safe_eval.gl_order() == [first, second]


def test_gl_env_sets_pyopengl_only_for_linux_headless():
    e = osutil.gl_env({"PYOPENGL_PLATFORM": "egl", "X": "1"}, "glfw")
    assert e["MUJOCO_GL"] == "glfw" and "PYOPENGL_PLATFORM" not in e and e["X"] == "1"
    assert osutil.gl_env({}, "osmesa") == {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}


def test_group_kwargs(osname):
    kw = osutil.group_kwargs()
    if osname == "Windows":
        assert kw == {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)}
    else:
        assert kw == {"start_new_session": True}


def test_kill_tree_windows_uses_taskkill(monkeypatch):
    monkeypatch.setattr(osutil.platform, "system", lambda: "Windows")
    calls = []
    monkeypatch.setattr(osutil.os, "killpg", lambda *a: pytest.fail("no killpg on Windows"), raising=False)
    how = osutil.kill_tree(1234, hard=True, run=lambda argv, **kw: calls.append((argv, kw)))
    assert calls[0][0] == ["taskkill", "/PID", "1234", "/T", "/F"] and calls[0][1]["timeout"] == 30
    osutil.kill_tree(1234, hard=False, run=lambda argv, **kw: calls.append((argv, kw)))
    assert "/F" not in calls[1][0] and how.startswith("taskkill")


def test_kill_tree_posix_signals_the_group(monkeypatch):
    monkeypatch.setattr(osutil.platform, "system", lambda: "Linux")
    seen = []
    monkeypatch.setattr(osutil.os, "getpgid", lambda pid: 77, raising=False)
    monkeypatch.setattr(osutil.os, "killpg", lambda pg, sig: seen.append((pg, sig)), raising=False)
    osutil.kill_tree(5, hard=True)
    osutil.kill_tree(5, hard=False)
    assert seen == [(77, signal.SIGKILL), (77, signal.SIGTERM)]


def test_pid_alive_never_signals_on_windows(monkeypatch):
    monkeypatch.setattr(osutil.platform, "system", lambda: "Windows")
    monkeypatch.setattr(osutil.os, "kill", lambda *a: pytest.fail("os.kill(pid, 0) terminates on Windows"))
    monkeypatch.setattr(osutil, "_win_alive", lambda pid: pid == 42)
    assert osutil.pid_alive(42) and not osutil.pid_alive(43)
    assert local._alive(None) is True


def test_real_process_tree_kill():
    """Real child in its own group, killed with kill_popen on whatever OS runs the test."""
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], **osutil.group_kwargs())
    assert osutil.pid_alive(p.pid)
    osutil.kill_popen(p)
    assert p.wait(timeout=30) != 0
    assert not osutil.pid_alive(p.pid) or os.name != "nt"  # POSIX: reaped by wait


def test_crashed_codes(osname):
    assert safe_eval.crashed(-11) and safe_eval.crashed(139) and safe_eval.crashed(0xC0000005)
    assert not safe_eval.crashed(0) and not safe_eval.crashed(1)


def test_link_or_copy_falls_back_to_copy(tmp_path, monkeypatch):
    src = tmp_path / "a.xml"
    src.write_text("<mujoco/>", encoding="utf-8")

    def no_symlink(*a, **k):
        raise OSError(1314, "A required privilege is not held by the client")  # Windows without dev mode
    monkeypatch.setattr(osutil.os, "symlink", no_symlink)
    assert osutil.link_or_copy(src, tmp_path / "b.xml") == "copy"
    assert (tmp_path / "b.xml").read_text(encoding="utf-8") == "<mujoco/>"


def test_shell_script_argv(osname, monkeypatch, tmp_path):
    monkeypatch.setattr(osutil.shutil, "which", lambda n: None)
    assert osutil.shell_script_argv(tmp_path / "s.sh") is None
    monkeypatch.setattr(osutil.shutil, "which", lambda n: "C:/Git/bin/bash.exe" if osname == "Windows" else "/bin/bash")
    argv = osutil.shell_script_argv(tmp_path / "s.sh", "x")
    assert argv[2:] == ["x"] and "\\" not in argv[1] if osname == "Windows" else argv[1] == str(tmp_path / "s.sh")


def test_no_posix_only_calls_outside_osutil():
    """killpg / setsid / SIGKILL / fcntl / shell=True / start_new_session only live in osutil.py."""
    pkg = Path(osutil.__file__).parent
    bad = []
    for f in pkg.rglob("*.py"):
        if f.name == "osutil.py" or "templates" in f.parts:  # templates run on Kaggle / HPC (Linux)
            continue
        text = f.read_text(encoding="utf-8")
        for needle in ("killpg", "setsid", "SIGKILL", "import fcntl", "shell=True", "start_new_session", "os.symlink"):
            if needle in text:
                bad.append(f"{f.relative_to(pkg)}: {needle}")
    assert not bad, bad


def test_text_io_always_utf8():
    """Every read_text / write_text in the package passes an encoding (Windows uses cp1252 otherwise)."""
    import ast
    pkg = Path(osutil.__file__).parent
    bad = []
    for f in pkg.rglob("*.py"):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("read_text", "write_text")
                    and not n.args[1:] and not (n.func.attr == "read_text" and n.args)
                    and "encoding" not in {k.arg for k in n.keywords}):
                bad.append(f"{f.relative_to(pkg)}:{n.lineno}")
    assert not bad, bad
