"""OS-simulation tests: GL backend choice per platform (no MuJoCo import needed)."""
import ast
from pathlib import Path

import pytest

from envsuite import render

PKG = Path(render.__file__).resolve().parent


@pytest.fixture
def env(monkeypatch):
    for k in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


@pytest.mark.parametrize("plat", ["darwin", "win32"])
def test_native_default_untouched(env, plat):
    env.setattr(render.sys, "platform", plat)
    render.ensure_gl_backend()
    import os
    assert "MUJOCO_GL" not in os.environ and "PYOPENGL_PLATFORM" not in os.environ


@pytest.mark.parametrize("plat,bad", [("darwin", "egl"), ("win32", "osmesa"), ("darwin", "wgl")])
def test_invalid_override_dropped(env, plat, bad):
    import os
    env.setattr(render.sys, "platform", plat)
    env.setenv("MUJOCO_GL", bad)
    env.setenv("PYOPENGL_PLATFORM", "egl")
    with pytest.warns(RuntimeWarning):
        render.ensure_gl_backend()
    assert "MUJOCO_GL" not in os.environ and "PYOPENGL_PLATFORM" not in os.environ


@pytest.mark.parametrize("plat,good", [("darwin", "cgl"), ("darwin", "glfw"), ("win32", "wgl"),
                                       ("linux", "glfw"), ("linux", "osmesa")])
def test_valid_override_kept(env, plat, good):
    import os
    env.setattr(render.sys, "platform", plat)
    env.setenv("MUJOCO_GL", good)
    render.ensure_gl_backend()
    assert os.environ["MUJOCO_GL"] == good


@pytest.mark.parametrize("libs,want", [({"EGL"}, "egl"), ({"OSMesa"}, "osmesa"), (set(), "egl")])
def test_linux_headless(env, libs, want):
    import os
    env.setattr(render.sys, "platform", "linux")
    env.setattr(render, "_have_lib", lambda n: n in libs)
    render.ensure_gl_backend()
    assert os.environ["MUJOCO_GL"] == want and os.environ["PYOPENGL_PLATFORM"] == want


def test_linux_desktop_untouched(env):
    import os
    env.setattr(render.sys, "platform", "linux")
    env.setenv("DISPLAY", ":0")
    render.ensure_gl_backend()
    assert "MUJOCO_GL" not in os.environ


def test_no_posix_only_calls():
    bad = {"killpg", "setsid", "fcntl", "symlink", "getuid", "fork"}
    for f in PKG.rglob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and n.attr in bad:
                pytest.fail(f"{f.name}:{n.lineno} uses {n.attr}")
            if isinstance(n, ast.keyword) and n.arg == "shell" and getattr(n.value, "value", False) is True:
                pytest.fail(f"{f.name}:{n.lineno} uses shell=True")
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in n.names] + [getattr(n, "module", None) or ""]
                assert "fcntl" not in names, f.name
