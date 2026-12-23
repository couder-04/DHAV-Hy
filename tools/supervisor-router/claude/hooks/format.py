#!/usr/bin/env python3
"""PostToolUse hook for Write and Edit: format the file that was just written.

Runs a formatter only when the project already uses it, so it never
introduces a style the project did not choose. Never blocks: any failure
is ignored.
"""
import os
import shutil
import subprocess
import sys

from _common import project_root, read_input

PRETTIER_EXT = {
    ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".css", ".scss",
    ".json", ".vue", ".svelte", ".html", ".yaml", ".yml",
}


def pyproject_mentions(root, section):
    try:
        with open(os.path.join(root, "pyproject.toml")) as handle:
            return section in handle.read()
    except OSError:
        return False


def pick_formatter(root, path):
    ext = os.path.splitext(path)[1].lower()
    if ext in PRETTIER_EXT:
        prettier = os.path.join(root, "node_modules", ".bin", "prettier")
        if os.path.exists(prettier):
            return [prettier, "--write", "--log-level", "silent", path]
    elif ext == ".py":
        uses_ruff = (
            os.path.exists(os.path.join(root, "ruff.toml"))
            or os.path.exists(os.path.join(root, ".ruff.toml"))
            or pyproject_mentions(root, "[tool.ruff")
        )
        if uses_ruff and shutil.which("ruff"):
            return ["ruff", "format", "--quiet", path]
        if pyproject_mentions(root, "[tool.black") and shutil.which("black"):
            return ["black", "--quiet", path]
    elif ext == ".go" and shutil.which("gofmt"):
        return ["gofmt", "-w", path]
    elif ext == ".rs" and shutil.which("rustfmt"):
        return ["rustfmt", "--edition", "2021", path]
    return None


def main():
    data = read_input()
    raw = (data.get("tool_input") or {}).get("file_path")
    if not raw:
        return
    cwd = data.get("cwd") or os.getcwd()
    path = os.path.realpath(os.path.join(cwd, raw))
    root = project_root(data)
    if not os.path.isfile(path) or not path.startswith(root + os.sep):
        return
    command = pick_formatter(root, path)
    if command:
        subprocess.run(command, cwd=root, capture_output=True, timeout=20)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
    sys.exit(0)
