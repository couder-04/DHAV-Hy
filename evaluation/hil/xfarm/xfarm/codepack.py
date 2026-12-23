"""Code packs: everything a remote job installs, built on the laptop so remote jobs need
no GitHub access (no tokens, no Kaggle/Colab secrets).

A pack holds two installables, built from *committed* sources only:

* ``dhav-envsuite`` at the tag pinned by the job's xfarm commit (``[tool.uv.sources]`` in
  that commit's pyproject, cross-checked against its ``uv.lock``), taken from a local
  environments clone (``paths.envsuite_repo``, default ``../environments``) or, failing
  that, a cached bare mirror cloned once with the laptop's own git auth;
* ``xfarm`` at the job's commit.

Each is ``git archive``d, then built into a pure-python wheel (``uv build``; source
tarball fallback). Packs are cached per (xfarm commit, envsuite commit) under
``runs/_code/<key>/`` and reused by every job and target (Kaggle dataset, Colab Drive
folder, PARAM login node).

``remote.code_source: git`` keeps the old path (pip installs both from GitHub; private
repos then need a ``GITHUB_TOKEN`` secret on the remote).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from . import gitutil
from .config import Config

MANIFEST = "xfarm-code.json"
SOURCES = ("archive", "git")


class PackError(RuntimeError):
    pass


def code_source(cfg: Config) -> str:
    """``remote.code_source`` (archive | git); default archive. Legacy ``kaggle.code_source``
    (git | bundle) is ignored: ``bundle`` is what archive now does for every target."""
    v = str((cfg.get("remote") or {}).get("code_source") or "archive").lower()
    if v not in SOURCES:
        raise PackError(f"remote.code_source must be one of {SOURCES}, got {v!r}")
    return v


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- what the job commit pins ---------------------------------------------------------
def pinned_envsuite(cfg: Config, commit: str) -> dict:
    """{git, tag, commit|None} pinned by xfarm@commit; falls back to cfg['envsuite']."""
    es = cfg["envsuite"]
    out = {"git": es["git"], "tag": es["tag"], "commit": None, "from": "config"}
    try:
        pp = gitutil.git("show", f"{commit}:pyproject.toml", cwd=cfg.root)
    except gitutil.GitError:
        return out
    m = re.search(r'^dhav-envsuite\s*=\s*\{[^}]*git\s*=\s*"([^"]+)"[^}]*tag\s*=\s*"([^"]+)"', pp, re.M)
    if m:
        out.update(git=m.group(1), tag=m.group(2), **{"from": "pyproject"})
    try:
        lock = gitutil.git("show", f"{commit}:uv.lock", cwd=cfg.root)
        m = re.search(r'name = "dhav-envsuite"\s*\nversion = "[^"]+"\s*\nsource = \{ git = "[^"]*\?tag='
                      + re.escape(out["tag"]) + r'#([0-9a-f]{40})"', lock)
        if m:
            out["commit"] = m.group(1)
    except gitutil.GitError:
        pass
    return out


# ---- local sources ------------------------------------------------------------------
def _has(repo: Path, rev: str) -> str | None:
    try:
        return gitutil.git("rev-parse", "--verify", "-q", f"{rev}^{{commit}}", cwd=repo)
    except gitutil.GitError:
        return None


def _editable_envsuite() -> Path | None:
    try:
        from importlib.metadata import distribution
        du = distribution("dhav-envsuite").read_text("direct_url.json")
        url = (json.loads(du) if du else {}).get("url", "")
        if url.startswith("file://"):
            return Path(url[len("file://"):])
    except Exception:  # noqa: BLE001
        return None
    return None


def envsuite_candidates(cfg: Config) -> list[Path]:
    c = []
    if os.environ.get("XFARM_ENVSUITE_REPO"):
        c.append(Path(os.environ["XFARM_ENVSUITE_REPO"]).expanduser())
    p = cfg.get_path("paths", "envsuite_repo")
    if p:
        c.append(p)
    e = _editable_envsuite()
    if e:
        c.append(e)
    c.append(cfg.runs_dir / "_code" / "envsuite.git")  # cached bare mirror
    seen, out = set(), []
    for x in c:
        x = x.resolve()
        if x not in seen and ((x / ".git").exists() or (x / "HEAD").is_file()):
            seen.add(x)
            out.append(x)
    return out


def resolve_envsuite(cfg: Config, pin: dict, clone: bool = True) -> tuple[Path, str]:
    """(local repo, commit) for the pinned envsuite tag; fetches the tag / clones a mirror if needed."""
    tag, want = pin["tag"], pin.get("commit")
    tried = []
    for repo in envsuite_candidates(cfg):
        sha = _has(repo, tag)
        if not sha:
            gitutil.ok("fetch", "-q", "origin", "tag", tag, "--no-tags", cwd=repo)
            sha = _has(repo, tag)
        tried.append(f"{repo} ({'tag ' + tag + ' -> ' + sha[:10] if sha else 'no tag ' + tag})")
        if sha and (not want or sha == want):
            return repo, sha
    mirror = cfg.runs_dir / "_code" / "envsuite.git"
    if clone and not mirror.exists():
        mirror.parent.mkdir(parents=True, exist_ok=True)
        try:  # laptop-side, with the laptop's own git auth (gh / credential helper / GITHUB_TOKEN env)
            gitutil.git("clone", "-q", "--bare", pin["git"], str(mirror))
            sha = _has(mirror, tag)
            if sha and (not want or sha == want):
                return mirror, sha
            tried.append(f"{mirror} (fresh mirror: {'tag ' + tag + ' -> ' + sha[:10] if sha else 'no tag'})")
        except gitutil.GitError as e:
            shutil.rmtree(mirror, ignore_errors=True)
            tried.append(f"clone {pin['git']} failed: {str(e)[-200:]}")
    raise PackError(f"cannot find dhav-envsuite {tag}" + (f" at {want[:10]} (uv.lock)" if want else "")
                    + ". Tried: " + "; ".join(tried or ["nothing"])
                    + ". Set paths.envsuite_repo to your environments clone and `git fetch --tags` there.")


def ensure_commit(repo: Path, commit: str) -> str:
    sha = _has(repo, commit)
    if not sha:
        gitutil.ok("fetch", "-q", "origin", commit, cwd=repo)
        sha = _has(repo, commit)
    if not sha:
        raise PackError(f"xfarm commit {commit[:12]} is not in {repo}: `git fetch` (or push it from the "
                        "submitting laptop) first")
    return sha


# ---- building -----------------------------------------------------------------------
def _commit_epoch(repo: Path, sha: str) -> str:
    try:
        return gitutil.git("show", "-s", "--format=%ct", sha, cwd=repo)
    except gitutil.GitError:
        return "315532800"


def build_one(repo: Path, sha: str, name: str, out: Path, wheel: bool = True) -> Path:
    """git archive repo@sha, then build a wheel from it (fallback: ship the source tarball)."""
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="xfarm-pack-") as td:
        td = Path(td)
        src_tgz = td / f"{name}-src-{sha[:10]}.tar.gz"
        p = subprocess.run(["git", "archive", "--format=tar.gz", f"--prefix={name}/", "-o", str(src_tgz), sha],
                           cwd=repo, env=gitutil.git_env(), text=True, capture_output=True, encoding="utf-8")
        if p.returncode != 0:
            raise PackError(f"git archive {name}@{sha[:10]} failed: {p.stderr.strip()[-300:]}")
        if wheel:
            with tarfile.open(src_tgz) as t:
                t.extractall(td / "x", filter="data") if sys.version_info >= (3, 12) else t.extractall(td / "x")
            env = {**os.environ, "SOURCE_DATE_EPOCH": _commit_epoch(repo, sha)}
            wd = td / "whl"
            cmds = []
            if shutil.which("uv"):
                cmds.append(["uv", "build", "--wheel", "--out-dir", str(wd), str(td / "x" / name)])
            cmds.append([sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(wd), str(td / "x" / name)])
            for cmd in cmds:
                r = subprocess.run(cmd, env=env, text=True, capture_output=True, encoding="utf-8")
                whl = sorted(wd.glob("*.whl")) if r.returncode == 0 and wd.is_dir() else []
                if whl:
                    dst = out / whl[0].name
                    shutil.copy2(whl[0], dst)
                    return dst
        dst = out / src_tgz.name
        shutil.copy2(src_tgz, dst)
        return dst


def pack_key(xfarm_sha: str, env_sha: str) -> str:
    return f"xfarm-code-{xfarm_sha[:10]}-{env_sha[:8]}"  # also the Kaggle dataset slug (<= 50 chars)


def load_manifest(d: Path) -> dict | None:
    m = d / MANIFEST
    if not m.is_file():
        return None
    man = json.loads(m.read_text(encoding="utf-8"))
    for part in ("envsuite", "xfarm"):
        f = d / man[part]["file"]
        if not f.is_file() or _sha256(f) != man[part]["sha256"]:
            return None
    man["dir"] = str(d)
    return man


def build_pack(cfg: Config, commit: str, wheel: bool = True) -> dict:
    """Build (or reuse) the pack for xfarm@commit. Returns its manifest (+ ``dir``, ``cached``)."""
    if not commit or commit == "HEAD":
        commit = gitutil.head_commit(cfg.root) or ""
    if not commit:
        raise PackError(f"{cfg.root} is not a git checkout: commit first (remote jobs install committed code)")
    xsha = ensure_commit(cfg.root, commit)
    pin = pinned_envsuite(cfg, xsha)
    erepo, esha = resolve_envsuite(cfg, pin)
    key = pack_key(xsha, esha)
    d = cfg.runs_dir / "_code" / key
    man = load_manifest(d)
    if man:
        man["cached"] = True
        return man
    tmp = d.with_name(key + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    ef = build_one(erepo, esha, "envsuite", tmp, wheel)
    xf = build_one(cfg.root, xsha, "xfarm", tmp, wheel)
    man = {"key": key, "schema": 1,
           "envsuite": {"dist": "dhav-envsuite", "extras": "onnx,torch", "tag": pin["tag"], "commit": esha,
                        "pinned_by": pin["from"], "file": ef.name, "sha256": _sha256(ef)},
           "xfarm": {"dist": "xfarm", "extras": "train", "commit": xsha, "file": xf.name, "sha256": _sha256(xf)}}
    (tmp / MANIFEST).write_text(json.dumps(man, indent=2), encoding="utf-8")
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)
    man.update(dir=str(d), cached=False)
    return man


def files(man: dict) -> list[Path]:
    d = Path(man["dir"])
    return [d / man["envsuite"]["file"], d / man["xfarm"]["file"], d / MANIFEST]


def settings_block(man: dict, remote_dir: str, inline: bool = False) -> dict:
    """The ``code`` entry for bootstrap SETTINGS: where the files sit on the remote."""
    s = {"source": "archive", "dir": remote_dir, "key": man["key"],
         "envsuite": {k: man["envsuite"][k] for k in ("dist", "extras", "file", "sha256", "tag", "commit")},
         "xfarm": {k: man["xfarm"][k] for k in ("dist", "extras", "file", "sha256", "commit")}}
    if inline:
        s["inline"] = {p.name: base64.b64encode(p.read_bytes()).decode() for p in files(man)[:2]}
    return s


def git_block(cfg: Config, commit: str) -> dict:
    pin = pinned_envsuite(cfg, commit) if commit and commit != "HEAD" else {
        "git": cfg["envsuite"]["git"], "tag": cfg["envsuite"]["tag"]}
    g = cfg["github"]
    return {"source": "git", "envsuite_git": pin["git"], "envsuite_tag": pin["tag"],
            "xfarm_git": f"https://github.com/{g['org']}/{g['xfarm_repo']}"}


def describe(man: dict) -> str:
    e, x = man["envsuite"], man["xfarm"]
    return (f"{man['key']}{' (cached)' if man.get('cached') else ''}: {e['file']} "
            f"[{e['tag']} @ {e['commit'][:10]}] + {x['file']} [@ {x['commit'][:10]}]")
