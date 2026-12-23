# xfarm remote bootstrap (generated; do not edit). Job: $job_id
# Installs the pinned eval suite + xfarm at commit $commit (from the shipped code pack,
# no GitHub access needed), gets the starter kit,
# then runs `xfarm run-job`. Works on Kaggle, Colab and plain Linux.
import base64, json, os, pathlib, shutil, subprocess, sys, time, zipfile, tarfile

T0 = time.time()
JOB = json.loads(base64.b64decode("$job_b64"))
SETTINGS = json.loads(base64.b64decode("$settings_b64"))
WORK = pathlib.Path(SETTINGS["work_dir"]); WORK.mkdir(parents=True, exist_ok=True)
OUT = pathlib.Path(SETTINGS["out_dir"]); OUT.mkdir(parents=True, exist_ok=True)
if SETTINGS.get("session_hours"):  # run-job fits training + eval into what is left of the session
    os.environ.setdefault("XFARM_SESSION_DEADLINE", str(T0 + float(SETTINGS["session_hours"]) * 3600))
# The host's own log keeps only the last few thousand lines (Kaggle): keep the full log in out/.
LOG = OUT / "logs" / "run.log"; LOG.parent.mkdir(parents=True, exist_ok=True)


def call(cmd, drain_s=30):
    """Run ``cmd``; stream its output to stdout and to out/logs/run.log. Returns the exit code.

    Waits for the process, not for the end of its output: a leftover grandchild (e.g. an env
    worker) that still holds the pipe can't keep the session alive after ``cmd`` has exited."""
    import threading
    p = subprocess.Popen(list(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def pump():
        with open(LOG, "ab") as log:
            for line in iter(p.stdout.readline, b""):
                try:
                    sys.stdout.buffer.write(line); sys.stdout.flush()
                    log.write(line); log.flush()
                except (OSError, ValueError):
                    pass

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    rc = p.wait()
    t.join(drain_s)
    if t.is_alive():
        print(f"[xfarm] exit {rc}; its output pipe is still held open by a leftover process: not waiting",
              flush=True)
    return rc


def note(msg):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(msg + "\n")


def sh(*cmd, hint=None):
    note("+ " + " ".join(cmd))
    rc = call(cmd)  # output streams to the log: pip/git errors stay visible
    if rc != 0:
        print(f"[xfarm] command failed (exit {rc}): {' '.join(cmd)}", flush=True)
        if hint:
            print("[xfarm] hint:", hint, flush=True)
        raise SystemExit(rc)


def secret(name):
    if os.environ.get(name):
        return os.environ[name]
    try:  # Kaggle: Add-ons -> Secrets (only for kernels ticked in the UI)
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        pass
    try:  # Colab: key icon -> Secrets
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return None


CODE = SETTINGS["code"]
pip = [sys.executable, "-m", "pip", "install", "--progress-bar", "off", "--disable-pip-version-check"]


def _sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_pkg(part):
    """Locate one shipped installable; copes with hosts that auto-extract uploads."""
    want = CODE[part]["file"]
    root = pathlib.Path(CODE["dir"])
    hits = [p for p in ([root / want] + sorted(root.rglob(want))) if p.is_file()]
    if hits:
        got = _sha256(hits[0])
        if got != CODE[part]["sha256"]:
            raise SystemExit(f"[xfarm] {hits[0]} sha256 {got[:12]} != expected {CODE[part]['sha256'][:12]}")
        return hits[0]
    stem = want[:-4] if want.endswith(".whl") else want.split(".tar")[0]
    for d in sorted(p for p in root.rglob("*") if p.is_dir() and p.name.startswith(stem)):
        if any(d.glob("*.dist-info")):  # extracted wheel: zip it back (RECORD hashes still match)
            out = WORK / "wheels" / want
            out.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted(d.rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(d).as_posix())
            return out
        for q in sorted(d.rglob("pyproject.toml")):  # extracted source archive
            return q.parent
    raise SystemExit(f"[xfarm] {want} not found under {root} (files: "
                     f"{[str(p.relative_to(root)) for p in root.rglob('*')][:20]})")


def _installed(key):
    """Same code already installed in this environment (a re-run on a persistent host)?"""
    import importlib.util
    m = WORK / ".xfarm-installed"
    return (m.is_file() and m.read_text(encoding="utf-8").strip() == key
            and all(importlib.util.find_spec(n) is not None for n in ("envsuite", "xfarm")))


CODE_KEY = CODE.get("key") or f"git:{CODE.get('envsuite_tag')}:{JOB.get('commit')}"
if _installed(CODE_KEY):
    note(f"[xfarm] code {CODE_KEY} already installed; skipping pip")
elif CODE["source"] == "archive":
    # Everything was built on the laptop from committed code: no GitHub access needed here.
    if CODE.get("inline"):
        root = WORK / "code" / CODE["key"]
        root.mkdir(parents=True, exist_ok=True)
        for name, data in CODE["inline"].items():
            (root / name).write_bytes(base64.b64decode(data))
        CODE["dir"] = str(root)
    e, x = find_pkg("envsuite"), find_pkg("xfarm")
    print(f"[xfarm] code pack {CODE['key']}: envsuite {CODE['envsuite']['tag']} "
          f"@ {CODE['envsuite']['commit'][:10]}, xfarm @ {CODE['xfarm']['commit'][:10]}", flush=True)
    sh(*pip, f"{CODE['envsuite']['dist']}[{CODE['envsuite']['extras']}] @ {e.resolve().as_uri()}",
       f"{CODE['xfarm']['dist']}[{CODE['xfarm']['extras']}] @ {x.resolve().as_uri()}",
       hint="the shipped packages are local files; a failure here is a PyPI dependency or disk problem")
else:  # remote.code_source: git (fallback). Private repos need a GITHUB_TOKEN secret on this host.
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    _tok = secret("GITHUB_TOKEN")
    if _tok:  # auth header via env (never in argv / URLs / logs)
        os.environ.update({"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
                           "GIT_CONFIG_VALUE_0": "AUTHORIZATION: basic "
                           + base64.b64encode(("x-access-token:" + _tok).encode()).decode()})
    print("[xfarm] code_source=git; GITHUB_TOKEN", "found" if _tok else "NOT set", flush=True)
    sh(*pip, "dhav-envsuite[onnx,torch] @ git+" + CODE["envsuite_git"] + "@" + CODE["envsuite_tag"],
       "xfarm[train] @ git+" + CODE["xfarm_git"] + "@" + JOB["commit"],
       hint="git clone exit 128 = repo private/unreachable: use remote.code_source: archive (default), "
            "or attach a GITHUB_TOKEN secret to this kernel/notebook")
if not _installed(CODE_KEY):
    (WORK / ".xfarm-installed").write_text(CODE_KEY, encoding="utf-8")
note(f"[xfarm] setup (install) {time.time() - T0:.0f}s")

# starter kit (task registration + robot assets; never vendored in git)
def _listing(root, depth=2):
    root = pathlib.Path(root)
    if not root.exists():
        return [f"{root} (missing)"]
    rows = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if len(rel.parts) <= depth:
            rows.append(f"{root.name}/{rel}{'/' if p.is_dir() else ''}")
    return rows or [f"{root} (empty)"]


def find_starter(src, starter, dataset=None, username=None, input_root=None):
    """Unpack/copy the starter kit into ``starter``; fail early with a clear message if the
    dataset is not mounted (e.g. a private dataset not shared with this Kaggle account)."""
    src, starter = pathlib.Path(src), pathlib.Path(starter)
    if starter.exists() and any(starter.iterdir()):
        kids = [p for p in starter.iterdir() if not p.name.startswith((".", "__MACOSX"))]
        return kids[0] if len(kids) == 1 and kids[0].is_dir() else starter
    if not src.exists() and input_root and dataset:  # newer mount layouts nest the slug deeper
        slug = dataset.split("/")[-1]
        hits = [p for p in sorted(pathlib.Path(input_root).rglob(slug)) if p.is_dir()] \
            if pathlib.Path(input_root).exists() else []
        if hits:
            src = hits[0]
    if not src.exists():
        who = f"Kaggle user {username}" if username else "this Kaggle account"
        lines = [f"[xfarm] starter dataset {dataset or src} not mounted; share it with {who} as Viewer"
                 + (f" (kaggle.com/datasets/{dataset} -> Settings -> Sharing)" if dataset else "")
                 + ", then resubmit.", f"[xfarm] looked for {src}"]
        if input_root:
            lines.append(f"[xfarm] {input_root} contains:")
            lines += ["[xfarm]   " + r for r in _listing(input_root)]
        print("\n".join(lines), flush=True)
        raise SystemExit(3)
    if src.is_dir():
        zips = sorted(list(src.rglob("*.zip")) + list(src.rglob("*.tar.gz")))
        if zips:
            src = zips[0]
        else:  # an unzipped checkout: Kaggle's input mount is slow per file, so leave history out
            shutil.copytree(src, starter, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    if src.is_file():
        with (zipfile.ZipFile(src) if src.suffix == ".zip" else tarfile.open(src)) as arc:
            arc.extractall(starter)
    if not starter.exists() or not any(starter.iterdir()):
        print(f"[xfarm] starter kit at {src} is empty or not a zip/tar.gz/folder", flush=True)
        raise SystemExit(3)
    kids = [p for p in starter.iterdir() if not p.name.startswith((".", "__MACOSX"))]
    return kids[0] if len(kids) == 1 and kids[0].is_dir() else starter


starter = find_starter(SETTINGS["starter_src"], WORK / "starter", SETTINGS.get("starter_dataset"),
                       SETTINGS.get("kaggle_username"), SETTINGS.get("input_root"))

os.environ.update(SETTINGS.get("env", {}))
os.environ["XFARM_STARTER_DIR"] = str(starter)
sub = os.environ.get("XFARM_REMOTE_ASSETS_SUBDIR")
if sub:
    os.environ["DHAV_ASSETS_DIR"] = str(starter / sub)
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["XFARM_ROOT"] = str(WORK)
(WORK / "config").mkdir(exist_ok=True); (WORK / "experiments").mkdir(exist_ok=True)
(WORK / "job.json").write_text(json.dumps(JOB), encoding="utf-8")
cmd = [sys.executable, "-m", "xfarm", "run-job", str(WORK / "job.json"), "--out", str(OUT),
       "--device", SETTINGS.get("device", "auto")]
note(f"[xfarm] setup (install + starter kit) {time.time() - T0:.0f}s")
note("+ " + " ".join(cmd))
rc = call(cmd)
if LOG.stat().st_size > 50 * 2 ** 20:  # keep out/ small: a long training log compresses ~10x
    import gzip
    with open(LOG, "rb") as f, gzip.open(str(LOG) + ".gz", "wb") as g:
        shutil.copyfileobj(f, g)
    LOG.unlink()
jr = OUT / "job_result.json"
if not jr.is_file():  # run-job died hard (e.g. a segfault) before writing anything
    print(f"[xfarm] run-job exit {rc} without job_result.json", flush=True)
    jr.write_text(json.dumps({"job_id": JOB.get("id"), "status": "failed", "eval_status": "failed",
                              "error": f"run-job exit {rc} before job_result.json",
                              "policy_files": sorted(p.name for p in (OUT / "policy").glob("*"))
                              if (OUT / "policy").is_dir() else []}, indent=2), encoding="utf-8")
print(jr.read_text(encoding="utf-8"), flush=True)
if json.loads(jr.read_text(encoding="utf-8")).get("status") != "done":
    raise SystemExit(rc or 1)
# status done (maybe with eval warnings): exit 0 so the kernel completes and outputs are kept
if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):  # Kaggle script kernel: leave now, so the kernel is COMPLETE
    sys.stdout.flush(); sys.stderr.flush()   # (not on Colab: there this file runs inside the notebook)
    os._exit(0)
