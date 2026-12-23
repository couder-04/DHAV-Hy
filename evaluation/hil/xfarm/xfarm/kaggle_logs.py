"""``xfarm logs <job> [--live|--follow]``: read a Kaggle kernel's log, also while it runs.

``kaggle kernels logs`` (ListKernelSessionOutput) is empty for a live session: Kaggle writes that
file only when the session ends. Live text comes from the kernels logs stream, the endpoint the
official kaggle package (>= 2.2) uses for ``kaggle kernels logs --follow``::

    GET {api}/v1/kernels/logs/stream/{owner}/{slug}     (Accept: text/event-stream)

While the session runs it is a server-sent event stream (``data: {"stream_name", "time",
"data"}`` events, ended by ``data: END_OF_LOG``) that stays open; after the session it returns
the saved log as a JSON list of the same entries. If that path is missing (older API), the
SDK's RPC form ``POST {api}/v1/kernels.KernelsApiService/GetKernelSessionLogsStream`` with
``ApiGetKernelSessionLogsStreamRequest`` (userName, kernelSlug) is tried.

Auth and base URL are built the way kagglesdk's ``KaggleHttpClient`` does: ``api.kaggle.com``
(``kagglesdk.kaggle_env.get_endpoint``), ``Authorization: Bearer <token>`` for a ``KGAT_`` API
token, HTTP basic ``(username, key)`` for a legacy key - with the credentials of the pool
account that claimed the job. The SDK itself sends with no timeout (an open stream would hang
forever), so the request is sent here with ``timeout=(connect, idle)``: a read that gets no
bytes for ``idle`` seconds ends the read, which for a live stream just means "paused at the
latest line". Credentials are never printed or logged.
"""

from __future__ import annotations

import collections
import json
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

END_SENTINEL = "END_OF_LOG"
DEFAULT_API = "https://api.kaggle.com"
STREAM_PATH = "/v1/kernels/logs/stream/{owner}/{slug}"
RPC_PATH = "/v1/kernels.KernelsApiService/GetKernelSessionLogsStream"
TERMINAL = ("complete", "error", "cancelacknowledged", "cancelrequested", "cancelled")


class IdleTimeout(Exception):
    """No bytes for ``idle`` seconds: the stream paused at the latest line."""


class StreamError(Exception):
    """Network / HTTP problem, with a message that is safe to print (no credentials)."""


# --------------------------------------------------------------------------- parsing

def entry_text(ev) -> list[str]:
    """Text lines of one log entry: a dict ``{stream_name, time, data}`` (or ``text`` /
    ``message`` / ``line``), a JSON string of one or a list of those, or plain text."""
    if isinstance(ev, list):
        return [t for e in ev for t in entry_text(e)]
    if isinstance(ev, dict):
        for k in ("data", "text", "message", "line", "log"):
            if isinstance(ev.get(k), str):
                return ev[k].splitlines() or [""]
        return []
    if not isinstance(ev, str):
        return [str(ev)]
    s = ev.strip()
    if s[:1] in ("{", "["):
        try:
            return entry_text(json.loads(s))
        except json.JSONDecodeError:
            pass
    return ev.splitlines() or [""]


class SSEParser:
    """Server-sent events, line by line. ``feed(line)`` returns finished event payloads: the
    ``data:`` lines of one event (joined by newlines) end at a blank line, or at the next
    ``data:`` line starting a JSON entry when the server does not separate events. Comments
    (``:``) and other fields are ignored. ``END_OF_LOG`` sets ``ended``. ``flush()`` returns
    the pending event (used when the stream pauses or closes)."""

    def __init__(self):
        self.buf: list[str] = []
        self.ended = False

    def flush(self) -> list[str]:
        out = ["\n".join(self.buf)] if self.buf else []
        self.buf = []
        return out

    def feed(self, raw) -> list[str]:
        if self.ended:
            return []
        line = (raw if isinstance(raw, str) else raw.decode("utf-8", "replace")).rstrip("\r\n")
        if line == "":
            return self.flush()
        if line.startswith(":") or not line.startswith("data:"):
            return []
        payload = line[6:] if line[5:6] == " " else line[5:]
        if payload == END_SENTINEL:
            self.ended = True
            return self.flush()
        out = self.flush() if self.buf and payload[:1] in ("{", "[") else []
        self.buf.append(payload)
        return out


def sse_events(lines: Iterable[str]) -> Iterator[str]:
    """All event payloads of a finished SSE text."""
    p = SSEParser()
    for ln in lines:
        yield from p.feed(ln)
        if p.ended:
            return
    yield from p.flush()


def blob_entries(text: str) -> Iterator[str]:
    """Lines of a saved (non-SSE) log: a JSON list of entries, or plain text."""
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        yield from text.splitlines()
        return
    yield from entry_text(payload if isinstance(payload, list) else [payload])


# --------------------------------------------------------------------------- transport

class Response:
    """What ``read_stream`` needs from a connection (the fakes in tests implement this)."""
    sse: bool = True

    def lines(self) -> Iterator[str]:  # raises IdleTimeout / StreamError
        raise NotImplementedError

    def text(self) -> str:
        raise NotImplementedError

    def close(self) -> None:
        pass


def api_base() -> str:
    try:
        from kagglesdk.kaggle_env import KaggleEnv, get_endpoint, get_env
        env = get_env()
        ep = get_endpoint(env)
        return ep if env == KaggleEnv.PROD else f"{ep}/api"
    except Exception:  # noqa: BLE001 - kagglesdk missing or changed: the public prod endpoint
        return DEFAULT_API


def auth_for(account: dict):
    """requests auth for a pool account, like kagglesdk's KaggleHttpClient._try_fill_auth."""
    import requests

    key = str(account.get("key") or "")

    class Bearer(requests.auth.AuthBase):
        def __init__(self, token):
            self._t = token

        def __call__(self, r):
            r.headers["Authorization"] = f"Bearer {self._t}"
            return r

        def __repr__(self):
            return "Bearer(<hidden>)"
    if key.startswith("KGAT_"):
        return Bearer(key)
    return requests.auth.HTTPBasicAuth(str(account.get("username") or ""), key)


def _safe(e: BaseException) -> str:
    """Exception text without anything that looks like a credential."""
    import re
    s = f"{type(e).__name__}: {e}"
    s = re.sub(r"(KGAT_)[A-Za-z0-9_\-]+", r"\1***", s)
    s = re.sub(r"(Authorization['\"]?\s*[:=]\s*['\"]?)[^'\"\s,}]+(\s+[^'\"\s,}]+)?", r"\1***", s)
    return s[:300]


class HttpResponse(Response):
    def __init__(self, resp, idle: float):
        self._r, self.idle = resp, idle
        self.sse = (resp.headers.get("Content-Type") or "").lower().startswith("text/event-stream")

    def _wrap(self, fn):
        import requests
        try:
            import urllib3.exceptions as u3
            timeouts, other = (u3.ReadTimeoutError, TimeoutError), (u3.HTTPError,)
        except ImportError:  # pragma: no cover - requests always brings urllib3
            timeouts, other = (TimeoutError,), ()
        try:
            return fn()
        except (requests.exceptions.ReadTimeout, *timeouts):
            raise IdleTimeout(str(self.idle)) from None
        except (requests.exceptions.RequestException, OSError, *other) as e:
            if "timed out" in str(e).lower():
                raise IdleTimeout(str(self.idle)) from None
            raise StreamError(_safe(e)) from None

    def lines(self):
        # line by line as bytes arrive (iter_lines waits for 512-byte chunks, which would
        # hold back the latest lines until the idle timeout and then lose them)
        raw = self._r.raw
        try:
            raw.decode_content = True
        except AttributeError:
            pass
        while True:
            b = self._wrap(raw.readline)
            if not b:
                return
            yield b.decode("utf-8", "replace") if isinstance(b, bytes) else b

    def text(self):
        def read():
            self._r.encoding = self._r.encoding or "utf-8"
            return self._r.text
        return self._wrap(read)

    def close(self):
        try:
            self._r.close()
        except Exception:  # noqa: BLE001, S110
            pass


def http_open(account: dict, kernel: str, connect_timeout: float, idle_timeout: float) -> Response:
    """Open the logs stream of ``kernel`` (``owner/slug``) as ``account``."""
    try:
        import requests
    except ImportError as e:
        raise StreamError("the `requests` package is missing: `uv pip install kaggle`") from e
    owner, _, slug = kernel.partition("/")
    slug = slug.split("/")[0]
    base, auth = api_base(), auth_for(account)
    hdr = {"User-Agent": "kaggle-api/v1.7.0 xfarm", "Accept": "text/event-stream, */*"}
    to = (connect_timeout, idle_timeout)
    try:
        r = requests.get(base + STREAM_PATH.format(owner=owner, slug=slug), headers=hdr, auth=auth,
                         stream=True, timeout=to)
        if r.status_code in (404, 405):
            r.close()
            body = {"userName": owner, "kernelSlug": slug}
            try:
                from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionLogsStreamRequest
                q = ApiGetKernelSessionLogsStreamRequest()
                q.user_name, q.kernel_slug = owner, slug
                body = ApiGetKernelSessionLogsStreamRequest.to_dict(q)
            except Exception:  # noqa: BLE001, S110 - same JSON by hand
                pass
            r = requests.post(base + RPC_PATH, json=body, headers={**hdr, "Content-Type": "application/json"},
                              auth=auth, stream=True, timeout=to)
    except requests.exceptions.RequestException as e:
        if "timed out" in str(e).lower():
            raise StreamError(f"could not connect to the Kaggle API within {connect_timeout:.0f}s") from None
        raise StreamError(f"could not reach the Kaggle API ({_safe(e)})") from None
    if r.status_code in (401, 403):
        r.close()
        raise StreamError(f"Kaggle refused the log stream for {kernel} (HTTP {r.status_code}): wrong account "
                          f"or kernel slug, or the account key is no longer valid")
    if r.status_code >= 400:
        r.close()
        raise StreamError(f"Kaggle log stream for {kernel}: HTTP {r.status_code}")
    return HttpResponse(r, idle_timeout)


# --------------------------------------------------------------------------- reading

class Printer:
    """Prints lines (UTF-8), optionally also to ``--out``; with ``tail`` it holds the first
    burst and prints only its last N lines."""

    def __init__(self, out=None, tail: int | None = None, save: Path | None = None):
        from .osutil import utf8_stream
        self.out = out or utf8_stream(sys.stdout)
        self.tail = collections.deque(maxlen=tail) if tail else None
        self.fh = open(save, "a", encoding="utf-8", newline="\n") if save else None  # noqa: SIM115
        self.count = 0

    def line(self, s: str) -> None:
        self.count += 1
        if self.tail is not None:
            self.tail.append(s)
            return
        self._emit(s)

    def _emit(self, s: str) -> None:
        self.out.write(s + "\n")
        self.out.flush()
        if self.fh:
            self.fh.write(s + "\n")
            self.fh.flush()

    def flush_tail(self) -> None:
        if self.tail is not None:
            for s in self.tail:
                self._emit(s)
            self.tail = None

    def note(self, s: str) -> None:
        from .osutil import utf8_stream
        self.flush_tail()
        err = utf8_stream(sys.stderr)
        err.write(f"[xfarm] {s}\n")
        err.flush()

    def close(self) -> None:
        self.flush_tail()
        if self.fh:
            self.fh.close()


def read_once(resp: Response, pr: Printer, skip: int = 0, deadline: float | None = None,
              clock: Callable[[], float] = time.monotonic) -> tuple[str, int]:
    """Print the entries of one connection, skipping the first ``skip`` lines (the server
    replays from the start on reconnect). Returns (why it stopped, lines seen in total):
    ``end`` (END_OF_LOG or saved log), ``closed``, ``idle`` or ``deadline``."""
    seen = 0

    def emit(payload) -> None:
        nonlocal seen
        for t in entry_text(payload):
            seen += 1
            if seen > skip:
                pr.line(t)
    try:
        if not resp.sse:
            for t in blob_entries(resp.text()):
                seen += 1
                if seen > skip:
                    pr.line(t)
            return "end", seen
        p = SSEParser()
        why = "closed"
        try:
            for ln in resp.lines():
                for payload in p.feed(ln):
                    emit(payload)
                if p.ended:
                    why = "end"
                    break
                if deadline is not None and clock() > deadline:
                    why = "deadline"
                    break
        except IdleTimeout:
            why = "idle"
        for payload in p.flush():  # what arrived before a pause / close
            emit(payload)
        return why, seen
    finally:
        resp.close()


def stream_logs(open_fn: Callable[[], Response], pr: Printer, *, follow: bool = False,
                status_fn: Callable[[], str] | None = None, max_s: float = 3600, idle: float = 15,
                sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                max_failures: int = 5) -> int:
    """Read the stream; with ``follow`` reconnect (backoff 2..30 s) until the kernel is
    terminal, printing only lines not printed before. Returns an exit code."""
    deadline = clock() + max_s if max_s else None
    seen, fails, backoff = 0, 0, 2.0
    while True:
        try:
            why, total = read_once(open_fn(), pr, skip=seen, deadline=deadline, clock=clock)
        except StreamError as e:
            fails += 1
            if not follow or fails >= max_failures:
                pr.note(f"log stream failed: {e}")
                return 1
            pr.note(f"log stream error ({e}); retrying in {backoff:.0f}s")
            why, total = "error", seen
        else:
            fails = 0 if total > seen else fails
        progressed = total > seen
        seen = max(seen, total)
        pr.flush_tail()
        if why == "end":
            pr.note("end of log (session finished)")
            return 0
        if why == "deadline":
            pr.note(f"stopped after the overall limit of {max_s:.0f}s (--max-time)")
            return 0
        if not follow:
            if why == "idle":
                pr.note(f"no new output for {idle:g}s (stream paused at latest line); "
                        f"use --follow to keep reading")
            else:
                pr.note("stream closed")
            return 0
        st = None
        if status_fn:
            try:
                st = status_fn()
            except Exception as e:  # noqa: BLE001 - keep following, the stream decides
                pr.note(f"could not read kernel status ({_safe(e)})")
        if st in TERMINAL:
            # one last read for the tail of the log, then stop
            try:
                _w, total = read_once(open_fn(), pr, skip=seen, deadline=deadline, clock=clock)
                seen = max(seen, total)
            except StreamError:
                pass
            pr.note(f"kernel is {st}; done")
            return 0
        if deadline is not None and clock() > deadline:
            pr.note(f"stopped after the overall limit of {max_s:.0f}s (--max-time)")
            return 0
        backoff = 2.0 if progressed else min(30.0, backoff * 2)
        sleep(backoff)


# --------------------------------------------------------------------------- command

def local_log_paths(cfg, job: dict) -> list[Path]:
    """Where a job's log is on this machine (fetched/collected run, local runner)."""
    run = cfg.runs_dir / job["experiment"] / job["id"]
    return [run / "logs" / "run.log", run / "out" / "logs" / "run.log",
            cfg.runs_dir / "_local" / job["id"] / "log.txt"]


def elsewhere_hint(cfg, job: dict) -> str:
    t = job.get("target")
    paths = ", ".join(str(p) for p in local_log_paths(cfg, job))
    if t == "local":
        return f"job {job['id']} runs locally; its log is {cfg.runs_dir / '_local' / job['id'] / 'log.txt'}"
    if t == "colab":
        return (f"job {job['id']} runs on Colab: the live log is the notebook's cell output; after the run "
                f"it is in the Drive job folder at out/logs/run.log (`xfarm collect {job['id'][:12]}` copies it to {paths.split(', ')[0]})")
    if t == "param":
        rd = (job.get("remote") or {}).get("remote_dir") or "the job folder on the login node"
        return f"job {job['id']} runs on PARAM (SLURM): the log is the slurm-*.out file in {rd}"
    return f"job {job['id']} has no Kaggle kernel; look in {paths}"


def run_logs(cfg, job: dict, a, *, open_fn=None, status_fn=None, account=None, out=None,
             sleep=time.sleep, clock=time.monotonic) -> int:
    """``xfarm logs``. Default: a finished kernel prints its saved log; a running one is read
    like ``--live`` (until the stream pauses for ``--idle-timeout`` s)."""
    tail = int(a.tail) if getattr(a, "tail", None) else None
    save = Path(a.out) if getattr(a, "out", None) else None
    live, follow = bool(getattr(a, "live", False)), bool(getattr(a, "follow", False))
    idle = float(getattr(a, "idle_timeout", 15) or 15)
    connect = float(getattr(a, "connect_timeout", 10) or 10)
    max_s = float(getattr(a, "max_time", 3600) or 0)

    def note(s):
        from .osutil import utf8_stream
        err = utf8_stream(sys.stderr)
        err.write(f"[xfarm] {s}\n")
        err.flush()

    if job.get("target") != "kaggle":
        for p in local_log_paths(cfg, job):
            if p.is_file() and not live and not follow:
                pr = Printer(out, tail, save)
                for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    pr.line(ln)
                pr.close()
                note(f"log: {p}")
                return 0
        note(elsewhere_hint(cfg, job))
        return 1 if not job.get("target") else 0
    kernel = (job.get("remote") or {}).get("kernel")
    acct_name = (job.get("remote") or {}).get("account") or (job.get("kaggle") or {}).get("account")
    if not kernel:
        note(f"job {job['id']} is {job['state']} and has no Kaggle kernel yet (not submitted); nothing to read")
        return 1
    if job["state"] in ("done", "failed", "cancelled") and not (live or follow):
        for p in local_log_paths(cfg, job)[:2]:
            if p.is_file():
                pr = Printer(out, tail, save)
                for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    pr.line(ln)
                pr.close()
                note(f"log (collected): {p}")
                return 0
    if status_fn is None or open_fn is None:
        from .runners import get_runner
        r = get_runner("kaggle", cfg)
        if account is None:
            account = r.pool.get(acct_name)
        status_fn = status_fn or (lambda: r.status(job))
        open_fn = open_fn or (lambda: http_open(account, kernel, connect, idle))
    st = None
    try:
        st = status_fn()
    except Exception as e:  # noqa: BLE001 - the stream works without it
        note(f"could not read kernel status ({_safe(e)}); reading the stream anyway")
    terminal = st in TERMINAL
    note(f"{kernel} ({acct_name}): kernel {st or 'unknown'}"
         + ("" if terminal else (" - following until it ends" if follow else
                                 f" - live log, stops after {idle:g}s without new output")))
    pr = Printer(out, tail, save)
    try:
        return stream_logs(open_fn, pr, follow=follow and not terminal, status_fn=status_fn,
                           max_s=max_s, idle=idle, sleep=sleep, clock=clock)
    except KeyboardInterrupt:
        pr.note("interrupted")
        return 130
    finally:
        pr.close()
        if save:
            note(f"saved to {save}")
