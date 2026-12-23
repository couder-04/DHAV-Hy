"""xfarm logs: SSE parsing, live/idle stop, follow dedup, tail, terminal and non-Kaggle paths.
No network: the stream is a fake Response."""
import io
import json
import types
from pathlib import Path

import pytest

from xfarm import kaggle_logs as kl


class Fake(kl.Response):
    def __init__(self, lines=(), idle=False, sse=True, text="", error=None):
        self._lines, self._idle, self.sse, self._text, self._err = list(lines), idle, sse, text, error
        self.closed = False

    def lines(self):
        yield from self._lines
        if self._err:
            raise kl.StreamError(self._err)
        if self._idle:
            raise kl.IdleTimeout("15")

    def text(self):
        return self._text

    def close(self):
        self.closed = True


def ev(s, stream="stdout"):
    return "data: " + json.dumps({"stream_name": stream, "time": 1.0, "data": s})


def pr(tail=None, save=None):
    buf = io.StringIO()
    return kl.Printer(buf, tail, save), buf


def test_sse_parser_json_text_multiline_and_end():
    lines = [": keepalive", ev("a\n"), "", "data: raw text", "", "data: one", "data: two", "",
             "event: x", ev("b"), ev("c"), "data: END_OF_LOG", ev("never")]
    got = list(kl.sse_events(lines))
    assert [t for g in got for t in kl.entry_text(g)] == ["a", "raw text", "one", "two", "b", "c"]


def test_entry_text_variants():
    assert kl.entry_text({"stream_name": "stderr", "data": "x\ny"}) == ["x", "y"]
    assert kl.entry_text('{"message": "m"}') == ["m"]
    assert kl.entry_text("[{\"data\": \"p\"}, {\"text\": \"q\"}]") == ["p", "q"]
    assert kl.entry_text("{not json") == ["{not json"]
    assert kl.entry_text("héllo ✓") == ["héllo ✓"]


def test_live_stops_on_idle_and_flushes_pending():
    p, buf = pr()
    f = Fake([ev("step 1"), "", "data: step 2"], idle=True)
    rc = kl.stream_logs(lambda: f, p, idle=15)
    assert rc == 0 and buf.getvalue().splitlines() == ["step 1", "step 2"] and f.closed


def test_idle_note_text(capsys):
    p, _ = pr()
    kl.stream_logs(lambda: Fake([ev("x")], idle=True), p, idle=7)
    assert "no new output for 7s (stream paused at latest line)" in capsys.readouterr().err


def test_end_of_log_and_closed():
    p, buf = pr()
    assert kl.stream_logs(lambda: Fake([ev("a"), "data: END_OF_LOG"]), p) == 0
    assert buf.getvalue() == "a\n"


def test_follow_dedups_replay_and_stops_when_terminal():
    conns = iter([Fake([ev("1"), ev("2")], idle=True),
                  Fake([ev("1"), ev("2"), ev("3")], idle=True),
                  Fake([ev("1"), ev("2"), ev("3"), ev("4")], idle=True)])
    states = iter(["running", "complete"])
    slept = []
    p, buf = pr()
    rc = kl.stream_logs(lambda: next(conns), p, follow=True, status_fn=lambda: next(states),
                        sleep=slept.append)
    assert rc == 0 and buf.getvalue().splitlines() == ["1", "2", "3", "4"]
    assert slept == [2.0]


def test_follow_gives_up_after_errors(capsys):
    p, _ = pr()
    rc = kl.stream_logs(lambda: Fake(error="boom"), p, follow=True, status_fn=lambda: "running",
                        sleep=lambda s: None, max_failures=3)
    assert rc == 1 and "log stream failed" in capsys.readouterr().err


def test_open_error_is_clean(capsys):
    def bad():
        raise kl.StreamError("could not reach the Kaggle API")
    p, _ = pr()
    assert kl.stream_logs(bad, p) == 1
    assert "could not reach" in capsys.readouterr().err


def test_overall_deadline():
    t = iter(range(0, 10_000, 100))
    p, buf = pr()
    rc = kl.stream_logs(lambda: Fake([ev(str(i)) for i in range(50)]), p, max_s=250, clock=lambda: next(t))
    assert rc == 0 and len(buf.getvalue().splitlines()) < 50


def test_tail_and_out_file(tmp_path):
    out = tmp_path / "log.txt"
    p, buf = pr(tail=2, save=out)
    kl.stream_logs(lambda: Fake([ev(f"l{i}") for i in range(5)], idle=True), p)
    p.close()
    assert buf.getvalue().splitlines() == ["l3", "l4"]
    assert out.read_text(encoding="utf-8").splitlines() == ["l3", "l4"]


def test_saved_blob_json_and_text():
    p, buf = pr()
    blob = json.dumps([{"stream_name": "stdout", "data": "done ✓\n"}, {"data": "x"}])
    assert kl.stream_logs(lambda: Fake(sse=False, text=blob), p) == 0
    p2, buf2 = pr()
    kl.stream_logs(lambda: Fake(sse=False, text="plain\nlines"), p2)
    assert buf.getvalue().splitlines() == ["done ✓", "x"] and buf2.getvalue().splitlines() == ["plain", "lines"]


def test_auth_never_leaks():
    pytest.importorskip("requests")
    a = kl.auth_for({"username": "u", "key": "KGAT_secret123"})
    assert "secret" not in repr(a)
    assert "secret" not in kl._safe(RuntimeError("Authorization: Bearer KGAT_secret123"))


def _cfg(tmp_path):
    return types.SimpleNamespace(runs_dir=tmp_path / "runs")


def _args(**kw):
    d = dict(live=False, follow=False, idle_timeout=15, connect_timeout=10, max_time=3600, tail=None, out=None)
    d.update(kw)
    return types.SimpleNamespace(**d)


def _job(**kw):
    j = {"id": "abc123def456", "experiment": "exp", "state": "running", "target": "kaggle",
         "remote": {"account": "acct1", "kernel": "owner/xfarm-abc123"}}
    j.update(kw)
    return j


def test_run_logs_terminal_prints_saved(tmp_path):
    buf = io.StringIO()
    blob = json.dumps([{"data": "final line"}])
    rc = kl.run_logs(_cfg(tmp_path), _job(state="done"), _args(), open_fn=lambda: Fake(sse=False, text=blob),
                     status_fn=lambda: "complete", out=buf)
    assert rc == 0 and buf.getvalue() == "final line\n"


def test_run_logs_terminal_prefers_collected(tmp_path):
    p = tmp_path / "runs" / "exp" / "abc123def456" / "logs" / "run.log"
    p.parent.mkdir(parents=True)
    p.write_text("collected\n", encoding="utf-8")
    buf = io.StringIO()
    rc = kl.run_logs(_cfg(tmp_path), _job(state="done"), _args(), open_fn=None, status_fn=None, out=buf)
    assert rc == 0 and buf.getvalue() == "collected\n"


def test_run_logs_running_defaults_to_live(tmp_path, capsys):
    buf = io.StringIO()
    rc = kl.run_logs(_cfg(tmp_path), _job(), _args(), open_fn=lambda: Fake([ev("epoch 3")], idle=True),
                     status_fn=lambda: "running", out=buf)
    assert rc == 0 and buf.getvalue() == "epoch 3\n"
    assert "stream paused at latest line" in capsys.readouterr().err


def test_run_logs_non_kaggle(tmp_path, capsys):
    assert kl.run_logs(_cfg(tmp_path), _job(target="colab", remote={}), _args()) == 0
    assert "Colab" in capsys.readouterr().err
    loc = tmp_path / "runs" / "_local" / "abc123def456" / "log.txt"
    loc.parent.mkdir(parents=True)
    loc.write_text("local out\n", encoding="utf-8")
    buf = io.StringIO()
    assert kl.run_logs(_cfg(tmp_path), _job(target="local", remote={}), _args(), out=buf) == 0
    assert buf.getvalue() == "local out\n"


def test_run_logs_not_submitted(tmp_path, capsys):
    assert kl.run_logs(_cfg(tmp_path), _job(state="queued", remote={}), _args()) == 1
    assert "not submitted" in capsys.readouterr().err


def test_cli_parses_logs():
    from xfarm import cli
    src = Path(cli.__file__).read_text(encoding="utf-8")
    for f in ("--live", "--follow", "--idle-timeout", "--tail", "--out", "--max-time", "--connect-timeout"):
        assert f in src


def test_http_stream_against_local_server(monkeypatch, capsys):
    """Real requests + socket timeouts: lines arrive as sent, the open stream ends on idle."""
    pytest.importorskip("requests")
    import http.server
    import threading
    import time

    seen_auth = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen_auth.append(self.headers.get("Authorization", ""))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(3):
                self.wfile.write((ev(f"line {i}\n") + "\n\n").encode())
                self.wfile.flush()
            time.sleep(5)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(kl, "api_base", lambda: f"http://127.0.0.1:{srv.server_port}")
    p, buf = pr()
    t = time.monotonic()
    rc = kl.stream_logs(lambda: kl.http_open({"username": "u", "key": "KGAT_x"}, "o/s", 3, 1), p, idle=1)
    srv.shutdown()
    assert rc == 0 and buf.getvalue().splitlines() == ["line 0", "line 1", "line 2"]
    assert time.monotonic() - t < 4 and seen_auth == ["Bearer KGAT_x"]
    assert "KGAT_x" not in capsys.readouterr().err
