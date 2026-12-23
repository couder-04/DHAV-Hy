"""Healthy / Degraded / Stale / Unreachable: one failed check must never show a server as offline."""
import json
import time

import pytest

from gpu_runner import jobs as J, service as V
from gpu_runner.bench import render
from gpu_runner.bridge import Bridge
from gpu_runner.service import ServerHealth, STALE_AFTER_S, UNREACHABLE_AFTER_S
from gpu_runner.transport import NotConnected

NOW = 100_000.0


def health(*pattern, gap=60):
    """A ServerHealth fed with ok/fail checks `gap` seconds apart, the last one at NOW."""
    h = ServerHealth()
    for i, ok in enumerate(pattern):
        h.record(ok, error="" if ok else "connection lost", slots=["slot"] if ok else None, now=NOW - gap * (len(pattern) - 1 - i))
    return h


def test_a_server_whose_recent_checks_all_worked_is_healthy():
    assert health(*[True] * 10).state(NOW) == "Healthy"


def test_one_failed_check_after_a_long_healthy_run_is_only_degraded_never_offline():
    h = health(*[True] * 9, False)
    assert h.state(NOW) == "Degraded"


def test_a_flaky_server_that_keeps_answering_is_degraded_not_offline():
    assert health(True, False, True, False, True, True, False, True, False, True).state(NOW) == "Degraded"


def test_a_few_minutes_without_an_answer_is_stale_and_keeps_its_last_known_state():
    h = health(True, True, False, False, False, False, gap=70)         # last answer about 4 minutes ago
    assert h.state(NOW) == "Stale" and h.last_good is not None


def test_only_a_long_silence_is_unreachable():
    h = health(True, False, False, False, False, False, False, False, False, False, gap=120)
    assert h.state(NOW) == "Unreachable"
    just_under = ServerHealth()
    just_under.record(True, slots=[], now=NOW - UNREACHABLE_AFTER_S + 30)
    just_under.record(False, error="x", now=NOW)
    assert just_under.state(NOW) == "Stale"


def test_it_recovers_to_healthy_by_itself_when_the_answers_come_back():
    h = health(*[False] * 10, gap=120)
    assert h.state(NOW) == "Unreachable"
    for i in range(10):
        h.record(True, slots=["slot"], now=NOW + 60 * i)
    assert h.state(NOW + 600) == "Healthy"


def test_a_single_failure_never_reaches_stale_at_the_bridges_one_minute_pace():
    assert STALE_AFTER_S >= 120 and UNREACHABLE_AFTER_S >= 600


# ---- through the service and the bridge -------------------------------------------------------------------------------

class Box:
    def __init__(self):
        self.down = False

    def sh(self, script, timeout=120, retry=True):
        if self.down:
            raise NotConnected("connection lost")
        if script.startswith("nvidia-smi"):
            return 0, "0, A100, 40960, 30000, 10\n", ""
        if "nproc" in script:
            return 0, "64\n3.0\n", ""
        return 0, "500G\n", ""

    def alive(self):
        return True


A100 = {"name": "a100", "kind": "direct", "root": "r", "speed": 1.0, "margin_gib": 3.0, "min_disk_gib": 50, "ssh": {"local": True}}


def make(tmp_path):
    box = Box()
    (tmp_path / "jobs").mkdir()
    svc = V.Service(servers={"a100": A100}, ledger=J.Ledger(tmp_path / "j.json"), transports={"a100": box}, repo=tmp_path)
    return svc, box, Bridge(svc, use_git=False)


def published(tmp_path):
    return json.loads((tmp_path / "gpus.json").read_text())


def test_one_failed_cycle_keeps_the_last_known_gpus_on_the_board_and_marks_the_server_degraded(tmp_path):
    svc, box, bridge = make(tmp_path)
    bridge.step()
    assert published(tmp_path)["health"]["a100"]["state"] == "Healthy"
    box.down = True
    bridge.step()
    board = published(tmp_path)
    assert board["health"]["a100"]["state"] == "Degraded"
    assert isinstance(board["servers"]["a100"], list) and board["servers"]["a100"][0]["gpu"] == "A100"   # not {"error": ...}
    box.down = False
    bridge.step()
    assert published(tmp_path)["health"]["a100"]["state"] == "Degraded"      # answering again, but one recent miss still counts
    for _ in range(4):
        bridge.step()
    assert published(tmp_path)["health"]["a100"]["state"] == "Healthy"       # back by itself after a few good cycles


def test_jobs_are_never_started_on_the_stale_view(tmp_path):
    svc, box, bridge = make(tmp_path)
    (tmp_path / "code").mkdir()
    bridge.step()
    box.down = True
    job = svc.ledger.add({"goal": "g", "submitter": "w", "code": "code", "command": "true", "est_hours": 0.1, "est_vram_gib": 1})
    bridge.step()
    assert job["state"] == "queued"            # the board looked fine, the real scan said the server was down


def test_a_long_silence_finally_shows_the_error(tmp_path):
    svc, box, bridge = make(tmp_path)
    bridge.step()
    box.down = True
    h = svc.health["a100"]
    h.checks = [(NOW - 5000 + i, True) for i in range(3)]
    h.last_ok = NOW - 5000
    bridge.step()
    board = published(tmp_path)
    assert board["health"]["a100"]["state"] == "Unreachable"
    assert "error" in board["servers"]["a100"]


def test_the_health_table_and_the_old_data_mark_appear_in_gpu_bench(tmp_path):
    svc, box, bridge = make(tmp_path)
    bridge.step()
    box.down = True
    bridge.step()
    text = render(published(tmp_path))
    assert "SERVERS" in text and "Degraded" in text and "(last known)" in text and "unreachable" not in text.lower()


def test_the_board_markdown_lists_server_health(tmp_path):
    svc, box, bridge = make(tmp_path)
    bridge.step()
    assert "| a100 | Healthy |" in (tmp_path / "BOARD.md").read_text()
