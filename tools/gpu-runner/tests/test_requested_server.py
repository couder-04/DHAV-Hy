import types

from gpu_runner import cli, plan as P


class Svc:
    def __init__(self, table):
        self.table = table

    def plan(self, card, scan):
        return 4.0, self.table, P.recommend(self.table)


def rows():
    return [P.Row("a100", "4", 19.8, 0.4, True), P.Row("h100", None, 2.8, 0.3, False, "not enough free VRAM"),
            P.Row("rudra", None, None, None, False, "unreachable: rudra: not connected. Run: gpu-runner connect rudra")]


def show(card, capsys):
    got = cli._show_plan(card, Svc(rows()), None)
    return got, capsys.readouterr().out


def test_auto_still_recommends_the_best_server(capsys):
    got, out = show({"bots": 64}, capsys)
    assert got.server == "a100" and "Recommended: a100" in out


def test_an_unreachable_asked_server_warns_and_does_not_pretend_the_best_one_is_used(capsys):
    got, out = show({"bots": 64, "server": "rudra"}, capsys)
    assert got.server == "rudra" and "Warning" in out and "can't be reached from this machine" in out
    assert "will not move to another server" in out and "a100 (4)" in out and "Recommended:" not in out


def test_an_asked_server_that_fits_is_the_one_reported(capsys):
    got, out = show({"bots": 64, "server": "a100"}, capsys)
    assert got.server == "a100" and "asks for a100, so it runs there" in out


def test_an_asked_server_that_cannot_take_it_fails_the_plan(capsys):
    got, out = show({"bots": 64, "server": "h100"}, capsys)
    assert got is None and "h100 can't take this job" in out and "server: auto" in out
