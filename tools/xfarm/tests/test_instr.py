"""INSTR.md lists every CLI command (hand-written sections) and its generated reference is current."""

from xfarm import instr


def _text():
    return instr.INSTR.read_text(encoding="utf-8")


def test_every_command_in_instr_sections():
    text = _text()
    hand = text[:text.index(instr.BEGIN)]
    missing = [n for n, _p, _h in instr.commands() if f"xfarm {n}" not in hand]
    assert not missing, f"INSTR.md has no example for: {missing}"


def test_every_flag_in_instr():
    text = _text()
    missing = [(n, f) for n, p, _h in instr.commands() for f in instr.flags(p) if f not in text]
    assert not missing, missing


def test_generated_block_is_current():
    text = _text()
    i, j = text.index(instr.BEGIN), text.index(instr.END) + len(instr.END)
    assert text[i:j] == instr.block(), "run: python -m xfarm.instr --write"


def test_readme_links_instr():
    lines = (instr.INSTR.parent / "README.md").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("# ") and "All commands: [INSTR.md](INSTR.md)" in lines[1:4]
