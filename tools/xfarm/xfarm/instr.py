"""Generate the command reference block of INSTR.md from the argparse CLI.

    python -m xfarm.instr            # print the block
    python -m xfarm.instr --write    # refresh it in INSTR.md (between the GENERATED markers)

``tests/test_instr.py`` fails when INSTR.md misses a command or the block is stale.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BEGIN, END = "<!-- BEGIN GENERATED: python -m xfarm.instr --write -->", "<!-- END GENERATED -->"
INSTR = Path(__file__).resolve().parent.parent / "INSTR.md"


def _subparsers(p: argparse.ArgumentParser):
    for a in p._actions:
        if isinstance(a, argparse._SubParsersAction):
            helps = {c.dest: c.help for c in a._choices_actions}
            for name, sp in a.choices.items():
                yield name, sp, helps.get(name) or ""


def commands(parser: argparse.ArgumentParser | None = None) -> list[tuple[str, argparse.ArgumentParser, str]]:
    """``[("train", parser, help), ("pool add", ...), ...]`` - every leaf and group command."""
    if parser is None:
        from .cli import build_parser
        parser = build_parser()
    out = []
    for name, sp, h in _subparsers(parser):
        out.append((name, sp, h))
        for sub, ssp, sh in _subparsers(sp):
            out.append((f"{name} {sub}", ssp, sh))
    return out


def flags(p: argparse.ArgumentParser) -> list[str]:
    return [o for a in p._actions for o in a.option_strings if o.startswith("--") and o != "--help"]


def _usage(name: str, p: argparse.ArgumentParser) -> str:
    parts = [f"xfarm {name}"]
    for a in p._actions:
        if isinstance(a, (argparse._HelpAction, argparse._SubParsersAction)):
            continue
        if not a.option_strings:
            parts.append(f"[{a.dest.upper()}]" if a.nargs == "?" else a.dest.upper())
            continue
        o = max(a.option_strings, key=len)
        if a.nargs == 0:
            s = o
        elif a.choices:
            s = f"{o} {{{','.join(map(str, a.choices))}}}"
        else:
            s = f"{o} {a.dest.upper()}"
        parts.append(s if a.required else f"[{s}]")
    return " ".join(parts)


def block() -> str:
    from .cli import build_parser
    lines = [BEGIN, "", "## Reference (every command and flag, generated from the CLI)", "", "```text",
             _usage("", build_parser()).replace("xfarm ", "xfarm", 1) + " COMMAND ..."]
    for name, p, h in commands():
        if any(isinstance(a, argparse._SubParsersAction) for a in p._actions):
            subs = ",".join(n for n, _, _ in _subparsers(p))
            lines.append(f"{_usage(name, p)} {{{subs}}} ...")
            if h:
                lines.append(f"    # {h}")
            continue
        lines.append(f"{_usage(name, p)}")
        if h:
            lines.append(f"    # {h}")
    lines += ["```", "", END]
    return "\n".join(lines)


def write(path: Path = INSTR) -> None:
    text = path.read_text(encoding="utf-8")
    i, j = text.index(BEGIN), text.index(END) + len(END)
    path.write_text(text[:i] + block() + text[j:], encoding="utf-8")


if __name__ == "__main__":
    if "--write" in sys.argv:
        write()
    else:
        print(block())
