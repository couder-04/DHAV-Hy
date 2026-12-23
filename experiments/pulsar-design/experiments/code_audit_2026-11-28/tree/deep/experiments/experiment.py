"""The registry record: one planned run family."""

from dataclasses import dataclass

SOURCES = ("rules.json", "screen", "round1", "round2")


@dataclass(frozen=True, kw_only=True)
class Experiment:
    """One planned run family: one arm, its seeds, its variant and its budget.

    Attributes
    ----------
    name : str
        Unique registry name, e.g. ``"E1[tcn]"`` or ``"round1:fades_B_bank"``.
    arm : str
        Arm spelling used by the source (``"H1_noH5"`` in rules.json, ``"h1"`` in the screen).
    seeds : tuple of int
        Seed rounds the source runs.
    variant : str
        Run variant of the source (``"e1"``, ``"ex"``, ``"curve"``, ``"switch"``, ...).
    budget : str
        Training budget as the source states it, e.g. ``"updates 23220"`` or ``"passes 10"``.
    stage : str
        Pipeline stage the experiment tests.
    plan_section : str
        Plan section written in the code or rules.json notes, or ``"unknown"``.
    source : str
        One of `SOURCES`.
    is_wired : bool
        False where the graph task raises NotWired.
    aliases : tuple of str
        Other spellings of the same arm in the other sources.
    """

    name: str
    arm: str
    seeds: tuple[int, ...]
    variant: str
    budget: str
    stage: str
    plan_section: str
    source: str
    is_wired: bool
    aliases: tuple[str, ...] = ()

    def summary_line(self) -> str:
        """Return one printable line: name, arm, seeds, stage, plan section and wiring."""
        seeds = ",".join(str(seed) for seed in self.seeds) or "-"
        wired = "wired" if self.is_wired else "NOT WIRED"
        return (
            f"{self.name:<34} arm {self.arm:<14} seeds {seeds:<8} {self.stage}  "
            f"{self.plan_section:<22} {wired}"
        )
