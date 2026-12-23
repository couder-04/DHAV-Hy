"""Check raw collect folders and packed training data.

Inputs are collect directories or a PackedView. Outputs include check
reports, usable-row filters, and head masks.

Examples
--------
>>> report = checks(pack_path)
>>> status = verdict(report)
>>> artifact_directory = write(report, output_directory)
"""

from deep.data.cleaning.checks import checks, packed_checks, raw_checks
from deep.data.cleaning.filters import filters
from deep.data.cleaning.masks import head_masks
from deep.data.cleaning.report import verdict, write
from deep.data.cleaning.rules import sign_check, world_rules

__all__ = [
    "checks",
    "filters",
    "head_masks",
    "packed_checks",
    "raw_checks",
    "sign_check",
    "verdict",
    "world_rules",
    "write",
]
