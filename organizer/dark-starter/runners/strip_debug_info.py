"""Removes TorchScript debug records from a saved policy file.

``torch.jit.save`` writes ``*.debug_pkl`` records next to the scripted code. They map the code back
to the source files on the exporting machine, so they contain that machine's absolute paths (and
with them the user's home folder name). The policy does not need them to load or run. This module
rewrites the archive without them; code, weights, constants and stored settings stay byte-identical.

Usage as a script::

    python runners/strip_debug_info.py path/to/final.pt [more.pt ...]
"""

import sys
import zipfile
from pathlib import Path

DEBUG_RECORD_SUFFIX = ".debug_pkl"
FIXED_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)  # constant timestamp so identical content gives identical bytes


def strip_debug_info(policy_path: Path) -> int:
    """Rewrites a TorchScript archive in place without its debug records.

    Args:
        policy_path: TorchScript file (a zip archive) to clean.

    Returns:
        Number of debug records removed.
    """
    temporary_path = policy_path.with_suffix(policy_path.suffix + ".tmp")
    removed_record_count = 0

    with zipfile.ZipFile(policy_path) as source_archive:
        with zipfile.ZipFile(temporary_path, "w", zipfile.ZIP_STORED) as clean_archive:
            for record in source_archive.infolist():
                if record.filename.endswith(DEBUG_RECORD_SUFFIX):
                    removed_record_count += 1
                    continue
                clean_record = zipfile.ZipInfo(record.filename, date_time=FIXED_ZIP_TIMESTAMP)
                clean_record.compress_type = zipfile.ZIP_STORED
                clean_archive.writestr(clean_record, source_archive.read(record.filename))

    temporary_path.replace(policy_path)
    return removed_record_count


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        removed_count = strip_debug_info(Path(argument))
        print(f"[strip] {argument}: removed {removed_count} debug records", flush=True)
