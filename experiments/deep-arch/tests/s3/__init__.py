"""Synthetic checks for the S3 harness."""

import traceback
from pathlib import Path
from unittest import SkipTest


def run_checks(output_dir: Path, namespace: dict) -> list[tuple[str, str, str]]:
    """Run the suite's synthetic checks in isolated scratch directories."""
    results = []
    for name, check in sorted(namespace.items()):
        if name.startswith("test_"):
            scratch = output_dir / name
            scratch.mkdir(parents=True, exist_ok=True)
            try:
                check(scratch)
                results.append((name, "pass", ""))
            except SkipTest as error:
                results.append((name, "skip", str(error)))
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
    return results
