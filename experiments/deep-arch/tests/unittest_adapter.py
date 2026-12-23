"""Run a ``unittest.TestCase`` under the repo runner contract (rows of name, status, note)."""

import unittest


def run_test_case(case_class: type[unittest.TestCase]) -> list[tuple[str, str, str]]:
    """Run every test of ``case_class``; one (name, status, note) row per test."""
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(case_class)
    result = unittest.TestResult()
    suite.run(result)
    notes: dict[str, tuple[str, str]] = {}
    for test, trace in result.failures + result.errors:
        notes[test.id()] = ("FAIL", trace)
    for test, reason in result.skipped:
        notes[test.id()] = ("skip", reason)
    rows = []
    for test in unittest.defaultTestLoader.loadTestsFromTestCase(case_class):
        status, note = notes.get(test.id(), ("pass", ""))
        rows.append((test.id().rsplit(".", 1)[-1], status, note))
    return rows
