"""Add one finished run to the benchmarks repo, as a local commit. Run with xfarm on the Python path."""
import json
import sys
import time
from pathlib import Path


def publish_run(results_path, bench, experiment, run_id) -> list[str]:
    from xfarm.publish import _write_and_commit, publish_problems, sanitize_results
    res = sanitize_results(json.loads(Path(results_path).read_text(encoding="utf-8")))
    problems = publish_problems(res)
    if problems:
        return problems
    bench = Path(bench)
    meta = {"experiment": experiment, "run_id": run_id, "published": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "suite_version": res.get("suite_version"), "envsuite_version": res.get("envsuite_version"), "compute": "gpu_runner",
            "artifacts": {}}
    _write_and_commit(bench, bench / "runs" / experiment / run_id, res, meta, f"results: {experiment}/{run_id}")
    return []


if __name__ == "__main__":
    found = publish_run(*sys.argv[1:5])
    if found:
        print("Not published: " + "; ".join(found))
        sys.exit(1)
    print("Added to the leaderboard.")
