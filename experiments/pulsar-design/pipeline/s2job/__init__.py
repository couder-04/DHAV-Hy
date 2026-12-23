"""S2 job 1 on one node (build contract E, graph v2 in stages/02-s2-job-graph.md).

tasks.py      every graph v2 task: needs, resource, scope, callable, pass rule; rules.json loader; real adapters
scheduler.py  dependency scheduler: CPU pool from affinity, one GPU queue over N GPUs (slowest first), packing,
              masks.json scopes, complete seed rounds, R as a finally node (also on SIGTERM), resume of DONE tasks
gpu_worker.py one process per GPU, data resident once, runs on CUDA streams (trainer.train_run, contract C)
telemetry.py  nvidia-smi (or a stub) every 5 s, updates/s, projected finish -> telemetry.csv
report.py     live status.html and the final report (R), every number also as CSV/JSON (figures in plots.py)
dry.py        the dry run: graph v2 with fake leaves (fake trainer, fake data checks) on CPU, for tests and B0
run.py        python -m s2job.run --rules rules.json --data <dirs or pack> --out <job dir>
"""
import sys
from pathlib import Path

_PIPE = str(Path(__file__).resolve().parents[1])
if _PIPE not in sys.path:                       # dataset, nets, s2data, plots live one folder up
    sys.path.insert(0, _PIPE)
