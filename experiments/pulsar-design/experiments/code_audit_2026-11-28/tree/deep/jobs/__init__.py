"""S2 job 1 on one node (build contract E, graph v2 in stages/02-s2-job-graph.md).

graph/        every graph v2 task (needs, resource, scope, callable, pass rule) in build stages;
              the rules.json loader; the real adapter of each graph ID, one module per kind of task
scheduling/   dependency scheduler: CPU pool from affinity, one GPU queue over N GPUs (slowest
              first), packing, masks.json scopes, complete seed rounds, R as a finally node,
              resume of DONE tasks
gpu_worker.py the GPU pool: one worker per card, data resident once, runs on CUDA streams
              (trainer.train_run); gpu_process.py the spawned worker, worker_spec.py what it runs
telemetry.py  nvidia-smi (or a stub) every 5 s, updates/s, projected finish -> telemetry.csv
report/       live status.html and the final report (R), every number also as CSV/JSON
dry.py        the dry run: graph v2 with fake leaves (fake trainer, fake data checks) on CPU
run.py        the job entry; screen.py the simple screen job. Cluster scripts call them through
              `python -m deep.training.job.run|screen` (thin entries next to rules.json).
"""
