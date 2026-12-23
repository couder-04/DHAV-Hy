"""S2 job 1, graph v2 (stages/02-s2-job-graph.md section 2).

Every task ID as a task, with its needs, resource, failure scope, callable and pass rule; the
rules.json loader; the real adapters each callable runs.

A task is one key of a graph ID: "C1A[tcn]", "G0[1]", "E1[lru/s2]", "SC[E1:lru/s2]". Needs are keys.
  needs  solid arrow: the need must be SATISFIED (see DependencyRules.satisfied: PASS, or a failure
         whose scope does not reach this task, e.g. an ARM failure of another arm, a HEAD mask, a
         FALLBACK, a NONE report)
  after  dotted arrow: the need must be finished, in any state
Scopes (graph v2 task table): ALL stops all real-data work (R still runs); DEVICE takes one GPU out
(its runs move to the other card); PROCESS = one retry from checkpoint; ARM masks one arm; HEAD
masks heads in scoring and selection; FALLBACK degrades and goes on; NONE is report only. A callable
may narrow or widen its scope in its result ("scope": "HEAD", "heads": [...]), as the table says for
DRAW, D1, AUD, K1, K4, K5.

Callables: fn(call, task) -> dict. call.ctx is the shared job context, call.gpu the card given to a
GPU task, call.dir the task's own folder, call.stop an Event set on SIGTERM. A result
{"ok": False, ...} or an exception is a FAIL. NotWired: the adapter has no real implementation yet
(integration wires it); it fails in the task's scope.

Training goes through the trainer of contract C, behind one adapter (training_runs.train()):
trainer.train_run(config, data_view, out_dir, device, stream=None) -> run dir with DONE.json,
metrics.jsonl, val_pred.npz. The DONE.json fields this job reads are listed in DONE_FIELDS.

Modules: task_model (Task, keys), rules_loader, context (GraphContext), builder and the three stage
modules with spawn (the task table), and the adapters by kind: preflight, data_tasks,
training_runs, gpu_runs, scoring, gates; adapters maps every graph ID to its callable.
"""
