"""Training: one trainer for every S2 arm, the single-run CLI and the run plans.

trainer (RunTrainer, fit) with run_outputs (run, train_run), accumulation, trainer_logging,
checkpoint_io, preparation / raw_sets / store, sources, prediction, sampler, schedule, hashing,
run_config; train (the train.py CLI) with legacy/ (the Phase 1 feature path); experiments (CLI)
with round1_plan, prediction_files, run_comparison. The job lives in deep.jobs (entries in job/).
"""
