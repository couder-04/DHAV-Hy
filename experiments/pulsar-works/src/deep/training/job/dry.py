"""Entry `python -m deep.training.job.dry` kept next to run.py; the dry run is deep.jobs.dry."""

from deep.jobs.dry import DRY_RULES, impl, loader, make_trainer

__all__ = ["DRY_RULES", "impl", "loader", "make_trainer"]
