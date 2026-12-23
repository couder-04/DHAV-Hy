"""S4 cost handling: the hook interface, B0's barrier, and the D87 method names."""

from deep.s4.constraints.barrier import BarrierConstraint
from deep.s4.constraints.base import ConstraintMethod

# D87: all four are tested against B0's barriers in rung 4; only the barrier is built now.
PLANNED_METHOD_NAMES = ("pid_lagrangian", "ipo", "p3o", "cat")
IMPLEMENTED_METHOD_NAMES = ("barrier",)

__all__ = [
    "IMPLEMENTED_METHOD_NAMES",
    "PLANNED_METHOD_NAMES",
    "BarrierConstraint",
    "ConstraintMethod",
]
