"""S4 cost handling: the hook interface, B0's barrier, and the D87 method names."""

from deep.s4.constraints.barrier import BarrierConstraint
from deep.s4.constraints.base import ConstraintMethod

# D87 tests each method against B0.
PLANNED_METHOD_NAMES = ("pid_lagrangian", "ipo", "p3o", "cat")
IMPLEMENTED_METHOD_NAMES = ("barrier", *PLANNED_METHOD_NAMES)

__all__ = [
    "IMPLEMENTED_METHOD_NAMES",
    "PLANNED_METHOD_NAMES",
    "BarrierConstraint",
    "ConstraintMethod",
]
