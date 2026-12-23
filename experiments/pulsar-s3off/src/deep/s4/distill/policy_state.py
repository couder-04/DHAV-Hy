"""Share one stateful TorchScript policy between robots by swapping each robot's state in and out.

A full copy of a team teacher per robot costs 17-20 MB, almost all of it weights that never
change; 2 x 4096 copies ran a 183 GB vast container out of memory (3 Dec 2026). The state that
does change is about 0.05 MB per robot: registered buffers plus plain tensor attributes the
wrappers assign (dark 494e3252 keeps e.g. ``v_est``, ``mode``, ``phase`` outside its buffers).
dark 53e0e011 also keeps about 150 Python scalars and lists (gear latches, counters, filters).
``state_names`` finds every tensor, scalar or list attribute any submodule method touches, and
``check_against_copies`` proves on random inputs that swapping equals per-robot deep copies.
"""

import copy
import re

import torch
from torch import Tensor

_ATTRIBUTE_PATTERN = re.compile(r"self\.(\w+)")
_STATE_TYPES = (Tensor, bool, int, float, list)


def _copied(value: object) -> object:
    """Return an independent copy of one state value (tensors cloned, lists copied deeply)."""
    if isinstance(value, Tensor):
        return value.clone()
    return copy.deepcopy(value)  # Scalars are immutable; lists may nest.


def _submodule(module: torch.jit.ScriptModule, prefix: str) -> torch.jit.ScriptModule:
    for part in filter(None, prefix.split(".")):
        module = getattr(module, part)
    return module


def state_names(module: torch.jit.ScriptModule) -> list[tuple[str, str]]:
    """Return (submodule path, attribute) of every non-parameter state attribute in use.

    State is a tensor, bool, int, float or list attribute.

    Constants are included too; swapping them is harmless and keeps the rule simple.
    """
    names = []
    for prefix, submodule in [("", module), *list(module.named_modules())[1:]]:
        found = {name for name, _ in submodule.named_buffers(recurse=False)}
        for method in submodule._c._method_names():
            found |= set(_ATTRIBUTE_PATTERN.findall(submodule._c._get_method(method).code))
        found -= {name for name, _ in submodule.named_children()}
        found -= {name for name, _ in submodule.named_parameters(recurse=False)}
        names += [
            (prefix, name)
            for name in sorted(found)
            if submodule._c.hasattr(name) and isinstance(submodule._c.getattr(name), _STATE_TYPES)
        ]
    return names


class SwappedPolicy:
    """One shared policy; ``call(robot, row)`` runs it with that robot's own state."""

    def __init__(self, policy: torch.jit.ScriptModule, robot_count: int) -> None:
        self.policy = copy.deepcopy(policy).eval()
        names = state_names(self.policy)
        self.owners = [_submodule(self.policy, prefix)._c for prefix, _ in names]
        self.attributes = [attribute for _, attribute in names]
        self.fresh = [
            _copied(owner.getattr(attribute))
            for owner, attribute in zip(self.owners, self.attributes, strict=True)
        ]
        self.states = [self._fresh_state() for _ in range(robot_count)]

    def _fresh_state(self) -> list[object]:
        return [_copied(value) for value in self.fresh]

    def reset(self, robot: int) -> None:
        """Give one robot the state of a freshly loaded policy."""
        self.states[robot] = self._fresh_state()

    @torch.no_grad()
    def call(self, robot: int, row: Tensor) -> Tensor:
        """Run the policy on a float (1, width) row as this robot; keep its new state."""
        pairs = list(zip(self.owners, self.attributes, strict=True))
        for (owner, attribute), value in zip(pairs, self.states[robot], strict=True):
            owner.setattr(attribute, value)
        output = self.policy(row)
        self.states[robot] = [owner.getattr(attribute) for owner, attribute in pairs]
        return output


@torch.no_grad()
def check_against_copies(policy: torch.jit.ScriptModule, width: int, tick_count: int = 60) -> None:
    """Raise if swapping differs from per-robot deep copies on random commands and resets."""
    generator = torch.Generator().manual_seed(0)
    robot_count = 4
    copies = [copy.deepcopy(policy).eval() for _ in range(robot_count)]
    swapped = SwappedPolicy(policy, robot_count)
    for tick in range(tick_count):
        rows = 0.5 * torch.randn(robot_count, width, generator=generator)
        rows[:, 0] = torch.linspace(-1.0, 9.0, robot_count)  # forward commands engage wrappers
        for robot in range(robot_count):
            if tick == tick_count // 2 and robot % 2 == 0:
                copies[robot] = copy.deepcopy(policy).eval()
                swapped.reset(robot)
            if (tick + robot) % 5 == 0:
                continue  # an inactive tick: neither may advance
            expected = copies[robot](rows[robot : robot + 1])
            if not torch.equal(expected, swapped.call(robot, rows[robot : robot + 1])):
                raise ValueError("teacher keeps state that state swapping does not capture")
