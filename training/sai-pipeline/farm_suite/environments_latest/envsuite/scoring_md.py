"""Run the scoring formula written in a scoring_vN.md.

The file is for people to read, and its ```formula block is what actually runs, so the two can't
drift apart. A block is `name = expression` lines, ending with `score = ...`. Expressions can only do
arithmetic on stored metrics: they are checked node by node and never passed to eval.
"""
from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path

BLOCK = re.compile(r"^```formula[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)
BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}
FUNCTIONS = {"metric", "scenario_scores", "course_times", "mean", "min", "max", "abs", "sum", "exp", "log"}
COMPARES = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}


class ScoringError(ValueError):
    """The scoring file itself is wrong."""


class _Missing(Exception):
    """A metric this run does not have: it needs a rerun."""

    def __init__(self, name):
        self.name = name


class _NoScore(Exception):
    """The run has its data, but the rules give it no score."""


@dataclass
class ScoreResult:
    value: float | None
    parts: dict = field(default_factory=dict)
    missing: list = field(default_factory=list)
    note: str = ""


def _functions(results: dict) -> dict:
    scenarios = results.get("scenarios") or {}

    def metric(path: str):
        node = scenarios
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                raise _Missing(path)
            node = node[key]
        if node is None:
            raise _Missing(path)
        return node

    def scenario_scores():
        from . import UNSCORED_ENV_IDS
        return [m["score"] for n, m in scenarios.items() if n not in UNSCORED_ENV_IDS and m.get("score") is not None]

    def course_times(*names):
        """100 m time of each course. A fall or an unfinished run anywhere gives no score."""
        out = []
        for name in names:
            if name not in scenarios:
                raise _Missing(name)
            m = scenarios[name]
            d = m.get("dash") or {}
            if m.get("falls") or m.get("fell"):
                raise _NoScore(f"fell on {name}")
            if not d.get("crossed") or d.get("time_to_distance_s") is None:
                raise _NoScore(f"did not finish {name}")
            out.append(d["time_to_distance_s"])
        return out

    def mean(values):
        values = list(values)
        if not values:
            raise _NoScore("nothing to average")
        return sum(values) / len(values)

    return {"metric": metric, "scenario_scores": scenario_scores, "course_times": course_times, "mean": mean,
            "min": min, "max": max, "abs": abs, "sum": sum, "exp": math.exp, "log": math.log}


def _eval(node, names: dict, funcs: dict):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in BINOPS:
        return BINOPS[type(node.op)](_eval(node.left, names, funcs), _eval(node.right, names, funcs))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand, names, funcs)
    if isinstance(node, ast.List):
        return [_eval(x, names, funcs) for x in node.elts]
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARES:
        return COMPARES[type(node.ops[0])](_eval(node.left, names, funcs), _eval(node.comparators[0], names, funcs))
    if isinstance(node, ast.IfExp):
        return _eval(node.body if _eval(node.test, names, funcs) else node.orelse, names, funcs)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in funcs and not node.keywords:
        return funcs[node.func.id](*[_eval(a, names, funcs) for a in node.args])
    raise ScoringError(f"not allowed in a formula: {ast.dump(node)[:80]}")


def _check(tree: ast.Module) -> list[ast.Assign]:
    """Refuse anything but `name = expression` before any of it runs."""
    allowed = (ast.Constant, ast.Name, ast.BinOp, ast.UnaryOp, ast.USub, ast.List, ast.Compare, ast.IfExp, ast.Call, ast.Load,
               *BINOPS, *COMPARES)
    lines = []
    for stmt in tree.body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
            raise ScoringError(f"each line must be `name = expression`, got: {ast.dump(stmt)[:80]}")
        for node in ast.walk(stmt.value):
            if not isinstance(node, allowed):
                raise ScoringError(f"not allowed in a formula: {type(node).__name__}")
            if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and not node.keywords):
                raise ScoringError(f"not allowed in a formula: a call to {ast.unparse(node.func)}")
        known = {s.targets[0].id for s in lines} | FUNCTIONS
        for node in ast.walk(stmt.value):
            if isinstance(node, ast.Name) and node.id not in known:
                raise ScoringError(f"unknown name in a formula: {node.id}")
        lines.append(stmt)
    if not lines or lines[-1].targets[0].id != "score":
        raise ScoringError("the last line must set `score`")
    return lines


class Scoring:
    def __init__(self, text: str, name: str = "scoring"):
        found = BLOCK.findall(text)
        if len(found) != 1:
            raise ScoringError(f"{name}: needs exactly one ```formula block, found {len(found)}")
        try:
            tree = ast.parse(found[0])
        except SyntaxError as e:
            raise ScoringError(f"{name}: bad formula: {e}") from e
        self.lines = _check(tree)
        self.name = name

    def score(self, results: dict) -> ScoreResult:
        funcs, names = _functions(results), {}
        try:
            for stmt in self.lines:
                names[stmt.targets[0].id] = _eval(stmt.value, names, funcs)
        except ScoringError:
            raise
        except _Missing as e:
            return ScoreResult(None, names, [e.name], "needs rerun")
        except _NoScore as e:
            return ScoreResult(None, names, [], str(e))
        except ZeroDivisionError:
            return ScoreResult(None, names, [], "divide by zero in the formula")
        except (OverflowError, ValueError) as e:
            return ScoreResult(None, names, [], f"cannot compute: {e}")
        value = names["score"]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            return ScoreResult(None, names, [], "the formula did not give a finite number")
        return ScoreResult(value, names)


def parse_scoring(path) -> Scoring:
    path = Path(path)
    return Scoring(path.read_text(encoding="utf-8"), path.name)


def score_text(text: str, results: dict) -> ScoreResult:
    return Scoring(text).score(results)
