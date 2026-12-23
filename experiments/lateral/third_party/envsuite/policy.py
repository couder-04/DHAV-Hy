"""Policy loaders: Python, rsl_rl ``.pt`` checkpoints, TorchScript, ONNX, baselines.

Policy protocol (anything with these methods works)::

    class MyPolicy:
        def reset(self): ...                       # optional, called per episode
        def act(self, obs: np.ndarray) -> np.ndarray: ...   # (OBS_DIM,) -> (ACT_DIM,)

See ``envsuite.contract`` for the observation / action layout. Loaded
policies are wrapped so they also expose ``contract``, ``name``, ``kind`` and
``reset(seed=...)``.

The contract comes from a ``deploy.yaml`` found next to the policy file, in
``params/`` beside it, or in ``../params/`` (the starter's export layout), or
from ``--deploy``; otherwise the built-in starter defaults are used.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import re
import sys
from pathlib import Path

import numpy as np
import yaml

from .contract import NUM_JOINTS, Contract


class MissingDependencyError(ImportError):
    """An optional extra (torch / onnxruntime) is needed for this policy file."""


class _TupleSafeLoader(yaml.SafeLoader):
    """SafeLoader that also reads the ``!!python/tuple`` tag mjlab writes into agent.yaml."""


_TupleSafeLoader.add_constructor("tag:yaml.org,2002:python/tuple",
                                 lambda loader, node: tuple(loader.construct_sequence(node)))


def find_deploy_yaml(policy_path: Path) -> Path | None:
    p = Path(policy_path).resolve()
    for d in (p.parent, p.parent / "params", p.parent.parent / "params"):
        for name in ("deploy.yaml", "deploy.yml"):
            if (d / name).is_file():
                return d / name
    return None


def _find_agent_yaml(policy_path: Path) -> Path | None:
    p = Path(policy_path).resolve()
    for cand in (p.parent / "agent.yaml", p.parent / "params" / "agent.yaml",
                 p.parent.parent / "params" / "agent.yaml"):
        if cand.is_file():
            return cand
    return None


class ZeroPolicy:
    """Zero action: hold the default stance with the wheels braked."""

    name = "zero"
    kind = "baseline"

    def __init__(self, contract: Contract):
        self.contract = contract

    def reset(self, seed: int = 0):
        pass

    def act(self, obs):
        return np.zeros(NUM_JOINTS)


class RandomPolicy:
    """Seeded uniform actions in [-1, 1] (a sanity baseline, not a controller)."""

    name = "random"
    kind = "baseline"

    def __init__(self, contract: Contract, seed: int = 0):
        self.contract = contract
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int = 0):
        self.rng = np.random.default_rng(self.seed * 1_000_003 + seed)

    def act(self, obs):
        return self.rng.uniform(-1.0, 1.0, NUM_JOINTS)


class TorchPolicy:
    """rsl_rl checkpoint (``actor_state_dict`` / ``model_state_dict``) or TorchScript."""

    def __init__(self, path: Path, contract: Contract, activation: str | None = None):
        try:
            import torch
        except ImportError as e:
            raise MissingDependencyError(
                "torch is required for .pt/.jit policies. Install the extra: "
                "pip install 'dhav-envsuite[torch]' (or uv pip install -e '.[torch]')") from e
        self.torch = torch
        self.contract = contract
        self.name = Path(path).name
        torch.set_num_threads(1)
        self.net = None
        import warnings
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.net = torch.jit.load(str(path), map_location="cpu").eval()
            self.kind = "torchscript"
            return
        except Exception:
            pass
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        sd = ckpt.get("actor_state_dict") or ckpt.get("model_state_dict") or ckpt
        self.kind = "rsl_rl"
        self.net, self.norm = self._mlp_from_state_dict(sd, activation or self._activation(path))

    def _activation(self, path: Path) -> str:
        a = _find_agent_yaml(path)
        if a is not None:
            cfg = yaml.load(a.read_text(encoding="utf-8"), Loader=_TupleSafeLoader) or {}
            for key in ("actor", "policy"):
                act = (cfg.get(key) or {}).get("activation")
                if act:
                    return str(act)
        return "elu"

    def _mlp_from_state_dict(self, sd, activation: str):
        torch = self.torch
        nn = torch.nn
        prefixes = [p for p in ("mlp.", "actor.", "") if any(k.startswith(p) and k.endswith(".weight") for k in sd)]
        prefix = prefixes[0]
        layers = sorted({int(k[len(prefix):].split(".")[0]) for k in sd
                         if k.startswith(prefix) and k.endswith(".weight")
                         and k[len(prefix):].split(".")[0].isdigit()})
        act_cls = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh, "selu": nn.SELU,
                   "lrelu": nn.LeakyReLU, "leaky_relu": nn.LeakyReLU, "silu": nn.SiLU,
                   "gelu": nn.GELU}[activation.lower()]
        mods = []
        for n, idx in enumerate(layers):
            w = sd[f"{prefix}{idx}.weight"]
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(sd[f"{prefix}{idx}.bias"])
            mods.append(lin)
            if n < len(layers) - 1:
                mods.append(act_cls())
        net = nn.Sequential(*mods).eval()
        in_dim = mods[0].in_features
        if in_dim != self.contract.num_obs:
            raise ValueError(f"actor expects {in_dim} inputs; contract gives {self.contract.num_obs} "
                             f"({self.contract.history_size} x {self.contract.num_one_step_obs})")
        norm = None
        for mk, sk in (("obs_normalizer._mean", "obs_normalizer._std"),
                       ("actor_obs_normalizer._mean", "actor_obs_normalizer._std")):
            if mk in sd:
                norm = (sd[mk].reshape(-1).float(), sd[sk].reshape(-1).float())
        return net, norm

    def reset(self, seed: int = 0):
        pass

    def act(self, obs):
        torch = self.torch
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
            if getattr(self, "norm", None) is not None:
                x = (x - self.norm[0]) / (self.norm[1] + 1e-2)
            y = self.net(x)
            if isinstance(y, (tuple, list)):
                y = y[0]
        return y.reshape(-1).numpy().astype(np.float64)


class OnnxPolicy:
    def __init__(self, path: Path, contract: Contract):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise MissingDependencyError(
                "onnxruntime is required for .onnx policies. Install the extra: "
                "pip install 'dhav-envsuite[onnx]' (or uv pip install -e '.[onnx]')") from e
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.contract = contract
        self.name = Path(path).name
        self.kind = "onnx"

    def reset(self, seed: int = 0):
        pass

    def act(self, obs):
        y = self.sess.run(None, {self.inp: np.asarray(obs, dtype=np.float32).reshape(1, -1)})[0]
        return np.asarray(y, dtype=np.float64).reshape(-1)


class PythonPolicy:
    """Wraps a user object implementing ``act(obs)`` (and optionally ``reset``)."""

    kind = "python"

    def __init__(self, obj, name: str, contract: Contract):
        if not callable(getattr(obj, "act", None)):
            raise TypeError(f"{name}: policy object has no act(obs) method")
        self.obj = obj
        self.name = name
        self.contract = getattr(obj, "contract", None) if isinstance(getattr(obj, "contract", None), Contract) else contract
        r = getattr(obj, "reset", None)
        self._reset = r if callable(r) else None
        self._reset_takes_seed = False
        if self._reset is not None:
            try:
                params = inspect.signature(self._reset).parameters
                self._reset_takes_seed = "seed" in params or any(
                    p.kind == p.VAR_KEYWORD for p in params.values())
            except (TypeError, ValueError):
                pass

    def reset(self, seed: int = 0):
        if self._reset is None:
            return
        if self._reset_takes_seed:
            self._reset(seed=seed)
        else:
            self._reset()

    def act(self, obs):
        return np.asarray(self.obj.act(obs), dtype=np.float64).reshape(-1)


_SPEC_RE = re.compile(r"^(?P<mod>.+):(?P<attr>[A-Za-z_][A-Za-z0-9_.]*)$")


def _import_file(path: Path):
    name = "envsuite_user_policy_" + hashlib.sha1(str(path).encode()).hexdigest()[:10]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    sys.path.insert(0, str(path.parent))  # allow sibling imports
    try:
        spec.loader.exec_module(mod)
    finally:
        try:
            sys.path.remove(str(path.parent))
        except ValueError:
            pass
    return mod


def _materialise(obj, name: str, contract: Contract):
    """``obj`` is a policy instance, a class, or a factory returning one."""
    if callable(getattr(obj, "act", None)) and not inspect.isclass(obj):
        return PythonPolicy(obj, name, contract)
    if callable(obj):
        return PythonPolicy(obj(), name, contract)
    raise TypeError(f"{name} is neither a policy (with act) nor a factory")


def _load_python(spec: str, contract: Contract):
    m = _SPEC_RE.match(spec)
    # "C:\x\p.py" must not be read as module "C" attr "\x..."; the regex
    # already requires an identifier after the colon.
    if m:
        mod_s, attr = m.group("mod"), m.group("attr")
    else:
        mod_s, attr = spec, "make_policy"
    p = Path(mod_s).expanduser()
    if p.suffix == ".py" or p.is_file():
        if not p.is_file():
            raise FileNotFoundError(f"policy file {p} not found")
        mod = _import_file(p.resolve())
    else:
        mod = importlib.import_module(mod_s)
    obj = mod
    for part in attr.split("."):
        if not hasattr(obj, part):
            raise AttributeError(f"{mod_s} has no attribute {attr!r} "
                                 "(Python policies must define make_policy() or use module:attr)")
        obj = getattr(obj, part)
    return _materialise(obj, f"{mod_s}:{attr}", contract)


def load_policy(path_or_spec, deploy: str | None = None, seed: int = 0):
    """Load a policy.

    ``path_or_spec`` may be:

    * a Python file (``policy.py``) or importable module name defining ``make_policy()``;
    * ``module:attr`` or ``file.py:attr`` where ``attr`` is a policy object,
      class or factory;
    * a TorchScript / rsl_rl checkpoint (``.pt``, ``.pth``, ``.jit``; needs the ``torch`` extra);
    * an ``.onnx`` file (needs the ``onnx`` extra);
    * ``zero`` or ``random`` (baselines);
    * an object that already has ``act(obs)`` (returned wrapped).
    """
    c = Contract.from_deploy_yaml(Path(deploy)) if deploy else Contract()
    if not isinstance(path_or_spec, (str, Path)):
        return _materialise(path_or_spec, type(path_or_spec).__name__, c)
    spec = str(path_or_spec)
    if spec in ("zero", "random"):
        return ZeroPolicy(c) if spec == "zero" else RandomPolicy(c, seed)
    path = Path(spec).expanduser()
    suffix = path.suffix.lower()
    if suffix in (".pt", ".pth", ".jit", ".onnx"):
        if not path.is_file():
            raise FileNotFoundError(f"policy file {path} not found")
        if not deploy:
            dy = find_deploy_yaml(path)
            c = Contract.from_deploy_yaml(dy) if dy else c
        if suffix == ".onnx":
            return OnnxPolicy(path, c)
        return TorchPolicy(path, c)
    return _load_python(spec, c)


def policy_sha256(path_or_spec) -> str | None:
    """sha256 of the policy file (None for module specs / baselines)."""
    if not isinstance(path_or_spec, (str, Path)):
        return None
    s = str(path_or_spec)
    m = _SPEC_RE.match(s)
    p = Path(m.group("mod") if m else s).expanduser()
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
