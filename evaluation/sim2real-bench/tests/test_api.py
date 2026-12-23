"""Public API contract: version, scenarios, contract dims, policy loaders, evaluate."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import envsuite
from envsuite.contract import ACT_DIM, OBS_DIM, action_spec, obs_spec

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "zero_policy.py"


def test_versions_and_scenarios():
    assert envsuite.__version__ == "1.2.3"
    assert envsuite.SUITE_VERSION == "v1.2.3"
    assert envsuite.SUITES == ("v1", "v1.1", "v1.2", "v1.2.1", "v1.2.2", "v1.2.3")
    assert envsuite.list_scenarios("v1.2") == list(envsuite.ENV_IDS_V1_2) and len(envsuite.ENV_IDS_V1_2) == 21
    # v1.2.1 = the v1.2 scenarios + two unscored stress scenarios
    assert envsuite.list_scenarios("v1.2.1") == list(envsuite.ENV_IDS_V1_2_1)
    # v1.2.2 = the v1.2.1 scenarios unchanged (only the wheel motor curve differs)
    assert envsuite.list_scenarios("v1.2.2") == list(envsuite.ENV_IDS_V1_2_2)
    # v1.2.3 = the same scenarios on the measured plant
    assert envsuite.list_scenarios() == envsuite.list_scenarios("v1.2.3") == list(envsuite.ENV_IDS_V1_2_3)
    assert envsuite.ENV_IDS_V1_2_3 == envsuite.ENV_IDS_V1_2_2
    assert envsuite.ENV_IDS_V1_2_2 == envsuite.ENV_IDS_V1_2_1
    assert envsuite.ENV_IDS_V1_2_1 == envsuite.ENV_IDS_V1_2 + ("stress_stairs", "stress_drop")
    assert envsuite.UNSCORED_ENV_IDS == ("stress_stairs", "stress_drop")
    s = envsuite.list_scenarios("v1.1")
    assert s == list(envsuite.ENV_IDS_V1_1) and len(s) == 16 and s[0] == "flat_speed_sweep"
    v1 = envsuite.list_scenarios("v1")
    assert v1 == list(envsuite.ENV_IDS_V1) and len(v1) == 10 and s[:10] == v1
    assert envsuite.list_scenarios("1.1") == s


def test_contract_specs():
    assert (OBS_DIM, ACT_DIM) == (360, 16)
    o, a = obs_spec(), action_spec()
    assert o["dim"] == OBS_DIM and o["frame_dim"] * o["history"] == OBS_DIM
    assert sum(t["dim"] for t in o["terms"]) == o["frame_dim"]
    assert a["dim"] == ACT_DIM and len(a["joints"]) == ACT_DIM
    assert a["joints"][3]["kind"] == "velocity" and a["joints"][0]["kind"] == "position"


def _check(pol):
    pol.reset(seed=3)
    y = pol.act(np.zeros(OBS_DIM, dtype=np.float32))
    assert y.shape == (ACT_DIM,) and np.all(np.isfinite(y))
    assert pol.contract.num_obs == OBS_DIM


def test_load_python_file():
    _check(envsuite.load_policy(str(EXAMPLE)))
    _check(envsuite.load_policy(EXAMPLE))
    _check(envsuite.load_policy(f"{EXAMPLE}:ZeroPolicy"))


def test_load_module_spec(tmp_path, monkeypatch):
    (tmp_path / "my_pol.py").write_text(
        "import numpy as np\n"
        "class P:\n"
        "    def act(self, obs):\n        return np.ones(16)\n"
        "inst = P()\n"
        "def make_policy():\n    return P()\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    for spec in ("my_pol:make_policy", "my_pol:P", "my_pol:inst", "my_pol"):
        _check(envsuite.load_policy(spec))
    sys.modules.pop("my_pol", None)


def test_load_object_and_baselines():
    class P:
        def act(self, obs):
            return np.zeros(16)
    _check(envsuite.load_policy(P()))
    _check(envsuite.load_policy("zero"))
    _check(envsuite.load_policy("random"))


def test_load_missing_attr(tmp_path):
    f = tmp_path / "bad.py"
    f.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(AttributeError):
        envsuite.load_policy(str(f))


def _torch_model():
    torch = pytest.importorskip("torch")
    return torch, torch.nn.Sequential(torch.nn.Linear(OBS_DIM, 32), torch.nn.ELU(),
                                      torch.nn.Linear(32, ACT_DIM)).eval()


def test_load_torchscript(tmp_path):
    torch, net = _torch_model()
    p = tmp_path / "policy.pt"
    torch.jit.script(net).save(str(p))
    _check(envsuite.load_policy(str(p)))


def test_load_onnx(tmp_path):
    pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    w = numpy_helper.from_array(np.zeros((OBS_DIM, ACT_DIM), np.float32), "W")
    g = helper.make_graph([helper.make_node("MatMul", ["obs", "W"], ["act"])], "g",
                          [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, OBS_DIM])],
                          [helper.make_tensor_value_info("act", TensorProto.FLOAT, [1, ACT_DIM])], [w])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    p = tmp_path / "policy.onnx"
    onnx.save(m, str(p))
    _check(envsuite.load_policy(str(p)))


def test_missing_assets_message(tmp_path, monkeypatch):
    from envsuite import config
    monkeypatch.delenv("DHAV_ASSETS_DIR", raising=False)
    monkeypatch.delenv("DHAV_SUITE_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    if (config.SUITE_ROOT / "config.yaml").is_file():
        pytest.skip("local config.yaml present")
    with pytest.raises(config.AssetsNotFoundError, match="DHAV_ASSETS_DIR"):
        config.load_config()


def test_cli_list(capsys):
    from envsuite.cli import main
    assert main(["list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == envsuite.list_scenarios()


def test_evaluate_schema(tmp_path):
    from envsuite.config import load_config
    try:
        load_config()
    except FileNotFoundError as e:
        pytest.skip(f"robot assets not found: {e}")
    res = envsuite.evaluate(str(EXAMPLE), scenarios=["flat_tracking"], out_dir=tmp_path, video=False,
                            suite="v1.1")
    on_disk = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert on_disk == res
    for k in ("schema_version", "suite_version", "envsuite_version", "manifest_sha256", "seed",
              "created_utc", "platform", "policy", "scenarios", "aggregate", "videos"):
        assert k in res
    assert res["schema_version"] == 1 and res["suite_version"] == "v1.1"
    assert res["policy"]["sha256"] and len(res["manifest_sha256"]) == 64
    m = res["scenarios"]["flat_tracking"]
    for k in ("fell", "mean_vx", "rmse_vx", "rmse_vy", "rmse_yaw", "cot", "progress", "duration_s", "score"):
        assert k in m
    assert m["fell"] is False and 0.0 <= m["progress"] <= 1.0
    for k in ("score", "falls", "mean_rmse_vx", "mean_cot"):
        assert k in res["aggregate"]
    assert res["videos"] == {}
    assert res["suite_config"]["history_init"] == "current"
    assert res["suite_config"]["hw_torque_nm"] == [40.0, 40.0, 80.0, 40.0]
    assert res["suite_config"]["policy_hz"] == 50.0
    assert res["scenarios"]["flat_tracking"]["fell"] is False


def test_evaluate_schema_v1(tmp_path):
    from envsuite.config import load_config
    try:
        load_config()
    except FileNotFoundError as e:
        pytest.skip(f"robot assets not found: {e}")
    res = envsuite.evaluate(str(EXAMPLE), scenarios=["flat_tracking"], out_dir=tmp_path, video=False,
                            suite="v1")
    assert res["suite_version"] == "v1" and "suite_config" not in res
    assert res["manifest_sha256"] == envsuite.api.manifest_sha256("v1")
    with pytest.raises(ValueError):
        envsuite.evaluate(str(EXAMPLE), scenarios=["dash_100m"], out_dir=tmp_path / "x", video=False,
                          suite="v1")
