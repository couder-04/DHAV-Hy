"""CPU checks for checkpoint/export/limits, writing only into a new requested folder."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault('ROBOT_ROOT', str(HERE.parent.parent))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import torch
    import yaml
    import constants as C
    from model import ActorCritic, DeployPolicy, frame_major_to_term_major, load_weights
    from recovery_plan import config
    torch.set_num_threads(1)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    # the stride geometry must be the checkpoint's exactly; v2 retunes only the wheel law and the blend speeds
    tunable = {'k_yaw', 'speed_cap', 'v_on', 'v_full'}
    geo = lambda g: {k: v for k, v in g.items() if k not in tunable}   # noqa: E731
    if geo(dict(C.GAIT)) != geo(ck['gait']):
        raise ValueError('Preflight must use the exact checkpoint gait geometry in SPRINT_CFG')
    ac = ActorCritic().eval()
    assert load_weights(ac, ck['model']) == 'sprint'
    dp = yaml.safe_load((HERE.parent / 'deploy_template.yaml').read_text())
    np.testing.assert_allclose(C.KP, dp['stiffness'])
    np.testing.assert_allclose(C.KD, dp['damping'])
    np.testing.assert_allclose(C.EFFORT_LIMIT, dp['effort_limit'])
    np.testing.assert_allclose(C.SATURATION_EFFORT, dp['actuator']['saturation_effort'])
    np.testing.assert_allclose(C.VELOCITY_LIMIT, dp['actuator']['velocity_limit'])
    assert C.WHEEL_TARGET_CLIP == 45.0 and C.MAX_TILT_COS >= .342
    assert np.isclose(C.POLICY_DT, .02)
    module = DeployPolicy(ac).eval()
    scripted = torch.jit.script(module)
    file = a.out / 'smoke_policy.pt'
    scripted.save(str(file))
    deployed = torch.jit.load(str(file)).eval()
    torch.manual_seed(3)
    f = torch.randn(12, 10, 60) * .01
    f[:, :, 0] = torch.tensor([0., .5, 2., 3., 4., 6.5] * 2)[:, None]
    f[:, :, 8] = -1.
    speeds = torch.linspace(0., 45., 12)
    for i in [28,32,36,40]:
        f[:, :, i] = speeds[:, None] * .05
    obs = frame_major_to_term_major(f.reshape(12,600))
    with torch.no_grad():
        expected, actual = module(obs), deployed(obs)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual, deployed(obs.flip(0)).flip(0), atol=1e-4, rtol=1e-4)
        assert actual.shape == (12,16) and torch.isfinite(actual).all()
        wheels = actual[:, [3,7,11,15]] * 5.
        assert wheels.abs().max() <= 45.0001
        # Requested nominal wheel braking is bounded, independently of learned weights.
        requested = .5 * (wheels - speeds[:,None])
        avail = torch.clamp(14. * (1 + speeds / 45), min=0, max=14)
        assert (requested >= -C.WHEEL_BRAKE_LIMIT * avail[:,None] - 1e-4).all()
    result = dict(checkpoint_iteration=ck['iteration'], checkpoint_load='pass',
                  export_parity='pass', stateless_batch='pass', hardware_contract='pass',
                  nominal_brake_bound='pass', note='Software checks only; no speed or rule-compliance claim')
    (a.out / 'report.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
