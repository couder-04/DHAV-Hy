"""Sub-stage 1a (Note 4 section 5, step C): do the organisers' evaluator and the suite hand the
policy the same frames, in the same layout, with the same start fill? Plus F2 (float32 vs 64).

Changes no evaluator file. It runs the organisers' rollout (eval_policy_dhav1w.rollout) on flat
ground with a recording wrapper around the policy: at every policy step it keeps the input the
network got and the raw signals the frame was built from. It then pushes the same raw signals
through the suite's frame builder (envsuite.contract.ObsBuilder) and compares, for four start
settings. Same state into both builders, so physics differences between the two cannot show up.

usage: python check_frames.py <private copy of organisers' scripts> <policy dir> <out dir> [steps]
The policy dir holds final.pt (or policy.pt) and deploy.yaml.
"""
import sys, os, copy, json, types, yaml
import numpy as np, torch

org, pol_dir, out = sys.argv[1:4]
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 100
sys.path.insert(0, org)
import eval_policy_dhav1w as ev
import sim2sim_mujoco_dhav1w as drv
import envsuite
from envsuite.contract import ObsBuilder, OBS_DIMS, WHEEL_MASK

pt = next(f"{pol_dir}/{n}" for n in ("final.pt", "policy.pt") if os.path.exists(f"{pol_dir}/{n}"))
base = yaml.safe_load(open(f"{pol_dir}/deploy.yaml"))
SETTINGS = {  # name: the two start-fill fields written into a copy of deploy.yaml
    "bf1_current": {"history_backfill_first_frame": True, "history_init": "current"},
    "bf0_current": {"history_backfill_first_frame": False, "history_init": "current"},
    "bf1_standing": {"history_backfill_first_frame": True, "history_init": "standing"},
    "bf0_standing": {"history_backfill_first_frame": False, "history_init": "standing"},
}
CMD = np.array([1.0, 0.0, 0.0], dtype=np.float32)


class Recorder:
    """Stands in for rt.policy: records the input, the raw signals, the output."""

    def __init__(self, net, data, idx, rt):
        self.net, self.d, self.idx, self.rt = net, data, idx, rt
        self.inputs, self.raw, self.last = [], [], np.zeros(16)

    def _rec(self, x):
        d, i = self.d, self.idx
        R = d.xmat[i.base_id].reshape(3, 3)
        q = d.qpos[i.qpos_idx].copy()
        self.raw.append(dict(ang=R.T @ d.cvel[i.base_id][:3], grav=R.T @ np.array([0.0, 0.0, -1.0]),
                             q=q, dq=d.qvel[i.dof_idx].copy(), last=self.last.copy()))
        self.inputs.append(x.numpy().reshape(-1).astype(np.float64))

    def _out(self, y):
        a = y.detach().numpy().reshape(-1)
        c = self.rt.raw_action_clip
        self.last = np.clip(a, -c, c) if c is not None else a.copy()
        return y

    def __call__(self, x):
        self._rec(x); return self._out(self.net(x))

    def act_inference(self, x):
        self._rec(x); return self._out(self.net.act_inference(x))


def terms_of(vec, order, H):
    """Term-major, oldest first: {term: (H, dim)}."""
    o, res = 0, {}
    for n in order:
        k = OBS_DIMS[n]; res[n] = vec[o:o + H * k].reshape(H, k); o += H * k
    return res


def fill_kind(frames, standing):
    """What the H-1 older slots hold at step 0: copies, standing, zeros or mixed."""
    old, new = frames[:-1], frames[-1]
    for name, ref in (("copies", new), ("standing", standing), ("zeros", np.zeros_like(new))):
        if np.allclose(old, ref, atol=1e-6):
            return name
    return "mixed"


def frames_match(diff):
    """diff: {term: largest |organisers - suite| over all steps}. True if the frames count as equal.
    TODO(human)"""
    raise NotImplementedError


report = {"policy": pt, "deploy_history_layout": base.get("history_layout"), "settings": {}}
model = ev.load_model(str(ev.scenebuild.resolve_scene("flat")), 0.0, 0.10)
data = ev.mujoco.MjData(model)
idx = ev.index_model(model)
for sname, fields in SETTINGS.items():
    cfg = copy.deepcopy(base); cfg.update(fields)
    dpath = f"{out}/deploy_{sname}.yaml"
    yaml.safe_dump(cfg, open(dpath, "w"), sort_keys=False)

    # organisers' side: unchanged rollout, recording wrapper around the network
    rt = ev.build_runtime(sname, pt, dpath, False, actuator_args=types.SimpleNamespace(actuator_model="p50"))
    rt.spawn_yaw = 0.0
    rec = Recorder(rt.policy, data, idx, rt); net = rt.policy; rt.policy = rec
    ev.rollout(model, data, rt, idx, CMD, steps * rt.policy_dt)
    org_in = np.array(rec.inputs[:steps])
    if rt.history_layout != drv.LAYOUT_TERM_MAJOR:  # bring to the suite's layout to compare
        org_in = np.array([drv.term_major_from_step_major(v, rt.num_one_step_obs, rt.has_pose_cmd) for v in org_in])

    # suite side: same raw signals through the suite's frame builder
    c = envsuite.load_policy(pt, deploy=dpath).contract
    assert list(c.joint_names) == list(drv.POLICY_JOINT_NAMES), "joint order differs"
    ob = ObsBuilder(c); ob.reset()
    suite_in = []
    for r in rec.raw[:steps]:
        q_rel = r["q"] - c.default_joint_pos; q_rel[WHEEL_MASK] = 0.0
        suite_in.append(ob.push(CMD, r["ang"], r["grav"], q_rel, r["dq"], r["last"], rt.cmd_pose).astype(np.float64))
    suite_in = np.array(suite_in)

    H = c.history_size
    o0, s0 = terms_of(org_in[0], c.obs_order, H), terms_of(suite_in[0], c.obs_order, H)
    frames0 = lambda t: np.concatenate([t[n] for n in c.obs_order], axis=1)
    standing = np.concatenate([ob.standing_frame()[n] for n in c.obs_order])
    diff = {n: float(np.abs(np.array([terms_of(a, c.obs_order, H)[n] - terms_of(b, c.obs_order, H)[n]
                                      for a, b in zip(org_in, suite_in)])).max()) for n in c.obs_order}

    # F2: the recorded inputs through the network in float32 and float64
    x = torch.from_numpy(np.array(rec.inputs[:steps], dtype=np.float32))
    call = (lambda m, v: m.act_inference(v)) if rt.kind == "mlp" else (lambda m, v: m(v))
    net64 = copy.deepcopy(net)
    (net64.mlp if rt.kind == "mlp" else net64).double()
    with torch.no_grad():
        y32 = call(net, x).double().numpy(); y64 = call(net64, x.double()).numpy()

    report["settings"][sname] = {
        "steps": len(org_in), "history_size": H, "inputs": int(org_in.shape[1]),
        "fill_organisers": fill_kind(frames0(o0), standing), "fill_suite": fill_kind(frames0(s0), standing),
        "max_diff_per_term": diff, "frames_match": frames_match(diff),
        "f2_max_action_diff_f32_vs_f64": float(np.abs(y32 - y64).max()),
    }
    print(sname, json.dumps(report["settings"][sname]))

json.dump(report, open(f"{out}/frames_report.json", "w"), indent=1)
print("written", f"{out}/frames_report.json")
