import sys, os, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
import copykit.gate_course as G
import copykit.probes as P
pol = os.path.abspath(sys.argv[1])
def one(job):
    log = P._simulate_org(job); s = log.steps
    t = np.asarray(s["t"]); p = np.asarray(s["base_pos"]); v = np.asarray(s["true_lin_vel_b"]); rpy = np.asarray(s["true_rpy"]); w = np.asarray(s["true_ang_vel_b"])
    seed = job["seed"]; lay = G.field_layout(seed); tp, f, d = job["pushes"][0]
    ip = min(np.searchsorted(t, tp), len(t) - 1); ie = len(t) - 1
    xp = float(p[ip, 0]); mu = next((m for x0, x1, m, H in lay["patches"] if x0 <= xp < x1), None)
    ob = [(round(x0 - xp, 1), round(x1 - xp, 1), round(y0, 1), round(y1, 1), round(h * 100)) for x0, x1, y0, y1, h in lay["obstacles"] if -3 < x0 - xp < 8]
    roll = np.degrees(rpy[:, 0]); pitch = np.degrees(rpy[:, 1])
    k = slice(ip, ie + 1)
    return dict(seed=seed, loaded=job["payload"], push_t=tp, push_side=int(np.sign(f[1])), v_at_push=round(float(v[ip, 0]), 2), x_push=round(xp, 1), y_push=round(float(p[ip, 1]), 2),
                mu_here=round(mu, 2) if mu else None, obstacles_near=ob, fall_t=round(float(t[ie]), 1), fall_x=round(float(p[ie, 0]), 1), fall_y=round(float(p[ie, 1]), 2),
                dt_push_to_fall=round(float(t[ie] - tp), 1), roll_extreme=round(float(roll[k][np.argmax(np.abs(roll[k]))]), 0), pitch_extreme=round(float(pitch[k][np.argmax(np.abs(pitch[k]))]), 0),
                roll_before_push=round(float(np.abs(roll[max(ip - 50, 0):ip]).max()), 1), yaw_end=round(float(np.degrees(rpy[ie, 2])), 0))
if __name__ == "__main__":
    out = []
    for s0, seeds in ((100, (105, 115, 117, 157)), (300, (303, 315, 323, 327, 337, 339))):
        G.GATE_SEED0 = s0
        J = [j for j in G.jobs(60, vx=6.0) if j["test"] == "G_gate" and j["seed"] in seeds]
        with ProcessPoolExecutor(max_workers=6, initializer=P._init, initargs=(pol,)) as ex:
            out += list(ex.map(one, J))
    for r in out: print(json.dumps(r))
