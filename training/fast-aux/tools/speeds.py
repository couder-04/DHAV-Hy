"""Mean speed and 100 m time per driver-steered course from a course-gate folder: speeds.py <gate_dir>"""
import glob, sys
import numpy as np
d = sys.argv[1]
for c in ["flat", "grass", "marble", "bumps_5cm", "bumps_10cm"]:
    v, t = [], []
    for f in sorted(glob.glob(f"{d}/logs/course_{c}_s*.npz")):
        z = np.load(f); m = z["cmd"][:, 0] > 0.1; x = z["base_pos"][:, 0]
        v.append(z["true_lin_vel_b"][m, 0].mean()); t.append(z["t"][np.argmax(x >= 100)] if x.max() >= 100 else np.nan)
    print(f"{c:11s} mean vx {np.mean(v):.2f}  100 m times {np.round(t, 1)}")
