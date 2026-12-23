"""Interactive tester: MuJoCo viewer + control panel.

    cd tester
    python play.py --policy ../release/stageA/final.pt

Physics = the official evaluator's (see controller.py / check.py for the parity check).

Keyboard (in either window):
    W / S  (or Up / Down)      vx +- 0.25 m/s
    A / D  (or Left / Right)   yaw rate +- 0.25 rad/s   (A = turn left)
    Q / E  (or , / .)          vy +- 0.1 m/s            (Q = strafe left)
    Space or X                 zero command             Backspace  reset to lane start
    Enter                      drop obstacle ahead
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import queue
import re
import threading
import time
from collections import deque
from pathlib import Path

# The passive viewer dies after a few seconds under Wayland on this laptop; force X11 GLFW.
os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
os.environ.pop("WAYLAND_DISPLAY", None)

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402
import tkinter as tk  # noqa: E402
from tkinter import filedialog, ttk  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from arena import LANE_LEN, LANES, PARK_Y, SPAWN_X, build_arena  # noqa: E402
from controller import WHEELS, PolicyController  # noqa: E402

WHEEL_R = 0.086
GLFW_KEYS = {265: "up", 264: "down", 263: "left", 262: "right", 32: "space", 44: "comma",
             46: "period", 259: "backspace", 257: "enter",
             87: "up", 83: "down", 65: "left", 68: "right", 81: "comma", 69: "period", 88: "space"}
# MuJoCo's own viewer binds some of these letters to render toggles (e.g. S, A, W, E, Q).
VIEWER_LETTER_KEYS = {87, 83, 65, 68, 81, 69, 88}


class Sim:
    """Owns model/data; runs in a background thread. The UI only writes `p` and posts events."""

    def __init__(self, policy: str, lane: str, seed: int):
        self.arena = build_arena(seed)
        self.m = self.arena.model
        self.d = mujoco.MjData(self.m)
        self.ctl = PolicyController(self.m, policy)
        self.base = self.ctl.base_id
        self.wheel_g = self.ctl.wheel_geoms
        self.wheel_dofs = self.ctl.dadr[WHEELS]
        self.mass0 = float(self.m.body_mass[self.base])
        self.ipos0 = self.m.body_ipos[self.base].copy()
        self.fric0 = float(self.m.geom_friction[self.wheel_g[0], 0])
        self.solref0 = float(self.m.geom_solref[self.wheel_g[0], 0])
        self.patch_grid = np.random.default_rng(seed + 7).random((60, 30))   # 2 m cells over x[-10,110] y[-10,50]

        self.p = dict(vx=0.0, vy=0.0, wz=0.0, friction=self.fric0, patches=False, softness=self.solref0,
                      crr=0.0, payload=0.0, com_x=0.0, com_y=0.0, com_z=0.0, push=250.0,
                      obs_h=0.08, obs_depth=0.3, obs_width=1.2, rt=1.0, chase=True, auto_reset=True)
        self._applied = {}
        self.events: queue.Queue = queue.Queue()
        self.lane = lane
        self.paused = False
        self.quit = False
        self.status = "ok"
        self.fell_at = None
        self.push_left = 0
        self.push_vec = np.zeros(3)
        self.next_drop = 0
        self.recording = None
        self.guard_frames = 0
        self.max_vx = 0.0
        self.tel = {k: deque(maxlen=500) for k in
                    ("t", "cmd_vx", "vx", "vhat", "cmd_wz", "wz", "roll", "pitch", "h")}
        self.now: dict = {}
        self.ctl.spawn(self.d, SPAWN_X, LANES[lane])

    # ---------------------------------------------------------------- helpers
    def _patch(self, x, y):
        gx, gy = np.clip((x + 10) / 2, 0, 58.999), np.clip((y + 10) / 2, 0, 28.999)
        x0, y0 = int(gx), int(gy)
        fx, fy = gx - x0, gy - y0
        g = self.patch_grid
        v = (g[x0, y0] * (1 - fx) * (1 - fy) + g[x0 + 1, y0] * fx * (1 - fy)
             + g[x0, y0 + 1] * (1 - fx) * fy + g[x0 + 1, y0 + 1] * fx * fy)
        return 0.5 + 0.5 * v          # friction multiplier in [0.5, 1.0]

    def _yaw(self):
        w, x, y, z = self.d.qpos[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def _spawn(self):
        self.ctl.spawn(self.d, SPAWN_X, LANES[self.lane])
        self.status, self.fell_at, self.push_left, self.max_vx = "ok", None, 0, 0.0
        self._applied = {}

    # ----------------------------------------------------------------- events
    def handle_events(self, viewer):
        while not self.events.empty():
            ev = self.events.get()
            kind = ev[0]
            if kind == "reset":
                self._spawn()
            elif kind == "lane":
                self.lane = ev[1]
                self._spawn()
            elif kind == "push":
                yaw = self._yaw()
                fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
                left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
                vec = {"left": left, "right": -left, "front": fwd, "back": -fwd}[ev[1]]
                self.push_vec = vec * self.p["push"]
                self.push_left = int(round(0.1 / self.m.opt.timestep))
            elif kind == "drop":
                self._drop()
            elif kind == "clear":
                for k, mid in enumerate(self.arena.drop_mocap_ids):
                    self.d.mocap_pos[mid] = [k * 1.0, PARK_Y, 0.05]
            elif kind == "pause":
                self.paused = not self.paused
            elif kind == "load":
                try:
                    self.ctl = PolicyController(self.m, ev[1])
                    self._spawn()
                except Exception as e:  # keep the old policy
                    print(f"[load failed] {e}")
            elif kind == "record":
                self._toggle_record()
            elif kind == "chase":
                self._set_cam(viewer)

    def _drop(self):
        k = self.next_drop % len(self.arena.drop_mocap_ids)
        self.next_drop += 1
        g, mid = self.arena.drop_geom_ids[k], self.arena.drop_mocap_ids[k]
        h, depth, width = self.p["obs_h"], self.p["obs_depth"], self.p["obs_width"]
        size = np.array([depth / 2, width / 2, h / 2])
        self.m.geom_size[g] = size
        self.m.geom_rbound[g] = float(np.linalg.norm(size))
        self.m.geom_aabb[g] = [0, 0, 0, *size]
        yaw = self._yaw()
        ahead = 1.2 + depth / 2 + max(0.0, self.ctl.base_state(self.d)[2][0]) * 0.6
        x = self.d.qpos[0] + ahead * math.cos(yaw)
        y = self.d.qpos[1] + ahead * math.sin(yaw)
        self.d.mocap_pos[mid] = [x, y, h / 2]
        self.d.mocap_quat[mid] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    def _toggle_record(self):
        if self.recording is None:
            out = Path(__file__).resolve().parent / "recordings"
            out.mkdir(exist_ok=True)
            path = out / time.strftime("session_%Y%m%d_%H%M%S.csv")
            f = open(path, "w", newline="")
            w = csv.writer(f)
            w.writerow(["t", "lane", "x", "y", "cmd_vx", "cmd_vy", "cmd_wz", "vx", "vy", "wz", "vhat_x",
                        "height", "roll_deg", "pitch_deg", "w_FL", "w_FR", "w_RL", "w_RR", "mu_FL", "mu_FR",
                        "mu_RL", "mu_RR", "payload", "push_active", "status"])
            self.recording = (f, w, path)
            print(f"[record] -> {path}")
        else:
            self.recording[0].close()
            print(f"[record] saved {self.recording[2]}")
            self.recording = None

    def _set_cam(self, viewer):
        if self.p["chase"]:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = self.base
            viewer.cam.distance = 2.8
            viewer.cam.elevation = -18
            viewer.cam.azimuth = 150
        else:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    # ------------------------------------------------------------------ params
    def apply_params(self):
        p, m, d = self.p, self.m, self.d
        # friction (optionally spatially patchy), per wheel
        mus = []
        for gid, wb in zip(self.wheel_g, ("FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel")):
            mu = p["friction"]
            if p["patches"]:
                pos = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, wb)]
                mu *= self._patch(pos[0], pos[1])
            m.geom_friction[gid, 0] = mu
            m.geom_solref[gid, 0] = p["softness"]
            mus.append(mu)
        self.now["mu"] = mus
        # payload
        key = (p["payload"], p["com_x"], p["com_y"], p["com_z"])
        if self._applied.get("payload") != key:
            m.body_mass[self.base] = self.mass0 + p["payload"]
            m.body_ipos[self.base] = self.ipos0 + np.array([p["com_x"], p["com_y"], p["com_z"]])
            mujoco.mj_setConst(m, d)
            self._applied["payload"] = key
        # rolling resistance: tau = -Crr * r * N * tanh(w)
        d.qfrc_applied[self.wheel_dofs] = 0.0
        if p["crr"] > 0:
            normal = np.zeros(4)
            f6 = np.zeros(6)
            for i in range(d.ncon):
                c = d.contact[i]
                for k, gid in enumerate(self.wheel_g):
                    if c.geom1 == gid or c.geom2 == gid:
                        mujoco.mj_contactForce(m, d, i, f6)
                        normal[k] += abs(f6[0])
            w = d.qvel[self.wheel_dofs]
            d.qfrc_applied[self.wheel_dofs] = -p["crr"] * WHEEL_R * normal * np.tanh(w / 1.0)

    # -------------------------------------------------------------------- tick
    def tick(self):
        """One policy step (= decimation physics steps)."""
        m, d, ctl, p = self.m, self.d, self.ctl, self.p
        ctl.cmd = np.array([p["vx"], p["vy"], p["wz"]])
        self.apply_params()
        rot, ang, lin = ctl.base_state(d)
        ctl.policy_tick(d)
        for _ in range(ctl.decimation):
            if self.push_left > 0:
                d.xfrc_applied[self.base, :3] = self.push_vec
                self.push_left -= 1
            else:
                d.xfrc_applied[self.base, :3] = 0.0
            ctl.apply_torques(d)
            mujoco.mj_step(m, d)

        # telemetry
        roll = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
        pitch = math.degrees(-math.asin(np.clip(rot[2, 0], -1, 1)))
        tilt = math.degrees(math.acos(np.clip(rot[2, 2], -1, 1)))
        h = float(d.qpos[2])
        if tilt > 70 and self.status == "ok":
            self.status, self.fell_at = "FELL", d.time
        if self.status == "ok":
            self.max_vx = max(self.max_vx, lin[0])
        x_rel = d.qpos[0]
        if x_rel > LANE_LEN - 2:
            if self.lane == "flat":
                d.qpos[0] -= LANE_LEN - 10      # flat lane loops seamlessly
            else:
                self.status = "END OF LANE"
                if self.fell_at is None:
                    self.fell_at = d.time
        if self.fell_at is not None and p["auto_reset"] and d.time - self.fell_at > 1.5:
            self._spawn()
        t = d.time
        wheel_w = d.qvel[self.wheel_dofs].copy()
        vhat = ctl.v_hat
        self.now.update(t=t, x=float(d.qpos[0]), y=float(d.qpos[1]), lin=lin, ang=ang, vhat=vhat, h=h,
                        roll=roll, pitch=pitch, tilt=tilt, wheel_w=wheel_w, status=self.status,
                        max_vx=self.max_vx, push=self.push_left > 0,
                        policy=ctl.policy_path.parent.name + "/" + ctl.policy_path.name)
        for k, v in (("t", t), ("cmd_vx", p["vx"]), ("vx", lin[0]), ("vhat", vhat[0]), ("cmd_wz", p["wz"]),
                     ("wz", ang[2]), ("roll", roll), ("pitch", pitch), ("h", h)):
            self.tel[k].append(float(v))
        if self.recording is not None:
            self.recording[1].writerow([f"{t:.3f}", self.lane, f"{d.qpos[0]:.3f}", f"{d.qpos[1]:.3f}",
                                        p["vx"], p["vy"], p["wz"], f"{lin[0]:.3f}", f"{lin[1]:.3f}",
                                        f"{ang[2]:.3f}", f"{vhat[0]:.3f}", f"{h:.3f}", f"{roll:.1f}",
                                        f"{pitch:.1f}", *[f"{w:.1f}" for w in wheel_w],
                                        *[f"{u:.2f}" for u in self.now["mu"]], p["payload"],
                                        int(self.push_left > 0), self.status])

    # -------------------------------------------------------------------- loop
    def run(self, viewer):
        with viewer.lock():
            self._set_cam(viewer)
        anchor_wall, anchor_sim, last_rt = time.perf_counter(), self.d.time, self.p["rt"]
        flag_hist = deque([viewer.opt.flags.copy()], maxlen=8)
        while viewer.is_running() and not self.quit:
            with viewer.lock():
                if self.guard_frames > 0:
                    viewer.opt.flags[:] = flag_hist[0]
                    self.guard_frames -= 1
                else:
                    flag_hist.append(viewer.opt.flags.copy())
                self.handle_events(viewer)
                if not self.paused:
                    self.tick()
            viewer.sync()
            if self.paused or self.p["rt"] != last_rt or self.d.time < anchor_sim:
                anchor_wall, anchor_sim, last_rt = time.perf_counter(), self.d.time, self.p["rt"]
                if self.paused:
                    time.sleep(0.03)
                continue
            target = anchor_wall + (self.d.time - anchor_sim) / self.p["rt"]
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.5:   # can't keep up: re-anchor instead of spiralling
                anchor_wall, anchor_sim = time.perf_counter(), self.d.time
        if self.recording is not None:
            self._toggle_record()
        self.quit = True


# =========================================================================== UI
class Panel:
    def __init__(self, root: tk.Tk, sim: Sim):
        self.root, self.sim = root, sim
        root.title("Interactive tester")
        root.geometry("1400x900")
        root.minsize(900, 500)
        self.vars: dict[str, tk.Variable] = {}
        # bigger, easier-to-hit widgets
        st = ttk.Style(root)
        st.configure("TButton", padding=(14, 10), font=("TkDefaultFont", 11))
        st.configure("TCheckbutton", padding=(4, 8), font=("TkDefaultFont", 11))
        st.configure("TRadiobutton", padding=(8, 8), font=("TkDefaultFont", 11))
        st.configure("TLabelframe.Label", font=("TkDefaultFont", 11, "bold"))
        # scrollable left column: canvas + scrollbar + inner frame
        holder = ttk.Frame(root)
        holder.pack(side="left", fill="y")
        self.scroll_canvas = tk.Canvas(holder, width=420, highlightthickness=0)
        sbar = ttk.Scrollbar(holder, orient="vertical", command=self.scroll_canvas.yview)
        self.scroll_canvas.configure(yscrollcommand=sbar.set)
        sbar.pack(side="right", fill="y")
        self.scroll_canvas.pack(side="left", fill="y", expand=True)
        left = ttk.Frame(self.scroll_canvas, padding=6)
        win = self.scroll_canvas.create_window((0, 0), window=left, anchor="nw")
        left.bind("<Configure>", lambda e: self.scroll_canvas.configure(scrollregion=self.scroll_canvas.bbox("all")))
        self.scroll_canvas.bind("<Configure>", lambda e: self.scroll_canvas.itemconfigure(win, width=e.width))

        def wheel(ev):
            # only scroll the control column when the pointer is over it
            w = root.winfo_containing(ev.x_root, ev.y_root)
            while w is not None and w is not holder:
                w = w.master
            if w is None:
                return
            d = -1 if (getattr(ev, "num", 0) == 4 or getattr(ev, "delta", 0) > 0) else 1
            self.scroll_canvas.yview_scroll(3 * d, "units")
            return "break"
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            root.bind_all(seq, wheel)
        right = ttk.Frame(root, padding=6)
        right.pack(side="left", fill="both", expand=True)

        # ---- commands
        f = self._group(left, "Command (RC sticks)")
        self._slider(f, "vx", "forward vx [m/s]", -1.0, 4.2, 0.05)
        self._slider(f, "vy", "lateral vy [m/s]", -1.0, 1.0, 0.05)
        self._slider(f, "wz", "yaw rate [rad/s]", -2.0, 2.0, 0.05)
        row = ttk.Frame(f)
        row.pack(fill="x")
        ttk.Button(row, text="Zero", command=lambda: self._set_cmd(0, 0, 0)).pack(side="left")
        for v in (1.0, 2.0, 3.0, 3.4):
            ttk.Button(row, text=f"{v} m/s", command=lambda v=v: self._set_cmd(v, 0, 0)).pack(side="left")

        # ---- terrain
        f = self._group(left, "Terrain")
        self.vars["lane"] = tk.StringVar(value=sim.lane)
        row = ttk.Frame(f)
        row.pack(fill="x")
        for i, lane in enumerate(LANES):
            ttk.Radiobutton(row, text=lane, value=lane, variable=self.vars["lane"],
                            command=lambda: sim.events.put(("lane", self.vars["lane"].get()))
                            ).grid(row=i // 3, column=i % 3, sticky="w")
        ttk.Button(f, text="Reset to lane start  [Backspace]", command=lambda: sim.events.put(("reset",))).pack(fill="x")
        self._slider(f, "obs_h", "obstacle height [m]", 0.02, 0.20, 0.01)
        self._slider(f, "obs_depth", "obstacle depth [m]", 0.05, 1.5, 0.05)
        self._slider(f, "obs_width", "obstacle width [m]", 0.2, 4.0, 0.1)
        row = ttk.Frame(f)
        row.pack(fill="x")
        ttk.Button(row, text="Drop obstacle ahead  [Enter]", command=lambda: sim.events.put(("drop",))).pack(side="left")
        ttk.Button(row, text="Clear", command=lambda: sim.events.put(("clear",))).pack(side="left")

        # ---- pushes
        f = self._group(left, "Push (0.1 s)")
        self._slider(f, "push", "force [N]", 0, 500, 10)
        row = ttk.Frame(f)
        row.pack(fill="x")
        for d in ("left", "right", "front", "back"):
            ttk.Button(row, text=d, command=lambda d=d: sim.events.put(("push", d))).pack(side="left")

        # ---- ground
        f = self._group(left, "Ground (wheel contact)")
        self._slider(f, "friction", "friction mu", 0.1, 1.5, 0.05)
        self._check(f, "patches", "patchy friction (x0.5..1.0, 2 m patches)")
        self._slider(f, "softness", "softness: solref timeconst [s]", 0.002, 0.08, 0.002)
        self._slider(f, "crr", "rolling resistance Crr (grass ~0.05)", 0.0, 0.15, 0.005)

        # ---- payload
        f = self._group(left, "Payload")
        self._slider(f, "payload", "added mass [kg]", 0.0, 15.0, 0.5)
        self._slider(f, "com_x", "COM x [m]", -0.1, 0.1, 0.01)
        self._slider(f, "com_y", "COM y [m]", -0.1, 0.1, 0.01)
        self._slider(f, "com_z", "COM z [m]", 0.0, 0.2, 0.01)

        # ---- sim
        f = self._group(left, "Simulation")
        self._slider(f, "rt", "speed (x real time)", 0.1, 1.0, 0.05)
        row = ttk.Frame(f)
        row.pack(fill="x")
        ttk.Button(row, text="Pause", command=lambda: sim.events.put(("pause",))).pack(side="left")
        self.rec_btn = ttk.Button(row, text="Record CSV", command=self._record)
        self.rec_btn.pack(side="left")
        ttk.Button(row, text="Load policy", command=self._load).pack(side="left")
        ttk.Button(row, text="Latest", command=self._latest).pack(side="left")
        self._check(f, "chase", "chase camera", on_change=lambda: sim.events.put(("chase",)))
        self._check(f, "auto_reset", "auto-reset after fall / lane end")

        # ---- telemetry
        self.info = tk.StringVar()
        ttk.Label(right, textvariable=self.info, font=("Monospace", 10), justify="left").pack(anchor="nw")
        fig = Figure(figsize=(6.5, 5.5), dpi=90)
        self.ax1, self.ax2 = fig.add_subplot(211), fig.add_subplot(212)
        self.l_cmd, = self.ax1.plot([], [], "k--", label="cmd vx")
        self.l_vx, = self.ax1.plot([], [], "b", label="vx (true)")
        self.l_vh, = self.ax1.plot([], [], "c", alpha=0.7, label="vx (estimator)")
        self.l_wzc, = self.ax1.plot([], [], "m--", lw=0.8, label="cmd yaw")
        self.l_wz, = self.ax1.plot([], [], "m", lw=0.8, label="yaw rate")
        self.ax1.set_ylim(-2.2, 4.6)
        self.ax1.set_xlim(-10, 0)
        self.ax1.legend(loc="upper left", fontsize=7, ncol=3)
        self.ax1.set_ylabel("m/s, rad/s")
        self.ax1.grid(alpha=0.3)
        self.l_roll, = self.ax2.plot([], [], "r", label="roll")
        self.l_pitch, = self.ax2.plot([], [], "g", label="pitch")
        self.ax2.axhline(70, color="r", lw=0.6, ls=":")
        self.ax2.axhline(-70, color="r", lw=0.6, ls=":")
        self.ax2.set_ylim(-40, 40)
        self.ax2.set_xlim(-10, 0)
        self.ax2.set_ylabel("deg")
        self.ax2.set_xlabel("time [s] (last 10 s)")
        self.ax2.legend(loc="upper left", fontsize=7)
        self.ax2.grid(alpha=0.3)
        fig.tight_layout()
        self.canvas = FigureCanvasTkAgg(fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        root.bind("<Key>", self._key)
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._refresh()

    # widgets
    def _group(self, parent, title):
        f = ttk.LabelFrame(parent, text=title, padding=4)
        f.pack(fill="x", pady=2)
        return f

    def _slider(self, parent, key, label, lo, hi, res):
        var = tk.DoubleVar(value=self.sim.p[key])
        self.vars[key] = var

        def changed(_=None, key=key, var=var):
            self.sim.p[key] = round(float(var.get()), 4)
        tk.Scale(parent, label=label, from_=lo, to=hi, resolution=res, orient="horizontal", length=330,
                 width=22, sliderlength=44, font=("TkDefaultFont", 10),
                 variable=var, command=changed).pack(fill="x", pady=2)

    def _check(self, parent, key, label, on_change=None):
        var = tk.BooleanVar(value=self.sim.p[key])
        self.vars[key] = var

        def changed():
            self.sim.p[key] = bool(var.get())
            if on_change:
                on_change()
        ttk.Checkbutton(parent, text=label, variable=var, command=changed).pack(anchor="w")

    def _set_cmd(self, vx, vy, wz):
        for k, v in (("vx", vx), ("vy", vy), ("wz", wz)):
            self.sim.p[k] = v
            self.vars[k].set(v)

    def _record(self):
        self.sim.events.put(("record",))
        self.rec_btn.config(text="Stop rec" if self.sim.recording is None else "Record CSV")

    def _load(self):
        path = filedialog.askopenfilename(initialdir=str(self.sim.ctl.policy_path.parent),
                                          filetypes=[("policy", "*.pt")])
        if path:
            self.sim.events.put(("load", path))

    def _latest(self):
        d = self.sim.ctl.policy_path.parent
        pols = sorted(d.glob("policy_*.pt"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))
        if pols:
            self.sim.events.put(("load", str(pols[-1])))

    def _key(self, ev):
        key_map = {"Up": "up", "Down": "down", "Left": "left", "Right": "right", "space": "space",
                   "comma": "comma", "period": "period", "BackSpace": "backspace", "Return": "enter"}
        for k, name in (("w", "up"), ("s", "down"), ("a", "left"), ("d", "right"), ("q", "comma"),
                        ("e", "period"), ("x", "space")):
            key_map[k] = key_map[k.upper()] = name
        if ev.keysym in key_map and not isinstance(ev.widget, tk.Entry):
            handle_key(self.sim, key_map[ev.keysym])

    def _close(self):
        self.sim.quit = True
        self.root.after(200, self.root.destroy)

    def _refresh(self):
        s = self.sim
        if s.quit:
            self.root.destroy()
            return
        for k in ("vx", "vy", "wz"):           # keyboard changes -> sliders
            if abs(self.vars[k].get() - s.p[k]) > 1e-6:
                self.vars[k].set(s.p[k])
        n = s.now
        if n:
            lin, ang, vh = n["lin"], n["ang"], n["vhat"]
            ww = n["wheel_w"]
            self.info.set(
                f"policy  {n['policy']}\n"
                f"lane    {s.lane:6s}  x {n['x']:6.1f} m   t {n['t']:6.1f} s   "
                f"{'PAUSED' if s.paused else ''}  {'REC' if s.recording else ''}\n"
                f"status  {n['status']}{'   PUSH' if n['push'] else ''}\n"
                f"cmd     vx {s.p['vx']:+5.2f}  vy {s.p['vy']:+5.2f}  wz {s.p['wz']:+5.2f}\n"
                f"actual  vx {lin[0]:+5.2f}  vy {lin[1]:+5.2f}  wz {ang[2]:+5.2f}   max vx {n['max_vx']:.2f}\n"
                f"est.    vx {vh[0]:+5.2f}  vy {vh[1]:+5.2f}  (estimator)\n"
                f"body    h {n['h']:.3f} m  roll {n['roll']:+5.1f}  pitch {n['pitch']:+5.1f}  tilt {n['tilt']:4.1f} deg\n"
                f"wheels  w [rad/s] {ww[0]:+5.1f} {ww[1]:+5.1f} {ww[2]:+5.1f} {ww[3]:+5.1f}   "
                f"(limit 40 -> 3.44 m/s)\n"
                f"        mu {'  '.join(f'{u:.2f}' for u in n.get('mu', [0] * 4))}")
            t = np.array(s.tel["t"])
            if len(t) > 1:
                tt = t - t[-1]
                for line, k in ((self.l_cmd, "cmd_vx"), (self.l_vx, "vx"), (self.l_vh, "vhat"),
                                (self.l_wzc, "cmd_wz"), (self.l_wz, "wz"), (self.l_roll, "roll"),
                                (self.l_pitch, "pitch")):
                    y = np.array(s.tel[k])
                    m = min(len(tt), len(y))
                    line.set_data(tt[-m:], y[-m:])
                self.canvas.draw_idle()
        self.root.after(150, self._refresh)


def handle_key(sim: Sim, key: str):
    p = sim.p
    if key == "up":
        p["vx"] = round(min(4.2, p["vx"] + 0.25), 2)
    elif key == "down":
        p["vx"] = round(max(-1.0, p["vx"] - 0.25), 2)
    elif key == "left":
        p["wz"] = round(min(2.0, p["wz"] + 0.25), 2)
    elif key == "right":
        p["wz"] = round(max(-2.0, p["wz"] - 0.25), 2)
    elif key == "comma":
        p["vy"] = round(min(1.0, p["vy"] + 0.1), 2)
    elif key == "period":
        p["vy"] = round(max(-1.0, p["vy"] - 0.1), 2)
    elif key == "space":
        p["vx"] = p["vy"] = p["wz"] = 0.0
    elif key == "backspace":
        sim.events.put(("reset",))
    elif key == "enter":
        sim.events.put(("drop",))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=str(Path(__file__).resolve().parents[1] / "release" / "stageA" / "final.pt"))
    ap.add_argument("--lane", default="flat", choices=list(LANES))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sim = Sim(args.policy, args.lane, args.seed)

    def key_cb(code):
        if code in GLFW_KEYS:
            if code in VIEWER_LETTER_KEYS:
                sim.guard_frames = 6      # undo whatever render toggle MuJoCo bound to this letter
            handle_key(sim, GLFW_KEYS[code])

    viewer = mujoco.viewer.launch_passive(sim.m, sim.d, key_callback=key_cb,
                                          show_left_ui=False, show_right_ui=False)
    th = threading.Thread(target=sim.run, args=(viewer,), daemon=True)
    th.start()
    root = tk.Tk()
    Panel(root, sim)
    root.mainloop()
    sim.quit = True
    th.join(timeout=2)
    viewer.close()
    # MuJoCo's viewer segfaults while the interpreter tears down its GLFW state; everything
    # (recording, viewer) is already closed here, so skip the destructors.
    import sys
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
