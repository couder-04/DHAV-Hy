"""Sim2real variant of the drive launcher (adds a sim2real profile + seed, passed to drive_world_s2r.py).

Launcher for live driving: pick any exported policy, a track, top speed and input, then drive it in the viewer.

    ./drive_gui.sh              (sources sim/local.env, then runs this file with that interpreter)

It runs scripts/drive_world.py as a child process (the MuJoCo viewer window is where you drive), streams its output
into the log pane, and keeps a lap board of every finished lap in runs/laps.csv. A policy needs a deploy.yaml next to
it; if there is none, pick one with "deploy.yaml..." and the launcher stages the pair under runs/gui_stage/ (links,
nothing is copied or changed). Settings (recent policies, last choices) live in runs/gui_settings.json.
"""
import csv, glob, hashlib, json, os, queue, re, signal, subprocess, sys, threading, time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import yaml

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("S2R_RELEASE") or HERE.parent.parent.parent / "release" / "superspeed")   # policies, sim kit, working dir
RUNS = HERE / "runs"; RUNS.mkdir(exist_ok=True)
SETTINGS = RUNS / "gui_settings.json"
LAPS = RUNS / "laps.csv"
DRIVER = HERE / "drive_world_s2r.py"
BENCH = HERE / "bench_std.py"
sys.path.insert(0, str(HERE))
from s2r import PROFILES  # noqa: E402
from bench_std import SUITES, BENCH_VERSION  # noqa: E402

TRACKS = [  # keep in step with scripts/drive_world.py
    ("flat", "plane, 100 m"),
    ("slippery", "grass bumps, friction patches down to 0.08"),
    ("rough", "random bumps up to 5 cm"),
    ("field course", "bumpy patches, mixed friction, low obstacles"),
    ("obstacles", "ramps, stairs, rubble, bank, pillars, curbs (go slow)"),
    ("temple", "7 flights up, ramps and stairs down (~130 m)"),
    ("drag strip", "300 m flat, splits at 100 / 200 m"),
    ("hills", "rolling hills up to 0.8 m, with a twist"),
    ("pitch", "football pitch: grass, mounds, wet patches"),
    ("marble hall", "polished 0.30, wet spots 0.12, grippy rugs"),
    ("washboard", "corrugations shortening 1.2 -> 0.35 m"),
    ("slalom", "8 solid cones, weave (go slow)"),
    ("gusts", "side wind zones 35-130 N"),
    ("ramp 15", "long 15 deg ramp up, platform, ramp down"),
    ("ramp 25", "long 25 deg ramp up, platform, ramp down"),
]
try:
    from random_tracks import get_gui_track_list as _rand_gui_tracks  # noqa: E402
    TRACKS.extend(_rand_gui_tracks())
except Exception:
    pass

HELP = """Gamepad: left stick = forward/back and strafe, right stick = turn
  Y / X = next / previous track,  B = back to start (after a fall),  hold A = slow mode (2 m/s)
  D-pad up = load / unload 10 kg,  D-pad L / R = CoM push 250 N,  LB / RB = front-hip push 250 N left / right
Keyboard (in the viewer window): arrows = speed / strafe steps,  , . = turn,  Backspace = stop,
  Delete = zero strafe + turn,  Page Up / Down = next / previous track,  Home = back to start,
  Insert or keypad 8 = payload on / off,  keypad 4 / 6 = push left / right,  End = camera mode  (or the buttons above the log)
Close the viewer window or press Stop to end a session. Laps are timed start line -> finish line."""


def load_settings():
    try: return json.loads(SETTINGS.read_text())
    except Exception: return {}


def save_settings(s):
    try: SETTINGS.write_text(json.dumps(s, indent=1))
    except OSError: pass


def sha256(path, n=12):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()[:n]


def pads():
    out = []
    for p in sorted(glob.glob("/dev/input/js*")):
        try: name = Path(f"/sys/class/input/{Path(p).name}/device/name").read_text().strip()
        except OSError: name = "gamepad"
        out.append(f"{p}  ({name})")
    return out + ["keyboard only"]


class App:
    def __init__(self, root):
        self.root = root; self.proc = None; self.q = queue.Queue(); self.mode = None
        self.cfg = load_settings(); self.deploy = None; self.policy_label = ""
        root.title("Policy drive + sim2real benchmark"); root.geometry("1180x840"); root.minsize(980, 700)
        st = ttk.Style()
        try: st.theme_use("clam")
        except tk.TclError: pass
        st.configure("Go.TButton", font=("TkDefaultFont", 11, "bold"), padding=8)
        st.configure("Head.TLabel", font=("TkDefaultFont", 13, "bold"))
        st.configure("Small.TLabel", foreground="#555")

        top = ttk.Frame(root, padding=10); top.pack(fill="both", expand=True)
        top.columnconfigure(0, weight=3); top.columnconfigure(1, weight=2); top.rowconfigure(1, weight=1)

        # ---- policy
        pf = ttk.LabelFrame(top, text="Policy", padding=8); pf.grid(row=0, column=0, columnspan=2, sticky="ew")
        pf.columnconfigure(1, weight=1)
        ttk.Label(pf, text="file").grid(row=0, column=0, sticky="w")
        self.pol = tk.StringVar()
        self.pol_box = ttk.Combobox(pf, textvariable=self.pol, values=self.cfg.get("recent", []))
        self.pol_box.grid(row=0, column=1, sticky="ew", padx=6)
        self.pol_box.bind("<<ComboboxSelected>>", lambda e: (setattr(self, "deploy", None), self.inspect()))
        self.pol_box.bind("<Return>", lambda e: self.inspect())
        ttk.Button(pf, text="Browse...", command=self.browse).grid(row=0, column=2)
        ttk.Button(pf, text="deploy.yaml...", command=self.browse_deploy).grid(row=0, column=3, padx=(6, 0))
        self.info = ttk.Label(pf, text="", style="Small.TLabel", justify="left")
        self.info.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))

        # ---- left: tracks + drive options
        lf = ttk.Frame(top); lf.grid(row=1, column=0, sticky="nsew", pady=(10, 0), padx=(0, 10))
        lf.columnconfigure(0, weight=1); lf.rowconfigure(0, weight=1)
        tf = ttk.LabelFrame(lf, text="Track (double-click to drive)", padding=6); tf.grid(row=0, column=0, sticky="nsew")
        tf.columnconfigure(0, weight=1); tf.rowconfigure(0, weight=1)
        self.tracks = ttk.Treeview(tf, columns=("name", "what", "best"), show="headings", height=13, selectmode="browse")
        for c, w, t in (("name", 110, "track"), ("what", 330, "what it is"), ("best", 110, "best lap")):
            self.tracks.heading(c, text=t); self.tracks.column(c, width=w, anchor="w", stretch=(c == "what"))
        for k, (n, d) in enumerate(TRACKS): self.tracks.insert("", "end", iid=str(k), values=(f"{k}  {n}", d, ""))
        self.tracks.grid(row=0, column=0, sticky="nsew")
        self.tracks.selection_set(str(self.cfg.get("track", 0))); self.tracks.bind("<Double-1>", lambda e: self.drive())

        of = ttk.LabelFrame(lf, text="Drive", padding=8); of.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        of.columnconfigure(1, weight=1)
        ttk.Label(of, text="top speed").grid(row=0, column=0, sticky="w")
        self.vmax = tk.DoubleVar(value=self.cfg.get("vmax", 7.5))
        self.vscale = ttk.Scale(of, from_=0.5, to=12.0, variable=self.vmax, command=lambda v: self._vlabel())
        self.vscale.grid(row=0, column=1, sticky="ew", padx=6)
        self.vtxt = ttk.Label(of, width=26); self.vtxt.grid(row=0, column=2, sticky="w")
        ttk.Label(of, text="input").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.js = tk.StringVar(); self.js_box = ttk.Combobox(of, textvariable=self.js, state="readonly", width=40)
        self.js_box.grid(row=1, column=1, sticky="w", padx=6, pady=(6, 0)); self.refresh_pads()
        bf = ttk.Frame(of); bf.grid(row=1, column=2, sticky="w", pady=(6, 0))
        ttk.Button(bf, text="rescan", command=self.refresh_pads).pack(side="left")
        ttk.Button(bf, text="pad test", command=self.pad_test).pack(side="left", padx=4)
        ttk.Label(of, text="axes / buttons").grid(row=2, column=0, sticky="w", pady=(6, 0))
        mf = ttk.Frame(of); mf.grid(row=2, column=1, columnspan=2, sticky="w", padx=6, pady=(6, 0))
        self.axes = tk.StringVar(value=self.cfg.get("axes", "0,1,3")); self.btns = tk.StringVar(value=self.cfg.get("buttons", "0,1,2,3"))
        ttk.Entry(mf, textvariable=self.axes, width=9).pack(side="left")
        ttk.Label(mf, text="strafe,fwd,turn    ", style="Small.TLabel").pack(side="left")
        ttk.Entry(mf, textvariable=self.btns, width=9).pack(side="left")
        ttk.Label(mf, text="A,B,X,Y    ", style="Small.TLabel").pack(side="left")
        self.dpad = tk.StringVar(value=self.cfg.get("dpad", "axes:6,7"))
        ttk.Entry(mf, textvariable=self.dpad, width=16).pack(side="left")
        ttk.Label(mf, text="D-pad: axes:H,V or buttons:U,D,L,R", style="Small.TLabel").pack(side="left")
        ttk.Label(of, text="camera").grid(row=4, column=0, sticky="w", pady=(6, 0))
        self.cam = tk.StringVar(value=self.cfg.get("cam", "lock"))
        cf = ttk.Frame(of); cf.grid(row=4, column=1, columnspan=2, sticky="w", padx=6, pady=(6, 0))
        for val, txt in (("lock", "locked on robot"), ("chase", "chase (behind, follows heading)"), ("off", "viewer's own")):
            ttk.Radiobutton(cf, text=txt, value=val, variable=self.cam).pack(side="left", padx=(0, 10))
        ttk.Label(cf, text="(End key cycles it while driving)", style="Small.TLabel").pack(side="left")
        ttk.Label(of, text="payload").grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.start_kg = tk.BooleanVar(value=self.cfg.get("start_kg", False))
        ttk.Checkbutton(of, text="start with the 10 kg payload loaded (toggle any time with D-pad up)",
                        variable=self.start_kg).grid(row=3, column=1, columnspan=2, sticky="w", padx=6, pady=(6, 0))

        ttk.Label(of, text="sim2real").grid(row=5, column=0, sticky="w", pady=(6, 0))
        sf = ttk.Frame(of); sf.grid(row=5, column=1, columnspan=2, sticky="w", padx=6, pady=(6, 0))
        self.s2r = tk.StringVar(value=self.cfg.get("s2r", "nominal"))   # default: sim2real on (pick "off" for ideal physics)
        ttk.Combobox(sf, textvariable=self.s2r, values=list(PROFILES), state="readonly", width=10).pack(side="left")
        ttk.Label(sf, text="  seed").pack(side="left")
        self.s2r_seed = tk.StringVar(value=str(self.cfg.get("s2r_seed", 0)))
        ttk.Entry(sf, textvariable=self.s2r_seed, width=6).pack(side="left", padx=(4, 8))
        self.apply_b = ttk.Button(sf, text="Apply now (restarts the track)", state="disabled", command=self.apply_s2r); self.apply_b.pack(side="left")
        ttk.Label(sf, text="  ranges: README.md / s2r.py", style="Small.TLabel").pack(side="left")

        gf = ttk.Frame(lf); gf.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self.go = ttk.Button(gf, text="Drive", style="Go.TButton", command=self.drive); self.go.pack(side="left")
        self.stop_b = ttk.Button(gf, text="Stop", command=self.stop, state="disabled"); self.stop_b.pack(side="left", padx=6)
        ttk.Separator(gf, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Label(gf, text="headless test:").pack(side="left")
        self.tvx = tk.DoubleVar(value=self.cfg.get("test_vx", 3.0)); self.ts = tk.DoubleVar(value=self.cfg.get("test_s", 30.0))
        ttk.Spinbox(gf, from_=0.5, to=12, increment=0.5, textvariable=self.tvx, width=5).pack(side="left", padx=(4, 0))
        ttk.Label(gf, text="m/s").pack(side="left")
        ttk.Spinbox(gf, from_=5, to=120, increment=5, textvariable=self.ts, width=5).pack(side="left", padx=(6, 0))
        ttk.Label(gf, text="s").pack(side="left")
        self.tall = tk.BooleanVar(value=False)
        ttk.Checkbutton(gf, text="all tracks", variable=self.tall).pack(side="left", padx=6)
        self.test_b = ttk.Button(gf, text="Run test", command=self.test); self.test_b.pack(side="left")

        bm = ttk.LabelFrame(lf, text=f"Benchmark ({BENCH_VERSION}; headless, same seeds for every policy)", padding=8)
        bm.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(bm, text="suite").pack(side="left")
        self.suite = tk.StringVar(value=self.cfg.get("suite", "standard"))
        ttk.Combobox(bm, textvariable=self.suite, values=list(SUITES), state="readonly", width=9).pack(side="left", padx=(4, 8))
        ttk.Label(bm, text="profiles").pack(side="left")
        self.bprof = tk.StringVar(value=self.cfg.get("bench_profiles", "standard"))
        ttk.Entry(bm, textvariable=self.bprof, width=18).pack(side="left", padx=(4, 8))
        ttk.Label(bm, text="seeds").pack(side="left")
        self.bseeds = tk.StringVar(value=self.cfg.get("bench_seeds", "0,1,2"))
        ttk.Entry(bm, textvariable=self.bseeds, width=8).pack(side="left", padx=(4, 8))
        ttk.Label(bm, text="sims").pack(side="left")
        self.bwork = tk.IntVar(value=self.cfg.get("bench_workers", 2))
        ttk.Spinbox(bm, from_=1, to=3, textvariable=self.bwork, width=3).pack(side="left", padx=(4, 8))
        self.bench_b = ttk.Button(bm, text="Run benchmark", command=self.bench); self.bench_b.pack(side="left")
        self.dash_b = ttk.Button(bm, text="100 m dash", command=lambda: self.bench(only="dash100")); self.dash_b.pack(side="left", padx=4)
        ttk.Button(bm, text="Last result", command=self.show_result).pack(side="left")
        self.last_md = None

        # ---- right: laps + log
        rf = ttk.Frame(top); rf.grid(row=1, column=1, sticky="nsew", pady=(10, 0))
        rf.columnconfigure(0, weight=1); rf.rowconfigure(0, weight=1); rf.rowconfigure(2, weight=1)
        lb = ttk.LabelFrame(rf, text="Lap board", padding=6); lb.grid(row=0, column=0, sticky="nsew")
        lb.columnconfigure(0, weight=1); lb.rowconfigure(0, weight=1)
        self.laps = ttk.Treeview(lb, columns=("when", "track", "time", "vmax", "kg", "policy", "mode"), show="headings", height=8)
        for c, w in (("when", 70), ("track", 95), ("time", 70), ("vmax", 50), ("kg", 35), ("policy", 140), ("mode", 110)):
            self.laps.heading(c, text=c); self.laps.column(c, width=w, anchor="w", stretch=(c == "policy"))
        self.laps.tag_configure("best", background="#fff3c4")
        self.laps.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(lb, orient="vertical", command=self.laps.yview); sb.grid(row=0, column=1, sticky="ns")
        self.laps.configure(yscrollcommand=sb.set)
        lv = ttk.LabelFrame(rf, text="Live (while driving)", padding=6); lv.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.live = []
        r1 = ttk.Frame(lv); r1.pack(fill="x")
        for txt, cmd in (("Load / unload 10 kg", "payload"), ("Push L 250N", "push left"), ("Push R 250N", "push right"),
                         ("Camera mode", "camera")):
            b = ttk.Button(r1, text=txt, state="disabled", command=lambda c=cmd: self.send(c)); b.pack(side="left", padx=(0, 6))
            self.live.append(b)
        self.kg_txt = ttk.Label(r1, text="payload: -", style="Small.TLabel"); self.kg_txt.pack(side="left", padx=6)
        r2 = ttk.Frame(lv); r2.pack(fill="x", pady=(4, 0))
        for txt, cmd in (("Hip push L 250N", "hip push left 250"), ("Hip push R 250N", "hip push right 250"),
                         ("Hip push L 200N", "hip push left 200"), ("Hip push R 200N", "hip push right 200")):
            b = ttk.Button(r2, text=txt, state="disabled", command=lambda c=cmd: self.send(c)); b.pack(side="left", padx=(0, 6))
            self.live.append(b)
        lg = ttk.LabelFrame(rf, text="Log", padding=6); lg.grid(row=2, column=0, sticky="nsew", pady=(8, 0))
        lg.columnconfigure(0, weight=1); lg.rowconfigure(0, weight=1)
        self.log = tk.Text(lg, height=10, wrap="none", font=("TkFixedFont", 9), bg="#16181d", fg="#d8dee9",
                           insertbackground="#d8dee9", relief="flat")
        self.log.grid(row=0, column=0, sticky="nsew")
        self.log.tag_configure("lap", foreground="#a3e635"); self.log.tag_configure("fall", foreground="#f87171")
        self.log.tag_configure("me", foreground="#7dd3fc")
        sl = ttk.Scrollbar(lg, orient="vertical", command=self.log.yview); sl.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=sl.set)

        hf = ttk.LabelFrame(top, text="Controls", padding=6); hf.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        ttk.Label(hf, text=HELP, justify="left", font=("TkFixedFont", 9)).pack(anchor="w")
        self.status = ttk.Label(top, text="ready", style="Small.TLabel"); self.status.grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))

        self.load_laps()
        first = (self.cfg.get("recent") or [str(ROOT / "final" / "final.pt")])[0]
        self.pol.set(first); self.inspect()
        root.protocol("WM_DELETE_WINDOW", self.quit)
        root.after(100, self.pump)

    # ------------------------------------------------------------------ policy
    def browse(self):
        p = filedialog.askopenfilename(title="Policy (TorchScript .pt)", initialdir=str(Path(self.pol.get() or ROOT).parent),
                                       filetypes=[("TorchScript", "*.pt *.pth *.jit"), ("all", "*")])
        if p: self.pol.set(p); self.deploy = None; self.inspect()

    def browse_deploy(self):
        p = filedialog.askopenfilename(title="deploy.yaml for this policy", initialdir=str(Path(self.pol.get() or ROOT).parent),
                                       filetypes=[("deploy file", "*.yaml *.yml"), ("all", "*")])
        if p: self.deploy = Path(p); self.inspect()

    def inspect(self):
        p = Path(self.pol.get()).expanduser()
        if not p.is_file():
            self.info.config(text="no such file", foreground="#b91c1c"); return False
        dep = self.deploy or (p.parent / "deploy.yaml")
        if not dep.is_file():
            self.info.config(text=f"{p.name}: no deploy.yaml next to it. Pick one with 'deploy.yaml...'", foreground="#b91c1c")
            return False
        try:
            d = yaml.safe_load(open(dep)); tw = d.get("twist_command", {})
            vx, vy, wz = tw.get("lin_vel_x", [0, 0]), tw.get("lin_vel_y", [0, 0]), tw.get("ang_vel_z", [0, 0])
            self.vx_decl = float(vx[1])
            st = d.get("stateful"); hist = d.get("history_size", d.get("history_length", "?"))
            txt = (f"{p.parent.name}/{p.name}   sha256 {sha256(p)}   {p.stat().st_size / 1e6:.1f} MB   deploy: "
                   f"{'next to it' if dep == p.parent / 'deploy.yaml' else dep}\n"
                   f"vx {vx[0]:+g}..{vx[1]:+g} m/s   vy {vy[0]:+g}..{vy[1]:+g}   wz {wz[0]:+g}..{wz[1]:+g}   history {hist}   "
                   f"policy {1 / float(d.get('policy_dt', 0.02)):.0f} Hz   {'stateful' if st else 'stateless'}"
                   + (f": {st.get('reason', '')}" if isinstance(st, dict) else ""))
            self.info.config(text=txt, foreground="#1f2937")
        except Exception as e:
            self.info.config(text=f"could not read {dep.name}: {e}", foreground="#b91c1c"); return False
        self.policy_label = f"{p.parent.name}/{p.name}"
        if "vmax" not in self.cfg or self.cfg.get("vmax_for") != str(p): self.vmax.set(min(12.0, max(0.5, self.vx_decl)))
        self._vlabel(); return True

    def staged(self):
        """Path to pass to drive_world.py: the policy itself, or a staged folder with links to it and its deploy.yaml."""
        p = Path(self.pol.get()).expanduser().resolve()
        if self.deploy is None or self.deploy.resolve() == p.parent / "deploy.yaml": return p
        d = RUNS / "gui_stage" / f"{sha256(p)}_{sha256(self.deploy)}"; d.mkdir(parents=True, exist_ok=True)
        for name, src in ((p.name, p), ("deploy.yaml", self.deploy.resolve())):
            ln = d / name
            if ln.is_symlink() or ln.exists(): ln.unlink()
            ln.symlink_to(src)
        return d / p.name

    def _vlabel(self):
        v = self.vmax.get(); dec = getattr(self, "vx_decl", None)
        self.vtxt.config(text=f"{v:.1f} m/s" + ("   (above declared)" if dec is not None and v > dec + 1e-6 else ""))

    def remember(self):
        p = str(Path(self.pol.get()).expanduser())
        rec = [p] + [r for r in self.cfg.get("recent", []) if r != p]
        self.cfg.update(s2r=self.s2r.get(), s2r_seed=self.seed_int(), recent=rec[:12], track=self.track(), vmax=round(self.vmax.get(), 2), vmax_for=p,
                        axes=self.axes.get(), buttons=self.btns.get(), dpad=self.dpad.get(), cam=self.cam.get(), start_kg=self.start_kg.get(), test_vx=self.tvx.get(), test_s=self.ts.get())
        save_settings(self.cfg); self.pol_box.config(values=self.cfg["recent"])

    # ------------------------------------------------------------------ input
    def refresh_pads(self):
        opts = pads(); self.js_box.config(values=opts)
        want = self.cfg.get("js")
        self.js.set(next((o for o in opts if want and o.startswith(want)), opts[0]))

    def js_path(self):
        v = self.js.get(); return "none" if v.startswith("keyboard") else v.split()[0]

    def pad_test(self):
        if self.js_path() == "none": messagebox.showinfo("pad test", "No gamepad selected."); return
        self.launch(["--policy", "unused", "--js", self.js_path(), "--js-debug"], "pad test", "move sticks and press buttons; the numbers show in the log. Stop when done.")

    # ------------------------------------------------------------------ run
    def track(self):
        s = self.tracks.selection(); return int(s[0]) if s else 0

    def seed_int(self):
        try: return int(self.s2r_seed.get())
        except ValueError: return 0

    def apply_s2r(self):
        self.send(f"s2r {self.s2r.get()} {self.seed_int()}")

    def base_args(self):
        if not self.inspect(): messagebox.showerror("policy", self.info.cget("text")); return None
        return ["--policy", str(self.staged()), "--vx-max", f"{self.vmax.get():.2f}", "--s2r", self.s2r.get(), "--s2r-seed", str(self.seed_int())] + (["--payload"] if self.start_kg.get() else [])

    def drive(self):
        a = self.base_args()
        if a is None: return
        k = self.track(); self.cfg["js"] = self.js_path(); self.remember()
        self.launch(a + ["--js", self.js_path(), "--axes", self.axes.get(), "--buttons", self.btns.get(), "--dpad", self.dpad.get(),
                         "--cam", self.cam.get(), "--track", str(k)], "drive", f"driving {self.policy_label} on track {k} {TRACKS[k][0]}")

    def test(self):
        a = self.base_args()
        if a is None: return
        k = -1 if self.tall.get() else self.track(); self.remember()
        self.launch(a + ["--js", "none", "--test", "--test-steer", "--track", str(k), "--test-vx", f"{self.tvx.get():g}",
                              "--test-s", f"{self.ts.get():g}"], "test",
                    f"headless test {self.policy_label} on {'all tracks' if k < 0 else TRACKS[k][0]} at {self.tvx.get():g} m/s")

    def bench(self, only=""):
        if not self.inspect(): messagebox.showerror("policy", self.info.cget("text")); return
        self.cfg.update(suite=self.suite.get(), bench_profiles=self.bprof.get(), bench_seeds=self.bseeds.get(), bench_workers=self.bwork.get())
        self.remember()
        bad = [p for p in self.bprof.get().split(",") if p not in PROFILES]
        if bad: messagebox.showerror("profiles", f"unknown profile(s) {bad}; choose from {list(PROFILES)}"); return
        args = [str(self.staged()), "--suite", "quick" if only else self.suite.get(), "--profiles", self.bprof.get(),
                "--seeds", self.bseeds.get(), "--workers", str(max(1, min(3, self.bwork.get())))] + (["--only", only] if only else [])
        tag = Path(self.pol.get()).parent.name
        self.launch(args, "bench", f"benchmark {tag}: {only or self.suite.get()} / {self.bprof.get()} / seeds {self.bseeds.get()}", script=BENCH)

    def show_result(self, path=None):
        """Table window for a benchmark result (the .md written by bench_std.py; default: the last one of this session)."""
        p = Path(path or self.last_md or "")
        if not p.is_file():
            q = filedialog.askopenfilename(title="benchmark result", initialdir=str(RUNS / "bench"), filetypes=[("result", "*.md")])
            if not q: return
            p = Path(q)
        results = p.read_text().split("**Total")[0]                  # later tables (e.g. HIL latency) are not results
        rows = [r.strip().strip("|").split("|") for r in results.splitlines() if r.startswith("| ") and not r.startswith("| case")]
        w = tk.Toplevel(self.root); w.title(p.name); w.geometry("1250x420")
        tv = ttk.Treeview(w, columns=("case", "profile", "pass", "falls", "lane", "self-coll.", "metrics"), show="headings")
        for c, wd in (("case", 110), ("profile", 80), ("pass", 60), ("falls", 45), ("lane", 45), ("self-coll.", 65), ("metrics", 900)):
            tv.heading(c, text=c); tv.column(c, width=wd, anchor="w", stretch=(c == "metrics"))
        tv.tag_configure("bad", background="#fde2e2"); tv.tag_configure("ok", background="#e3f6e3")
        for r in rows:
            r = [x.strip() for x in r]
            if len(r) == 6: r.insert(5, "-")                       # a result from before std-2: no self-collision column
            if len(r) < 7: continue
            pn = r[2].split("/"); good = len(pn) == 2 and pn[0] == pn[1].split()[0] and r[3] == "0" and r[5] in ("0", "-")
            tv.insert("", "end", values=r[:7], tags=("ok" if good else "bad",))
        tv.pack(fill="both", expand=True)
        tot = [l for l in p.read_text().splitlines() if l.startswith("**Total")]
        ttk.Label(w, text=(tot[0].strip("*") if tot else "") + f"    file: {p}", padding=6).pack(anchor="w")

    def launch(self, args, mode, msg, script=DRIVER):
        if self.proc and self.proc.poll() is None:
            if not messagebox.askyesno("busy", "A session is running. Stop it and start this one?"): return
            self.stop(wait=True)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore")
        env["PYTHONPATH"] = f"{ROOT / 'sim'}:{env.get('PYTHONPATH', '')}"
        self.mode = mode; self.write(f"\n=== {msg}\n", "me")
        self.proc = subprocess.Popen([sys.executable, str(script)] + args, cwd=str(ROOT), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        self.go.config(state="disabled"); self.test_b.config(state="disabled"); self.stop_b.config(state="normal")
        self.bench_b.config(state="disabled"); self.dash_b.config(state="disabled")
        for b in self.live: b.config(state="normal" if mode == "drive" else "disabled")
        self.apply_b.config(state="normal" if mode == "drive" else "disabled")
        self.status.config(text=msg)

    def send(self, cmd):
        """Live command to the running session (payload / push left / push right), read by drive_world.py on stdin."""
        p = self.proc
        if p and p.poll() is None and p.stdin:
            try: p.stdin.write(cmd + "\n"); p.stdin.flush()
            except (BrokenPipeError, OSError): pass

    def _reader(self, proc):
        for line in proc.stdout: self.q.put(line)
        self.q.put(None)

    def stop(self, wait=False):
        p = self.proc
        if p and p.poll() is None:
            try: os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError: pass
            if wait:
                try: p.wait(5)
                except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL)

    def pump(self):
        try:
            while True:
                line = self.q.get_nowait()
                if line is None:
                    rc = self.proc.poll() if self.proc else None
                    self.write(f"=== ended{'' if rc in (0, None, -15) else f' (exit {rc})'}\n", "me")
                    self.go.config(state="normal"); self.test_b.config(state="normal"); self.stop_b.config(state="disabled")
                    self.bench_b.config(state="normal"); self.dash_b.config(state="normal")
                    if self.mode == "bench" and self.last_md: self.show_result(self.last_md)
                    for b in self.live: b.config(state="disabled")
                    self.apply_b.config(state="disabled")
                    self.kg_txt.config(text="payload: -")
                    self.status.config(text="ready"); continue
                self.handle(line)
        except queue.Empty: pass
        self.root.after(100, self.pump)

    def handle(self, line):
        st = line.strip()
        if st.startswith("[run] "):
            self.write(line, "lap" if " PASS" in st else "fall"); return
        if st.startswith("[bench] done"):
            self.last_md = st.rsplit("-> ", 1)[-1]; self.write(line, "me"); self.status.config(text=st[8:]); return
        m = re.match(r"\[(lap|split|fall|payload|push|s2r)\] (.*)", st)
        if not m:
            self.write(line); return
        kind, kv = m.group(1), dict(x.split("=", 1) for x in m.group(2).split() if "=" in x)
        self.write(line, "fall" if kind == "fall" else "me" if kind in ("payload", "push", "s2r") else "lap")
        if kind == "lap":
            row = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "track": int(kv["track"]), "time": float(kv["time"]),
                   "vmax": float(kv["vmax"]), "kg": float(kv.get("kg", 0)), "policy": self.policy_label, "mode": self.mode, "s2r": f"{self.s2r.get()}/{self.seed_int()}"}
            self.add_lap(row); self.save_laps(); self.status.config(text=f"lap: track {row['track']} {TRACKS[row['track']][0]} in {row['time']:.2f} s")
        elif kind == "payload":
            on = m.group(2).startswith("on"); self.kg_txt.config(text="payload: 10 kg on" if on else "payload: none")
            self.status.config(text="payload loaded (10 kg)" if on else "payload unloaded")
        elif kind == "s2r":
            self.status.config(text="sim2real: " + m.group(2)[:110])
        elif kind == "push":
            self.status.config(text=f"push {m.group(2).split()[0]}: 250 N for 0.1 s")
        elif kind == "split":
            self.status.config(text=f"split {kv.get('at')} m: {float(kv['time']):.2f} s")
        else:
            self.status.config(text=f"fell on {kv.get('name')} at x {kv.get('x')} m - press B / Home to restart")

    # ------------------------------------------------------------------ laps
    def load_laps(self):
        self.rows = []
        if LAPS.exists():
            try:
                for r in csv.DictReader(open(LAPS)):
                    r["track"], r["time"], r["vmax"] = int(r["track"]), float(r["time"]), float(r["vmax"])
                    r["kg"] = float(r.get("kg") or 0); self.rows.append(r)
            except Exception: self.rows = []
        self.redraw_laps()

    def save_laps(self):
        cols = ["when", "track", "time", "vmax", "kg", "policy", "mode", "s2r"]
        try:
            with open(LAPS, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(self.rows)
        except OSError as e: self.write(f"could not save laps: {e}\n", "fall")

    def add_lap(self, row):
        self.rows.append(row); self.redraw_laps()

    def redraw_laps(self):
        self.laps.delete(*self.laps.get_children()); best = {}
        for r in self.rows:
            k = r["track"]
            if k not in best or r["time"] < best[k]["time"]: best[k] = r
        for r in reversed(self.rows[-300:]):
            k = r["track"]
            self.laps.insert("", "end", values=(r["when"][5:16].replace("-", "/"), f"{k} {TRACKS[k][0] if k < len(TRACKS) else ''}",
                                                f"{r['time']:.2f} s", f"{r['vmax']:.2f}", f"{r['kg']:g}", r["policy"], f"{r['mode']} {r.get('s2r', '')}".strip()),
                             tags=("best",) if best.get(k) is r else ())
        for k in range(len(TRACKS)):
            b = best.get(k); self.tracks.set(str(k), "best", "" if b is None else f"{b['time']:.2f} s")

    def write(self, s, tag=None):
        self.log.insert("end", s, tag); self.log.see("end")
        if int(self.log.index("end").split(".")[0]) > 4000: self.log.delete("1.0", "1000.0")

    def quit(self):
        self.stop(wait=True); self.remember(); self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk(); App(root); root.mainloop()
