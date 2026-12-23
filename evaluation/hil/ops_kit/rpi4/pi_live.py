#!/usr/bin/env python3
"""Live MuJoCo viewer in the browser: the simulation runs here (the Pi), the picture shows on the Mac.

  python pi_live.py --dark ~/xterra/dark                 # listens on 127.0.0.1:8080
  # on the Mac:  ssh -L 8080:localhost:8080 xterra-pi    then open http://localhost:8080

The page has: the live picture (MJPEG), a scenario dropdown (every case of ops_kit/bench/cases.py), a custom
command form (vx, vy, wz, scene, ramp angle, friction, payload, push), Stop, the run log, and a latency test.
Each run is the organisers' own sim2sim (via bench/run_case.py), paced to real time when the machine is fast
enough. On a Pi 4 expect roughly 0.2-0.5x real time for physics plus software rendering: the clock on the
page shows simulated seconds, so slow motion is visible, not hidden.

DRIVE mode (like the real robot): plug a USB joystick / gamepad into the Pi, press Drive. The joystick is read
here (/dev/input/js*), mapped to (vx, vy, wz) within the policy's deploy.yaml command ranges, and sent to the
running simulation 50 times a second; the policy, the physics and the rendering all run on the Pi, only video goes
to the Mac. Unplugging the stick (or this server stopping) drops the command to 0 0 0 within 0.5 s. A gamepad
plugged into the Mac also works ("use this Mac's gamepad" on the page, browser Gamepad API) when no USB stick is
on the Pi. Default mapping (most gamepads): left stick up/down = vx, left stick left/right = vy, right stick
left/right = wz; check the live axis readout on the page and change it with --vx-axis/--vy-axis/--wz-axis
(and --*-sign). RC transmitters in USB-joystick mode: --vx-throttle (throttle stick bottom = stop, top = full).

Also works unchanged on the Mac or a vast.ai box (anything with MuJoCo + torch).
Use --public to listen on all interfaces instead of tunnelling (only on a trusted LAN: there is no login).
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import math
import os
import shlex
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "bench"
sys.path.insert(0, str(BENCH))
import cases as CASES  # noqa: E402

STATE = {"proc": None, "label": "", "started": 0.0, "log": None, "cmd": ""}
LOCK = threading.Lock()
DRIVE = {"active": False, "port": 9870, "lim": {"vx": (-0.5, 8.0), "vy": (-0.5, 0.5), "wz": (-1.0, 1.0)}}
JOY = {"dev": None, "name": "", "axes": {}, "buttons": {}}
WEB = {"axes": {}, "t": 0.0}                       # gamepad on the Mac, via the browser
CMD = {"v": [0.0, 0.0, 0.0], "src": "none"}


def limits_from_deploy(policy: str) -> dict:
    lim = dict(DRIVE["lim"])
    try:
        import yaml
        d = yaml.safe_load(Path(policy).with_name("deploy.yaml").read_text()).get("twist_command") or {}
        for k, key in (("vx", "lin_vel_x"), ("vy", "lin_vel_y"), ("wz", "ang_vel_z")):
            if key in d:
                lim[k] = (float(d[key][0]), float(d[key][1]))
    except Exception as e:  # noqa: BLE001
        print(f"[live] deploy.yaml limits not read ({e}); using {lim}")
    return lim


def map_axes(a, axes: dict) -> list[float]:
    """Stick positions (-1..1, Linux convention: up and left are negative) -> (vx, vy, wz) in m/s, rad/s.
    Modes (`--rc-map`):
      split_smooth (default): inside deadzone -> 0; outside rises smoothly 0..1 and scales +hi / -lo separately.
      org_0to1: imp.txt RC rule (0..1 throttle -> 0..vx_max linearly, zero smoothing assistance).
      org_linear: raw affine [-1, 1] -> [lo, hi] (exposes asymmetric deploy.yaml midpoint drift at stick centre).
    """
    dz = min(0.95, max(0.0, float(a.deadzone)))
    rc_map = getattr(a, "rc_map", "split_smooth")
    lim = DRIVE["lim"]

    def raw_signed(i, sign, default=0.0):
        return max(-1.0, min(1.0, sign * float(axes.get(i, default))))

    if rc_map == "org_linear":
        def lin(v, lo_hi):
            lo, hi = float(lo_hi[0]), float(lo_hi[1])
            v0 = 0.0 if abs(v) <= dz else v
            return min(hi, max(lo, lo + 0.5 * (v0 + 1.0) * (hi - lo)))
        vx = lin(raw_signed(a.vx_axis, a.vx_sign), lim["vx"])
        vy = lin(raw_signed(a.vy_axis, a.vy_sign), lim["vy"])
        wz = lin(raw_signed(a.wz_axis, a.wz_sign), lim["wz"])
        return [round(vx, 3), round(vy, 3), round(wz, 3)]

    def ax(i, sign):
        v = raw_signed(i, sign)
        return 0.0 if abs(v) <= dz else math.copysign((abs(v) - dz) / (1.0 - dz), v)

    def scale(u, lo_hi):
        lo, hi = float(lo_hi[0]), float(lo_hi[1])
        val = u * max(0.0, hi) if u >= 0.0 else (-u) * min(0.0, lo)
        return min(hi, max(lo, val))

    if rc_map == "org_0to1":
        if getattr(a, "vx_throttle", False):
            u_vx = 0.5 * (raw_signed(a.vx_axis, a.vx_sign, -1.0) + 1.0)
        else:
            u_vx = max(0.0, raw_signed(a.vx_axis, a.vx_sign, 0.0))
        vx = min(float(lim["vx"][1]), max(0.0, u_vx * max(0.0, float(lim["vx"][1]))))
        vy = scale(raw_signed(a.vy_axis, a.vy_sign), lim["vy"])
        wz = scale(raw_signed(a.wz_axis, a.wz_sign), lim["wz"])
        return [round(vx, 3), round(vy, 3), round(wz, 3)]

    if a.vx_throttle:
        raw = raw_signed(a.vx_axis, a.vx_sign, -1.0)
        t = 0.5 * (raw + 1.0)
        x = 0.0 if t <= dz else (t - dz) / (1.0 - dz)
    else:
        x = ax(a.vx_axis, a.vx_sign)
    vx = scale(x, lim["vx"])
    vy = scale(ax(a.vy_axis, a.vy_sign), lim["vy"])
    wz = scale(ax(a.wz_axis, a.wz_sign), lim["wz"])
    return [round(vx, 3), round(vy, 3), round(wz, 3)]


def joystick_thread(a):
    """Read the first /dev/input/js* (Linux joystick API: 8-byte events), reconnecting on unplug."""
    while True:
        devs = [a.js] if a.js else sorted(glob.glob("/dev/input/js*"))
        if not devs or not os.path.exists(devs[0]):
            JOY.update(dev=None, axes={}, buttons={})
            time.sleep(1.0)
            continue
        dev = devs[0]
        try:
            name_f = Path("/sys/class/input") / Path(dev).name / "device" / "name"
            JOY["name"] = name_f.read_text().strip() if name_f.exists() else dev
            with open(dev, "rb") as f:
                JOY.update(dev=dev, axes={}, buttons={})
                print(f"[live] joystick: {JOY['name']} ({dev})")
                while True:
                    ev = f.read(8)
                    if len(ev) < 8:
                        break
                    _t, val, typ, num = struct.unpack("IhBB", ev)
                    typ &= 0x7F                     # strip JS_EVENT_INIT
                    if typ == 0x02:
                        JOY["axes"][num] = val / 32767.0
                    elif typ == 0x01:
                        JOY["buttons"][num] = val
        except OSError as e:
            print(f"[live] joystick {dev}: {e} (permission? run setup_rpi4.sh, then log out and in)")
        JOY.update(dev=None, axes={}, buttons={})
        time.sleep(1.0)


def current_cmd(a):
    if JOY["dev"] is not None:
        return map_axes(a, JOY["axes"]), "usb:" + (JOY["name"] or JOY["dev"])
    if time.time() - WEB["t"] < 0.5:
        return map_axes(a, WEB["axes"]), "mac-gamepad"
    return [0.0, 0.0, 0.0], "none"


def sender_thread(a):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    while True:
        v, src = current_cmd(a)
        CMD.update(v=v, src=src)
        p = STATE["proc"]
        if DRIVE["active"] and p is not None and p.poll() is None:
            sock.sendto(f"{v[0]} {v[1]} {v[2]}".encode(), ("127.0.0.1", DRIVE["port"]))
        time.sleep(0.02)


def policies(a) -> list[str]:
    found = []
    for p in [a.policy] if a.policy else []:
        found.append(str(Path(p).expanduser()))
    found += sorted(glob.glob(str(Path(a.dark) / "submission" / "final.pt")))
    found += sorted(glob.glob(str(Path(a.policies).expanduser() / "*" / "*.pt")))
    seen, out = set(), []
    for f in found:
        if f not in seen and Path(f).exists():
            seen.add(f)
            out.append(f)
    return out


def stop():
    with LOCK:
        p = STATE["proc"]
        if p and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except Exception:
                p.terminate()
            try:
                p.wait(timeout=5)
            except Exception:
                os.killpg(p.pid, signal.SIGKILL)
        STATE["proc"] = None


def start(a, policy: str, case: dict, label: str, live: bool = False):
    stop()
    DRIVE["active"] = live
    frame = a.frame
    try:
        os.remove(frame)
    except FileNotFoundError:
        pass
    vx, vy, wz = case["cmd"]
    cmd = [sys.executable, str(BENCH / "run_case.py"), "--dark", a.dark, "--scene", case.get("scene", "flat"),
           "--stream", frame, "--stream-fps", str(a.fps)]
    if case.get("scene") == "ramp":
        cmd += ["--ramp-deg", str(case.get("ramp_deg", 0.0))]
    if case.get("friction") not in (None, ""):
        cmd += ["--friction", str(case["friction"])]
    if case.get("payload"):
        cmd += ["--payload", ",".join(str(v) for v in case["payload"])]
    if live:
        cmd += ["--live-cmd-port", str(DRIVE["port"])]
    cmd += ["--", "--policy", policy, "--cmd-vel", str(vx), str(vy), str(wz),
            "--duration", str(case.get("duration", 30.0)), "--spawn-yaw", str(case.get("spawn_yaw", 0.0))]
    if case.get("push"):
        f, dx, dy, t0, dur = case["push"]
        cmd += ["--push-force-n", str(f), "--push-dir", str(dx), str(dy), "0", "--push-start-s", str(t0),
                "--push-dur-s", str(dur)]
    log = open(a.logfile, "w")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    with LOCK:
        STATE.update(proc=p, label=label, started=time.time(), log=a.logfile, cmd=shlex.join(cmd))


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>xTerra live sim</title>
<style>body{font-family:-apple-system,system-ui,sans-serif;margin:16px;background:#111;color:#ddd}
img{width:100%;max-width:960px;background:#000;border-radius:6px}select,input,button{font-size:14px;margin:2px}
fieldset{border:1px solid #444;border-radius:6px;margin:8px 0;max-width:940px}pre{background:#000;padding:8px;
max-width:940px;height:180px;overflow:auto;font-size:12px}.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
input[type=number]{width:70px}</style></head><body>
<h3>xTerra live sim <small id="st"></small></h3>
<img id="v" src="/stream">
<fieldset><legend>Policy</legend><select id="pol">%POLS%</select></fieldset>
<fieldset><legend>Scenario</legend><div class="row"><select id="case">%CASES%</select>
<button onclick="go('/start?case='+encodeURIComponent(val('case')))">Run</button>
<button onclick="go('/stop')">Stop</button><button onclick="lat()">Latency test</button></div></fieldset>
<fieldset><legend>Custom</legend><div class="row">
vx <input id="vx" type="number" step="0.5" value="3"> vy <input id="vy" type="number" step="0.1" value="0">
wz <input id="wz" type="number" step="0.1" value="0"> s <input id="dur" type="number" value="30">
scene <select id="scene"><option>flat</option><option>ramp</option><option>uneven:0.05</option>
<option>uneven:0.10</option><option>stairs:0.08</option></select>
ramp deg <input id="ramp" type="number" value="15"> yaw <input id="yaw" type="number" step="0.1" value="0">
mu <input id="mu" type="number" step="0.1" placeholder="default">
payload kg,x,y,z <input id="pay" placeholder="10,0.05,0.05,0.10" size="14">
push N@s <input id="push" placeholder="250@5" size="7">
<button onclick="custom()">Run custom</button></div></fieldset>
<fieldset><legend>Drive with a joystick (like the robot)</legend><div class="row">
scene <select id="dscene"><option value="flat">flat</option><option value="ramp:10">ramp 10&deg;</option>
<option value="ramp:15">ramp 15&deg;</option><option value="ramp:25">ramp 25&deg;</option>
<option value="uneven:0.05">uneven 5 cm</option><option value="uneven:0.10">uneven 10 cm</option></select>
<label><input id="dpay" type="checkbox"> 10 kg payload</label>
mu <input id="dmu" type="number" step="0.1" placeholder="default">
<button onclick="drive()">Drive</button><button onclick="go('/stop')">Stop</button>
<label><input id="webpad" type="checkbox"> use this Mac's gamepad</label></div>
<div id="joy" style="font-family:monospace;font-size:13px;margin-top:6px"></div></fieldset>
<pre id="log"></pre>
<script>
function val(i){return document.getElementById(i).value}
function go(u){fetch(u+(u.includes('?')?'&':'?')+'policy='+encodeURIComponent(val('pol')),{method:'POST'}).then(r=>r.text()).then(t=>{})}
function custom(){const q=new URLSearchParams({vx:val('vx'),vy:val('vy'),wz:val('wz'),dur:val('dur'),scene:val('scene'),
 ramp:val('ramp'),yaw:val('yaw'),mu:val('mu'),pay:val('pay'),push:val('push')});go('/start?'+q.toString())}
function drive(){const sc=val('dscene').split(':');const q=new URLSearchParams({scene:sc[0],ramp:sc[1]||'0',
 mu:val('dmu'),pay:document.getElementById('dpay').checked?'1':''});go('/drive?'+q.toString())}
setInterval(()=>{if(!document.getElementById('webpad').checked)return;const g=[...navigator.getGamepads()].find(x=>x);
 if(!g)return;fetch('/cmd?axes='+g.axes.map(x=>x.toFixed(3)).join(','),{method:'POST'})},40);
setInterval(()=>fetch('/joy').then(r=>r.json()).then(j=>{document.getElementById('joy').textContent=
 'stick: '+(j.dev?j.name:'no USB joystick on the Pi')+'  |  axes '+Object.entries(j.axes).map(([k,v])=>k+':'+v.toFixed(2)).join(' ')
 +'  |  cmd vx '+j.cmd[0].toFixed(2)+' vy '+j.cmd[1].toFixed(2)+' wz '+j.cmd[2].toFixed(2)+' ('+j.src+')'+(j.driving?'  DRIVING':'')}),200);
function lat(){document.getElementById('log').textContent='timing the policy...';
 fetch('/latency?policy='+encodeURIComponent(val('pol'))).then(r=>r.text()).then(t=>document.getElementById('log').textContent=t)}
setInterval(()=>fetch('/status').then(r=>r.json()).then(s=>{document.getElementById('st').textContent=
 s.running?('running: '+s.label+' ('+s.wall.toFixed(0)+' s wall)'):('idle '+(s.label?'(last: '+s.label+', exit '+s.rc+')':''));
 if(!document.getElementById('log').textContent.startsWith('[latency')&&!document.getElementById('log').textContent.startsWith('timing'))
 {const l=document.getElementById('log');l.textContent=s.tail;l.scrollTop=1e9}}),1000);
</script></body></html>"""


def make_handler(a):
    cases = {c["name"]: c for c in CASES.build()}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype="text/plain; charset=utf-8"):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                pols = "".join(f"<option>{html.escape(p)}</option>" for p in policies(a))
                cs = "".join(f"<option>{html.escape(n)}</option>" for n in cases)
                return self._send(200, PAGE.replace("%POLS%", pols).replace("%CASES%", cs), "text/html; charset=utf-8")
            if u.path == "/stream":
                return self.stream()
            if u.path == "/status":
                p = STATE["proc"]
                tail = ""
                if STATE["log"] and Path(STATE["log"]).exists():
                    tail = "".join(Path(STATE["log"]).read_text(errors="replace").splitlines(True)[-25:])
                return self._send(200, json.dumps({"running": bool(p and p.poll() is None), "label": STATE["label"],
                                                   "rc": None if not p else p.poll(), "tail": tail,
                                                   "wall": time.time() - STATE["started"]}), "application/json")
            if u.path == "/joy":
                return self._send(200, json.dumps({"dev": JOY["dev"], "name": JOY["name"],
                                                   "axes": {str(k): v for k, v in sorted(JOY["axes"].items())},
                                                   "buttons": JOY["buttons"], "cmd": CMD["v"], "src": CMD["src"],
                                                   "driving": DRIVE["active"] and bool(STATE["proc"] and STATE["proc"].poll() is None),
                                                   "limits": DRIVE["lim"]}), "application/json")
            if u.path == "/latency":
                pol = q.get("policy") or (policies(a) or [""])[0]
                r = subprocess.run([sys.executable, str(HERE / "latency_check.py"), pol], capture_output=True, text=True)
                return self._send(200, r.stdout + r.stderr)
            return self._send(404, "not found")

        def do_POST(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            pol = q.get("policy") or (policies(a) or [""])[0]
            if u.path == "/cmd":
                try:
                    WEB["axes"] = {i: float(v) for i, v in enumerate(q.get("axes", "").split(",")) if v != ""}
                    WEB["t"] = time.time()
                except ValueError:
                    pass
                return self._send(200, "ok")
            if u.path == "/drive":
                DRIVE["lim"] = limits_from_deploy(pol)
                c = {"cmd": [0.0, 0.0, 0.0], "duration": a.drive_seconds, "scene": q.get("scene", "flat"),
                     "ramp_deg": float(q.get("ramp") or 0.0), "spawn_yaw": 0.0, "friction": q.get("mu") or None}
                if q.get("pay"):
                    c["payload"] = [10.0, 0.05, 0.05, 0.10]
                start(a, pol, c, f"DRIVE {c['scene']}" + (f" {c['ramp_deg']:g} deg" if c["scene"] == "ramp" else ""),
                      live=True)
                return self._send(200, "driving")
            if u.path == "/stop":
                DRIVE["active"] = False
                stop()
                return self._send(200, "stopped")
            if u.path == "/start":
                if "case" in q:
                    c = dict(cases[q["case"]])
                    if c["cmd"][0] == CASES.FULL:
                        c["cmd"] = [8.0] + c["cmd"][1:]
                    start(a, pol, c, q["case"])
                    return self._send(200, "started")
                f = lambda k, d=0.0: float(q[k]) if q.get(k) not in (None, "") else d   # noqa: E731
                c = {"cmd": [f("vx"), f("vy"), f("wz")], "duration": f("dur", 30.0), "scene": q.get("scene", "flat"),
                     "ramp_deg": f("ramp", 15.0), "spawn_yaw": f("yaw"), "friction": q.get("mu") or None}
                if q.get("pay"):
                    c["payload"] = [float(v) for v in q["pay"].split(",")]
                if q.get("push"):
                    n, t0 = q["push"].split("@")
                    c["push"] = [float(n), 0.0, 1.0, float(t0), 0.1]
                start(a, pol, c, f"custom vx={c['cmd'][0]:g} vy={c['cmd'][1]:g} wz={c['cmd'][2]:g} {c['scene']}")
                return self._send(200, "started")
            return self._send(404, "not found")

        def stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            last = 0.0
            try:
                while True:
                    try:
                        m = os.path.getmtime(a.frame)
                    except FileNotFoundError:
                        m = 0.0
                    if m and m != last:
                        last = m
                        try:
                            jpg = Path(a.frame).read_bytes()
                        except FileNotFoundError:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1.0 / (2 * a.fps))
            except (BrokenPipeError, ConnectionResetError):
                return

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dark", default=os.environ.get("DARK_REPO", str(Path.home() / "xterra" / "dark")))
    ap.add_argument("--policy", default=None, help="extra policy to list first")
    ap.add_argument("--policies", default=str(Path.home() / "xterra" / "policies"), help="folder of <name>/final.pt")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--public", action="store_true", help="listen on 0.0.0.0 (trusted LAN only)")
    ap.add_argument("--fps", type=float, default=12.0, help="frames/s pushed to the browser (Pi 4: 8-12)")
    ap.add_argument("--frame", default=str(Path("/dev/shm" if Path("/dev/shm").is_dir() else "/tmp") / "xterra_frame.jpg"))
    ap.add_argument("--logfile", default="/tmp/xterra_live.log")
    ap.add_argument("--js", default=None, help="joystick device (default: first /dev/input/js*)")
    ap.add_argument("--vx-axis", type=int, default=1)
    ap.add_argument("--vx-sign", type=float, default=-1.0, help="-1: stick up (negative axis) = forward")
    ap.add_argument("--vy-axis", type=int, default=0)
    ap.add_argument("--vy-sign", type=float, default=-1.0, help="-1: stick left = +vy (left)")
    ap.add_argument("--wz-axis", type=int, default=3)
    ap.add_argument("--wz-sign", type=float, default=-1.0, help="-1: stick left = +wz (turn left)")
    ap.add_argument("--vx-throttle", action="store_true", help="vx axis is a non-centering RC throttle stick")
    ap.add_argument("--rc-map", choices=("split_smooth", "org_0to1", "org_linear"), default="split_smooth",
                    help="stick curve: split_smooth | org_0to1 (imp.txt 0..1->vx_max) | org_linear (raw [-1,1]->[lo,hi])")
    ap.add_argument("--deadzone", type=float, default=0.06)
    ap.add_argument("--drive-seconds", type=float, default=1800.0, help="length of a drive session (sim time)")
    a = ap.parse_args()
    a.dark = str(Path(a.dark).expanduser())
    host = "0.0.0.0" if a.public else "127.0.0.1"
    threading.Thread(target=joystick_thread, args=(a,), daemon=True).start()
    threading.Thread(target=sender_thread, args=(a,), daemon=True).start()
    srv = ThreadingHTTPServer((host, a.port), make_handler(a))
    srv.daemon_threads = True
    print(f"[live] http://{host}:{a.port}  (dark={a.dark}, {len(policies(a))} policies)")
    try:
        srv.serve_forever()
    finally:
        stop()


if __name__ == "__main__":
    main()
