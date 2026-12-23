#!/usr/bin/env python
"""Write the two obstacle courses used in the README videos into the robot's xmls folder (inside SIM_REPO).

  make_courses.py            -> scene_mixed_track.xml  (2 m flat, five 8 cm stairs, landing, 12 deg ramp, landing,
                                                         four 10 cm stairs, long top landing)
                             -> scene_runup_track.xml  (the same course after a 40 m flat run-up, 6 m wide)
Render with:  tools/render_course.py policy/final.pt <xmls>/scene_runup_track.xml 8.0 24 out.mp4 --slow-at 33 --slow-vx 2
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_aux.paths import SIM_REPO  # noqa: E402

sys.path.insert(0, str(SIM_REPO / "scripts"))
import _scene_builder as sb  # noqa: E402  (the organisers' scene builder: lighting, floor, robot include)


def course(name: str, start_x: float, half_width: float, top_len: float) -> Path:
    g = []

    def box(tag, x0, x1, top):
        g.append(f'    <geom name="{tag}" type="box" material="stair" contype="1" conaffinity="1" '
                 f'size="{(x1 - x0) / 2:.4f} {half_width:.4f} {top / 2:.4f}" pos="{(x0 + x1) / 2:.4f} 0 {top / 2:.4f}"/>')

    x, z = start_x, 0.0
    for k in range(5):                                   # 8 cm stairs, 20 cm treads
        z += 0.08
        box(f"a{k}", x, x + 0.20, z)
        x += 0.20
    box("landA", x, x + 1.5, z)
    x += 1.5
    th, L, h = math.radians(12.0), 1.5, 0.15            # 12 deg ramp up
    rise = L * math.tan(th)
    box("rampbase", x, x + L, z)
    cx, cz = x + L / 2, z + rise / 2
    qw, qy = math.cos(-th / 2), math.sin(-th / 2)
    g.append(f'    <geom name="ramp" type="box" material="stair" contype="1" conaffinity="1" '
             f'size="{L / 2 / math.cos(th):.4f} {half_width:.4f} {h:.4f}" '
             f'pos="{cx + h * math.sin(th):.4f} 0 {cz - h * math.cos(th):.4f}" quat="{qw:.6f} 0 {qy:.6f} 0"/>')
    x += L
    z += rise
    box("landB", x, x + 1.5, z)
    x += 1.5
    for k in range(4):                                   # 10 cm stairs, 25 cm treads
        z += 0.10
        box(f"b{k}", x, x + 0.25, z)
        x += 0.25
    box("landC", x, x + top_len, z)
    xml = (sb._scene_header(name) + "  <worldbody>\n" + sb._SCENE_LIGHT + sb._FLOOR_GEOM + "\n".join(g)
           + "\n  </worldbody>\n</mujoco>\n")
    out = sb.ROBOT_XML_DIR / f"scene_{name}.xml"
    out.write_text(xml)
    return out


if __name__ == "__main__":
    print(course("mixed_track", 2.0, 2.0, 10.0))
    print(course("runup_track", 40.0, 3.0, 30.0))
