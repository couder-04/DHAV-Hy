"""Print the wheel-ground contact the simulator really uses, for each way the robot is built.

Ledger M10, note 1 section 1b. Not a policy run: the robot stands with motors off for 0.5 s
so the wheels touch the floor, then every wheel contact is printed (contact size and the five
friction numbers: slide, slide, torsional, rolling, rolling).
usage: python check_contacts.py <path to dhav1w.xml>"""
import sys, mujoco

CASES = {
    # the organisers' sim2sim script: robot file as it is, plain floor without its own friction
    "sim2sim (robot file, plain floor)": dict(floor=None, prio=0, wheel=None),
    # environment suite v1: floor friction at priority 1, the same as the wheel
    "suite v1 (floor priority 1)": dict(floor=(1.0, 0.02, 0.0), prio=1, wheel=None),
    # environment suite v1.1 and v1.2: floor friction at priority 2, nominal ground
    "suite v1.2 nominal (floor priority 2)": dict(floor=(1.0, 0.02, 0.0), prio=2, wheel=None),
    # suite v1.2 rolling-resistance test, c_r 0.1: rolling = 0.1 x 0.086 m
    "suite v1.2 rolling test (floor priority 2)": dict(floor=(1.0, 0.02, 0.0086), prio=2, wheel=None),
    # mjlab training config FULL_COLLISION: wheel condim 3, sliding 0.6
    "training config (wheel condim 3, 0.6)": dict(floor=None, prio=0, wheel=(3, 0.6)),
}

def build(xml, floor, prio, wheel):
    spec = mujoco.MjSpec.from_file(xml)
    g = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    if floor is not None:
        g.friction, g.priority = list(floor), prio
    if wheel is not None:
        for w in spec.geoms:
            if w.name.endswith("_wheel_collision"):
                w.condim, w.friction = wheel[0], [wheel[1], 0.005, 0.0001]
    return spec.compile()

for name, case in CASES.items():
    m = build(sys.argv[1], **case); d = mujoco.MjData(m)
    for _ in range(int(0.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    print(f"\n{name}")
    for c in d.contact[:d.ncon]:
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(i)) or "?" for i in c.geom]
        if any(n.endswith("_wheel_collision") for n in names):
            print(f"  {names[0]:>18} / {names[1]:<18} dim {c.dim}  friction {[round(float(x), 4) for x in c.friction]}")
