import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sys, time, numpy as np, h2r_io
from localsim import LocalSim, summarize
from controller import Plan, Controller
from retarget import FINGER_JOINTS
import os
TASK = os.environ["H2R_TASK"]  # task directory

def fake_hello():
    names, units = [], []
    for s in ("left", "right"):
        names.append(f"{s}_wrist_joint"); units.append("pose_wxyz")
        for j in FINGER_JOINTS:
            names.append(f"{s}_{j}"); units.append("rad")
    return {"joint_names": names, "joint_units": units, "ctrl_range": [None] * len(names), "ctrl_limited": [False] * len(names)}

def run(plan_path, ki=2.0, lead=0.0, T=None, verbose=0, seed=None, servo_scale=1.0, fb=0.0, friction=1.0, finger_gain=1.0, mass=1.0, quiet=False):
    task = h2r_io.load_task(TASK)
    sim = LocalSim(task, servo_scale, friction, finger_gain, mass)
    plan = Plan(plan_path)
    ctl = Controller(fake_hello(), plan, ki=ki, lead_s=lead, fb_gain=fb)
    T = T or len(plan.time)
    sim.reset(ctl.targets(0.0))
    class C:
        def targets(self, t, q):
            ob = sim.d.qpos[sim.obj_q[plan.obj]:sim.obj_q[plan.obj] + 7].copy() if plan.obj else None
            return ctl.targets(t, sim.robot_q(), 0, ob)
    t0 = time.time()
    rec = sim.run(C(), T, rng=None if seed is None else np.random.default_rng(seed))
    out, hands = sim.score(rec)
    if quiet:
        return out, hands, rec
    print(plan_path, f"ki={ki} lead={lead} fb={fb} T={T} {time.time()-t0:.1f}s")
    ok = summarize(out, hands)
    if verbose:
        for t in range(0, T, verbose):
            print(t, " ".join(f"{o[-5:]} {se[t]:.3f}/{oe[t]:4.1f}" for o, (se, oe) in out.items()),
                  " ".join(f"{s[0]} {kp[t]:.3f}/{tip[t]:.3f}" for s, (kp, tip) in hands.items()))
    return out, hands, rec

if __name__ == "__main__":
    a = sys.argv
    run(a[1], float(a[2]) if len(a) > 2 else 2.0, float(a[3]) if len(a) > 3 else 0.0,
        int(a[4]) if len(a) > 4 and a[4] != '0' else None, verbose=int(a[5]) if len(a) > 5 else 30,
        fb=float(a[6]) if len(a) > 6 else 0.0)
