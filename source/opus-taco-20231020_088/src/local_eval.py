"""Offline rollout of a plan in the local MuJoCo replica, with per-frame object and hand-keypoint errors."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R
from retarget import HandKinematics, human_keypoints, TIP_IDX
from plan import quat_xyzw, FPS


def object_points(m, name):
    bid = m.body(f"object_{name}").id
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == bid and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            gp = R.from_quat(quat_xyzw(m.geom_quat[g])).apply(v) + m.geom_pos[g]
            pts.append(gp)
    pts = np.vstack(pts)
    return pts[np.random.default_rng(0).choice(len(pts), min(400, len(pts)), replace=False)]


def rollout(sim, task, plan, control_steps=3, lead=0.0, record=True, hooks=None, end_frame=None):
    m, d = sim.m, sim.d
    demo = task.demo
    sides = task.hand_sides
    init = {s: plan.targets(s, 0.0) for s in ("left", "right") if s in plan.sides}
    sim.reset(init)
    dt = m.opt.timestep
    rec_stride = int(round(1 / FPS / dt))
    end_tick = int(round(plan.t[-1] / dt)) if end_frame is None else end_frame * rec_stride
    kins = {s: HandKinematics(m, s, task.robot.semantics["hands"][s]["fingers"]["joints"]) for s in sides}
    kp_bodies = {s: kins[s].bodies for s in sides}
    objs = {p: (m.body(f"object_{p}").id, object_points(m, p)) for p in demo.part_order}
    ref = {p: demo.part_pose(p) for p in demo.part_order}
    hk = {s: human_keypoints(demo, s) for s in sides}
    out = {"kp": {s: [] for s in sides}, "tip": {s: [] for s in sides}, "surf": {p: [] for p in objs},
           "ang": {p: [] for p in objs}}
    for tick in range(end_tick + 1):
        if tick % rec_stride == 0:
            f = tick // rec_stride
            for s in sides:
                e = np.linalg.norm(d.xpos[kp_bodies[s]] - hk[s][f], axis=-1)
                out["kp"][s].append(e.mean()); out["tip"][s].append(e[TIP_IDX].mean())
            for p, (bid, pts) in objs.items():
                rp, rq = ref[p][0][f], ref[p][1][f]
                ra = R.from_quat(quat_xyzw(rq)); aa = R.from_quat(quat_xyzw(d.xquat[bid]))
                out["surf"][p].append(np.linalg.norm(aa.apply(pts) + d.xpos[bid] - ra.apply(pts) - rp, axis=-1).mean())
                out["ang"][p].append(np.degrees((ra.inv() * aa).magnitude()))
        if tick == end_tick:
            break
        if tick % control_steps == 0:
            t = tick * dt
            for s in plan.sides:
                pose, fing = plan.targets(s, t, lead)
                if hooks:
                    pose, fing = hooks(s, t, pose, fing, sim)
                sim.set_targets(s, pose, fing)
        sim.step()
    return {k: {kk: np.array(vv) for kk, vv in v.items()} for k, v in out.items()}


def summary(out):
    s = []
    for k in ("kp", "tip"):
        for side, v in out[k].items():
            s.append(f"{k}[{side}] mean {v.mean()*100:.2f} max {v.max()*100:.2f}cm")
    for p in out["surf"]:
        s.append(f"{p}: surf max {out['surf'][p].max()*100:.2f}cm @{out['surf'][p].argmax()} ang max {out['ang'][p].max():.1f}")
    ok = all(v.max() < 0.04 for v in out["kp"].values()) and all(v.max() < 0.03 for v in out["tip"].values()) \
        and all(v.max() < 0.05 for v in out["surf"].values()) and all(v.max() < 30 for v in out["ang"].values())
    return ("PASS " if ok else "FAIL ") + " | ".join(s)
