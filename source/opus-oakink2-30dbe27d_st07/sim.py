"""Local MuJoCo replica of the evaluation (nominal physics, pose servo as qfrc_applied) for fast plan checks."""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

from controller import PlanTrajectory, CONTROL_TICKS
from retarget import HandKinematics, human_keypoints, TIP_IDX


class LocalSim:
    def __init__(self, task, surface_points=None):
        self.task = task
        self.m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        self.sem = task.robot.semantics
        self.demo = task.demo
        self.surface = surface_points
        self.kins = {s: HandKinematics(self.m, s, self.sem) for s in task.hand_sides}
        self.targets_h = {s: human_keypoints(self.demo, s) for s in task.hand_sides}

    def rollout(self, plan, ff_gain=1.0, lead_s=0.0, perturb=None, record=False, stop_on_fail=False):
        m = self.m
        d = mujoco.MjData(m)
        traj = PlanTrajectory(plan, self.demo.time_s, plan["servos"], ff_gain=ff_gain)
        servos = plan["servos"]
        init = traj.initial()
        # objects
        for name, pose in self.task.initial_object_state["object_roots"].items():
            j = m.joint(f"object_{name}_free")
            d.qpos[m.jnt_qposadr[j.id]:m.jnt_qposadr[j.id] + 7] = pose
        joint_adr = {}
        for n, v in init.items():
            j = m.joint(n)
            a = m.jnt_qposadr[j.id]
            if isinstance(v, list):
                d.qpos[a:a + 7] = v
            else:
                d.qpos[a] = v
            joint_adr[n] = (a, m.jnt_dofadr[j.id])
        act = {m.actuator(i).name[:-5]: i for i in range(m.nu)}
        mujoco.mj_forward(m, d)
        dt = m.opt.timestep
        T = len(self.demo.time_s)
        end_tick = int(round(self.demo.time_s[-1] / dt))
        obj_pos = np.zeros((T, 2, 3)); obj_quat = np.zeros((T, 2, 4)); robot_q = []
        parts = self.demo.part_order
        padr = [m.jnt_qposadr[m.joint(f"object_{p}_free").id] for p in parts]
        tgt = init
        rel, err = np.empty(4), np.empty(3)
        frame = 0
        for tick in range(end_tick + 1):
            if tick % 10 == 0:
                for k, a in enumerate(padr):
                    obj_pos[frame, k] = d.qpos[a:a + 3]; obj_quat[frame, k] = d.qpos[a + 3:a + 7]
                if record:
                    robot_q.append(d.qpos.copy())
                frame += 1
            if tick == end_tick:
                break
            if tick % CONTROL_TICKS == 0:
                tgt = traj.targets((tick + CONTROL_TICKS) * dt + lead_s)
                for n, v in tgt.items():
                    if not isinstance(v, list):
                        d.ctrl[act[n]] = v
            for n, v in tgt.items():
                if isinstance(v, list):
                    s = servos[n]; q, vv = joint_adr[n]
                    v = np.asarray(v)
                    qq = d.qpos[q + 3:q + 7] / np.linalg.norm(d.qpos[q + 3:q + 7])
                    mujoco.mju_mulQuat(rel, qq * [1, -1, -1, -1], v[3:] / np.linalg.norm(v[3:]))
                    mujoco.mju_quat2Vel(err, -rel if rel[0] < 0 else rel, 1.0)
                    d.qfrc_applied[vv:vv + 3] = s["kp_translation"] * (v[:3] - d.qpos[q:q + 3]) - s["kd_translation"] * d.qvel[vv:vv + 3]
                    d.qfrc_applied[vv + 3:vv + 6] = s["kp_rotation"] * err - s["kd_rotation"] * d.qvel[vv + 3:vv + 6]
            mujoco.mj_step(m, d)
        return self.score(obj_pos, obj_quat, np.array(robot_q) if record else None)

    def score(self, obj_pos, obj_quat, robot_q=None):
        out = {}
        ref = [self.demo.part_pose(p) for p in self.demo.part_order]
        surf = np.zeros((len(obj_pos), 2)); ori = np.zeros((len(obj_pos), 2))
        for k, (rp, rq) in enumerate(ref):
            Ra = R.from_quat(obj_quat[:, k][:, [1, 2, 3, 0]]); Rr = R.from_quat(rq[:, [1, 2, 3, 0]])
            ori[:, k] = np.degrees((Ra * Rr.inv()).magnitude())
            if self.surface is not None:
                pts = self.surface[k]
                pa = np.einsum("tij,pj->tpi", Ra.as_matrix(), pts) + obj_pos[:, k][:, None]
                pr = np.einsum("tij,pj->tpi", Rr.as_matrix(), pts) + rp[:, None]
                surf[:, k] = np.linalg.norm(pa - pr, axis=-1).mean(1)
            else:
                surf[:, k] = np.linalg.norm(obj_pos[:, k] - rp, axis=-1)
        out["surf"] = surf; out["ori"] = ori; out["obj_pos"] = obj_pos; out["obj_quat"] = obj_quat
        if robot_q is not None:
            kp = {}; tip = {}
            for s, kin in self.kins.items():
                e1 = []; e2 = []
                for t, q in enumerate(robot_q):
                    kin.d.qpos[:] = q; mujoco.mj_kinematics(self.m, kin.d)
                    e = np.linalg.norm(kin.d.xpos[kin.kp_bodies] - self.targets_h[s][t], axis=1)
                    e1.append(e.mean()); e2.append(e[TIP_IDX].mean())
                kp[s] = np.array(e1); tip[s] = np.array(e2)
            out["kp"] = kp; out["tip"] = tip
        ok = (surf <= 0.05).all(1) & (ori <= 30).all(1)
        if robot_q is not None:
            for s in kp:
                ok &= (kp[s] <= 0.04) & (tip[s] <= 0.03)
        out["ok"] = ok
        return out


def report(res, every=10):
    print("pass all:", bool(res["ok"].all()), "first fail", np.where(~res["ok"])[0][:1],
          "max surf", res["surf"].max(0).round(3), "max ori", res["ori"].max(0).round(1),
          *(f"{s} kp {res['kp'][s].max():.3f} tip {res['tip'][s].max():.3f}" for s in res.get("kp", {})))
    if every:
        for t in range(0, len(res["surf"]), every):
            print("  ", t, res["surf"][t].round(3), res["ori"][t].round(1),
                  *(f"{res['kp'][s][t]:.3f}/{res['tip'][s][t]:.3f}" for s in res.get("kp", {})))


def contact_summary(m, d, bodies=("object_o02_0202_00001", "object_o02_0202_00002")):
    ids = {m.body(b).id: b[-1] for b in bodies}
    out = {}
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        for a, b in ((b1, b2), (b2, b1)):
            if a in ids:
                mujoco.mj_contactForce(m, d, i, f6)
                key = (ids[a], m.body(b).name)
                pen, fn = out.get(key, (0, 0))
                out[key] = (min(pen, c.dist), fn + f6[0])
    return {k: (round(v[0] * 1000, 1), round(v[1], 2)) for k, v in out.items()}
