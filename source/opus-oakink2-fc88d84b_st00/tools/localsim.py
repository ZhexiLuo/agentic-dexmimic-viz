"""Local MuJoCo rehearsal of a plan (no DR): pose servo emulated with xfrc_applied spring-dampers.

Returns per-frame object surface/orientation errors and hand keypoint/fingertip errors, approximating the bench.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

from retarget import FINGER_JOINTS, HandModel, human_keypoints, TIP_ROWS


class LocalSim:
    def __init__(self, task, servo_scale=1.0, friction=1.0, finger_gain=1.0, mass=1.0):
        self.task = task
        self.m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        self.m.geom_friction[:, 0] *= friction
        self.m.actuator_gainprm[:, 0] *= finger_gain
        self.m.actuator_biasprm[:, 1] *= finger_gain
        for o in task.demo.part_order:
            b = self.m.body("object_" + o).id
            self.m.body_mass[b] *= mass
        self.d = mujoco.MjData(self.m)
        self.servos = {s: task.robot.semantics["pose_servos"][f"{s}_wrist_joint"] for s in task.hand_sides}
        self.servo_scale = servo_scale
        m = self.m
        self.car = {s: m.body(f"{s}_wrist_carriage").id for s in task.hand_sides}
        self.wadr = {s: m.jnt_qposadr[m.joint(f"{s}_wrist_joint").id] for s in task.hand_sides}
        self.vadr = {s: m.jnt_dofadr[m.joint(f"{s}_wrist_joint").id] for s in task.hand_sides}
        self.act = {}
        for s in task.hand_sides:
            self.act[s] = [m.actuator(f"{s}_{j}_ctrl").id for j in FINGER_JOINTS]
        self.fq = {s: [m.jnt_qposadr[m.joint(f"{s}_{j}").id] for j in FINGER_JOINTS] for s in task.hand_sides}
        self.objs = list(task.demo.part_order)
        self.obj_q = {o: m.jnt_qposadr[m.joint(f"object_{o}_free").id] for o in self.objs}
        self.verts = {}
        for o in self.objs:
            b = m.body("object_" + o).id
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g]]
            V = np.concatenate([R.from_quat(m.geom_quat[g], scalar_first=True).apply(
                m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:m.mesh_vertadr[m.geom_dataid[g]] + m.mesh_vertnum[m.geom_dataid[g]]]) + m.geom_pos[g] for g in gs])
            self.verts[o] = V[np.random.default_rng(0).choice(len(V), min(len(V), 200), replace=False)]

    def reset(self, init):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        for o, st in self.task.initial_object_state["object_roots"].items():
            d.qpos[self.obj_q[o]:self.obj_q[o] + 7] = st
        self.apply_targets(init, set_state=True)
        mujoco.mj_forward(m, d)

    def apply_targets(self, tg, set_state=False):
        self.target = tg
        for s in self.task.hand_sides:
            pose = np.asarray(tg[f"{s}_wrist_joint"])
            if set_state:
                self.d.qpos[self.wadr[s]:self.wadr[s] + 7] = pose
            for a, j, qa in zip(self.act[s], FINGER_JOINTS, self.fq[s]):
                self.d.ctrl[a] = tg[f"{s}_{j}"]
                if set_state:
                    self.d.qpos[qa] = tg[f"{s}_{j}"]

    def servo(self):
        d = self.d
        d.xfrc_applied[:] = 0
        for s in self.task.hand_sides:
            g = self.servos[s]
            k = self.servo_scale
            pose = np.asarray(self.target[f"{s}_wrist_joint"])
            b = self.car[s]
            p = d.xpos[b]
            v = d.qvel[self.vadr[s]:self.vadr[s] + 3]
            w_local = d.qvel[self.vadr[s] + 3:self.vadr[s] + 6]
            Rm = d.xmat[b].reshape(3, 3)
            w = Rm @ w_local
            f = k * g["kp_translation"] * (pose[:3] - p) - k * g["kd_translation"] * v
            qcur = R.from_matrix(Rm)
            err = (R.from_quat(pose[3:], scalar_first=True) * qcur.inv()).as_rotvec()
            tq = k * g["kp_rotation"] * err - k * g["kd_rotation"] * w
            d.xfrc_applied[b, :3] = f
            d.xfrc_applied[b, 3:] = tq

    def robot_q(self):
        q = []
        for s in ("left", "right"):
            q += list(self.d.qpos[self.wadr[s]:self.wadr[s] + 7]) + list(self.d.qpos[self.fq[s]])
        return np.array(q)

    def run(self, ctl, T, substeps=10, rng=None):
        """ctl.targets(t, robot_q_dict) -> targets dict. Records at every control tick (30 Hz)."""
        rec = {"obj": [], "q": []}
        dt = self.m.opt.timestep
        for k in range(T):
            t = k * substeps * dt
            rec["obj"].append({o: self.d.qpos[self.obj_q[o]:self.obj_q[o] + 7].copy() for o in self.objs})
            rec["q"].append({s: (self.d.qpos[self.wadr[s]:self.wadr[s] + 7].copy(), self.d.qpos[self.fq[s]].copy())
                             for s in self.task.hand_sides})
            if k == T - 1:
                break
            tg = ctl.targets(t + substeps * dt, rec["q"][-1])
            self.apply_targets(tg)
            for _ in range(substeps):
                self.servo()
                if rng is not None:
                    for o in self.objs:
                        b = self.m.body("object_" + o).id
                        self.d.xfrc_applied[b, :3] += rng.normal(0, 0.1, 3) * self.m.body_subtreemass[b]
                mujoco.mj_step(self.m, self.d)
        return rec

    def score(self, rec):
        demo = self.task.demo
        T = len(rec["obj"])
        out = {}
        for o in self.objs:
            pos, q = demo.part_pose(o)
            se, oe = [], []
            for t in range(T):
                a = rec["obj"][t][o]
                Ra, Rr = R.from_quat(a[3:], scalar_first=True), R.from_quat(q[t], scalar_first=True)
                se.append(np.linalg.norm(Ra.apply(self.verts[o]) + a[:3] - Rr.apply(self.verts[o]) - pos[t], axis=1).mean())
                oe.append(np.degrees((Ra * Rr.inv()).magnitude()))
            out[o] = (np.array(se), np.array(oe))
        hands = {}
        for s in self.task.hand_sides:
            hm = HandModel(self.m, s)
            tg = human_keypoints(demo.hands[s].joints_m)
            kp = []
            for t in range(T):
                qw, qf = rec["q"][t][s]
                x = np.concatenate([qw[:3], R.from_quat(qw[3:], scalar_first=True).as_rotvec(), qf])
                kp.append(hm.fk(x))
            dist = np.linalg.norm(np.array(kp) - tg[:T], axis=-1)
            hands[s] = (dist.mean(1), dist[:, TIP_ROWS].mean(1))
        return out, hands


def summarize(out, hands, every=60):
    ok = np.ones(len(next(iter(out.values()))[0]), bool)
    for o, (se, oe) in out.items():
        ok &= (se <= 0.05) & (oe <= 30)
        print(f"  {o}: surf max {se.max():.3f} ori max {oe.max():.1f}")
    for s, (kp, tip) in hands.items():
        ok &= (kp <= 0.04) & (tip <= 0.03)
        print(f"  {s}: kp max {kp.max():.3f} tip max {tip.max():.3f}")
    print("  pass frames", ok.sum(), "/", len(ok), "first fail", np.flatnonzero(~ok)[:1])
    return ok.all()
