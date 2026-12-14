"""Local MuJoCo replica of the evaluation physics used for planning (nominal, no DR).

The free wrist is driven like UniSim's floating-root servo: world-frame PD force on position and body-frame PD
torque on orientation (shortest arc), applied to the wrist carriage; finger targets go to the position actuators.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

from retarget_ik import FINGERS, KEYPOINT_BODIES, MANO_INDICES


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_axis_angle(q):
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    if s < 1e-12:
        return np.zeros(3)
    return q[1:] / s * 2 * np.arctan2(s, q[0])


class LocalSim:
    def __init__(self, scene_xml, semantics, side, obj_body):
        self.m = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.side = side
        self.servos = {}
        for s in ("left", "right"):
            sv = semantics["pose_servos"][f"{s}_wrist_joint"]
            j = m.joint(f"{s}_wrist_joint")
            self.servos[s] = dict(body=m.body(sv["body"]).id, qa=j.qposadr[0], va=j.dofadr[0],
                                  g=(sv["kp_translation"], sv["kd_translation"], sv["kp_rotation"], sv["kd_rotation"]))
        self.act_of = {m.joint(m.actuator_trnid[a, 0]).name: a for a in range(m.nu)}
        self.obj = m.body(obj_body).id
        oj = m.body_jntadr[self.obj]
        self.obj_qa, self.obj_va = m.jnt_qposadr[oj], m.jnt_dofadr[oj]
        self.kp_bodies = [m.body(f"{side}_hand_C_MC").id] + [m.body(f"{side}_{n}").id for f in FINGERS
                                                             for n in KEYPOINT_BODIES[f]]
        self.targets = {s: np.r_[0, 0, 1, 1, 0, 0, 0.] for s in ("left", "right")}

    def perturb(self, friction=1.0, mass=1.0, com=(0.0, 0.0, 0.0)):
        """Scale hand/object sliding friction and object mass/inertia (robustness variants)."""
        m = self.m
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if b == self.obj or m.body(b).name.startswith(self.side + "_"):
                m.geom_friction[g, 0] *= friction
        m.body_mass[self.obj] *= mass
        m.body_inertia[self.obj] *= mass
        m.body_ipos[self.obj] += np.asarray(com, float)

    def reset(self, robot_q, obj_pose):
        """robot_q: dict joint name -> value (pose joints: 7 list)."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        for name, v in robot_q.items():
            j = m.joint(name)
            if m.jnt_type[j.id] == mujoco.mjtJoint.mjJNT_FREE:
                d.qpos[j.qposadr[0]:j.qposadr[0] + 7] = v
            else:
                d.qpos[j.qposadr[0]] = v
        d.qpos[self.obj_qa:self.obj_qa + 7] = obj_pose
        self.set_targets(robot_q)
        mujoco.mj_forward(m, d)

    def set_targets(self, robot_q):
        for name, v in robot_q.items():
            if name.endswith("_wrist_joint"):
                self.targets[name.split("_")[0]] = np.asarray(v, float)
            elif name in self.act_of:
                self.d.ctrl[self.act_of[name]] = v

    def _servo(self):
        d = self.d
        d.xfrc_applied[:] = 0
        for s, sv in self.servos.items():
            tgt = self.targets[s]
            q = d.qpos[sv["qa"]:sv["qa"] + 7]
            v = d.qvel[sv["va"]:sv["va"] + 6]
            kp, kd, kpr, kdr = sv["g"]
            f = kp * (tgt[:3] - q[:3]) - kd * v[:3]
            quat = q[3:] / np.linalg.norm(q[3:])
            rel = quat_mul(quat * np.array([1, -1, -1, -1]), tgt[3:] / np.linalg.norm(tgt[3:]))
            tb = kpr * quat_axis_angle(rel) - kdr * v[3:]
            Rm = np.empty(9)
            mujoco.mju_quat2Mat(Rm, quat)
            d.xfrc_applied[sv["body"], :3] = f
            d.xfrc_applied[sv["body"], 3:] = Rm.reshape(3, 3) @ tb

    def step(self, n):
        for _ in range(n):
            self._servo()
            mujoco.mj_step(self.m, self.d)

    def get_state(self):
        return (self.d.time, self.d.qpos.copy(), self.d.qvel.copy(), self.d.act.copy(), self.d.ctrl.copy(),
                {k: v.copy() for k, v in self.targets.items()}, self.d.qacc_warmstart.copy())

    def set_state(self, st):
        t, qp, qv, act, ctrl, tg, ws = st
        self.d.time = t
        self.d.qpos[:] = qp
        self.d.qvel[:] = qv
        self.d.act[:] = act
        self.d.ctrl[:] = ctrl
        self.d.qacc_warmstart[:] = ws
        self.targets = {k: v.copy() for k, v in tg.items()}
        mujoco.mj_forward(self.m, self.d)

    def obj_pose(self):
        return self.d.qpos[self.obj_qa:self.obj_qa + 7].copy()

    def keypoints(self):
        return self.d.xpos[self.kp_bodies].copy()
