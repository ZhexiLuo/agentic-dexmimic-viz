"""Local nominal-physics replica of the evaluation (no DR): scene.xml + UniSim-style floating-root pose servo.

Used for fast development and diagnosis only; the official benchmark server is the sole judge.
"""
import numpy as np
import mujoco


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qmul(a, b):
    o = np.zeros(4)
    mujoco.mju_mulQuat(o, a, b)
    return o


class LocalSim:
    def __init__(self, scene_xml, semantics, object_body="object_target"):
        self.m = mujoco.MjModel.from_xml_path(scene_xml)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.servos = []
        for name, s in semantics["pose_servos"].items():
            j = m.joint(name)
            b = m.body(s["body"]).id
            self.servos.append(dict(name=name, qadr=int(j.qposadr[0]), dadr=int(j.dofadr[0]), body=b,
                                    kp=s["kp_translation"], kd=s["kd_translation"], kpr=s["kp_rotation"],
                                    kdr=s["kd_rotation"], target=None))
        self.act = {m.joint(int(m.actuator_trnid[a, 0])).name: a for a in range(m.nu)}
        self.obj = m.body(object_body).id
        self.obj_q = int(m.jnt_qposadr[m.body_jntadr[self.obj]])

    def reset(self, init, obj_pose):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[self.obj_q:self.obj_q + 7] = obj_pose
        self.set_targets(init, init_state=True)
        mujoco.mj_forward(m, d)

    def set_targets(self, targets, init_state=False):
        m, d = self.m, self.d
        for s in self.servos:
            s["target"] = np.asarray(targets[s["name"]], float)
            if init_state:
                d.qpos[s["qadr"]:s["qadr"] + 7] = s["target"]
        for n, a in self.act.items():
            d.ctrl[a] = targets[n]
            if init_state:
                d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]] = targets[n]

    def step(self, n=1):
        m, d = self.m, self.d
        for _ in range(n):
            d.xfrc_applied[:] = 0
            for s in self.servos:
                q = d.qpos[s["qadr"]:s["qadr"] + 7]
                v = d.qvel[s["dadr"]:s["dadr"] + 6]
                quat = q[3:] / np.linalg.norm(q[3:])
                f = s["kp"] * (s["target"][:3] - q[:3]) - s["kd"] * v[:3]
                rel = qmul(quat_conj(quat), s["target"][3:])
                if rel[0] < 0:
                    rel = -rel
                aa = np.zeros(3)
                mujoco.mju_quat2Vel(aa, rel, 1.0)
                tau_b = s["kpr"] * aa - s["kdr"] * v[3:]
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, quat)
                R = R.reshape(3, 3)
                tau_w = R @ tau_b
                # force acts at the body origin; xfrc_applied acts at the body COM
                com = d.xipos[s["body"]] - d.xpos[s["body"]]
                tau_w = tau_w + np.cross(-com, f)
                d.xfrc_applied[s["body"], :3] = f
                d.xfrc_applied[s["body"], 3:] = tau_w
            mujoco.mj_step(m, d)

    def obj_pose(self):
        return self.d.qpos[self.obj_q:self.obj_q + 7].copy()

    def wrist_pose(self, name):
        s = [x for x in self.servos if x["name"] == name][0]
        return self.d.qpos[s["qadr"]:s["qadr"] + 7].copy()
