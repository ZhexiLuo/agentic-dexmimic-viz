"""Local MuJoCo replica of the evaluation physics (nominal, no DR) for offline trajectory optimization.

The free wrist is driven by the same spring-damper pose servo as UniSim's floating-root servo (applied as an
external wrench); fingers use the model's position actuators. The controller is the same `Controller` class
the deployed client uses, fed with frames built from the simulator state.
"""
import json

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R


class LocalSim:
    def __init__(self, model_xml, semantics, hello, friction=1.0, mass=1.0):
        self.m = mujoco.MjModel.from_xml_path(str(model_xml))
        self.m.geom_friction[:, 0] *= friction
        ob = self.m.body("object_cuboid").id
        self.m.body_mass[ob] *= mass
        self.m.body_inertia[ob] *= mass
        self.d = mujoco.MjData(self.m)
        self.hello = hello
        m = self.m
        self.joint_names = hello["joint_names"]
        self.servos = []
        for name, s in semantics["pose_servos"].items():
            jid = m.joint(name).id
            self.servos.append(dict(name=name, body=m.body(s["body"]).id, qa=int(m.jnt_qposadr[jid]),
                                    va=int(m.jnt_dofadr[jid]), gains=(s["kp_translation"], s["kd_translation"],
                                                                     s["kp_rotation"], s["kd_rotation"]),
                                    target=None))
        self.act = {}
        for i in range(m.nu):
            jn = m.joint(int(m.actuator_trnid[i, 0])).name
            self.act[jn] = i
        self.obj_body = m.body("object_cuboid").id
        oj = m.body_jntadr[self.obj_body]
        self.obj_qa = int(m.jnt_qposadr[oj])
        self.dt = m.opt.timestep

    def reset(self, init_targets, obj_pose):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        for s in self.servos:
            t = init_targets[s["name"]]
            d.qpos[s["qa"]:s["qa"] + 7] = t
        for jn, i in self.act.items():
            d.qpos[m.jnt_qposadr[m.joint(jn).id]] = init_targets[jn]
        d.qpos[self.obj_qa:self.obj_qa + 7] = obj_pose
        mujoco.mj_forward(m, d)
        self.apply(init_targets)

    def apply(self, targets):
        for s in self.servos:
            s["target"] = np.asarray(targets[s["name"]], float)
        for jn, i in self.act.items():
            self.d.ctrl[i] = targets[jn]

    def _servo(self):
        d, m = self.d, self.m
        for s in self.servos:
            q = d.qpos[s["qa"]:s["qa"] + 7]; v = d.qvel[s["va"]:s["va"] + 6]
            kp, kd, kr, kdr = s["gains"]
            t = s["target"]
            f = kp * (t[:3] - q[:3]) - kd * v[:3]
            qc = q[3:] / np.linalg.norm(q[3:])
            rq = R.from_quat(qc, scalar_first=True)
            rel = rq.inv() * R.from_quat(t[3:], scalar_first=True)
            tau = kr * rel.as_rotvec() - kdr * v[3:]
            tw = rq.apply(tau)
            com = rq.apply(m.body_ipos[s["body"]])
            tw = tw + np.cross(-com, f)
            d.xfrc_applied[s["body"]] = np.concatenate([f, tw])

    def step(self, n):
        for _ in range(n):
            self._servo()
            mujoco.mj_step(self.m, self.d)

    def frame(self):
        d = self.d
        o = d.xpos[self.obj_body]; oq = d.xquat[self.obj_body]
        return {"time_s": d.time, "bodies": {"object_cuboid": [*o, *oq]}}

    def obj_pose(self):
        return np.concatenate([self.d.xpos[self.obj_body], self.d.xquat[self.obj_body]])

    def robot_state(self):
        return self.d.qpos.copy()
