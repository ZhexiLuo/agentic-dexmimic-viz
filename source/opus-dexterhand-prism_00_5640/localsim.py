"""Local MuJoCo model of the evaluation world (nominal physics, no DR) used for planning and offline checks."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R


class LocalSim:
    def __init__(self, model, semantics):
        self.m = model
        self.d = mujoco.MjData(model)
        self.servos = []
        for name, s in semantics["pose_servos"].items():
            j = model.joint(name)
            self.servos.append((int(j.qposadr[0]), int(j.dofadr[0]), s, name))
        self.act_q = {}
        for a in range(model.nu):
            jid = model.actuator_trnid[a, 0]
            self.act_q[model.joint(jid).name] = a
        self.obj_q = model.joint("object_prism_free").qposadr[0]
        self.obj_v = model.joint("object_prism_free").dofadr[0]
        self.pose_targets = {}
        self._rel, self._err = np.empty(4), np.empty(3)

    def set_targets(self, targets):
        """targets: dict joint name -> value (pose list or scalar)."""
        for name, v in targets.items():
            if name in self.act_q:
                self.d.ctrl[self.act_q[name]] = v
            else:
                self.pose_targets[name] = np.asarray(v, float)

    def step(self, n=1):
        m, d = self.m, self.d
        for _ in range(n):
            for q, v, s, name in self.servos:
                target = self.pose_targets.get(name)
                if target is None:
                    continue
                quat = d.qpos[q + 3:q + 7] / np.linalg.norm(d.qpos[q + 3:q + 7])
                mujoco.mju_mulQuat(self._rel, quat * [1, -1, -1, -1], target[3:] / np.linalg.norm(target[3:]))
                mujoco.mju_quat2Vel(self._err, -self._rel if self._rel[0] < 0 else self._rel, 1.0)
                d.qfrc_applied[v:v + 3] = s["kp_translation"] * (target[:3] - d.qpos[q:q + 3]) - s["kd_translation"] * d.qvel[v:v + 3]
                d.qfrc_applied[v + 3:v + 6] = s["kp_rotation"] * self._err - s["kd_rotation"] * d.qvel[v + 3:v + 6]
            mujoco.mj_step(m, d)

    def object_pose(self):
        return self.d.qpos[self.obj_q:self.obj_q + 7].copy()


def rot_err_deg(q1, q2):
    """wxyz quats."""
    return np.degrees((R.from_quat(np.asarray(q1)[..., [1, 2, 3, 0]]).inv() * R.from_quat(np.asarray(q2)[..., [1, 2, 3, 0]])).magnitude())
