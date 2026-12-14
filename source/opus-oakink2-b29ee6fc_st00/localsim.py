"""Local MuJoCo replica of the evaluation (nominal physics, PD pose servo via xfrc_applied) for fast iteration."""

import numpy as np
import mujoco

from retarget_ik import quat_mul


def quat_conj(q):
    return q * np.array([1, -1, -1, -1])


def rotvec(q):
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    if s < 1e-12:
        return 2 * q[1:]
    return 2 * np.arctan2(s, q[0]) * q[1:] / s


class LocalSim:
    def __init__(self, model, task):
        self.m = model
        self.d = mujoco.MjData(model)
        self.task = task
        sem = task.robot.semantics
        self.sem = sem
        self.servos = {}
        for side in ("left", "right"):
            s = sem["pose_servos"][f"{side}_wrist_joint"]
            j = model.joint(f"{side}_wrist_joint")
            self.servos[side] = dict(s, body=model.body(s["body"]).id, qadr=j.qposadr[0], dadr=j.dofadr[0])
        self.act = {model.actuator(i).name: i for i in range(model.nu)}
        self.targets = {}

    def reset(self, init, obj_state):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        for side in ("left", "right"):
            s = self.servos[side]
            d.qpos[s["qadr"]:s["qadr"] + 7] = init[f"{side}_wrist_joint"]
        for n, v in init.items():
            if not n.endswith("wrist_joint"):
                d.qpos[m.joint(n).qposadr[0]] = v
        for name, pose in obj_state["object_roots"].items():
            j = m.joint(f"object_{name}_free")
            d.qpos[j.qposadr[0]:j.qposadr[0] + 7] = pose
        mujoco.mj_forward(m, d)
        self.set_targets(init)

    def set_targets(self, targets):
        self.targets = targets
        for n, v in targets.items():
            if not n.endswith("wrist_joint"):
                self.d.ctrl[self.act[n + "_ctrl"]] = v

    def step(self, n):
        m, d = self.m, self.d
        for _ in range(n):
            d.xfrc_applied[:] = 0
            for side, s in self.servos.items():
                tgt = np.asarray(self.targets[f"{side}_wrist_joint"])
                x = d.qpos[s["qadr"]:s["qadr"] + 3]
                q = d.qpos[s["qadr"] + 3:s["qadr"] + 7]
                v = d.qvel[s["dadr"]:s["dadr"] + 3]
                w_local = d.qvel[s["dadr"] + 3:s["dadr"] + 6]
                R = d.xmat[s["body"]].reshape(3, 3)
                w = R @ w_local
                f = s["kp_translation"] * (tgt[:3] - x) - s["kd_translation"] * v
                err = rotvec(quat_mul(tgt[3:], quat_conj(q)))
                tau = s["kp_rotation"] * err - s["kd_rotation"] * w
                # force at the body origin (carriage CoM at origin)
                d.xfrc_applied[s["body"], :3] = f
                d.xfrc_applied[s["body"], 3:] = tau
            mujoco.mj_step(m, d)

    def body_pose(self, name):
        b = self.m.body(name).id
        return np.concatenate([self.d.xpos[b], self.d.xquat[b]])
