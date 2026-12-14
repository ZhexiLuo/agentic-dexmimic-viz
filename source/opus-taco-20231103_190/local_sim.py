"""Local MuJoCo replica of the evaluation world used for planning and checking a plan (no DR by default).

The free wrists are driven by the same spring-damper pose servo law as the benchmark (UniSim floating-root servo):
F = kp (p* - p) - kd v,  tau = kp_r * rotvec(q^-1 q*) - kd_r * w (body frame), applied as an external wrench.
"""

import numpy as np
import mujoco

from retarget_ik import HandModel, quat_to_mat


class LocalSim:
    def __init__(self, scene_xml, servos, hand_sides=("left", "right"), physics_dt=None):
        self.m = mujoco.MjModel.from_xml_path(str(scene_xml))
        if physics_dt:
            self.m.opt.timestep = physics_dt
        self.d = mujoco.MjData(self.m)
        self.hands = {s: HandModel(self.m, s) for s in ("left", "right")}
        self.servos = servos
        self.act = {self.m.actuator(i).name[:-5]: i for i in range(self.m.nu)}  # strip _ctrl
        self.objects = {}
        for j in range(self.m.njnt):
            name = self.m.joint(j).name
            if name.startswith("object_") and self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                self.objects[name[len("object_"):-len("_free")]] = int(self.m.jnt_qposadr[j])
        self.targets = {}

    def reset(self, robot_x, object_state):
        mujoco.mj_resetData(self.m, self.d)
        for s, x in robot_x.items():
            self.hands[s].set(self.d, x)
        for name, pose in object_state.items():
            a = self.objects[name]
            self.d.qpos[a:a + 7] = pose
        mujoco.mj_forward(self.m, self.d)
        self.set_targets(robot_x)

    def set_targets(self, robot_x):
        for s, x in robot_x.items():
            hm = self.hands[s]
            self.targets[s] = np.asarray(x[:7], float).copy()
            for name, v in zip(hm.finger_names, x[7:]):
                self.d.ctrl[self.act[name]] = v

    def _servo(self):
        self.d.xfrc_applied[:] = 0
        for s, tgt in self.targets.items():
            hm, g = self.hands[s], self.servos[f"{s}_wrist_joint"]
            p = self.d.qpos[hm.qadr:hm.qadr + 3]
            q = self.d.qpos[hm.qadr + 3:hm.qadr + 7] / np.linalg.norm(self.d.qpos[hm.qadr + 3:hm.qadr + 7])
            v = self.d.qvel[hm.dadr:hm.dadr + 3]
            w = self.d.qvel[hm.dadr + 3:hm.dadr + 6]  # body frame
            f = g["kp_translation"] * (tgt[:3] - p) - g["kd_translation"] * v
            qi = np.zeros(4)
            mujoco.mju_negQuat(qi, q)
            r = np.zeros(4)
            mujoco.mju_mulQuat(r, qi, tgt[3:7] / np.linalg.norm(tgt[3:7]))
            if r[0] < 0:
                r = -r
            e = np.zeros(3)
            mujoco.mju_quat2Vel(e, r, 1.0)
            tau = g["kp_rotation"] * e - g["kd_rotation"] * w
            R = quat_to_mat(q)
            b = hm.carriage
            self.d.xfrc_applied[b, :3] = f
            self.d.xfrc_applied[b, 3:] = R @ tau

    def step(self, n=1):
        for _ in range(n):
            self._servo()
            mujoco.mj_step(self.m, self.d)

    def object_pose(self, name):
        a = self.objects[name]
        return self.d.qpos[a:a + 7].copy()
