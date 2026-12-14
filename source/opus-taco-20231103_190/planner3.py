"""Build the streamed target plan: penetration-aware IK + servo feedforward, plus the initial robot pose."""

import numpy as np
import mujoco

from retarget_ik import HandModel
from hoi_analysis import ContactMap
from ik import IkConfig, retarget_sequence
from grasp import squeeze_series


class Plan:
    """Time-parameterised robot targets with servo feedforward; feedback is the controller's job."""

    def __init__(self, task, model, X, servos, squeeze=None):
        self.task, self.model = task, model
        self.time = np.asarray(task.demo.time_s, float)
        self.dt = float(self.time[1] - self.time[0])
        self.hands = {s: HandModel(model, s) for s in task.hand_sides}
        self.X, self.servos = X, servos
        self.mass = {s: float(model.body_subtreemass[self.hands[s].carriage]) for s in task.hand_sides}
        # Finger servo: force = kp (ctrl - q) - kv qdot - damping qdot, so ctrl = q* + (kv + damping) / kp * qdot*.
        self.finger_lead = {}
        for s, hm in self.hands.items():
            lead = np.zeros(len(hm.finger_names))
            for i, name in enumerate(hm.finger_names):
                a = model.actuator(name + "_ctrl").id
                kp = float(model.actuator_gainprm[a, 0])
                kv = -float(model.actuator_biasprm[a, 2])
                lead[i] = (kv + float(model.dof_damping[hm.fd[i]])) / kp if kp > 0 else 0.0
            self.finger_lead[s] = lead
        self.finger_ff = 1.0
        self.cache = {}
        for s in task.hand_sides:
            P = X[s][:, :3].copy()
            Q = X[s][:, 3:7].copy()
            for t in range(1, len(Q)):
                if np.dot(Q[t], Q[t - 1]) < 0:
                    Q[t] = -Q[t]
            F = X[s][:, 7:].copy()
            if squeeze and s in squeeze:
                F = np.clip(F + squeeze[s], self.hands[s].lo, self.hands[s].hi)
            self.cache[s] = (P, Q, F)

    def _interp(self, arr, t):
        t = np.clip(t, self.time[0], self.time[-1])
        i = min(int((t - self.time[0]) / self.dt), len(self.time) - 2)
        a = (t - self.time[i]) / self.dt
        return arr[i] * (1 - a) + arr[i + 1] * a

    def pose(self, s, t):
        P, Q, _ = self.cache[s]
        q = self._interp(Q, t)
        return self._interp(P, t), q / np.linalg.norm(q)

    def fingers(self, s, t):
        return self._interp(self.cache[s][2], t)

    def targets(self, t, lead_s=0.0):
        out = {}
        h = 1.0 / 60.0
        for s in self.task.hand_sides:
            g = self.servos[f"{s}_wrist_joint"]
            p, q = self.pose(s, t + lead_s)
            p1, q1 = self.pose(s, t + lead_s + h)
            p0, q0 = self.pose(s, t + lead_s - h)
            v = (p1 - p0) / (2 * h)
            a = (p1 - 2 * p + p0) / (h * h)
            cmd_p = p + g["kd_translation"] / g["kp_translation"] * v + self.mass[s] / g["kp_translation"] * a
            w = np.zeros(3)
            qi = np.zeros(4)
            mujoco.mju_negQuat(qi, q0)
            r = np.zeros(4)
            mujoco.mju_mulQuat(r, qi, q1)
            mujoco.mju_quat2Vel(w, r, 2 * h)
            rot = g["kd_rotation"] / g["kp_rotation"] * w
            cmd_q = q.copy()
            mujoco.mju_quatIntegrate(cmd_q, rot, 1.0)
            f = self.fingers(s, t + lead_s)
            if self.finger_ff:
                fv = (self.fingers(s, t + lead_s + h) - self.fingers(s, t + lead_s - h)) / (2 * h)
                f = f + self.finger_ff * self.finger_lead[s] * fv
            f = np.clip(f, self.hands[s].lo, self.hands[s].hi)
            out[s] = np.r_[cmd_p, cmd_q / np.linalg.norm(cmd_q), f]
        return out

    def initial(self):
        return {s: self.X[s][0].copy() for s in self.task.hand_sides}


def build_plan(task, model=None, cfg=None, smooth=1, squeeze_rad=None):
    if model is None:
        model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    cmaps = {s: ContactMap(task.demo, model, task.demo.part_order, s) for s in task.hand_sides}
    gates = {s: cmaps[s].press_gate(task.demo) for s in task.hand_sides}
    X = retarget_sequence(task, cfg or IkConfig(), contact_maps=cmaps, smooth=smooth, press_gates=gates)
    squeeze = None
    if squeeze_rad:
        plan_hands = {s: HandModel(model, s) for s in task.hand_sides}
        squeeze = {s: squeeze_series(plan_hands[s], s, cmaps[s].flags() * gates[s], squeeze_rad.get(s, 0.0))
                   for s in task.hand_sides}
    return Plan(task, model, X, task.robot.semantics["pose_servos"], squeeze=squeeze)
