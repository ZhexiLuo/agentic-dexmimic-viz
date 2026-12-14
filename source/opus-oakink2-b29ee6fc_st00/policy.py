"""Policy: the retargeted plan and its time-indexed joint targets."""

import json
import os

import numpy as np

from plan import load_reference, load_model, MANO_AXES
from retarget_ik import retarget
from controller import WristFeedforward, servo_body_inertia
from grasp import adjust_plan
from retarget_ik import quat_to_mat, mat_to_quat

CL_PARAMS = {"gain_rot": 0.7, "gain_pos": 0.7, "max_rot_deg": 20.0, "max_pos_m": 0.025, "tau_s": 0.15}
if os.environ.get("CL_PARAMS"):
    CL_PARAMS.update(json.loads(os.environ["CL_PARAMS"]))


def build_plan(task, log=print):
    model = load_model(task)
    ref = load_reference(task)
    sem = task.robot.semantics
    plan = retarget(model, sem, ref, MANO_AXES, task.hand_sides, log=log)
    plan = adjust_plan(model, task, ref, plan, log=log)
    dt = float(ref["time_s"][1] - ref["time_s"][0])
    out = {"time_s": ref["time_s"]}
    finit = plan.pop("right_fingers_init", None)
    grasp = plan.pop("grasp", None)
    for side, (W, F) in plan.items():
        servo = sem["pose_servos"][f"{side}_wrist_joint"]
        mass, inertia = servo_body_inertia(model, servo["body"])
        ff = WristFeedforward(servo, mass, inertia + 0.005, dt)
        out[f"{side}_wrist"] = W
        out[f"{side}_wrist_cmd"] = ff.targets(W)
        out[f"{side}_fingers"] = F
    if finit is not None:
        out["right_fingers_init"] = finit[None]
    if grasp is not None:
        out["grasp_pos"], out["grasp_R"] = grasp
    return out


def interp(time_s, arr, t):
    t = min(max(t, time_s[0]), time_s[-1])
    i = min(int(np.searchsorted(time_s, t, side="right")) - 1, len(time_s) - 2)
    a = (t - time_s[i]) / (time_s[i + 1] - time_s[i])
    return (1 - a) * arr[i] + a * arr[i + 1]



def _log_R(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - a < 1e-6:
        w, V = np.linalg.eigh(R)
        return V[:, -1] * a
    return a * v / (2 * np.sin(a))


def _exp_R(r):
    a = np.linalg.norm(r)
    if a < 1e-12:
        return np.eye(3)
    k = r / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class SlipCorrector:
    """Closed-loop compensation of in-hand slip of the held spoon.

    Estimates the actual grasp transform G_est = W_obs^-1 S_obs (low-pass filtered) and returns a wrist-frame
    correction that moves the planned spoon pose back towards where the plan expects it (partial gain, clamped),
    rotating about the planned spoon position in the hand.
    """

    def __init__(self, g_pos, g_R, gain_rot=0.6, gain_pos=0.6, max_rot_deg=20.0, max_pos_m=0.025, tau_s=0.15):
        self.g_pos, self.g_R = np.asarray(g_pos), np.asarray(g_R)
        self.p_e, self.R_e = self.g_pos.copy(), self.g_R.copy()
        self.gr, self.gp = gain_rot, gain_pos
        self.max_rot, self.max_pos, self.tau = np.radians(max_rot_deg), max_pos_m, tau_s

    def update(self, wrist_pose, spoon_pose, dt):
        Rw = quat_to_mat(wrist_pose[3:])
        p = Rw.T @ (np.asarray(spoon_pose[:3]) - wrist_pose[:3])
        R = Rw.T @ quat_to_mat(spoon_pose[3:])
        a = min(1.0, dt / self.tau)
        self.p_e = self.p_e + a * (p - self.p_e)
        self.R_e = self.R_e @ _exp_R(a * _log_R(self.R_e.T @ R))

    def correction(self):
        """(R_c, t_c) in the wrist frame: x_new = R_c x + t_c applied as W_new = W_plan * C."""
        r = _log_R(self.g_R @ self.R_e.T) * self.gr
        n = np.linalg.norm(r)
        if n > self.max_rot:
            r *= self.max_rot / n
        Rc = _exp_R(r)
        delta = self.gp * Rc @ (self.g_pos - self.p_e)
        n = np.linalg.norm(delta)
        if n > self.max_pos:
            delta *= self.max_pos / n
        t = self.g_pos - Rc @ self.g_pos + delta
        return Rc, t


def apply_correction(pose, Rc, tc):
    Rw = quat_to_mat(pose[3:])
    out = np.empty(7)
    out[:3] = pose[:3] + Rw @ tc
    out[3:] = mat_to_quat(Rw @ Rc)
    return out


class Policy:
    def __init__(self, task, plan, joint_names, dt_ctrl, closed_loop=True):
        self.plan, self.names, self.dt_ctrl = plan, joint_names, dt_ctrl
        self.sem = task.robot.semantics
        self.time_s = plan["time_s"]
        self.closed_loop = closed_loop and "grasp_pos" in plan
        self.correctors = {}

    def observe(self, episode, wrist_pose, spoon_pose):
        if not self.closed_loop:
            return
        c = self.correctors.get(episode)
        if c is None:
            c = self.correctors[episode] = SlipCorrector(self.plan["grasp_pos"], self.plan["grasp_R"], **CL_PARAMS)
        c.update(np.asarray(wrist_pose, float), np.asarray(spoon_pose, float), self.dt_ctrl)

    def targets(self, t, episode=None):
        tq = t + 0.5 * self.dt_ctrl + 1.0 / 120.0
        out = {}
        for side in ("left", "right"):
            w = interp(self.time_s, self.plan[f"{side}_wrist_cmd"], tq)
            w[3:] /= np.linalg.norm(w[3:])
            if side == "right" and episode in self.correctors:
                Rc, tc = self.correctors[episode].correction()
                w = apply_correction(w, Rc, tc)
            out[f"{side}_wrist_joint"] = [float(x) for x in w]
            f = interp(self.time_s, self.plan[f"{side}_fingers"], tq)
            for n, v in zip(self.sem["hands"][side]["fingers"]["joints"], f):
                out[n] = float(v)
        return {n: out[n] for n in self.names}

    def initial(self):
        init = {}
        for side in ("left", "right"):
            init[f"{side}_wrist_joint"] = [float(x) for x in self.plan[f"{side}_wrist"][0]]
            for n, v in zip(self.sem["hands"][side]["fingers"]["joints"], self.plan[f"{side}_fingers_init"][0]
                            if f"{side}_fingers_init" in self.plan else self.plan[f"{side}_fingers"][0]):
                init[n] = float(v)
        return {n: init[n] for n in self.names}
