"""Feed-forward tracking controller shared by the socket client (main.py) and the local MuJoCo replica.

The plan is a robot qpos trajectory on the 30 Hz reference clock (wrist free-joint poses + finger joints). The wrist
is driven by the benchmark's floating-root PD servo F = kp (p* - p) - kd v, so a target equal to the reference lags.
We send p* = p_ref + (kd/kp) v_ref + (M/kp) a_ref (and the rotational analogue), which makes the servo force equal
to the force needed to follow the reference exactly. Finger targets get an optional squeeze offset (towards
flexion) while the human hand is in contact with the object, to turn kinematic contact into grip force.
"""

import numpy as np
import mujoco


def quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def quat_log(q):
    """Rotation vector of a unit quaternion (wxyz)."""
    v = np.zeros(3)
    q = q if q[0] >= 0 else -q
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def quat_exp(r):
    q = np.zeros(4)
    angle = np.linalg.norm(r)
    if angle < 1e-12:
        return np.array([1.0, 0, 0, 0])
    mujoco.mju_axisAngle2Quat(q, r / angle, angle)
    return q


class Plan:
    def __init__(self, model, qpos, ref_dt, sides, finger_joints, servos, squeeze=None, lead_s=0.0, pinch=None):
        self.model, self.qpos, self.dt = model, np.asarray(qpos), ref_dt
        self.sides, self.finger_joints, self.servos = sides, finger_joints, servos
        self.T = len(self.qpos)
        self.squeeze = squeeze  # {side: (T, 22)} offsets added to finger targets, or None
        self.lead_s = lead_s
        self.pinch = pinch  # dict(weight={side: (T,)}, depth=float, centre=(T, 3)) or None
        self.wq = {s: int(model.joint(f"{s}_wrist_joint").qposadr[0]) for s in sides}
        self.fq = {s: np.array([model.joint(n).qposadr[0] for n in finger_joints[s]]) for s in sides}
        # Mass and rotational inertia moved by each wrist servo (the carriage subtree).
        self.mass, self.inertia = {}, {}
        for s in sides:
            b = model.body(servos[f"{s}_wrist_joint"]["body"]).id
            self.mass[s] = float(model.body_subtreemass[b])
            self.inertia[s] = float(model.body_inertia[b].max())
        self._precompute()

    def _precompute(self):
        T, dt = self.T, self.dt
        self.pos, self.vel, self.acc, self.quat, self.omega, self.alpha = {}, {}, {}, {}, {}, {}
        for s in self.sides:
            a = self.wq[s]
            p = self.qpos[:, a:a + 3]
            q = self.qpos[:, a + 3:a + 7].copy()
            for t in range(1, T):
                if np.dot(q[t], q[t - 1]) < 0:
                    q[t] = -q[t]
            v = np.gradient(p, dt, axis=0)
            acc = np.gradient(v, dt, axis=0)
            # Body-frame angular velocity: w_t = log(q_t^-1 q_{t+1}) / dt (central).
            w = np.zeros((T, 3))
            for t in range(T):
                t0, t1 = max(t - 1, 0), min(t + 1, T - 1)
                rel = quat_mul(q[t0] * [1, -1, -1, -1], q[t1])
                w[t] = quat_log(rel) / ((t1 - t0) * dt)
            al = np.gradient(w, dt, axis=0)
            self.pos[s], self.vel[s], self.acc[s] = p, v, acc
            self.quat[s], self.omega[s], self.alpha[s] = q, w, al

    def _interp(self, arr, x):
        i = int(np.clip(np.floor(x), 0, self.T - 1))
        j = min(i + 1, self.T - 1)
        f = float(np.clip(x - i, 0, 1))
        return (1 - f) * arr[i] + f * arr[j]

    def set_object_feedback(self, object_ref, contact_w, k_pos=0.5, k_rot=0.5, max_pos=0.02, max_rot=0.3):
        """Enable object-pose feedback: object_ref (T, 7) reference root pose of the object, contact_w
        {side: (T,)} in [0, 1], how much each hand holds the object at each reference frame."""
        self.fb = dict(ref=np.asarray(object_ref), w=contact_w, k_pos=k_pos, k_rot=k_rot, max_pos=max_pos,
                       max_rot=max_rot)

    def _object_correction(self, x, obj_obs):
        """Rigid correction (centre c, rotation vector e, translation d) moving the observed object to the
        reference, scaled by the feedback gains and clipped."""
        fb = self.fb
        i = int(np.clip(round(x), 0, self.T - 1))
        ref = fb["ref"][i]
        c = np.asarray(obj_obs[:3], float)
        if np.linalg.norm(self._interp(fb["ref"][:, :3], x) - c) > fb.get("gate_m", 0.1):
            return None  # object lost: feedback would drag the hands away from the reference
        d = fb["k_pos"] * (self._interp(fb["ref"][:, :3], x) - c)
        n = np.linalg.norm(d)
        if n > fb["max_pos"]:
            d *= fb["max_pos"] / n
        qo = np.asarray(obj_obs[3:], float)
        # World-frame rotation taking the observed orientation to the reference: q_ref * q_obs^-1.
        e = fb["k_rot"] * quat_log(quat_mul(ref[3:], qo * [1, -1, -1, -1]))
        a = np.linalg.norm(e)
        if a > fb["max_rot"]:
            e *= fb["max_rot"] / a
        return c, e, d

    def targets(self, time_s, ff=1.0, obj_obs=None):
        """Joint targets {name: value} for the hello joint order (pose joints as 7-lists)."""
        x = (time_s + self.lead_s) / self.dt
        out = {}
        corr = None
        if obj_obs is not None and getattr(self, "fb", None) is not None:
            corr = self._object_correction(x, obj_obs)
        for s in self.sides:
            sv = self.servos[f"{s}_wrist_joint"]
            p = self._interp(self.pos[s], x)
            v = self._interp(self.vel[s], x)
            acc = self._interp(self.acc[s], x)
            p_cmd = p + ff * (sv["kd_translation"] / sv["kp_translation"] * v
                              + self.mass[s] / sv["kp_translation"] * acc)
            if self.pinch is not None:
                if self.pinch.get("mutual"):
                    other = [o for o in self.sides if o != s][0]
                    c = self._interp(self.pos[other], x)
                else:
                    c = self._interp(self.pinch["centre"], x)
                u = c - p
                u /= max(np.linalg.norm(u), 1e-6)
                p_cmd = p_cmd + self.pinch["depth"] * self._interp(self.pinch["weight"][s], x) * u
            i = int(np.clip(np.floor(x), 0, self.T - 1))
            j = min(i + 1, self.T - 1)
            f = float(np.clip(x - i, 0, 1))
            rel = quat_mul(self.quat[s][i] * [1, -1, -1, -1], self.quat[s][j])
            q = quat_mul(self.quat[s][i], quat_exp(f * quat_log(rel)))
            w = self._interp(self.omega[s], x)
            al = self._interp(self.alpha[s], x)
            r = ff * (sv["kd_rotation"] / sv["kp_rotation"] * w + self.inertia[s] / sv["kp_rotation"] * al)
            q_cmd = quat_mul(q, quat_exp(r))
            q_cmd /= np.linalg.norm(q_cmd)
            if corr is not None:
                c, e, d = corr  # noqa
                w_s = self._interp(self.fb["w"][s], x)
                qe = quat_exp(w_s * e)
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, qe)
                p_cmd = c + R.reshape(3, 3) @ (p_cmd - c) + w_s * d
                q_cmd = quat_mul(qe, q_cmd)
                q_cmd /= np.linalg.norm(q_cmd)
            out[f"{s}_wrist_joint"] = [float(c) for c in p_cmd] + [float(c) for c in q_cmd]
            fing = self._interp(self.qpos[:, self.fq[s]], x + getattr(self, "finger_lead_s", 0.0) / self.dt)
            if self.squeeze is not None:
                fing = fing + self._interp(self.squeeze[s], x)
            for n, val in zip(self.finger_joints[s], fing):
                out[n] = float(val)
        return out
