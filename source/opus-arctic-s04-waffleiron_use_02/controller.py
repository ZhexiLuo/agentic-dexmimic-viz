"""Closed-loop controller that plays a retargeted plan through the bench's wrist pose servos and finger servos.

Wrist: pose servo target = planned pose + feed-forward (servo damping and carriage inertia along the planned
motion) + an integral term on the observed wrist tracking error, which cancels the steady load of the object.
Fingers: planned joint angles plus an optional per-frame "squeeze" offset that closes the fingers further while
the hand is in contact with the object in the reference.
"""
import numpy as np

QUAT_EPS = 1e-9


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_log(q):
    q = q if q[0] >= 0 else -q
    v = q[1:]
    s = np.linalg.norm(v)
    if s < 1e-12:
        return 2 * v
    return 2 * np.arctan2(s, q[0]) * v / s


def quat_exp(r):
    a = np.linalg.norm(r)
    if a < 1e-12:
        return np.array([1.0, *(0.5 * r)])
    return np.array([np.cos(a / 2), *(np.sin(a / 2) * r / a)])


def _rotate(q, v):
    return quat_mul(quat_mul(q, np.array([0.0, *v])), quat_conj(q))[1:]


class PlanController:
    def __init__(self, plan, joint_names, joint_controls, pose_servos, ref_hz=30.0, ki_t=1.5, ki_r=1.0,
                 ff=True, i_limit_t=0.08, i_limit_r=0.5, press_m=0.0, squeeze=1.0, obj_gain=0.0, obj_alpha=0.5, obj_max_t=0.06, obj_max_r=0.6, gate_t=0.06, gate_r=0.6):
        self.plan, self.names, self.ref_hz = plan, list(joint_names), ref_hz
        self.controls = dict(zip(joint_names, joint_controls))
        self.servos = pose_servos
        self.sides = [s for s in ("left", "right") if f"{s}_wrist" in plan]
        self.T = len(plan[f"{self.sides[0]}_wrist"])
        self.ki_t, self.ki_r, self.ff = ki_t, ki_r, ff
        self.i_limit_t, self.i_limit_r = i_limit_t, i_limit_r
        self.integral = {}
        self.press_m, self.squeeze = press_m, squeeze
        self.obj_gain, self.obj_alpha, self.obj_max_t, self.obj_max_r = obj_gain, obj_alpha, obj_max_t, obj_max_r
        self.gate_t, self.gate_r = gate_t, gate_r
        self.obj_corr = {}  # part -> (dp, rotvec, pivot) low-pass filtered correction
        # q layout offsets
        self.qoff = {}
        o = 0
        for n in self.names:
            self.qoff[n] = o
            o += 7 if self.controls[n] == "pose" else 1
        self.finger_names = {s: plan[f"{s}_finger_names"] for s in self.sides} if f"{self.sides[0]}_finger_names" in plan else None

    def _sample(self, key, t):
        x = t * self.ref_hz
        i = int(np.clip(np.floor(x), 0, self.T - 1))
        j = min(i + 1, self.T - 1)
        a = float(np.clip(x - i, 0, 1))
        A, B = self.plan[key][i], self.plan[key][j]
        return A, B, a

    def wrist_des(self, side, t):
        A, B, a = self._sample(f"{side}_wrist", t)
        p = (1 - a) * A[:3] + a * B[:3]
        qa, qb = A[3:], B[3:] if np.dot(A[3:], B[3:]) >= 0 else -B[3:]
        q = (1 - a) * qa + a * qb
        return p, q / np.linalg.norm(q)

    def fingers_des(self, side, t):
        A, B, a = self._sample(f"{side}_fingers", t)
        f = (1 - a) * A + a * B
        if f"{side}_squeeze" in self.plan:
            SA, SB, _ = self._sample(f"{side}_squeeze", t)
            f = f + self.squeeze * ((1 - a) * SA + a * SB)
        return f

    def initial(self):
        return self.targets(0.0, None, 0.0)

    def update_object(self, t, obj_pose, hinge):
        """Correction transform per part: rigid motion taking the observed part pose to its reference pose."""
        if obj_pose is None or self.obj_gain <= 0 or "ref_bottom" not in self.plan:
            return
        pb = np.asarray(obj_pose[:3], float)
        qb = np.asarray(obj_pose[3:7], float)
        qb = qb / np.linalg.norm(qb)
        obs = {"bottom": (pb, qb), "top": (pb, quat_mul(qb, quat_exp(np.array([0, 0, -1.0]) * hinge)))}
        for part in ("bottom", "top"):
            A, B, a = self._sample(f"ref_{part}", t)
            pr = (1 - a) * A[:3] + a * B[:3]
            qr = A[3:] if a < 0.5 else B[3:]
            po, qo = obs[part]
            rot = quat_log(quat_mul(qr, quat_conj(qo)))  # world-frame rotation obs -> ref
            # Gate: a large error means the object is no longer in the grasp; chasing it only drags the hands away.
            gate = float(np.clip(2.0 - max(np.linalg.norm(pr - po) / self.gate_t, np.linalg.norm(rot) / self.gate_r), 0, 1))
            rot = rot * gate
            n = np.linalg.norm(rot)
            if n > self.obj_max_r:
                rot = rot * self.obj_max_r / n
            dp = (pr - po) * gate
            n = np.linalg.norm(dp)
            if n > self.obj_max_t:
                dp = dp * self.obj_max_t / n
            old = self.obj_corr.get(part)
            if old is not None:
                dp = self.obj_alpha * dp + (1 - self.obj_alpha) * old[0]
                rot = self.obj_alpha * rot + (1 - self.obj_alpha) * old[1]
                po = self.obj_alpha * po + (1 - self.obj_alpha) * old[2]
            self.obj_corr[part] = (dp, rot, po)

    def targets(self, t, robot_q, dt, obj_pose=None, hinge=0.0):
        out = {}
        self.update_object(t, obj_pose, hinge)
        h = 1.0 / self.ref_hz
        for side in self.sides:
            name = f"{side}_wrist_joint"
            p, q = self.wrist_des(side, t)
            pt, qt = p.copy(), q.copy()
            if self.ff:
                s = self.servos[name]
                p1, q1 = self.wrist_des(side, t + h)
                p0, q0 = self.wrist_des(side, max(t - h, 0))
                v = (p1 - p0) / (2 * h)
                acc = (p1 - 2 * p + p0) / h ** 2
                pt = pt + (s["kd_translation"] * v + 2.0 * acc) / s["kp_translation"]
                w = quat_log(quat_mul(quat_conj(q0), q1)) / (2 * h)  # body-frame angular velocity
                qt = quat_mul(qt, quat_exp(s["kd_rotation"] * w / s["kp_rotation"]))
            if self.obj_corr and f"{side}_contact" in self.plan:
                CA, CB, a = self._sample(f"{side}_contact", t)
                PA, PB, _ = self._sample(f"{side}_part", t)
                c = ((1 - a) * CA + a * CB) * self.obj_gain
                part = "bottom"  # the base pose drives every hand; the lid follows the hinge
                dp, rot, pivot = self.obj_corr[part]
                Rq = quat_exp(c * rot)
                pt = pivot + _rotate(Rq, pt - pivot) + c * dp
                qt = quat_mul(Rq, qt)
            if self.press_m and f"{side}_press" in self.plan:
                A, B, a = self._sample(f"{side}_press", t)
                CA, CB, _ = self._sample(f"{side}_contact", t)
                pt = pt + self.press_m * ((1 - a) * CA + a * CB) * ((1 - a) * A + a * B)
            if robot_q is not None and dt > 0 and (self.ki_t > 0 or self.ki_r > 0):
                o = self.qoff[name]
                pa, qa = np.asarray(robot_q[o:o + 3]), np.asarray(robot_q[o + 3:o + 7])
                it, ir = self.integral.get(side, (np.zeros(3), np.zeros(3)))
                it = np.clip(it + self.ki_t * dt * (p - pa), -self.i_limit_t, self.i_limit_t)
                er = quat_log(quat_mul(quat_conj(qa), q))
                ir = np.clip(ir + self.ki_r * dt * er, -self.i_limit_r, self.i_limit_r)
                self.integral[side] = (it, ir)
                pt = pt + it
                qt = quat_mul(qt, quat_exp(ir))
            out[name] = [*map(float, pt), *map(float, qt / np.linalg.norm(qt))]
            f = self.fingers_des(side, t)
            for n, v in zip(self.plan[f"{side}_finger_names"], f):
                out[str(n)] = float(v)
        for n in self.names:
            if n not in out:
                out[n] = 0.0
        return out
