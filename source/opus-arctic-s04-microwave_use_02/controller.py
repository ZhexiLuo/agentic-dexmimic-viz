"""Closed-loop tracking controller that plays the IK plan through the bench's servos.

Wrist (pose servo, F = kp (x* - x) - kd v): the target is the planned pose plus a feed-forward lead that cancels the
servo's velocity damping and the carriage inertia (x* = x_ref + kd/kp v_ref + M/kp a_ref; the same on rotation), plus a
slow, clamped integral of the measured wrist tracking error that cancels static loads (e.g. the weight of the
microwave resting on the right palm while it is lifted).
Fingers (position servos): planned joints, with a small extra flexion on the contact phases (`squeeze`).
"""
import numpy as np

from plan_math import quat_mul, quat_conj, quat_exp, quat_log, slerp_series


class Reference:
    """30 Hz plan resampled at arbitrary times with velocity / acceleration estimates."""

    def __init__(self, time_s, wrist, fingers, extras=None):
        self.extras = extras or {}
        self.t = np.asarray(time_s, float)
        self.dt = float(self.t[1] - self.t[0])
        self.wrist = {s: np.asarray(w, float) for s, w in wrist.items()}
        self.fingers = {s: np.asarray(f, float) for s, f in fingers.items()}
        self.vel, self.acc, self.omega, self.alpha = {}, {}, {}, {}
        for s, w in self.wrist.items():
            p = w[:, :3]
            v = np.gradient(p, self.dt, axis=0)
            self.vel[s] = smooth(v, 3)
            self.acc[s] = smooth(np.gradient(self.vel[s], self.dt, axis=0), 3)
            q = w[:, 3:]
            om = np.zeros_like(p)
            for k in range(len(q) - 1):  # world angular velocity
                om[k] = quat_log(quat_mul(q[k + 1], quat_conj(q[k]))) / self.dt
            om[-1] = om[-2]
            om = 0.5 * (om + np.vstack([om[:1], om[:-1]]))
            self.omega[s] = smooth(om, 3)
            self.alpha[s] = smooth(np.gradient(self.omega[s], self.dt, axis=0), 3)

    def index(self, t):
        x = np.clip(t / self.dt, 0, len(self.t) - 1)
        i = int(min(np.floor(x), len(self.t) - 2))
        return i, x - i

    def sample(self, side, t):
        i, a = self.index(t)
        lerp = lambda arr: (1 - a) * arr[side][i] + a * arr[side][i + 1]
        w = self.wrist[side]
        q = slerp_series(w[i, 3:], w[i + 1, 3:], a)
        return dict(pos=(1 - a) * w[i, :3] + a * w[i + 1, :3], quat=q, vel=lerp(self.vel), acc=lerp(self.acc),
                    omega=lerp(self.omega), alpha=lerp(self.alpha), fingers=lerp(self.fingers))


def smooth(x, half):
    if half <= 0:
        return x
    k = np.ones(2 * half + 1) / (2 * half + 1)
    pad = np.pad(x, ((half, half), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(x.shape[1])], axis=1)


FLEX = {0: [2, 4], 1: [5, 7, 8], 2: [9, 11, 12], 3: [13, 15, 16], 4: [18, 20, 21]}


def support_force(ref, side, t, cfg):
    """World force (N) this hand should exert on the object: the reference object's m (a - g) shared among the
    hands in proportion to how much each lies under the object; only while the reference object is lifted."""
    ex = ref.extras
    if "load" not in ex:
        return np.zeros(3)
    i, a = ref.index(t + cfg["load_lead"])
    zref = (1 - a) * ex["obj_z"][i] + a * ex["obj_z"][i + 1]
    lift = np.clip((zref - ex["obj_z"][0] - 0.004) / 0.02, 0.0, 1.0)
    if lift <= 0:
        return np.zeros(3)
    key = "share" if "share" in ex else "support"
    sup = {s: (1 - a) * ex[key][s][i] + a * ex[key][s][i + 1] for s in ex[key]}
    tot = sum(sup.values())
    if tot < 0.05:
        return np.zeros(3)
    load = (1 - a) * ex["load"][i] + a * ex["load"][i + 1]
    return lift * cfg["load_gain"] * load * sup[side] / tot


def squeeze_fingers(ref, side, t, fingers, cfg):
    ex = ref.extras
    if cfg["squeeze"] <= 0 or "near" not in ex:
        return fingers
    i, a = ref.index(t)
    near = (1 - a) * ex["near"][side][i] + a * ex["near"][side][i + 1]
    out = fingers.copy()
    for f in range(5):
        w = np.clip((cfg["near_m"] - near[f]) / 0.01, 0.0, 1.0)
        out[FLEX[f]] += w * cfg["squeeze"]
    return out


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class WristServoModel:
    def __init__(self, servo):
        self.kp, self.kd = servo["kp_translation"], servo["kd_translation"]
        self.kpr, self.kdr = servo["kp_rotation"], servo["kd_rotation"]
        # Critically damped design of the bench servo: kd = 2 sqrt(kp M).
        self.mass = self.kd ** 2 / (4 * self.kp)
        self.inertia = self.kdr ** 2 / (4 * self.kpr)


class Controller:
    def __init__(self, ref, servos, sides, cfg):
        self.ref, self.sides, self.cfg = ref, sides, cfg
        self.servo = {s: WristServoModel(servos[s]) for s in sides}
        self.ipos = {s: np.zeros(3) for s in sides}
        self.irot = {s: np.zeros(3) for s in sides}
        self.follow_g = {s: 0.0 for s in sides}
        self.door_g = {s: 0.0 for s in sides}
        self.adapted = {s: np.zeros(3) for s in sides}

    def clamp(self, side, t):
        """Inward squeeze direction x weight of the bimanual clamp phases (precomputed from the reference)."""
        ex = self.ref.extras
        if "clamp" not in ex:
            return np.zeros(3)
        i, a = self.ref.index(t)
        w = (1 - a) * ex["clamp"][i] + a * ex["clamp"][i + 1]
        dvec = (1 - a) * ex["clamp_dir"][side][i] + a * ex["clamp_dir"][side][i + 1]
        n = np.linalg.norm(dvec)
        return np.zeros(3) if n < 1e-6 else w * dvec / n

    def contact_weight(self, side, t):
        ex = self.ref.extras
        if "near" not in ex:
            return 0.0
        i, a = self.ref.index(t)
        near = ((1 - a) * ex["near"][side][i] + a * ex["near"][side][i + 1]).min()
        return float(np.clip((self.cfg["follow_near_m"] - near) / 0.02, 0.0, 1.0))

    def object_follow(self, side, t, r, obj, dt):
        """Re-anchor the reference wrist pose to the measured object pose (partially, while in contact)."""
        ex = self.ref.extras
        target_g = self.cfg["follow"] * self.contact_weight(side, t)
        g = self.follow_g[side]
        g += np.clip(target_g - g, -dt / 0.3, dt / 0.3)
        self.follow_g[side] = g
        if obj is None or g <= 1e-4 or "obj_pos" not in ex:
            return r["pos"], r["quat"]
        i, a = self.ref.index(t)
        op = (1 - a) * ex["obj_pos"][i] + a * ex["obj_pos"][i + 1]
        oq = slerp_series(ex["obj_quat"][i], ex["obj_quat"][i + 1], a)
        dq = quat_mul(obj[3:], quat_conj(oq))
        dv = quat_log(dq)
        if np.linalg.norm(dv) > 0.6 or np.linalg.norm(obj[:3] - op) > 0.15:  # object lost: do not chase it
            return r["pos"], r["quat"]
        Rd = quat_mat(dq)
        p_new = Rd @ (r["pos"] - op) + obj[:3]
        pos = r["pos"] + g * (p_new - r["pos"])
        quat = quat_mul(quat_exp(g * dv), r["quat"])
        return pos, quat

    def door_follow(self, side, t, r, hinge, dt):
        """Rotate the reference wrist pose about the (reference) hinge axis by a fraction of the measured door-angle
        error while this hand's fingertips are at the door, so the fingers stay engaged with the door handle."""
        ex, c = self.ref.extras, self.cfg
        if hinge is None or "door_near" not in ex or c.get("door_follow", 0.0) <= 0:
            return r["pos"], r["quat"]
        i, a = self.ref.index(t)
        near = (1 - a) * ex["door_near"][side][i] + a * ex["door_near"][side][i + 1]
        w = c["door_follow"] * float(np.clip((c.get("door_near_m", 0.03) - near) / 0.015, 0.0, 1.0))
        g = self.door_g[side]
        g += np.clip(w - g, -dt / 0.2, dt / 0.2)
        self.door_g[side] = g
        if g <= 1e-4:
            return r["pos"], r["quat"]
        th_ref = (1 - a) * ex["hinge_ref"][i] + a * ex["hinge_ref"][i + 1]
        # The hand's door angle may lead the measured door by at most door_lead (pull / push spring), and is the
        # reference angle otherwise.
        lead = c.get("door_lead", 0.25)
        err = float(np.clip(th_ref, hinge - lead, hinge + lead) - th_ref)
        err = float(np.clip(err, -c.get("door_max", 0.6), c.get("door_max", 0.6)))
        op = (1 - a) * ex["obj_pos"][i] + a * ex["obj_pos"][i + 1]
        oq = slerp_series(ex["obj_quat"][i], ex["obj_quat"][i + 1], a)
        Rb = quat_mat(oq)
        axis = Rb @ ex["hinge_axis"]
        pivot = op + Rb @ ex["hinge_pos"]
        rv = axis * (g * err)
        dq = quat_exp(rv)
        pos = quat_mat(dq) @ (r["pos"] - pivot) + pivot
        return pos, quat_mul(dq, r["quat"])

    def wrist_target(self, side, t, measured, dt, obj=None, hinge=None):
        c, sv = self.cfg, self.servo[side]
        r = dict(self.ref.sample(side, t + c.get("time_lead", 0.0)))
        r["pos"], r["quat"] = self.object_follow(side, t, r, obj, dt)
        r["pos"], r["quat"] = self.door_follow(side, t, r, hinge, dt)
        self.adapted[side] = (r["pos"] - self.ref.sample(side, t)["pos"])
        lead_p = c["ff"] * (sv.kd / sv.kp * r["vel"] + sv.mass / sv.kp * r["acc"])
        lead_r = c["ff"] * (sv.kdr / sv.kpr * r["omega"] + sv.inertia / sv.kpr * r["alpha"])
        speed = np.linalg.norm(r["vel"])
        gate = float(np.clip(1.0 - speed / c.get("ki_speed", 1e9), 0.0, 1.0))
        if measured is not None and c["ki"] > 0 and gate > 0:
            # Error of the measured wrist against the reference (observation lag makes this a slow loop).
            rm = self.ref.sample(side, max(t - c["meas_delay"], 0.0))
            ep = rm["pos"] + self.adapted[side] - measured[:3]
            er = quat_log(quat_mul(rm["quat"], quat_conj(measured[3:])))
            self.ipos[side] = np.clip(self.ipos[side] + gate * c["ki"] * dt * ep, -c["imax"], c["imax"])
            self.irot[side] = np.clip(self.irot[side] + gate * c["ki_rot"] * dt * er, -c["imax_rot"], c["imax_rot"])
        pos = r["pos"] + lead_p + self.ipos[side] + support_force(self.ref, side, t, c) / sv.kp
        pos = pos + c.get("clamp_m", 0.0) * self.clamp(side, t)
        quat = quat_mul(quat_exp(lead_r + self.irot[side]), r["quat"])
        fingers = squeeze_fingers(self.ref, side, t, r["fingers"], c)
        return np.r_[pos, quat / np.linalg.norm(quat)], fingers
