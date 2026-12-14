"""Open-loop playback of the IK plan with inverse-dynamics feedforward for the free-wrist pose servo.

The pose servo is a spring-damper on absolute velocity: F = kp (x_t - x) - kd v. To make the wrist follow the
reference x_r(t), the target is x_t = x_r + (M a_r + kd v_r) / kp (and the rotational analogue in the body frame).
Finger targets are the IK joint positions plus a grasp-closure bias on the flexion joints of the grasping hand.
"""
import numpy as np
import mujoco
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp


def quat_log_local(q0, q1):
    """Body-frame rotation vector taking q0 to q1 (wxyz)."""
    r = Rotation.from_quat(q0, scalar_first=True).inv() * Rotation.from_quat(q1, scalar_first=True)
    return r.as_rotvec()


class WristTrack:
    """Smoothed reference wrist trajectory with velocity / acceleration, sampled at any time."""

    def __init__(self, t, poses, sigma=1.0):
        self.t = t
        pos = gaussian_filter1d(poses[:, :3], sigma, axis=0, mode="nearest") if sigma > 0 else poses[:, :3]
        quats = poses[:, 3:].copy()
        for i in range(1, len(quats)):
            if np.dot(quats[i], quats[i - 1]) < 0:
                quats[i] *= -1
        rot = Rotation.from_quat(quats, scalar_first=True)
        # smooth rotation in the tangent space around frame 0
        rv = (rot[0].inv() * rot).as_rotvec()
        if sigma > 0:
            rv = gaussian_filter1d(rv, sigma, axis=0, mode="nearest")
        rot = rot[0] * Rotation.from_rotvec(rv)
        self.pos, self.rot = pos, rot
        dt = np.diff(t)
        vel = np.gradient(pos, t, axis=0)
        acc = np.gradient(vel, t, axis=0)
        w = np.zeros((len(t), 3))
        w_mid = np.array([(rot[i].inv() * rot[i + 1]).as_rotvec() / dt[i] for i in range(len(t) - 1)])
        w[1:-1] = 0.5 * (w_mid[1:] + w_mid[:-1])
        w[0], w[-1] = w_mid[0], w_mid[-1]
        alpha = np.gradient(w, t, axis=0)
        self.vel, self.acc, self.w, self.alpha = vel, acc, w, alpha
        self.slerp = Slerp(t, rot)

    def sample(self, time):
        time = float(np.clip(time, self.t[0], self.t[-1]))
        f = lambda a: np.array([np.interp(time, self.t, c) for c in a.T])
        return f(self.pos), self.slerp(time), f(self.vel), f(self.acc), f(self.w), f(self.alpha)


class Controller:
    def __init__(self, model, plan, servos, params):
        self.p = params
        self.t = plan["time_s"]
        self.sides = plan["sides"]
        self.tracks, self.fingers, self.fnames = {}, {}, {}
        self.mass, self.inertia = {}, {}
        for side in self.sides:
            self.tracks[side] = WristTrack(self.t, plan[f"{side}_wrist"], params.get("sigma", 1.0))
            f = plan[f"{side}_fingers"].copy()
            if params.get("finger_sigma", 0) > 0:
                f = gaussian_filter1d(f, params["finger_sigma"], axis=0, mode="nearest")
            self.fingers[side] = f + plan.get(f"{side}_bias", 0.0)
            self.fnames[side] = list(plan[f"{side}_finger_names"])
            body = model.body(f"{side}_wrist_carriage").id
            self.mass[side] = float(model.body_subtreemass[body])
            self.inertia[side] = np.diag(model.body_inertia[body]) + params.get("extra_inertia", 0.004) * np.eye(3)
        self.servos = servos

    def set_object_reference(self, ref_poses, gates):
        """ref_poses: part -> (pos [T,3], wxyz [T,4]); gates: side -> (part name, gate [T]) for the object-relative
        correction of each hand."""
        self.ref_poses, self.gates = ref_poses, gates
        self.filtered = {}

    def correction(self, side, time, obs, key=None):
        """Rigid world transform (R, p_act, p_ref) moving the hand with the observed object error, weighted by gate."""
        if obs is None or side not in getattr(self, "gates", {}):
            return None
        part, gate = self.gates[side]
        g = float(np.interp(time, self.t, gate))
        if g <= 0 or part not in obs:
            return None
        pos, quat = self.ref_poses[part]
        k = float(np.clip(np.interp(time, self.t, np.arange(len(self.t))), 0, len(self.t) - 1))
        i0 = int(np.floor(k)); i1 = min(i0 + 1, len(self.t) - 1); f = k - i0
        p_ref = (1 - f) * pos[i0] + f * pos[i1]
        r_ref = Slerp([0, 1], Rotation.from_quat(np.stack([quat[i0], quat[i1]]), scalar_first=True))(f)
        p_act, q_act = np.asarray(obs[part][:3]), np.asarray(obs[part][3:7])
        r_err = Rotation.from_quat(q_act, scalar_first=True) * r_ref.inv()
        rv = r_err.as_rotvec()
        max_rot = np.radians(self.p.get("corr_max_rot_deg", 15.0))
        if np.linalg.norm(rv) > max_rot:
            rv *= max_rot / np.linalg.norm(rv)
        return g * self.p.get("corr_gain", 1.0), Rotation.from_rotvec(rv), p_act, p_ref

    def observe_wrist(self, key, side, time_obs, x_obs, dt):
        """Integral action on the wrist position: accumulates the tracking error of the observed wrist (per episode
        `key`), removing the steady-state offset of the pose servo."""
        ki = self.p.get("wrist_ki", 0.0)
        if ki <= 0:
            return
        integ = getattr(self, "integ", {})
        self.integ = integ
        x_ref = self.tracks[side].sample(time_obs)[0]
        e = integ.get((key, side), np.zeros(3)) + ki * dt * (x_ref - np.asarray(x_obs))
        lim = self.p.get("wrist_i_max_m", 0.02)
        integ[(key, side)] = np.clip(e, -lim, lim)

    def wrist_target(self, side, time, obs=None, key=None):
        s = self.servos[f"{side}_wrist_joint"]
        x, r, v, a, w, al = self.tracks[side].sample(time)
        x = x + getattr(self, "integ", {}).get((key, side), 0.0)
        c = self.correction(side, time, obs)
        if c is not None:
            g, re, p_act, p_ref = c
            x_new = re.apply(x - p_ref) + p_act
            dx = x_new - x
            max_shift = self.p.get("corr_max_shift_m", 0.02)
            if np.linalg.norm(dx) > max_shift:
                dx *= max_shift / np.linalg.norm(dx)
            x = x + g * dx
            r = Rotation.from_rotvec(g * re.as_rotvec()) * r
        for lift in self.p.get("approach_lift", []):  # trapezoidal world-frame offset during a pre-grasp approach
            if lift["side"] == side:
                t0, t1, t2, t3 = lift["t"]
                h = np.interp(time, [t0, t1, t2, t3], [0, 1, 1, 0])
                x = x + h * np.asarray(lift["offset_m"])
        ff = self.p.get("ff", 1.0)
        xt = x + ff * (self.mass[side] * a + s["kd_translation"] * v) / s["kp_translation"]
        tau = self.inertia[side] @ al + np.cross(w, self.inertia[side] @ w) + s["kd_rotation"] * w
        rt = r * Rotation.from_rotvec(ff * tau / s["kp_rotation"])
        q = rt.as_quat(scalar_first=True)
        return [*xt.tolist(), *(q / np.linalg.norm(q)).tolist()]

    def finger_targets(self, side, time):
        time = float(np.clip(time, self.t[0], self.t[-1]))
        f = self.fingers[side]
        return {n: float(np.interp(time, self.t, f[:, i])) for i, n in enumerate(self.fnames[side])}

    def initial(self, side):
        pose = self.tracks[side]
        q = pose.rot[0].as_quat(scalar_first=True)
        return [*pose.pos[0].tolist(), *q.tolist()]
