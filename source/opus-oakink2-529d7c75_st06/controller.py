"""Reference-tracking controller: IK plan + servo-inverse feedforward + slow integral feedback on the wrist.

The plan (wrist pose and finger joints per 30 Hz reference frame) comes from retarget.py. At each control tick
the wrist pose target is the planned pose shifted by the force the pose servo needs to produce the planned
acceleration and to cancel its own damping, plus an integral term on the observed wrist error.
"""
import numpy as np
import mujoco
from scipy.signal import savgol_filter

from retarget import quat_to_mat, mat_to_quat


def quat_log(q):
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, np.asarray(q, float) / np.linalg.norm(q), 1.0)
    return v


def quat_exp(w):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, w / (np.linalg.norm(w) + 1e-12), np.linalg.norm(w)) if np.linalg.norm(w) > 1e-12 \
        else q.__setitem__(0, 1.0)
    return q


def quat_mul(a, b):
    r = np.zeros(4)
    mujoco.mju_mulQuat(r, np.asarray(a, float), np.asarray(b, float))
    return r


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


class Plan:
    """Time-parameterized wrist pose (pos, quat) and finger joints with derivatives (body-frame angular)."""

    def __init__(self, time_s, poses, fingers, smooth=7):
        self.t = np.asarray(time_s, float)
        dt = self.t[1] - self.t[0]
        quats = poses[:, 3:].copy()
        for i in range(1, len(quats)):
            if np.dot(quats[i], quats[i - 1]) < 0:
                quats[i] = -quats[i]
        pos = poses[:, :3]
        w = smooth if smooth % 2 else smooth + 1
        self.pos = savgol_filter(pos, w, 3, axis=0)
        self.vel = savgol_filter(pos, w, 3, deriv=1, delta=dt, axis=0)
        self.acc = savgol_filter(pos, w, 3, deriv=2, delta=dt, axis=0)
        self.quat = quats
        # body-frame angular velocity from finite differences of the rotation
        om = np.zeros((len(quats), 3))
        for i in range(len(quats) - 1):
            om[i] = quat_log(quat_mul(quat_conj(quats[i]), quats[i + 1])) / dt
        om[-1] = om[-2]
        om = np.vstack([om[:1], 0.5 * (om[1:] + om[:-1])])[:len(quats)]
        self.omega = savgol_filter(om, w, 2, axis=0)
        self.alpha = savgol_filter(om, w, 2, deriv=1, delta=dt, axis=0)
        self.fingers = np.asarray(fingers, float)

    def sample(self, time):
        t = np.clip(time, self.t[0], self.t[-1])
        i = int(min(np.searchsorted(self.t, t, side="right") - 1, len(self.t) - 2))
        a = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        lerp = lambda x: (1 - a) * x[i] + a * x[i + 1]
        q0, q1 = self.quat[i], self.quat[i + 1]
        q = quat_mul(q0, quat_exp(a * quat_log(quat_mul(quat_conj(q0), q1))))
        return dict(pos=lerp(self.pos), vel=lerp(self.vel), acc=lerp(self.acc), quat=q,
                    omega=lerp(self.omega), alpha=lerp(self.alpha), fingers=lerp(self.fingers))


class WristServoInverse:
    def __init__(self, servo, mass, inertia, ki_pos=2.0, ki_rot=1.0, i_limit=0.03):
        self.kp_t, self.kd_t = servo["kp_translation"], servo["kd_translation"]
        self.kp_r, self.kd_r = servo["kp_rotation"], servo["kd_rotation"]
        self.mass, self.inertia = mass, np.asarray(inertia, float)
        self.ki_pos, self.ki_rot, self.i_limit = ki_pos, ki_rot, i_limit
        self.int_pos = np.zeros(3)
        self.int_rot = np.zeros(3)

    def target(self, ref, observed_pose=None, observed_ref=None, dt=0.0):
        """ref: plan sample at the time the target will act; observed_ref: plan sample matching the observation."""
        if observed_pose is not None and observed_ref is not None and dt > 0:
            e = observed_ref["pos"] - observed_pose[:3]
            self.int_pos = np.clip(self.int_pos + self.ki_pos * e * dt, -self.i_limit, self.i_limit)
            er = quat_log(quat_mul(quat_conj(observed_pose[3:]), observed_ref["quat"]))
            self.int_rot = np.clip(self.int_rot + self.ki_rot * er * dt, -0.15, 0.15)
        ff = (self.mass * ref["acc"] + self.kd_t * ref["vel"]) / self.kp_t
        pos = ref["pos"] + ff + self.int_pos
        tau = (self.inertia * ref["alpha"] + self.kd_r * ref["omega"]) / self.kp_r  # body frame
        quat = quat_mul(ref["quat"], quat_exp(tau + self.int_rot))
        return np.concatenate([pos, quat / np.linalg.norm(quat)])


def kabsch(src, dst, w):
    """Weighted rigid transform (R, p) minimizing sum w ||R src + p - dst||^2."""
    w = np.asarray(w, float) / np.sum(w)
    cs, cd = w @ src, w @ dst
    H = ((src - cs) * w[:, None]).T @ (dst - cd)
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cd - R @ cs


def pose_to_rt(pose):
    return quat_to_mat(pose[3:7]), np.asarray(pose[:3], float)


def rt_to_pose(R, p):
    return np.concatenate([p, mat_to_quat(R)])


class GraspCorrector:
    """Chooses the wrist pose that best places the grasped tongs on their reference while keeping the robot hand
    keypoints within a budget of the human reference.

    Grasp transform G (part frames in the wrist frame) is estimated online from observed wrist and object poses and
    low-pass filtered. Points: tongs surface samples (tip region weighted by `tip_weight`) and the 21 robot
    keypoints in the wrist frame (from the IK plan)."""

    def __init__(self, part_points, tip_masks, kp_budget=0.027, tip_budget=0.019, tau=0.25):
        self.part_points = part_points     # name -> (N,3) points in the part frame
        self.tip_masks = tip_masks         # name -> (N,) bool
        self.kp_budget, self.tip_budget = kp_budget, tip_budget
        self.tau = tau
        self.G = {}                        # name -> (R, p) part pose in wrist frame (filtered)

    def update(self, wrist_pose, part_poses, dt):
        Rw, pw = pose_to_rt(wrist_pose)
        for name, pose in part_poses.items():
            Rp, pp = pose_to_rt(pose)
            Rg, pg = Rw.T @ Rp, Rw.T @ (pp - pw)
            if name not in self.G:
                self.G[name] = (Rg, pg)
                continue
            R0, p0 = self.G[name]
            a = min(1.0, dt / self.tau)
            dR = R0.T @ Rg
            w = quat_log(mat_to_quat(dR)) * a
            self.G[name] = (R0 @ quat_to_mat(quat_exp(w)), (1 - a) * p0 + a * pg)

    def solve(self, plan_pose, kp_wrist, kp_human, part_refs, obj_weight, tip_weight=4.0):
        """plan_pose: IK wrist pose; kp_wrist (21,3) robot keypoints in wrist frame; kp_human (21,3) world;
        part_refs: name -> reference world pose. Returns corrected wrist pose."""
        weights = obj_weight if isinstance(obj_weight, dict) else {k: obj_weight for k in part_refs}
        part_refs = {k: v for k, v in part_refs.items() if weights.get(k, 0) > 0 and k in self.G}
        if not part_refs:
            return plan_pose
        src_o, dst_o, w_o = [], [], []
        for name, ref in part_refs.items():
            if name not in self.G:
                continue
            Rg, pg = self.G[name]
            pts = self.part_points[name]
            Rr, pr = pose_to_rt(ref)
            src_o.append(pts @ Rg.T + pg); dst_o.append(pts @ Rr.T + pr)
            w_o.append(weights[name] * np.where(self.tip_masks[name], tip_weight, 1.0) / len(pts))
        src_o, dst_o, w_o = np.vstack(src_o), np.vstack(dst_o), np.concatenate(w_o)
        tips = [4, 8, 12, 16, 20]

        def fit(lam):
            w_h = np.full(21, lam / 21.0); w_h[tips] *= 2
            R, p = kabsch(np.vstack([src_o, kp_wrist]), np.vstack([dst_o, kp_human]),
                          np.concatenate([w_o, w_h]))
            e = np.linalg.norm(kp_wrist @ R.T + p - kp_human, axis=1)
            return R, p, e.mean() <= self.kp_budget and e[tips].mean() <= self.tip_budget

        lo, hi = 0.05, 200.0
        R, p, ok = fit(lo)
        if ok:
            return rt_to_pose(R, p)
        Rh, ph, ok = fit(hi)
        if not ok:
            return plan_pose
        for _ in range(14):
            mid = np.sqrt(lo * hi)
            R, p, ok = fit(mid)
            if ok:
                hi, Rh, ph = mid, R, p
            else:
                lo = mid
        return rt_to_pose(Rh, ph)
