import mujoco as mj
import numpy as np
from grasp import BODIES, Reference, extension, quat, rotation, solve
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp
from track import limited, path, smooth_rot


def squeeze(m: mj.MjModel, grip: np.ndarray, force: float) -> np.ndarray:
    d = mj.MjData(m)
    d.qpos[7:36] = grip
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    jac = np.empty((3, m.nv))
    torques = np.zeros(22)
    for body, point, direction in [
        (8, [0.003, 0.02, 0.044], [0, -1, 0]),
        (14, [-0.009, -0.02, 0.044], [0.18, 1, 0]),
        (19, [0.021, -0.02, 0.034], [0.1, 0.24, 0.1]),
    ]:
        mj.mj_jac(m, d, jac, None, np.array(point), body)
        torques += jac[:, 12:34].T @ direction
    return np.clip(grip[7:] + force * torques / m.actuator_gainprm[:22, 0], *m.actuator_ctrlrange[:22].T)


class Plan:
    def __init__(self, ref: Reference):
        grip, pts = solve(ref)
        phase = -0.15
        entry = extension(ref, grip, phase)
        frame = ref.basis[0] * Rotation.from_rotvec([0, phase, 0])
        self.start = np.r_[frame.apply(grip[:3]) + ref.p[0], quat(frame * rotation(grip[3:7])), entry[7:]]
        hold = squeeze(ref.model, grip, 4.0)
        bounds = ref.model.actuator_ctrlrange[:22].T
        self.palm = rotation(grip[3:7])
        self.grip = grip
        self.r0 = Rotation.from_rotvec([0, ref.spin[0], 0])
        f = np.arange(len(ref.p))
        spin = np.deg2rad(
            np.interp(
                f, [0, 40, 120, 180, 240, 300, 350, 410, 500, 599], [8, 2, 0, -6, -20, -35, -24, -41, -46, -49]
            )
        )
        extend = np.interp(
            f, [9, 16, 356, 383, 400, 416, 440, 500, 540, 599], [1, 0, 0, 0.64, 0.6, 0.36, 0.6, 0.6, 0.68, 0.75]
        )
        self.fingers = np.clip(hold + extend[:, None] * (entry[7:] - grip[7:]), *bounds)
        d = mj.MjData(ref.model)
        d.qpos[7:36] = entry
        mj.mj_kinematics(ref.model, d)
        pts = pts + np.where(f > 350, extend, 0)[:, None, None] * (d.xpos[BODIES] - pts)
        pivot = np.interp(f, [0, 50, 120, 220, 300, 360, 430, 540], [0, 4, 6, 20, 27, 20, 20, 25])[:, None]
        center = pivot * np.array([0.001, 0.0, -0.00015])
        orient, pos, ring = path(ref, pts, phase, spin, center)
        pos += np.clip(1 - np.abs(f - 10) / 10, 0, 1)[:, None] * ref.basis.apply([0.030, 0.014, 0])
        rot = smooth_rot(orient, 2.2)
        self.pos = gaussian_filter1d(pos, 2, axis=0)
        self.ref = ref
        self.servo_path(f, rot, ring)

    def servo_path(self, f, rot, ring):
        # Lead the damped wrist servo by its velocity and acceleration terms.
        wrist = self.pos + rot.apply(self.grip[:3])
        vel = np.gradient(wrist, axis=0) * 30
        acc = np.gradient(vel, axis=0) * 30
        step = (rot[1:] * rot[:-1].inv()).as_rotvec() * 30
        omega = np.vstack([step, step[-1]])
        alpha = np.gradient(omega, axis=0) * 30
        ticks = np.arange(5991) / 10
        self.feed = CubicSpline(f, wrist + 0.22 * vel + 0.012 * acc)(ticks)
        self.lead = CubicSpline(f, 0.22 * omega + 0.012 * alpha)(ticks)
        self.orient = Slerp(f, rot)(ticks)
        self.ring = Slerp(f, smooth_rot(ring, 1.8))(ticks)


class Controller:
    def __init__(self, plan: Plan):
        self.plan = plan
        self.corr = np.zeros(3)
        self.shift = np.zeros(3)

    def command(self, f: dict) -> np.ndarray:
        p = self.plan
        robot = np.asarray(f["robot_q"])
        obj = np.asarray(f["bodies"]["object_ring"])
        base = rotation(robot[3:7]) * p.palm.inv()
        ring = rotation(obj[3:7]) * p.r0
        rel = base.inv() * ring
        t = f["tick"]
        i = min(round(t / 10), 599)
        center = base.inv().apply(obj[:3] - robot[:3]) + p.grip[:3]
        error = ((p.orient[t] * rel).inv() * p.ring[t]).as_rotvec()
        adjust = rel.apply(error - limited(error, 0.245 if t < 4250 else 0.335))
        self.corr += 0.115 * (adjust - self.corr)
        corr = Rotation.from_rotvec(self.corr)
        lever = p.grip[:3] - [0.005, 0, 0.015]
        shift = corr.apply(lever) - lever
        off = p.pos[i] + p.orient[t].apply(corr.apply(center - lever) + lever) - p.ref.p[i]
        shift -= p.orient[t].inv().apply(off - limited(off, 0.029 if t < 4250 else 0.036))
        self.shift += 0.115 * (limited(shift, 0.2) - self.shift)
        pos = p.feed[t] + p.orient[t].apply(self.shift)
        pos[2] += 0.002
        r = Rotation.from_rotvec(limited(p.lead[t], 2.98)) * p.orient[t] * corr * p.palm
        return np.r_[pos, quat(r), p.fingers[i]]
