"""Plan construction (IK result -> timed wrist/finger targets with servo feedforward) and a local MuJoCo
replica of the evaluation physics (UniSim floating-root PD servo on each wrist carriage) for offline tuning."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R, Slerp

FPS = 30.0


def quat_xyzw(q):
    q = np.asarray(q)
    return np.concatenate([q[..., 1:], q[..., :1]], -1)


def quat_wxyz(q):
    q = np.asarray(q)
    return np.concatenate([q[..., 3:], q[..., :3]], -1)


class Plan:
    """Per-hand reference trajectory sampled at 30 Hz, evaluated at any time with feedforward lead."""

    def __init__(self, sides, pos, quat, fingers, servo, mass, inertia, finger_offset=None, ff=1.0):
        self.sides = sides
        self.finger_lead = 0.0
        self.T = len(next(iter(pos.values())))
        self.t = np.arange(self.T) / FPS
        self.pos, self.quat, self.fingers = pos, quat, fingers
        self.servo, self.mass, self.inertia, self.ff = servo, mass, inertia, ff
        self.finger_offset = finger_offset or {s: np.zeros_like(fingers[s]) for s in sides}
        self.slerp = {}
        self.vel, self.acc, self.omega, self.alpha = {}, {}, {}, {}
        for s in sides:
            q = quat[s].copy()
            for i in range(1, len(q)):
                if np.dot(q[i], q[i - 1]) < 0:
                    q[i] = -q[i]
            self.quat[s] = q
            rot = R.from_quat(quat_xyzw(q))
            self.slerp[s] = Slerp(self.t, rot)
            p = pos[s]
            v = np.gradient(p, 1 / FPS, axis=0)
            self.vel[s] = v
            self.acc[s] = np.gradient(v, 1 / FPS, axis=0)
            # body-frame angular velocity: log(R_i^T R_{i+1}) * fps, centered
            rv = (rot[:-1].inv() * rot[1:]).as_rotvec() * FPS
            w = np.vstack([rv[:1], 0.5 * (rv[:-1] + rv[1:]), rv[-1:]])
            self.omega[s] = w
            self.alpha[s] = np.gradient(w, 1 / FPS, axis=0)

    def _interp(self, arr, t):
        t = np.clip(t, 0, self.t[-1])
        return np.stack([np.interp(t, self.t, arr[:, k]) for k in range(arr.shape[1])], -1)

    def targets(self, side, t, lead=0.0):
        """Return wrist target pose [x,y,z,qw,qx,qy,qz] and finger targets at time t."""
        sv = self.servo[f"{side}_wrist_joint"]
        te = t + lead
        p = self._interp(self.pos[side], te)
        v = self._interp(self.vel[side], te)
        a = self._interp(self.acc[side], te)
        rot = self.slerp[side](np.clip(te, 0, self.t[-1]))
        w = self._interp(self.omega[side], te)
        al = self._interp(self.alpha[side], te)
        ff = self.ff if 0 < te < self.t[-1] else 0.0
        pt = p + ff * (sv["kd_translation"] * v + self.mass[side] * a) / sv["kp_translation"]
        rt = rot * R.from_rotvec(ff * (sv["kd_rotation"] * w + self.inertia[side] * al) / sv["kp_rotation"])
        x, y, z, ww = rt.as_quat()
        fing = self._interp(self.fingers[side] + self.finger_offset[side], te + self.finger_lead)
        return np.r_[pt, ww, x, y, z], fing


class LocalSim:
    """Plain-MuJoCo replica: PD wrench on the carriage body as in UniSim's FloatingRootServo."""

    def __init__(self, scene_xml, semantics, initial_object_state):
        self.m = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.d = mujoco.MjData(self.m)
        self.sem = semantics
        self.init_obj = initial_object_state
        self.servo = semantics["pose_servos"]
        m = self.m
        self.wrist_q = {s: m.jnt_qposadr[m.joint(f"{s}_wrist_joint").id] for s in ("left", "right")}
        self.wrist_v = {s: m.jnt_dofadr[m.joint(f"{s}_wrist_joint").id] for s in ("left", "right")}
        self.carriage = {s: m.body(f"{s}_wrist_carriage").id for s in ("left", "right")}
        self.act = {}
        for s in ("left", "right"):
            fj = semantics["hands"][s]["fingers"]["joints"]
            self.act[s] = np.array([m.actuator(f"{j}_ctrl").id for j in fj])
        self.fq = {s: np.array([m.jnt_qposadr[m.joint(j).id] for j in semantics["hands"][s]["fingers"]["joints"]])
                   for s in ("left", "right")}

    def subtree_mass(self, side):
        return float(self.m.body_subtreemass[self.carriage[side]])

    def reset(self, init_robot):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        for name, val in self.init_obj["object_roots"].items():
            j = m.joint(f"object_{name}_free").id
            d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 7] = val
        self.target = {}
        for s in ("left", "right"):
            pose, fing = init_robot[s]
            d.qpos[self.wrist_q[s]:self.wrist_q[s] + 7] = pose
            d.qpos[self.fq[s]] = fing
            d.ctrl[self.act[s]] = fing
            self.target[s] = np.asarray(pose, float)
        mujoco.mj_forward(m, d)

    def set_targets(self, side, pose, fingers):
        self.target[side] = np.asarray(pose, float)
        self.d.ctrl[self.act[side]] = fingers

    def step(self):
        m, d = self.m, self.d
        for s, sv in self.servo.items():
            side = s.split("_")[0]
            qa, va = self.wrist_q[side], self.wrist_v[side]
            pos, quat = d.qpos[qa:qa + 3], d.qpos[qa + 3:qa + 7] / np.linalg.norm(d.qpos[qa + 3:qa + 7])
            tgt = self.target[side]
            f = sv["kp_translation"] * (tgt[:3] - pos) - sv["kd_translation"] * d.qvel[va:va + 3]
            rel = R.from_quat(quat_xyzw(quat)).inv() * R.from_quat(quat_xyzw(tgt[3:7]))
            tq = sv["kp_rotation"] * rel.as_rotvec() - sv["kd_rotation"] * d.qvel[va + 3:va + 6]
            tw = R.from_quat(quat_xyzw(quat)).apply(tq)
            d.xfrc_applied[self.carriage[side]] = np.r_[f, tw]
        mujoco.mj_step(m, d)
