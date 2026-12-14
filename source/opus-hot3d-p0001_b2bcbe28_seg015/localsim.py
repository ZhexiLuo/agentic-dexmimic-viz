"""Local MuJoCo rollout of a Plan on the task scene (nominal physics, no DR), for fast offline tuning.

Replicates the bench's pose servo (force = kp (x* - x) - kd v at the carriage, body-frame torque
kp_r axis_angle(q^-1 q*) - kd_r w) and the finger position actuators of the task model.
"""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

from retarget import HandKinematics, reference_keypoints, FINGERTIP_INDICES, FINGER_NAMES

SIDES = ("left", "right")


def object_points(model, n=200):
    vid = model.geom("target_visual").dataid[0]
    v = model.mesh_vert[model.mesh_vertadr[vid]:model.mesh_vertadr[vid] + model.mesh_vertnum[vid]]
    g = model.geom("target_visual")
    v = Rotation.from_quat(g.quat, scalar_first=True).apply(v.astype(float)) + g.pos
    idx = np.linspace(0, len(v) - 1, n).astype(int)
    return v[idx]


class LocalSim:
    def __init__(self, task, control_dt=1 / 60, rng_seed=0, force_scale=0.0, gain_scale=1.0):
        self.task = task
        self.m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        self.d = mujoco.MjData(self.m)
        self.dt = self.m.opt.timestep
        self.substeps = int(round(control_dt / self.dt))
        self.control_dt = self.substeps * self.dt
        sem = task.robot.semantics
        self.servos = sem["pose_servos"]
        self.carriage = {s: self.m.body(self.servos[f"{s}_wrist_joint"]["body"]).id for s in SIDES}
        self.free = {s: self.m.joint(f"{s}_wrist_joint") for s in SIDES}
        self.act = {}
        for i in range(self.m.nu):
            j = self.m.joint(int(self.m.actuator_trnid[i, 0])).name
            self.act[j] = i
        self.obj = self.m.body("object_target").id
        self.obj_jnt = self.m.joint("object_target_free")
        self.pts = object_points(self.m)
        self.kin = {s: HandKinematics(self.m, s) for s in SIDES}
        self.rng = np.random.default_rng(rng_seed)
        self.force_scale = force_scale
        self.gain_scale = gain_scale

    def reset(self, init):
        mujoco.mj_resetData(self.m, self.d)
        st = self.task.initial_object_state["object_roots"]["target"]
        a = int(self.obj_jnt.qposadr[0])
        self.d.qpos[a:a + 7] = st
        for s in SIDES:
            qa = int(self.free[s].qposadr[0])
            self.d.qpos[qa:qa + 7] = init[f"{s}_wrist_joint"]
        for j, i in self.act.items():
            self.d.qpos[self.m.joint(j).qposadr[0]] = init[j]
        mujoco.mj_forward(self.m, self.d)
        self.targets = init

    def servo(self):
        self.d.xfrc_applied[:] = 0
        for s in SIDES:
            sv = self.servos[f"{s}_wrist_joint"]
            qa, va = int(self.free[s].qposadr[0]), int(self.free[s].dofadr[0])
            x, q = self.d.qpos[qa:qa + 3], self.d.qpos[qa + 3:qa + 7]
            v, w = self.d.qvel[va:va + 3], self.d.qvel[va + 3:va + 6]
            tgt = self.targets[f"{s}_wrist_joint"]
            f = sv["kp_translation"] * self.gain_scale * (np.array(tgt[:3]) - x) - sv["kd_translation"] * v
            R = Rotation.from_quat(q, scalar_first=True)
            rel = (R.inv() * Rotation.from_quat(tgt[3:], scalar_first=True)).as_rotvec()
            tau = sv["kp_rotation"] * self.gain_scale * rel - sv["kd_rotation"] * w
            b = self.carriage[s]
            self.d.xfrc_applied[b, :3] = f
            self.d.xfrc_applied[b, 3:] = R.apply(tau)

    def run(self, policy, duration, record_hz=30):
        """policy(t, sim) -> targets dict. Returns per-recording-frame metrics."""
        n_ticks = int(round(duration / self.dt))
        rec_stride = int(round(1 / record_hz / self.dt))
        log = {"t": [], "obj_pos": [], "obj_quat": [], "kp": {s: [] for s in SIDES}, "qpos": []}
        force = np.zeros(6)
        for tick in range(n_ticks + 1):
            if tick % rec_stride == 0:
                log["t"].append(tick * self.dt)
                log["obj_pos"].append(self.d.xpos[self.obj].copy())
                log["obj_quat"].append(self.d.xquat[self.obj].copy())
                log["qpos"].append(self.d.qpos.copy())
                for s in SIDES:
                    log["kp"][s].append(self.d.xpos[self.kin[s].bodies].copy())
            if tick == n_ticks:
                break
            if tick % self.substeps == 0:
                self.targets = policy(tick * self.dt, self)
                for j, i in self.act.items():
                    self.d.ctrl[i] = self.targets[j]
            if self.force_scale and tick % 300 == 150:
                force = np.r_[self.rng.normal(size=3) * 2.45 * 0.075, self.rng.normal(size=3) * 7.5 * 3e-4] * self.force_scale
            elif tick % 300 == 160:
                force = np.zeros(6)
            self.servo()
            self.d.xfrc_applied[self.obj] += force
            mujoco.mj_step(self.m, self.d)
        for k in ("t", "obj_pos", "obj_quat", "qpos"):
            log[k] = np.array(log[k])
        for s in SIDES:
            log["kp"][s] = np.array(log["kp"][s])
        return log


def evaluate_log(task, sim, log):
    demo = task.demo
    pos, quat = demo.part_pose("target")
    T = min(len(pos), len(log["t"]))
    Ra = Rotation.from_quat(log["obj_quat"][:T], scalar_first=True)
    Rr = Rotation.from_quat(np.asarray(quat)[:T], scalar_first=True)
    pa = log["obj_pos"][:T][:, None] + np.einsum("tij,nj->tni", Ra.as_matrix(), sim.pts)
    pr = np.asarray(pos)[:T][:, None] + np.einsum("tij,nj->tni", Rr.as_matrix(), sim.pts)
    surf = np.linalg.norm(pa - pr, axis=-1).mean(1)
    ang = np.degrees((Ra * Rr.inv()).magnitude())
    res = {"surf": surf, "ang": ang}
    for s in SIDES:
        ref = reference_keypoints(demo, s)[:T]
        e = np.linalg.norm(log["kp"][s][:T] - ref, axis=-1)
        res[f"{s}_kp"] = e.mean(1)
        res[f"{s}_tip"] = e[:, list(FINGERTIP_INDICES)].mean(1)
    ok = (surf <= 0.05) & (ang <= 30)
    for s in SIDES:
        ok &= (res[f"{s}_kp"] <= 0.04) & (res[f"{s}_tip"] <= 0.03)
    res["ok"] = ok
    return res


def summarize(res):
    keys = ["surf", "ang", "left_kp", "left_tip", "right_kp", "right_tip"]
    s = " ".join(f"{k}={res[k].max():.3f}@{int(res[k].argmax())}" for k in keys)
    bad = np.where(~res["ok"])[0]
    return f"{s} fails={len(bad)} first={bad[:1]}"
