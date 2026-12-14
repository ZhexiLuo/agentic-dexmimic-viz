"""Local MuJoCo replica of the bench rollout (pose servo + finger actuators) used to tune the controller offline.

Not used during evaluation. Applies the same spring-damper pose-servo law as the bench (force on the free-joint
translation, body-frame torque on its rotation), steps the task's scene.xml at its own timestep, and reports per-frame
object surface / orientation errors and hand keypoint errors against the reference on the 30 Hz grid.
Optional crude perturbations (friction / mass scaling, action lag) approximate sim-dr.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

from retarget import human_keypoints, keypoint_bodies, body_mesh

TIP_IDX = [4, 8, 12, 16, 20]


class LocalSim:
    def __init__(self, task, scene_path):
        self.task = task
        self.m = mujoco.MjModel.from_xml_path(str(scene_path))
        self.d = mujoco.MjData(self.m)
        self.demo = task.demo
        self.parts = list(self.demo.part_order)
        self.sides = list(task.hand_sides)
        self.servos = task.robot.semantics["pose_servos"]
        self.kp_ids = {s: [self.m.body(n).id for n in keypoint_bodies(s)] for s in self.sides}
        self.ref_kp = {s: human_keypoints(task, s) for s in self.sides}
        self.surf = {}
        for p in self.parts:
            v = body_mesh(self.m, p)[0]
            idx = np.linspace(0, len(v) - 1, 128).astype(int)
            self.surf[p] = np.asarray(v[idx], float)
        self.ref = {p: self.demo.part_pose(p) for p in self.parts}
        self.obj_q = {p: int(self.m.joint(f"object_{p}_free").qposadr[0]) for p in self.parts}
        self.nominal_friction = self.m.geom_friction.copy()
        self.nominal_mass = self.m.body_mass.copy()
        self.nominal_inertia = self.m.body_inertia.copy()
        self.act = {self.m.actuator(i).name: i for i in range(self.m.nu)}
        self.act_joint = {}
        for i in range(self.m.nu):
            self.act_joint[self.m.joint(self.m.actuator_trnid[i, 0]).name] = i

    def reset(self, init, friction=1.0, mass=1.0):
        m, d = self.m, self.d
        m.geom_friction[:] = self.nominal_friction
        obj_geoms = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("object_")]
        m.geom_friction[obj_geoms, 0] *= friction
        m.body_mass[:] = self.nominal_mass
        m.body_inertia[:] = self.nominal_inertia
        for p in self.parts:
            b = m.body(f"object_{p}").id
            m.body_mass[b] *= mass
            m.body_inertia[b] *= mass
        mujoco.mj_resetData(m, d)
        st = self.task.initial_object_state["object_roots"]
        for p in self.parts:
            d.qpos[self.obj_q[p]:self.obj_q[p] + 7] = st[p]
        self.apply_targets(init, set_state=True)
        mujoco.mj_forward(m, d)

    def apply_targets(self, targets, set_state=False):
        m, d = self.m, self.d
        self.pose_targets = {}
        for name, val in targets.items():
            if name.endswith("_wrist_joint"):
                self.pose_targets[name] = np.asarray(val, float)
                if set_state:
                    j = m.joint(name)
                    d.qpos[j.qposadr[0]:j.qposadr[0] + 7] = val
            else:
                i = self.act_joint.get(name)
                if i is not None:
                    d.ctrl[i] = val
                if set_state:
                    d.qpos[m.joint(name).qposadr[0]] = val

    def step(self):
        m, d = self.m, self.d
        rel, err = np.zeros(4), np.zeros(3)
        for name, tgt in self.pose_targets.items():
            s = self.servos[name]
            j = m.joint(name)
            q, v = int(j.qposadr[0]), int(j.dofadr[0])
            quat = d.qpos[q + 3:q + 7] / np.linalg.norm(d.qpos[q + 3:q + 7])
            mujoco.mju_mulQuat(rel, quat * [1, -1, -1, -1], tgt[3:] / np.linalg.norm(tgt[3:]))
            mujoco.mju_quat2Vel(err, -rel if rel[0] < 0 else rel, 1.0)
            d.qfrc_applied[v:v + 3] = s["kp_translation"] * (tgt[:3] - d.qpos[q:q + 3]) - s["kd_translation"] * d.qvel[v:v + 3]
            d.qfrc_applied[v + 3:v + 6] = s["kp_rotation"] * err - s["kd_rotation"] * d.qvel[v + 3:v + 6]
        mujoco.mj_step(m, d)

    def frame_errors(self, k):
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        surf, ori = [], []
        for p in self.parts:
            q = self.obj_q[p]
            pos, quat = d.qpos[q:q + 3], d.qpos[q + 3:q + 7]
            rp, rq = self.ref[p][0][k], self.ref[p][1][k]
            ra, rb = Rotation.from_quat(quat, scalar_first=True), Rotation.from_quat(rq, scalar_first=True)
            a = ra.apply(self.surf[p]) + pos
            b = rb.apply(self.surf[p]) + rp
            surf.append(np.linalg.norm(a - b, axis=1).mean())
            ori.append(np.degrees((ra.inv() * rb).magnitude()))
        kp, tip = [], []
        for s in self.sides:
            pts = d.xpos[self.kp_ids[s]]
            e = np.linalg.norm(pts - self.ref_kp[s][k], axis=1)
            kp.append(e.mean())
            tip.append(e[TIP_IDX].mean())
        return np.array(surf), np.array(ori), np.array(kp), np.array(tip)

    def rollout(self, targets_fn, init, control_steps=3, friction=1.0, mass=1.0, action_lag_steps=0, obs_fn=None):
        """targets_fn(time_s, state) -> targets dict. Returns per-frame errors (T, ...)."""
        self.reset(init, friction, mass)
        dt = self.m.opt.timestep
        T = len(self.demo.time_s)
        stride = int(round((1 / 30) / dt))
        end = (T - 1) * stride
        res = {"surf": [], "ori": [], "kp": [], "tip": []}
        pending = []
        for tick in range(end + 1):
            if tick % stride == 0:
                e = self.frame_errors(tick // stride)
                for key, val in zip(res, e):
                    res[key].append(val)
            if tick == end:
                break
            if tick % control_steps == 0:
                tg = targets_fn(tick * dt + control_steps * dt, self.d)
                pending.append((tick + action_lag_steps, tg))
            while pending and pending[0][0] <= tick:
                self.apply_targets(pending.pop(0)[1])
            self.step()
        return {k: np.array(v) for k, v in res.items()}


def summarize(res):
    return dict(surf=res["surf"].max(0).round(3), ori=res["ori"].max(0).round(1), kp=res["kp"].max(0).round(3),
                tip=res["tip"].max(0).round(3),
                ok=bool((res["surf"].max() <= .05) & (res["ori"].max() <= 30) & (res["kp"].max() <= .04)
                        & (res["tip"].max() <= .03)))
