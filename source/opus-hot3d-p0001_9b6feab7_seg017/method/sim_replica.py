"""Local nominal replica of the bench physics (MuJoCo scene of the task + pose-servo law), used to tune the plan.

The pose servo is F = kp (p* - p) - kd v at the wrist origin and tau = kp Log(q^-1 q*) - kd w in the body frame
(the law documented in the benchmark), finger joints use the model's position actuators. No domain randomisation.
"""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

from .controller import Plan, apply_correction
from .retarget_ik import HandModel, TIP_IDX


class Replica:
    def __init__(self, task_path, task, ref, surface_points):
        self.task_path = str(task_path)
        self.task = task
        self.sem = task.robot.semantics
        self.ref = ref
        self.pts = surface_points
        self.model = mujoco.MjModel.from_xml_path(f"{self.task_path}/scene.xml")
        self.hands = [HandModel(self.model, s, self.sem["hands"][s]["fingers"]["joints"]) for s in ("left", "right")]

    def sample_perturbation(self, rng):
        """One draw from the published sim-dr ranges (conf/evaluation/dr/shared.yaml), from our own RNG."""
        m = self.model
        return dict(
            fric_ho=rng.uniform(0.75, 1.25), fric_ot=rng.uniform(0.75, 1.25),
            mass=rng.uniform(0.9, 1.1), inertia=rng.uniform(0.85, 1.15),
            com=rng.uniform(-0.01, 0.01, 3) * np.array([1.0, 0.1, 0.65]),
            kp=np.exp(rng.uniform(np.log(0.9487), np.log(1.0488), m.nu)),
            kd=rng.uniform(0.95, 1.05, m.nu),
            servo=np.exp(rng.uniform(np.log(0.9487), np.log(1.0488), (2, 2))),
            servo_d=rng.uniform(0.95, 1.05, (2, 2)),
            armature=rng.uniform(0.9, 1.1, 2),
            action_lag=True, obs_lag_s=rng.uniform(0.0, 1 / 30), seed=int(rng.integers(1 << 30)))

    def rollout(self, plan_path, lead=None, hz=60.0, perturb=None):
        m = mujoco.MjModel.from_xml_path(f"{self.task_path}/scene.xml")
        d = mujoco.MjData(m)
        ob = m.body("object_target").id
        pt = perturb or {}
        servo_scale = np.ones((2, 2))
        servo_d = np.ones((2, 2))
        lag_rng = None
        if pt:
            obj_geoms = m.geom_bodyid == ob
            robot_geoms = np.array([m.body(int(b)).name.startswith(("left_", "right_")) for b in m.geom_bodyid])
            table = m.geom("table").id
            m.geom_friction[robot_geoms, 0] = pt["fric_ho"]
            m.geom_friction[obj_geoms, 0] = min(pt["fric_ho"], pt["fric_ot"])
            m.geom_friction[table, 0] = pt["fric_ot"]
            m.body_mass[ob] *= pt["mass"]
            m.body_inertia[ob] *= pt["mass"] * pt["inertia"]
            m.body_ipos[ob] += pt["com"]
            for a in range(m.nu):
                kp0, kv0 = m.actuator_gainprm[a, 0], -m.actuator_biasprm[a, 2]
                m.actuator_gainprm[a, 0] = kp0 * pt["kp"][a]
                m.actuator_biasprm[a, 1] = -kp0 * pt["kp"][a]
                m.actuator_biasprm[a, 2] = -kv0 * np.sqrt(pt["kp"][a]) * pt["kd"][a]
            servo_scale = pt["servo"]
            servo_d = pt["servo_d"]
            for k, side in enumerate(("left", "right")):
                c = m.body(f"{side}_wrist_carriage").id
                m.body_mass[c] *= pt["armature"][k]
                m.body_inertia[c] *= pt["armature"][k]
            if pt.get("action_lag"):
                lag_rng = np.random.default_rng(pt["seed"])
        plan = Plan(plan_path)
        lead = plan.lead_s if lead is None else lead
        servos = self.sem["pose_servos"]
        act = {m.joint(m.actuator_trnid[a][0]).name: a for a in range(m.nu)}
        init = plan.at(0.0)
        if plan.init_poses is not None:
            for k, n in enumerate(plan.pose_names):
                init[n] = list(plan.init_poses[k])
        for n, v in init.items():
            ad = m.joint(n).qposadr[0]
            if isinstance(v, list):
                d.qpos[ad:ad + 7] = v
            else:
                d.qpos[ad] = v
        oadr = m.joint("object_target_free").qposadr[0]
        d.qpos[oadr:oadr + 7] = self.task.initial_object_state["object_roots"]["target"]
        mujoco.mj_forward(m, d)
        dt = m.opt.timestep
        nsub = int(round(1 / hz / dt))
        lag_ticks = int(round((1 / 60) / dt))
        end = int(round(self.ref["time_s"][-1] / dt))
        stride = int(round((self.ref["time_s"][1] - self.ref["time_s"][0]) / dt))
        rel, err = np.empty(4), np.empty(3)
        qs = [d.qpos.copy()]
        tick = 0
        prev = init
        names = list(servos)
        fb = plan.make_feedback(f"{self.task_path}/scene.xml", self.sem, self.sem["joint_names"])
        layout = [(int(m.joint(n).qposadr[0]), 7 if n.endswith("wrist_joint") else 1) for n in self.sem["joint_names"]]
        obs_lag = int(round(pt.get("obs_lag_s", 0.017) / dt)) if pt else int(round(0.017 / dt))
        history = []
        while tick < end:
            new = plan.at(tick * dt + nsub * dt + lead)
            if fb is not None:
                history.append(np.concatenate([d.qpos[a:a + w] for a, w in layout]))
                lagged = history[max(0, len(history) - 1 - obs_lag // nsub)]
                new = apply_correction(new, plan, fb.update(0, tick * dt, lagged, nsub * dt))
            delay = lag_ticks if (lag_rng is not None and lag_rng.random() < 0.5) else 0
            for sub in range(nsub):
                tgt = prev if sub < delay else new
                if sub == 0 or sub == delay:
                    for n, a in act.items():
                        d.ctrl[a] = tgt[n]
                for k, n in enumerate(names):
                    s = servos[n]
                    j = m.joint(n)
                    q, v = j.qposadr[0], j.dofadr[0]
                    t = np.array(tgt[n])
                    qu = d.qpos[q + 3:q + 7] / np.linalg.norm(d.qpos[q + 3:q + 7])
                    mujoco.mju_mulQuat(rel, qu * [1, -1, -1, -1], t[3:])
                    mujoco.mju_quat2Vel(err, -rel if rel[0] < 0 else rel, 1.0)
                    d.qfrc_applied[v:v + 3] = (servo_scale[k, 0] * s["kp_translation"] * (t[:3] - d.qpos[q:q + 3])
                                               - servo_d[k, 0] * s["kd_translation"] * d.qvel[v:v + 3])
                    d.qfrc_applied[v + 3:v + 6] = (servo_scale[k, 1] * s["kp_rotation"] * err
                                                   - servo_d[k, 1] * s["kd_rotation"] * d.qvel[v + 3:v + 6])
                mujoco.mj_step(m, d)
                tick += 1
                if tick % stride == 0:
                    qs.append(d.qpos.copy())
            prev = new
        return np.array(qs), oadr

    def score(self, qs, oadr):
        po = self.ref["poses"][:, 0]
        n = len(po)
        se, oe = np.zeros(n), np.zeros(n)
        kp, tp = np.zeros((n, 2)), np.zeros((n, 2))
        objerr = np.zeros((n, 3))
        wristerr = np.zeros((n, 2, 3))
        tiperr = np.zeros((n, 2, 3))
        d = mujoco.MjData(self.model)
        for i in range(n):
            Ra = R.from_quat(qs[i, oadr + 3:oadr + 7], scalar_first=True)
            Rr = R.from_quat(po[i, 3:], scalar_first=True)
            se[i] = np.linalg.norm(Ra.apply(self.pts) + qs[i, oadr:oadr + 3] - Rr.apply(self.pts) - po[i, :3], axis=1).mean()
            oe[i] = np.degrees((Ra * Rr.inv()).magnitude())
            objerr[i] = qs[i, oadr:oadr + 3] - po[i, :3]
            d.qpos[:] = qs[i]
            mujoco.mj_kinematics(self.model, d)
            for k, h in enumerate(self.hands):
                P = h.points(d)
                Q = self.ref[f"hand_{h.side}_keypoints_m"][i]
                dist = np.linalg.norm(P - Q, axis=1)
                kp[i, k], tp[i, k] = dist.mean(), dist[TIP_IDX].mean()
                wristerr[i, k] = (P - Q).mean(0)
                tiperr[i, k] = (P - Q)[TIP_IDX].mean(0)
        ok = (se <= 0.05) & (oe <= 30) & (kp <= 0.04).all(1) & (tp <= 0.03).all(1)
        return dict(ok=bool(ok.all()), npass=int(ok.sum()), se=se, oe=oe, kp=kp, tp=tp, objerr=objerr,
                    handerr=wristerr, tiperr=tiperr, margin=float(min((0.05 - se).min() / 0.05, (30 - oe).min() / 30,
                                                       (0.04 - kp).min() / 0.04, (0.03 - tp).min() / 0.03)))
