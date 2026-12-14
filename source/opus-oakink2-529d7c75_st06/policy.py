"""Per-episode controller: IK plan + grasp-aware wrist correction + servo-inverse feedforward + pinch squeeze.

`build_plan` runs once per task (kinematic retargeting, ~5 s). `EpisodeController.step` maps one observation to
the joint targets of both hands. The unused hand is parked away from the scene.
"""
import numpy as np
import mujoco

from retarget import retarget, human_keypoints, quat_to_mat
from controller import Plan, WristServoInverse, GraspCorrector

TONGS = ("o02_0032_00001", "o02_0032_00002")
APPLE = "o02_0090_00001"
OBSERVED = TONGS + (APPLE,)
FINGER_NAMES = ['thumb_CMC_FE', 'thumb_CMC_AA', 'thumb_MCP_FE', 'thumb_MCP_AA', 'thumb_IP', 'index_MCP_FE',
                'index_MCP_AA', 'index_PIP', 'index_DIP', 'middle_MCP_FE', 'middle_MCP_AA', 'middle_PIP', 'middle_DIP',
                'ring_MCP_FE', 'ring_MCP_AA', 'ring_PIP', 'ring_DIP', 'pinky_CMC', 'pinky_MCP_FE', 'pinky_MCP_AA',
                'pinky_PIP', 'pinky_DIP']

DEFAULTS = dict(
    period_ticks=2,              # control period in physics ticks (150 Hz at the nominal 300 Hz)
    ki=2.0,                      # integral gain of the wrist error (1/s)
    obj_on=(45, 60),             # reference frames over which the tongs term of the wrist fit ramps in
    kp_budget=0.027, tip_budget=0.019,   # hand-keypoint / fingertip budgets of the wrist fit (m)
    tip_weight=4.0, tau=0.25, lookahead=0.5,
    squeeze=dict(thumb_CMC_FE=0.6, thumb_MCP_FE=0.6, thumb_IP=0.6),
    squeeze_window=(108, 120, 197, 205),  # ramp-in start/end, ramp-out start/end (reference frames)
    carry_budget=(0.033, 0.025, 110, 200),  # [kp_budget, tip_budget, first_frame, last_frame] used while carrying the apple
    int_start=0,                         # reference frame from which the wrist integral is active
    ki_rot=None,                         # rotational integral gain (defaults to ki)
    held_mass=0.0,                       # kg of held objects compensated by a constant upward wrist offset
    held_window=(45, 60, 200, 215),
    hold_squeeze={},                     # extra flexion while the tongs are held (rad)
    hold_window=(30, 42, 205, 215),
    apple_window=(118, 128, 195, 202),   # frames where the held apple joins the wrist fit
    apple_weight=8.0,
    park_pose=[-0.25, 0.65, 1.10, 1.0, 0.0, 0.0, 0.0],
)


def mesh_points(model, geom, count=400):
    g = model.geom(geom)
    mid = g.dataid[0]
    v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
    pts = v @ quat_to_mat(g.quat).T + g.pos
    idx = np.random.default_rng(0).choice(len(pts), min(count, len(pts)), replace=False)
    return pts[idx]


class TaskPlan:
    def __init__(self, task, side="right", params=None):
        self.p = dict(DEFAULTS, **(params or {}))
        self.task, self.side = task, side
        demo = task.demo
        self.model = mujoco.MjModel.from_xml_path(str(task.path / task.scene_xml if not str(task.scene_xml).startswith("/") else task.scene_xml))
        data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, data, 0)
        P, F, K, ik = retarget(self.model, demo, side, data.qpos.copy())
        self.P, self.K, self.ik = P, K, ik
        self.finger_joints = ik.finger_joints
        t = np.arange(len(P))
        a, b, c, d = self.p["squeeze_window"]
        win = np.clip((t - a) / (b - a), 0, 1) * np.clip((d - t) / (d - c), 0, 1)
        sq = np.zeros(len(FINGER_NAMES))
        for k, v in self.p["squeeze"].items():
            sq[FINGER_NAMES.index(k)] = v
        a, b, c, d = self.p["hold_window"]
        hwin = np.clip((t - a) / (b - a), 0, 1) * np.clip((d - t) / (d - c), 0, 1)
        hsq = np.zeros(len(FINGER_NAMES))
        for k, v in self.p["hold_squeeze"].items():
            hsq[FINGER_NAMES.index(k)] = v
        self.F_raw = F
        self.F = F + win[:, None] * sq + hwin[:, None] * hsq
        self.plan = Plan(demo.time_s, P, self.F)
        self.Kw = np.stack([(K[i] - P[i, :3]) @ quat_to_mat(P[i, 3:]) for i in range(len(P))])
        self.H = human_keypoints(demo, side)
        self.refs = {p: demo.part_pose(p) for p in OBSERVED}
        self.points = {p: mesh_points(self.model, p + "_visual") for p in OBSERVED}
        self.masks = {p: self.points[p][:, 2] > 0.12 for p in TONGS}
        self.masks[APPLE] = np.zeros(len(self.points[APPLE]), bool)
        body = self.model.body(f"{side}_wrist_carriage").id
        self.mass = float(self.model.body_subtreemass[body])
        self.servo = task.robot.semantics["pose_servos"][f"{side}_wrist_joint"]

    def initial_targets(self, joint_names):
        other = "left" if self.side == "right" else "right"
        out = {}
        for n in joint_names:
            if n == f"{self.side}_wrist_joint":
                out[n] = [float(x) for x in self.P[0]]
            elif n == f"{other}_wrist_joint":
                out[n] = list(self.p["park_pose"])
            elif n.startswith(self.side + "_"):
                out[n] = float(self.F[0][self.finger_joints.index(n)])
            else:
                out[n] = 0.0
        return out


class EpisodeController:
    def __init__(self, tp: TaskPlan, dt_s):
        self.tp, self.dt = tp, dt_s
        p = tp.p
        self.ctl = WristServoInverse(tp.servo, tp.mass, [0.2, 0.2, 0.2], ki_pos=p["ki"],
                                     ki_rot=p["ki"] if p["ki_rot"] is None else p["ki_rot"])
        self.corr = GraspCorrector(tp.points, tp.masks, p["kp_budget"], p["tip_budget"], p["tau"])
        self.period = p["period_ticks"] * dt_s

    def desired(self, t):
        tp, p = self.tp, self.tp.p
        f = t * 30.0
        i = int(np.clip(round(f), 0, len(tp.P) - 1))
        w = np.clip((f - p["obj_on"][0]) / (p["obj_on"][1] - p["obj_on"][0]), 0, 1)
        a, b, c, d = p["apple_window"]
        wa = p["apple_weight"] * np.clip((f - a) / (b - a), 0, 1) * np.clip((d - f) / (d - c), 0, 1)
        w = {TONGS[0]: w, TONGS[1]: w, APPLE: wa}
        cb = p["carry_budget"]
        if cb is not None and cb[2] <= f <= cb[3]:
            self.corr.kp_budget, self.corr.tip_budget = cb[0], cb[1]
        else:
            self.corr.kp_budget, self.corr.tip_budget = p["kp_budget"], p["tip_budget"]
        refs = {k: np.concatenate([tp.refs[k][0][i], tp.refs[k][1][i]]) for k in OBSERVED}
        return tp.Kw, i, self.corr.solve(tp.P[i], tp.Kw[i], tp.H[i], refs, w, p["tip_weight"])

    def step(self, t, wrist_obs, part_obs):
        """t: time (s); wrist_obs: observed wrist pose (7,); part_obs: name -> observed world pose (7,)."""
        tp = self.tp
        self.corr.update(wrist_obs, part_obs, self.period)
        ta = t + self.period * tp.p["lookahead"]
        ref = dict(tp.plan.sample(ta))
        _, _, dw = self.desired(ta)
        ref["pos"], ref["quat"] = dw[:3], dw[3:]
        cur = dict(tp.plan.sample(t))
        _, _, dc = self.desired(t)
        cur["pos"], cur["quat"] = dc[:3], dc[3:]
        active = t * 30.0 >= tp.p["int_start"]
        wrist = self.ctl.target(ref, wrist_obs if active else None, cur, self.period)
        if tp.p["held_mass"]:
            a, b, c, d = tp.p["held_window"]
            f = ta * 30.0
            k = np.clip((f - a) / (b - a), 0, 1) * np.clip((d - f) / (d - c), 0, 1)
            wrist = wrist.copy()
            wrist[2] += k * tp.p["held_mass"] * 9.81 / self.ctl.kp_t
        return wrist, ref["fingers"]
