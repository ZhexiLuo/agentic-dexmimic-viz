"""Build the full controller plan for a task from a JSON config (IK -> pinch closure -> grasp offsets -> Plan)."""
import json
import numpy as np
import mujoco

from retarget import HandKinematics, solve_hand, human_keypoints, closure_targets, solve_fingers, TIP_IDX
from grasp import window, finger_offsets
from plan import Plan


def subtree_mass(model, side):
    return float(model.body_subtreemass[model.body(f"{side}_wrist_carriage").id])


def build_ik(task, cfg, log=print):
    m = mujoco.MjModel.from_xml_path(str(task.path / "scene.xml"))
    T = len(task.demo.time_s)
    ik = {}
    for s in task.hand_sides:
        fj = task.robot.semantics["hands"][s]["fingers"]["joints"]
        kin = HandKinematics(m, s, fj)
        hk = human_keypoints(task.demo, s)
        w = np.ones(21)
        w[TIP_IDX] = 1.5
        p, q, f = solve_hand(kin, hk, w)
        c = cfg["hands"][s]
        if c.get("contact"):
            from contact_targets import ObjectSurface, contact_targets
            cc = c["contact"]
            obj = cc["object"]
            surf = ObjectSurface(task.demo.path / "meshes" / f"{obj}_visual.obj")
            opos, oquat = task.demo.part_pose(obj)
            tg, mask = contact_targets(hk, np.asarray(opos), np.asarray(oquat), surf, window(T, *cc["win"]),
                                       cc["depth"], cc.get("dist", 0.02))
            log(f"contact {s}: frames per finger {mask.sum(0).tolist()}")
            wf = np.ones(21)
            wf[0] = 0
            wf[TIP_IDX] = cc.get("tip_weight", 2.0)
            f = solve_fingers(kin, p, q, f, tg, wf)
        if c.get("closure", 0) > 0:
            win = window(T, *c["closure_win"])
            tg = np.array([closure_targets(hk[t], c["closure"] * win[t], tuple(c.get("closure_fingers",
                          ["index", "middle", "ring", "pinky"])), c.get("thumb_share", 0.5)) for t in range(T)])
            wf = np.ones(21)
            wf[0] = 0
            f = solve_fingers(kin, p, q, f, tg, wf)
        ik[f"{s}_pos"], ik[f"{s}_quat"], ik[f"{s}_fingers"] = p, q, f
        log(f"IK {s} done")
    return ik


def build_plan(task, cfg, ik):
    m = mujoco.MjModel.from_xml_path(str(task.path / "scene.xml"))
    sides = tuple(task.hand_sides)
    T = len(task.demo.time_s)
    pos = {s: np.array(ik[f"{s}_pos"]) for s in sides}
    offs = {}
    for s in sides:
        c = cfg["hands"][s]
        fj = task.robot.semantics["hands"][s]["fingers"]["joints"]
        offs[s] = finger_offsets(s, fj, T, window(T, *c["grip_win"]), {k: tuple(v) for k, v in c.get("grip", {}).items()})
        win = window(T, *c["grip_win"])
        for jn, val in c.get("joint_offsets", {}).items():
            offs[s][:, fj.index(f"{s}_{jn}")] += val * win
        if c.get("wrist_rot"):
            from scipy.spatial.transform import Rotation as Rot
            qs = Rot.from_quat(np.asarray(ik[f"{s}_quat"])[:, [1, 2, 3, 0]])
            qs = qs * Rot.from_rotvec(win[:, None] * np.asarray(c["wrist_rot"])[None])
            ik = dict(ik)
            ik[f"{s}_quat"] = qs.as_quat()[:, [3, 0, 1, 2]]
        if c.get("wrist_shift"):
            # object-frame shift of the wrist during grasp (pushes palm toward object)
            win = window(T, *c["grip_win"])
            pos[s] = pos[s] + win[:, None] * np.asarray(c["wrist_shift"])[None]
    plan = Plan(sides, pos, {s: np.array(ik[f"{s}_quat"]) for s in sides},
                {s: np.array(ik[f"{s}_fingers"]) for s in sides}, task.robot.semantics["pose_servos"],
                {s: subtree_mass(m, s) for s in sides}, {s: cfg.get("inertia", 0.2) for s in sides},
                finger_offset=offs, ff=cfg.get("ff", 1.0))
    plan.finger_lead = float(cfg.get("finger_lead_s", 0.0))
    return plan


def load_config(path):
    with open(path) as f:
        return json.load(f)
