"""Contact-gated finger closure: extra flexion on fingers whose human fingertip touches an object.

For every frame and finger, the human MANO fingertip distance to the nearest scored object surface (reference poses)
gives a gate in [0, 1]; the finger's flexion joints get `params["close_rad"][side] * gate` added so that the position
servos press the robot finger into the object and produce grip force.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FLEX = {"thumb": ["CMC_FE", "MCP_FE", "IP"], "index": ["MCP_FE", "PIP", "DIP"], "middle": ["MCP_FE", "PIP", "DIP"],
        "ring": ["MCP_FE", "PIP", "DIP"], "pinky": ["MCP_FE", "PIP", "DIP"]}


def object_vertices(model, part):
    from retarget import body_mesh
    return body_mesh(model, part)[0][::3]


def fingertip_distance(task, model, side):
    demo = task.demo
    tips = np.asarray(demo.hands[side].joints_m)[:, 16:21]  # thumb, index, middle, ring, little tips
    best = np.full(tips.shape[:2], np.inf)
    for part in demo.part_order:
        v = object_vertices(model, part)
        pos, quat = demo.part_pose(part)
        for t in range(len(pos)):
            w = Rotation.from_quat(quat[t], scalar_first=True).apply(v) + pos[t]
            d = np.linalg.norm(tips[t][:, None] - w[None], axis=-1).min(1)
            best[t] = np.minimum(best[t], d)
    return best


def closure_bias(task, model, plan, side, params):
    names = [str(n) for n in plan[f"{side}_finger_names"]]
    T = len(plan["time_s"])
    close = params.get("close_rad", {}).get(side, 0.0)
    bias = np.zeros((T, len(names)))
    if close == 0.0:
        return bias
    d = fingertip_distance(task, model, side)
    d0, width = params.get("gate_d0_m", 0.02), params.get("gate_width_m", 0.01)
    gate = np.clip((d0 + width - d) / width, 0.0, 1.0)
    gate = gaussian_filter1d(gate, params.get("gate_sigma", 2.0), axis=0, mode="nearest")
    for k, finger in enumerate(FINGERS):
        for joint in FLEX[finger]:
            name = f"{side}_{finger}_{joint}"
            if name in names:
                bias[:, names.index(name)] = close * gate[:, k]
    return bias


def correction_gates(task, model, sides, params):
    """side -> (part, gate[T]): the object each hand handles and how strongly to follow its observed pose error."""
    cfg = params.get("corr", {})
    out = {}
    for side in sides:
        if side not in cfg:
            continue
        part = cfg[side]["part"]
        demo = task.demo
        tips = np.asarray(demo.hands[side].joints_m)[:, 16:21]
        v = object_vertices(model, part)
        pos, quat = demo.part_pose(part)
        d = np.array([np.linalg.norm(tips[t][:, None] - (Rotation.from_quat(quat[t], scalar_first=True).apply(v)
                                                         + pos[t])[None], axis=-1).min() for t in range(len(pos))])
        d_on, width = cfg[side].get("d_on_m", 0.04), cfg[side].get("width_m", 0.03)
        gate = np.clip((d_on + width - d) / width, 0.0, 1.0)
        gate = gaussian_filter1d(gate, cfg[side].get("sigma", 3.0), mode="nearest")
        out[side] = (part, gate)
    return out
