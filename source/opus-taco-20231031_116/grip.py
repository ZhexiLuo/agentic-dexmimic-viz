"""Grip bias: extra finger flexion while a finger is in contact in the human reference.

The plan stores a per-frame, per-finger contact weight in [0, 1] (`<side>_contact`, thumb..pinky) computed from the
human fingertip-to-object distance. While a finger is in contact its flexion joints get an extra target offset, so the
position servos press the finger into the object instead of resting on its surface.
"""

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FLEX = ("CMC_FE", "MCP_FE", "PIP", "DIP", "IP")


def make_grip(task, plan, params):
    gains = params.get("grip_gain", None)  # {side: {finger: rad}} or {side: rad}
    if not gains or not isinstance(gains, dict):
        return {}
    t_ref = np.asarray(task.demo.time_s, float)
    out = {}
    for side, g in gains.items():
        key = f"{side}_contact"
        if key not in plan:
            continue
        w = np.asarray(plan[key], float)
        win = params.get("grip_window", {}).get(side)
        if win is not None:  # explicit [t_on, t_off] window (s) with linear ramps of grip_ramp_s, all fingers
            ramp = float(params.get("grip_ramp_s", 0.1))
            ww = np.clip((t_ref - win[0]) / ramp, 0, 1) * np.clip((win[1] - t_ref) / ramp, 0, 1)
            w = np.repeat(ww[:, None], 5, axis=1)
        per = g if isinstance(g, dict) else {f: float(g) for f in FINGERS}
        joint_scale = params.get("grip_joint_scale", {})
        lead = float(params.get("grip_lead_s", 0.0))
        hold = float(params.get("grip_min_weight", 0.0))

        def f(t, name, side=side, w=w, per=per, joint_scale=joint_scale, lead=lead):
            short = name[len(side) + 1:]
            finger = short.split("_")[0]
            if finger not in per or not any(short.endswith(x) for x in FLEX):
                return 0.0
            k = FINGERS.index(finger)
            wk = np.interp(t + lead, t_ref, w[:, k])
            scale = joint_scale.get(short.split("_", 1)[1], 1.0)
            return per[finger] * wk * scale
        out[side] = f
    return out
