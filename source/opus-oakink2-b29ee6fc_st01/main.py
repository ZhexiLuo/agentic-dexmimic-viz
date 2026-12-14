"""h2r-bench controller: keypoint-IK retargeting + grasp-closure offsets + closed-loop wrist correction.

    python main.py --task <task dir> --socket /tmp/h2r_x.sock [--method ik-grasp-servo]

The plan (wrist poses + finger joints per 30 Hz reference frame) is computed at start-up by `planner.build_plan`;
the controller streams it at 60 Hz with a small time lead, adds an integral wrist-position correction from the
observed wrist pose, and sends targets for every evaluation episode over the benchmark socket.
"""

import argparse
import hashlib
import json
import os
import pickle
import socket
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import h2r_io  # noqa: E402
from h2r_io.client import receive, send, start_request  # noqa: E402

from planner import build_plan, sample_plan  # noqa: E402

CONTROL_DT = 1.0 / 60.0


def source_sha256():
    h = hashlib.sha256()
    for name in ("retarget_ik.py", "planner.py", "main.py"):
        with open(os.path.join(HERE, name), "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def load_or_build_plan(task, cfg, cache_dir):
    """Plan cache keyed by task id, config and planner source; rebuilt (about 1 min) when stale or missing."""
    h = hashlib.sha256()
    h.update(task.task_id.encode() if hasattr(task, "task_id") else b"")
    h.update(json.dumps(cfg, sort_keys=True).encode())
    for name in ("retarget_ik.py", "planner.py"):
        with open(os.path.join(HERE, name), "rb") as f:
            h.update(f.read())
    key = h.hexdigest()
    path = os.path.join(os.path.dirname(os.path.abspath(cache_dir)), "plan_cache.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            cached = pickle.load(f)
        if cached.get("key") == key:
            return cached["plan"]
    plan = build_plan(task, cfg)
    try:
        with open(path, "wb") as f:
            pickle.dump({"key": key, "plan": plan}, f)
    except OSError:
        pass
    return plan


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _qlog(q):
    q = q if q[0] >= 0 else -q
    v = np.linalg.norm(q[1:])
    return np.zeros(3) if v < 1e-12 else 2 * np.arctan2(v, q[0]) * q[1:] / v


def _qexp(r):
    a = np.linalg.norm(r)
    return np.array([1.0, 0, 0, 0]) if a < 1e-12 else np.concatenate([[np.cos(a / 2)], np.sin(a / 2) * r / a])


def _clip_norm(v, m):
    n = np.linalg.norm(v)
    return v if n <= m else v * (m / n)


class EpisodeCtl:
    """Per-episode closed loop around the open-loop plan.

    * wrist position integrator: removes steady servo error (held-object weight, contact loads);
    * object feedback (held phase only): a slowly integrated, clamped world rotation `rc` and translation `tc`
      applied to the wrist about the held object's reference centre, so that in-hand slip of the object is
      compensated by moving the hand (bounded so the hand stays inside its keypoint tolerance).
    """

    def __init__(self, plan, layout, sides, cfg):
        self.plan, self.layout, self.sides, self.cfg = plan, layout, sides, cfg
        self.integ = {s: np.zeros(3) for s in sides}
        self.rc = {s: np.zeros(3) for s in sides}
        self.tc = {s: np.zeros(3) for s in sides}

    def _object_feedback(self, s, frame, t):
        fb = self.cfg.get("object_feedback", {}).get(s)
        if not fb:
            return None
        part = fb["part"]
        t0, t1 = self.plan["grip_window"][s]
        ramp = fb.get("ramp", 0.5)
        w = min(np.clip((t - (t0 + fb.get("on_delay", 0.3))) / ramp, 0, 1),
                np.clip(((t1 + fb.get("off_extend", 0.0)) - t) / ramp, 0, 1))
        body = frame.get("bodies", {}).get(f"object_{part}")
        pos_ref, quat_ref = self.plan["obj_ref"][part]
        tl = t - self.cfg["obs_lag_s"]
        ti = np.clip(np.interp(tl, self.plan["time"], np.arange(len(self.plan["time"]))), 0, len(pos_ref) - 1)
        i = int(round(float(ti)))
        pr, qr = np.asarray(pos_ref[i]), np.asarray(quat_ref[i])
        if body is not None and w > 0:
            po, qo = np.asarray(body[:3]), np.asarray(body[3:7])
            # world rotation that takes the observed object to the reference
            e_rot = _qlog(_qmul(qr, _qconj(qo)))
            e_pos = pr - po
            dt, tau = 1.0 / 60.0, fb.get("tau", 0.7)
            self.rc[s] = _clip_norm(self.rc[s] + dt / tau * fb.get("k_rot", 1.0) * e_rot * w,
                                    np.radians(fb.get("max_rot_deg", 10.0)))
            self.tc[s] = _clip_norm(self.tc[s] + dt / tau * fb.get("k_pos", 0.5) * e_pos * w,
                                    fb.get("max_pos", 0.01))
        if w <= 0:
            decay = np.exp(-(1.0 / 60.0) / fb.get("tau_off", 0.5))
            self.rc[s] *= decay
            self.tc[s] *= decay
        return pr

    def targets(self, frame, names):
        t = frame["time_s"]
        cfg = self.cfg
        cmd = sample_plan(self.plan, t + cfg["lead_s"])
        q = np.asarray(frame["robot_q"], float)
        out = {}
        for s in self.sides:
            jn = f"{s}_wrist_joint"
            obs = q[self.layout[jn][0]]
            ref_now = sample_plan(self.plan, t - cfg["obs_lag_s"], "ref")[jn]
            err = np.asarray(ref_now[:3]) - obs[:3]
            if cfg["ki"] > 0:
                self.integ[s] = np.clip(self.integ[s] + cfg["ki"] * CONTROL_DT * err, -cfg["imax"], cfg["imax"])
            pose = np.array(cmd[jn], float)
            pivot = self._object_feedback(s, frame, t)
            if pivot is not None:
                dq = _qexp(self.rc[s])
                # rotate wrist position about the object centre, then translate
                v = pose[:3] - pivot
                vq = _qmul(_qmul(dq, np.concatenate([[0.0], v])), _qconj(dq))[1:]
                pose[:3] = pivot + vq + self.tc[s]
                pose[3:] = _qmul(dq, pose[3:])
                pose[3:] /= np.linalg.norm(pose[3:])
            pose[:3] += self.integ[s]
            cmd[jn] = pose
        for n in names:
            v = cmd[n]
            out[n] = [float(x) for x in v] if np.ndim(v) else float(v)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket")
    ap.add_argument("--method", default="ik-grasp-servo")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--prepare-only", action="store_true", help="build/refresh plan_cache.pkl and exit")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    task = h2r_io.load_task(args.task)
    plan = load_or_build_plan(task, cfg, args.config)
    if args.prepare_only:
        print("plan ready")
        return
    layout = h2r_io.joint_layout(task.robot.semantics)
    sides = list(task.hand_sides)

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        init = sample_plan(plan, 0.0)
        init.update(sample_plan(plan, 0.0, "ref"))
        init = {n: ([float(x) for x in init[n]] if np.ndim(init[n]) else float(init[n])) for n in names}
        ctls = {e["episode_id"]: EpisodeCtl(plan, layout, sides, cfg) for e in hello["episodes"]}
        bodies = sorted({f"object_{fb['part']}" for fb in cfg.get("object_feedback", {}).values()})
        controller = {"name": "ik-grasp-servo", "source_sha256": source_sha256(), "config": cfg}
        send(stream, start_request(hello, method=args.method, controller=controller,
                                   initial_robot={e: init for e in ctls}, control_dt_s=CONTROL_DT,
                                   bodies=bodies))
        frames = receive(stream)
        while not frames.get("done", False):
            if frames.get("type") == "error":
                raise RuntimeError(frames)
            cmds = {f["episode_id"]: {"tick": f["tick"],
                                      "joint_targets": ctls[f["episode_id"]].targets(f, names)}
                    for f in frames["episodes"] if not f["done"]}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']} {f.get('detail')}")


if __name__ == "__main__":
    main()
