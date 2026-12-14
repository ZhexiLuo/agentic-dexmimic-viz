"""DexRetargetBench controller: grasp-aware keypoint-IK retargeting with pose-servo feedforward.

    python main.py --build --task /path/to/task            # (re)build assets/plan_raw.npz (~1 min)
    python main.py --socket /tmp/h2r.sock --task /path/to/task [--method NAME]
"""
import argparse
import json
import os
import socket
import sys
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

import mujoco  # noqa: E402
import h2r_io  # noqa: E402
from h2r_io.client import send, receive, PROTOCOL  # noqa: E402

from plan import build_plan, retarget_grasp, quat_mul, quat_conj, quat_log, quat_exp
from ik import human_keypoints, quat_to_mat  # noqa: E402

METHOD = "grasp-kpik-ff"
PLAN_ASSET = os.path.join(HERE, "assets", "plan_raw.npz")
# Grasp retargeting parameters used to build the plan asset.
GRASP = dict(radius=0.045, d_target=-0.003, w_contact=3.0, d_solo=None)
DEFAULTS = dict(control_ticks=3, lead_s=0.0, squeeze=0.0, ff_smooth=5, acc_gain=1.0, radius=0.03, wrist_ki=0.0, wrist_kp=0.0,
                obj_gain=0.0, obj_clip=0.02, obj_bias_clip=0.03,
                rot_kp=1.0, rot_ki=0.02, rot_clip=0.35, pos_kp=0.0, pos_ki=0.0, pos_clip=0.03)


def clipn(v, n):
    m = np.linalg.norm(v)
    return v * (n / m) if m > n else v


def slerp(q0, q1, a):
    q0, q1 = np.asarray(q0), np.asarray(q1)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    d = np.clip(np.dot(q0, q1), -1, 1)
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


class Interp:
    def __init__(self, time_s):
        self.t = np.asarray(time_s)

    def idx(self, t):
        t = np.clip(t, self.t[0], self.t[-1])
        i = int(min(np.searchsorted(self.t, t, side="right") - 1, len(self.t) - 2))
        a = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        return i, float(np.clip(a, 0, 1))

    def lin(self, arr, t):
        i, a = self.idx(t)
        return (1 - a) * arr[i] + a * arr[i + 1]

    def pose(self, arr, t):
        i, a = self.idx(t)
        return np.concatenate([(1 - a) * arr[i, :3] + a * arr[i + 1, :3], slerp(arr[i, 3:], arr[i + 1, 3:], a)])


def _build_side(args):
    task_dir, side = args
    task = h2r_io.load_task(task_dir)
    model = mujoco.MjModel.from_xml_path(os.path.join(task_dir, "scene.xml"))
    return retarget_grasp(task, model, sides=[side], **GRASP)


def build_raw(task_dir, out):
    """Grasp-aware retargeting of every participating hand, one process per hand."""
    task = h2r_io.load_task(task_dir)
    raw = {}
    with ProcessPoolExecutor(len(task.hand_sides)) as ex:
        for r in ex.map(_build_side, [(task_dir, s) for s in task.hand_sides]):
            raw.update(r)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, raw=np.array(raw, dtype=object), task_id=task.task_id if hasattr(task, "task_id") else "")
    return raw


def load_plan(task, task_dir, params, cache=None):
    model = mujoco.MjModel.from_xml_path(os.path.join(task_dir, "scene.xml"))
    cache = cache or PLAN_ASSET
    files = cache.split(",")
    if all(os.path.exists(c) for c in files):
        raw = {}
        for c in files:
            raw.update(np.load(c, allow_pickle=True)["raw"].item())
    else:
        raw = build_raw(task_dir, files[0])
    return build_plan(task, model, raw, squeeze=params["squeeze"], radius=params["radius"],
                      ff_smooth=params["ff_smooth"], acc_gain=params["acc_gain"])


def sha256_files(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


class Controller:
    def __init__(self, task, hello, plan, params):
        self.p = params
        self.plan = plan
        self.sides = list(task.hand_sides)
        self.names = hello["joint_names"]
        self.layout = h2r_io.joint_layout(task.robot.semantics)
        self.sem = task.robot.semantics
        self.interp = Interp(plan["time_s"])
        self.obj_pos, self.obj_quat = task.demo.part_pose("target")
        self.integ = {}
        self.fb = {}
        self.tips = {s: human_keypoints(task.demo, s)[:, [4, 8, 12, 16, 20]].mean(1) for s in self.sides}
        self.obj_bias = {}
        self.all_sides = ("left", "right")

    def object_feedback(self, t, episode, frame):
        """P+I correction (world rotation vector, position offset) from the observed object pose error."""
        p = self.p
        if frame is None or "object_target" not in frame.get("bodies", {}):
            return np.zeros(3), np.zeros(3)
        obs = np.asarray(frame["bodies"]["object_target"][:7], float)
        tobs = frame.get("time_s", t)
        ref_p = self.interp.lin(self.obj_pos, tobs)
        ref_q = self.interp.pose(np.concatenate([self.obj_pos, self.obj_quat], 1), tobs)[3:]
        e_p = ref_p - obs[:3]
        e_r = quat_log(quat_mul(ref_q, quat_conj(obs[3:] / np.linalg.norm(obs[3:]))))
        st = self.fb.setdefault(episode, {"ir": np.zeros(3), "ip": np.zeros(3)})
        if np.linalg.norm(e_p) > 0.15 or np.linalg.norm(e_r) > 1.0:   # object lost: no correction
            return np.zeros(3), np.zeros(3)
        st["ir"] = clipn(st["ir"] + p["rot_ki"] * e_r, p["rot_clip"])
        st["ip"] = clipn(st["ip"] + p["pos_ki"] * e_p, p["pos_clip"])
        return clipn(p["rot_kp"] * e_r + st["ir"], p["rot_clip"]), clipn(p["pos_kp"] * e_p + st["ip"], p["pos_clip"])

    def solo_weight(self, side, t):
        """1 when this hand holds the object alone (strict human contact), 0 when both or neither hold."""
        own = float(np.clip(self.interp.lin(self.plan[side]["contact30"], t).mean() * 2 - 0.5, 0, 1))
        others = [float(np.clip(self.interp.lin(self.plan[o]["contact30"], t).mean() * 2 - 0.5, 0, 1))
                  for o in self.sides if o != side]
        return own * (1 - max(others)) if others else own

    def targets_at(self, t, episode, frame=None):
        p, out = self.p, {}
        rot_fb, pos_fb = self.object_feedback(t, episode, frame)
        obj_shift = np.zeros(3)
        if frame is not None and p["obj_gain"] > 0 and "object_target" in frame.get("bodies", {}):
            ref = self.interp.lin(self.obj_pos, t)
            obs = np.asarray(frame["bodies"]["object_target"][:3])
            e = ref - obs
            if np.linalg.norm(e) < 0.15:
                b = self.obj_bias.setdefault(episode, np.zeros(3))
                b += p["obj_gain"] * e
                n = np.linalg.norm(b)
                if n > p["obj_bias_clip"]:
                    b *= p["obj_bias_clip"] / n
                obj_shift = b.copy()
        for side in self.all_sides:
            hand = self.sem["hands"][side]
            wj = hand["arm"]["joints"][0]
            fj = hand["fingers"]["joints"]
            if side in self.plan:
                pl = self.plan[side]
                wrist = self.interp.pose(pl["wrist_cmd"] if t > 0 else pl["wrist"], t + p["lead_s"])
                if frame is not None and (p["wrist_ki"] > 0 or p["wrist_kp"] > 0):
                    q = np.asarray(frame["robot_q"])
                    act = q[self.layout[wj][0]][:3]
                    refnow = self.interp.pose(pl["wrist"], t)[:3]
                    e = refnow - act
                    key = (episode, side)
                    I = self.integ.setdefault(key, np.zeros(3))
                    I += p["wrist_ki"] * e
                    I[:] = np.clip(I, -0.03, 0.03)
                    wrist[:3] += p["wrist_kp"] * e + I
                wrist[:3] += obj_shift
                c = self.solo_weight(side, t)
                if c > 0 and (np.any(rot_fb) or np.any(pos_fb)):
                    piv = self.interp.lin(self.tips[side], t)
                    dq = quat_exp(c * rot_fb)
                    Rm = quat_to_mat(dq)
                    wrist[:3] = piv + Rm @ (wrist[:3] - piv) + c * pos_fb
                    wrist[3:] = quat_mul(dq, wrist[3:])
                fing = self.interp.lin(pl["fingers_squeeze"], t + p["lead_s"])
                out[wj] = [float(x) for x in wrist]
                for n, v in zip(fj, fing):
                    out[n] = float(v)
            else:
                raise RuntimeError("unused hand not supported in this plan")
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket")
    ap.add_argument("--build", action="store_true", help="Build the plan asset and exit")
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--params", default="{}", help="JSON overrides of controller parameters")
    ap.add_argument("--cache", default=None, help="Optional plan cache file (npz)")
    args = ap.parse_args()
    params = dict(DEFAULTS, **json.loads(args.params))
    if args.build:
        build_raw(args.task, args.cache or PLAN_ASSET)
        print("plan asset written", flush=True)
        return
    task = h2r_io.load_task(args.task)
    t0 = time.time()
    plan = load_plan(task, args.task, params, args.cache)
    print(f"plan ready in {time.time() - t0:.1f}s", flush=True)

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        assert hello.get("protocol") == PROTOCOL, hello.get("protocol")
        ctrl = Controller(task, hello, plan, params)
        dt = hello["dt_s"] * params["control_ticks"]
        bodies = ["object_target"] if "object_target" in hello["observation"]["bodies"] else []
        init = ctrl.targets_at(0.0, None)
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                        "controller": {"name": "main.py", "params": params, "grasp": GRASP,
                                       "plan_sha256": sha256_files((args.cache or PLAN_ASSET).split(","))}},
            "requirements": {"bodies": bodies, "contacts": False, "control_dt_s": dt},
            "initial_robot": {e["episode_id"]: init for e in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                # targets for the end of this control period
                tt = f["time_s"] + dt
                cmds[f["episode_id"]] = {"tick": f["tick"],
                                         "joint_targets": ctrl.targets_at(tt, f["episode_id"], f)}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} at tick {f['tick']}", flush=True)


if __name__ == "__main__":
    main()
