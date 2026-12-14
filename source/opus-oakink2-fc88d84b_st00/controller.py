"""h2r-bench controller client: plays back a retargeted plan (wrist poses + finger joints) at 30 Hz.

Wrist targets get a small closed-loop correction: an integral term on the observed wrist position error keeps the
compliant pose servo (no force limit, finite stiffness) on the planned trajectory while it carries the object.
"""
import argparse
import hashlib
import os
import socket

import numpy as np
from scipy.spatial.transform import Rotation as R

from h2r_io.client import receive, send, start_request
from retarget import FINGER_JOINTS

CONTROL_DT = 1.0 / 30.0


class Plan:
    def __init__(self, path):
        z = np.load(path)
        self.path = path
        self.time = z["time_s"]
        self.sides = [s for s in ("left", "right") if s in z.files]
        self.X = {s: z[s] for s in self.sides}
        self.sha256 = hashlib.sha256(open(path, "rb").read()).hexdigest()
        # optional reference of the carried object + feedback window (per frame weight in [0, 1])
        self.obj = str(z["obj_name"]) if "obj_name" in z.files else None
        self.obj_side = str(z["obj_side"]) if "obj_side" in z.files else "right"
        if self.obj:
            self.obj_pos, self.obj_quat, self.fb_w = z["obj_pos"], z["obj_quat"], z["fb_weight"]

    def sample_obj(self, t):
        t = float(np.clip(t, self.time[0], self.time[-1]))
        i = int(np.clip(np.searchsorted(self.time, t) - 1, 0, len(self.time) - 2))
        a = float(np.clip((t - self.time[i]) / (self.time[i + 1] - self.time[i]), 0, 1))
        pos = (1 - a) * self.obj_pos[i] + a * self.obj_pos[i + 1]
        r0 = R.from_quat(self.obj_quat[i], scalar_first=True)
        r1 = R.from_quat(self.obj_quat[i + 1], scalar_first=True)
        rot = r0 * R.from_rotvec(a * (r0.inv() * r1).as_rotvec())
        w = (1 - a) * self.fb_w[i] + a * self.fb_w[i + 1]
        return pos, rot, w

    def sample(self, side, t):
        X = self.X[side]
        t = float(np.clip(t, self.time[0], self.time[-1]))
        i = int(np.clip(np.searchsorted(self.time, t) - 1, 0, len(self.time) - 2))
        a = (t - self.time[i]) / (self.time[i + 1] - self.time[i])
        a = float(np.clip(a, 0, 1))
        pos = (1 - a) * X[i, :3] + a * X[i + 1, :3]
        q = (1 - a) * X[i, 6:] + a * X[i + 1, 6:]
        r0, r1 = R.from_rotvec(X[i, 3:6]), R.from_rotvec(X[i + 1, 3:6])
        rot = r0 * R.from_rotvec(a * (r0.inv() * r1).as_rotvec())
        return pos, rot, q


class Controller:
    def __init__(self, hello, plan, ki=2.0, lead_s=0.0, fb_gain=0.0, fb_max_deg=25.0, fb_max_m=0.03, finger_lead_s=0.05):
        self.hello = hello
        self.fb_gain = fb_gain
        self.fb_max_rot = np.radians(fb_max_deg)
        self.fb_max_m = fb_max_m
        self.corr = {}  # episode -> (rotvec, translation) world-frame rigid correction of the carrying wrist
        self.plan = plan
        self.names = hello["joint_names"]
        self.ki = ki
        self.lead = lead_s
        self.finger_lead = finger_lead_s
        self.integral = {}
        # layout of robot_q (pose joints take 7 columns)
        self.qcol = {}
        c = 0
        for n, u in zip(self.names, hello["joint_units"]):
            self.qcol[n] = c
            c += 7 if u == "pose_wxyz" else 1
        self.range = {}
        for n, r, lim in zip(self.names, hello["ctrl_range"], hello["ctrl_limited"]):
            ok = bool(lim) and r is not None
            self.range[n] = (r[0] if ok else None, r[1] if ok else None, ok)

    def update_object_feedback(self, t, obj_pose, episode):
        """Integral correction: rotate/translate the carrying hand about the object so the object meets its reference."""
        if self.plan.obj is None or obj_pose is None or self.fb_gain <= 0:
            return
        rv, tr = self.corr.get(episode, (np.zeros(3), np.zeros(3)))
        ref_p, ref_r, w = self.plan.sample_obj(t)
        c_act = np.asarray(obj_pose[:3])
        r_act = R.from_quat(obj_pose[3:7], scalar_first=True)
        e = (ref_r * r_act.inv()).as_rotvec()
        a = self.fb_gain * CONTROL_DT
        if w <= 0:
            # outside the window: decay the correction back to zero
            rv, tr = rv * (1 - 3 * a), tr * (1 - 3 * a)
        else:
            step = R.from_rotvec(a * w * e)
            new_r = step * R.from_rotvec(rv)
            tr = step.apply(tr - c_act) + c_act + a * w * (ref_p - c_act)
            rv = new_r.as_rotvec()
            ang = np.linalg.norm(rv)
            if ang > self.fb_max_rot:
                rv = rv * self.fb_max_rot / ang
            n = np.linalg.norm(tr)
            if n > self.fb_max_m * 3:
                tr = tr * self.fb_max_m * 3 / n
        self.corr[episode] = (rv, tr)

    def apply_correction(self, pos, rot, episode):
        rv, tr = self.corr.get(episode, (np.zeros(3), np.zeros(3)))
        rc = R.from_rotvec(rv)
        new_pos = rc.apply(pos) + tr
        # limit the net wrist displacement
        d = new_pos - pos
        n = np.linalg.norm(d)
        if n > self.fb_max_m:
            new_pos = pos + d * self.fb_max_m / n
        return new_pos, rc * rot

    def targets(self, t, robot_q=None, episode=None, obj_pose=None):
        if obj_pose is not None:
            self.update_object_feedback(t, obj_pose, episode)
        out = {}
        for side in ("left", "right"):
            pos, rot, _ = self.plan.sample(side, t + self.lead)
            _, _, q = self.plan.sample(side, t + self.finger_lead)
            wname = f"{side}_wrist_joint"
            corrected = side == self.plan.obj_side and self.plan.obj is not None and self.fb_gain > 0
            if corrected:
                pos, rot = self.apply_correction(pos, rot, episode)
            if robot_q is not None and self.ki > 0:
                c = self.qcol[wname]
                actual = np.asarray(robot_q[c:c + 3])
                ref, ref_rot, _ = self.plan.sample(side, t)
                if corrected:
                    ref, _ = self.apply_correction(ref, ref_rot, episode)
                key = (episode, side)
                integ = self.integral.get(key, np.zeros(3))
                integ = np.clip(integ + (ref - actual) * self.ki * CONTROL_DT, -0.03, 0.03)
                self.integral[key] = integ
                pos = pos + integ
            quat = rot.as_quat(scalar_first=True)
            out[wname] = [float(v) for v in pos] + [float(v) for v in quat]
            for j, v in zip(FINGER_JOINTS, q):
                n = f"{side}_{j}"
                lo, hi, lim = self.range[n]
                out[n] = float(np.clip(v, lo, hi)) if lim else float(v)
        return out


def run(socket_path, plan_path, method, ki=2.0, lead_s=0.0, fb_gain=0.0):
    plan = Plan(plan_path)
    body = f"object_{plan.obj}" if plan.obj and fb_gain > 0 else None
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(socket_path)
        hello = receive(stream)
        ctl = Controller(hello, plan, ki=ki, lead_s=lead_s, fb_gain=fb_gain)
        init = ctl.targets(0.0)
        send(stream, start_request(
            hello, method=method,
            controller={"name": "keypoint-ik-playback", "plan": os.path.basename(plan_path),
                        "plan_sha256": plan.sha256, "ki": ki, "lead_s": lead_s, "fb_gain": fb_gain},
            bodies=[body] if body else [],
            initial_robot={e["episode_id"]: init for e in hello["episodes"]}, control_dt_s=CONTROL_DT))
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": ctl.targets(
                    f["time_s"] + CONTROL_DT, f["robot_q"], f["episode_id"],
                    f["bodies"][body][:7] if body else None)}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']} {f.get('detail')}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--socket", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--method", default="kpik")
    p.add_argument("--ki", type=float, default=2.0)
    p.add_argument("--lead", type=float, default=0.0)
    p.add_argument("--fb", type=float, default=0.0, help="object feedback gain (1/s)")
    a = p.parse_args()
    run(a.socket, a.plan, a.method, a.ki, a.lead, a.fb)
