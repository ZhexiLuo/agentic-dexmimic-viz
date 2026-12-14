"""h2r-bench controller: replays the keypoint-IK plan with closed-loop wrist correction and contact-gated grip.

    python main.py --socket /tmp/h2r_x.sock --method opus-kpik-wristpi [--plan plan.npz] [--task <task_dir> --build]

Online loop per control period (1/60 s), all episodes in lockstep:
  * wrist command = plan pose + inverse pose-servo feedforward (kd v + M a) / kp (translation and rotation);
  * + object-weight feedforward (m g / kp in z, shared by the gripping hands);
  * + integral correction of the observed wrist error w.r.t. the plan (weak 300 N/m / 20 N m/rad pose servo);
  * + object feedback: gripping wrists are shifted by OBJ_FOLLOW x the rigid motion from the reference to the observed
    laptop pose (negative: counteract the object error);
  * fingers = IK joints + contact-gated flexion bias (grip_schedule.py) on the fingers the human has on the laptop.
"""

import argparse
import hashlib
import json
import os
import socket

import numpy as np

from h2r_io.client import send, receive, start_request

HERE = os.path.dirname(os.path.abspath(__file__))
METHOD = "opus-kpik-wristpi"
CONTROL_DT = 1.0 / 60.0

# Tunables
LEAD_S = 0.0
KI_ROT = 3.0          # 1/s integral rate on wrist orientation error
I_POS_MAX = 0.06      # m
I_ROT_MAX = 0.35      # rad
GRIP_BIAS = 1.4     # rad added to flexion joints while gripping
GRIP_JOINT_KEYS = ("MCP_FE", "PIP", "DIP", "IP", "CMC_FE")
GRIP_GAIN = {"MCP_FE": 1.0, "PIP": 1.0, "DIP": 0.6, "IP": 1.0, "CMC_FE": 0.5}
# Pose servo of vw_free_sharpa_wave (robot semantics `pose_servos`, not sent in hello): F = kp (x* - x) - kd v
KP_T, KD_T, KP_R, KD_R = 300.0, 62.43, 20.0, 4.07
MASS = 3.25           # carriage + hand subtree mass (kg)
INERTIA = 0.21        # carriage + hand rotational inertia about the carriage (kg m^2)
# Object feedback through gripping hands: the wrist is moved by OBJ_FOLLOW x the rigid motion taking the reference object
# pose to the observed one. Negative = counteract (push the held object back towards its reference).
OBJ_FOLLOW = -1.0
OBJ_SHIFT_MAX = 0.10  # m, cap of the object-feedback wrist shift
OBJ_MASS = 1.056      # laptop mass (bottom + top) from the task model, kg
LOAD_FF = 1.0         # share of the object weight fed forward to gripping wrists
KI_POS = 10.0         # 1/s integral rate on wrist position error
FF_SMOOTH = 1.5       # Gaussian sigma (frames) for the derivative estimates


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_to_rotvec(q):
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    if s < 1e-9:
        return 2 * q[1:]
    return 2 * np.arctan2(s, q[0]) * q[1:] / s


def rotvec_to_quat(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.array([1.0, *(0.5 * v)])
    return np.array([np.cos(a / 2), *(np.sin(a / 2) * v / a)])


def slerp(q0, q1, u):
    if np.dot(q0, q1) < 0:
        q1 = -q1
    d = quat_mul(quat_conj(q0), q1)
    return quat_mul(q0, rotvec_to_quat(u * quat_to_rotvec(d)))


class Plan:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.t = z["time_s"]
        self.meta = json.loads(str(z["meta"]))
        self.sides = [k[:-6] for k in z.files if k.endswith("_wrist")]
        self.wrist = {s: z[f"{s}_wrist"].copy() for s in self.sides}
        self.fingers = {s: z[f"{s}_fingers"] for s in self.sides}
        self.grip = {s: z[f"{s}_grip"] if f"{s}_grip" in z.files else np.zeros((len(self.t), 5)) for s in self.sides}
        for s in self.sides:  # continuous quaternion signs
            q = self.wrist[s][:, 3:]
            for i in range(1, len(q)):
                if np.dot(q[i], q[i - 1]) < 0:
                    q[i] = -q[i]
        self.obj = z["object_root"].copy() if "object_root" in z.files else None
        if self.obj is not None:
            for i in range(1, len(self.obj)):
                if np.dot(self.obj[i, 3:], self.obj[i - 1, 3:]) < 0:
                    self.obj[i, 3:] = -self.obj[i, 3:]
        self.feedforward()
        with open(path, "rb") as f:
            self.sha256 = hashlib.sha256(f.read()).hexdigest()

    def feedforward(self):
        """Inverse servo dynamics: command = ref + (kd v + M a) / kp (translation), same in the body frame for rotation."""
        dt = float(np.median(np.diff(self.t)))
        k = np.arange(-5, 6)
        ker = np.exp(-0.5 * (k / FF_SMOOTH) ** 2)
        ker /= ker.sum()

        def smooth(x):
            xp = np.concatenate([np.repeat(x[:1], 5, 0), x, np.repeat(x[-1:], 5, 0)])
            return np.stack([np.convolve(xp[:, j], ker, mode="valid") for j in range(x.shape[1])], 1)

        self.cmd_wrist = {}
        for s in self.sides:
            W = self.wrist[s]
            p = smooth(W[:, :3])
            v = np.gradient(p, dt, axis=0)
            a = np.gradient(v, dt, axis=0)
            om = np.zeros((len(W), 3))
            for i in range(len(W) - 1):
                om[i] = quat_to_rotvec(quat_mul(quat_conj(W[i, 3:]), W[i + 1, 3:])) / dt
            om[-1] = om[-2]
            om = smooth(om)
            al = np.gradient(om, dt, axis=0)
            cmd = W.copy()
            cmd[:, :3] = W[:, :3] + (KD_T * v + MASS * a) / KP_T
            off = (KD_R * om + INERTIA * al) / KP_R
            for i in range(len(W)):
                cmd[i, 3:] = quat_mul(W[i, 3:], rotvec_to_quat(off[i]))
            self.cmd_wrist[s] = cmd

    def at(self, t, command=False):
        t = float(np.clip(t, self.t[0], self.t[-1]))
        i = int(min(np.searchsorted(self.t, t, side="right") - 1, len(self.t) - 2))
        u = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        out = {}
        for s in self.sides:
            src = self.cmd_wrist[s] if command else self.wrist[s]
            w0, w1 = src[i], src[i + 1]
            pos = (1 - u) * w0[:3] + u * w1[:3]
            q = slerp(w0[3:], w1[3:], u)
            f = (1 - u) * self.fingers[s][i] + u * self.fingers[s][i + 1]
            g = (1 - u) * self.grip[s][i] + u * self.grip[s][i + 1]
            out[s] = (pos, q, f, g)
        if self.obj is not None:
            o0, o1 = self.obj[i], self.obj[i + 1]
            out["object"] = ((1 - u) * o0[:3] + u * o1[:3], slerp(o0[3:], o1[3:], u))
        return out


class Controller:
    def __init__(self, hello, plan):
        self.plan = plan
        self.names = hello["joint_names"]
        self.controls = dict(zip(hello["joint_names"], hello["joint_controls"]))
        self.ranges = {n: (r, l) for n, r, l in zip(hello["joint_names"], hello["ctrl_range"], hello["ctrl_limited"])}
        self.layout = []  # (name, start, width) in robot_q
        k = 0
        for n in self.names:
            w = 7 if self.controls[n] == "pose" else 1
            self.layout.append((n, k, w))
            k += w
        self.grip_mask = {}
        for s in plan.sides:
            fn = plan.meta[f"{s}_finger_names"]
            # (22, 5) map: flexion joint of finger f gets grip[f]
            M = np.zeros((len(fn), 5))
            for j, n in enumerate(fn):
                for f, finger in enumerate(("thumb", "index", "middle", "ring", "pinky")):
                    if f"_{finger}_" in n and any(n.endswith(key) for key in GRIP_JOINT_KEYS):
                        M[j, f] = GRIP_GAIN.get(n.split(finger + "_")[1], 1.0)
            self.grip_mask[s] = M
        self.state = {}
        self.obj_body = plan.meta.get("object_root_body") if plan.obj is not None else None
        if self.obj_body and self.obj_body not in hello.get("observation", {}).get("bodies", []):
            self.obj_body = None

    @staticmethod
    def follow(pos, q, obj_ref, obj_obs, alpha):
        """Move a wrist pose by `alpha` of the rigid motion taking the reference object pose to the observed one."""
        if alpha == 0:
            return pos, q
        dq = quat_mul(obj_obs[1], quat_conj(obj_ref[1]))
        if dq[0] < 0:
            dq = -dq
        rv = quat_to_rotvec(dq)
        Rpos = quat_mul(quat_mul(dq, np.array([0.0, *(pos - obj_ref[0])])), quat_conj(dq))[1:]
        target = obj_obs[0] + Rpos
        shift = alpha * (target - pos)
        n = np.linalg.norm(shift)
        if n > OBJ_SHIFT_MAX:
            shift *= OBJ_SHIFT_MAX / n
        return pos + shift, quat_mul(rotvec_to_quat(alpha * rv), q)

    def targets_at(self, t, ep=None, frame=None):
        ref = self.plan.at(t + LEAD_S, command=True)
        now = self.plan.at(t)
        st = self.state.setdefault(ep, {s: {"ip": np.zeros(3), "ir": np.zeros(3)} for s in self.plan.sides})
        out = {}
        robot_q = None if frame is None else np.asarray(frame["robot_q"], float)
        obj_obs = None
        if frame is not None and self.obj_body and frame.get("bodies") and self.obj_body in frame["bodies"]:
            b = np.asarray(frame["bodies"][self.obj_body][:7], float)
            obj_obs = (b[:3], b[3:] / np.linalg.norm(b[3:]))
        gmax = {s: float(np.max(ref[s][3])) for s in self.plan.sides}
        gsum = sum(gmax.values())
        for s in self.plan.sides:
            pos, q, f, g = ref[s]
            if gsum > 0.5 and LOAD_FF > 0:
                pos = pos + np.array([0.0, 0.0, LOAD_FF * OBJ_MASS * 9.81 / KP_T * gmax[s] / gsum])
            if obj_obs is not None and "object" in now:
                alpha = OBJ_FOLLOW * float(np.max(g))
                pos, q = self.follow(pos, q, now["object"], obj_obs, alpha)
                pn, qn = self.follow(now[s][0], now[s][1], now["object"], obj_obs, alpha)
                now[s] = (pn, qn) + tuple(now[s][2:])
            if robot_q is not None:
                n, k, _ = next(x for x in self.layout if x[0] == f"{s}_wrist_joint")
                obs = robot_q[k:k + 7]
                ep_ = now[s][0] - obs[:3]
                er = quat_to_rotvec(quat_mul(now[s][1], quat_conj(obs[3:] / np.linalg.norm(obs[3:]))))
                st[s]["ip"] = np.clip(st[s]["ip"] + KI_POS * CONTROL_DT * ep_, -I_POS_MAX, I_POS_MAX)
                ir = st[s]["ir"] + KI_ROT * CONTROL_DT * er
                a = np.linalg.norm(ir)
                st[s]["ir"] = ir if a < I_ROT_MAX else ir * I_ROT_MAX / a
            pos = pos + st[s]["ip"]
            q = quat_mul(rotvec_to_quat(st[s]["ir"]), q)
            q = q / np.linalg.norm(q)
            out[f"{s}_wrist_joint"] = [*map(float, pos), *map(float, q)]
            fv = f + GRIP_BIAS * (self.grip_mask[s] @ g)
            for n, v in zip(self.plan.meta[f"{s}_finger_names"], fv):
                out[n] = float(v)
        for n in self.names:  # clip to control ranges
            if n in out and self.controls[n] == "position":
                (lo, hi), lim = self.ranges[n]
                if lim:
                    out[n] = float(min(max(out[n], lo), hi))
        missing = [n for n in self.names if n not in out]
        if missing:
            raise RuntimeError(f"plan misses joints {missing}")
        return out


def run(socket_path, plan_path, method):
    plan = Plan(plan_path)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(socket_path)
        hello = receive(stream)
        ctl = Controller(hello, plan)
        init = ctl.targets_at(0.0 - LEAD_S)
        msg = start_request(hello, method=method,
                            controller={"name": "keypoint-IK replay + wrist PI + contact-gated grip",
                                        "plan_sha256": plan.sha256},
                            initial_robot={e["episode_id"]: init for e in hello["episodes"]},
                            control_dt_s=CONTROL_DT,
                            bodies=[ctl.obj_body] if ctl.obj_body else [])
        send(stream, msg)
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                cmds[f["episode_id"]] = {"tick": f["tick"],
                                         "joint_targets": ctl.targets_at(f["time_s"], f["episode_id"], f)}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
            if frames.get("type") == "error":
                raise RuntimeError(frames)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']} {f.get('detail', '')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--plan", default=os.path.join(HERE, "plan.npz"))
    ap.add_argument("--task", help="task directory (needed with --build)")
    ap.add_argument("--build", action="store_true", help="recompute the plan from the task before connecting")
    a = ap.parse_args()
    if a.build:
        from build_plan import build
        build(a.task, a.plan)
    run(a.socket, a.plan, a.method)


if __name__ == "__main__":
    main()
