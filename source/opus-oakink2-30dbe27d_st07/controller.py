"""Plan-playback controller for h2r-bench: feedforward-compensated wrist pose servo + finger position targets."""

import json
import socket
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

from h2r_io import client as proto

CONTROL_TICKS = 5  # physics steps per control period (300 Hz physics -> 60 Hz control)


def wxyz_to_R(q):
    q = np.asarray(q)
    return R.from_quat(q[..., [1, 2, 3, 0]])


class PlanTrajectory:
    """Time-parameterized robot targets built from a 30 Hz plan."""

    def __init__(self, plan, time_s, servos, ff_gain=1.0, rot_ff_gain=1.0):
        self.t = np.asarray(time_s)
        self.hands = {}
        for side, p in plan["hands"].items():
            pos, quat, q = np.asarray(p["pos"]), np.asarray(p["quat"]), np.asarray(p["q"])
            dt = self.t[1] - self.t[0]
            v = np.gradient(pos, dt, axis=0)
            a = np.gradient(v, dt, axis=0)
            rot = wxyz_to_R(quat)
            # body-frame angular velocity via finite differences
            w = np.zeros_like(pos)
            rel = (rot[:-1].inv() * rot[1:]).as_rotvec() / dt
            w[1:-1] = 0.5 * (rel[:-1] + rel[1:]); w[0] = rel[0]; w[-1] = rel[-1]
            al = np.gradient(w, dt, axis=0)
            s = servos[p["wrist_joint"]]
            m_eff = (s["kd_translation"] / 2) ** 2 / s["kp_translation"]
            i_eff = (s["kd_rotation"] / 2) ** 2 / s["kp_rotation"]
            pos_cmd = pos + ff_gain * (s["kd_translation"] * v + m_eff * a) / s["kp_translation"]
            err = rot_ff_gain * (s["kd_rotation"] * w + i_eff * al) / s["kp_rotation"]
            rot_cmd = rot * R.from_rotvec(err)
            self.hands[side] = dict(pos=pos_cmd, rot=rot_cmd, slerp=Slerp(self.t, rot_cmd), q=q,
                                    joints=p["joints"], wrist_joint=p["wrist_joint"], pos0=pos[0], quat0=quat[0])
        self.extra = plan.get("finger_offsets", {})

    def initial(self):
        """Initial robot pose: the plan's first frame without the velocity feedforward offset."""
        out = self.targets(0.0)
        for side, h in self.hands.items():
            q = h["quat0"] / np.linalg.norm(h["quat0"])
            out[h["wrist_joint"]] = [*map(float, h["pos0"]), *map(float, q)]
        return out

    def targets(self, time_s):
        tt = float(np.clip(time_s, self.t[0], self.t[-1]))
        out = {}
        for side, h in self.hands.items():
            pos = np.array([np.interp(tt, self.t, h["pos"][:, k]) for k in range(3)])
            qw = h["slerp"]([tt]).as_quat()[0]
            out[h["wrist_joint"]] = [*map(float, pos), float(qw[3]), float(qw[0]), float(qw[1]), float(qw[2])]
            for k, name in enumerate(h["joints"]):
                out[name] = float(np.interp(tt, self.t, h["q"][:, k]))
        return out


def run(socket_path, plan, time_s, method, controller_info, lead_s=0.0, idle_targets=None, ff_gain=1.0):
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(socket_path)
        hello = proto.receive(stream)
        assert hello["protocol"] == proto.PROTOCOL, hello.get("protocol")
        dt = hello["dt_s"]
        servos = plan["servos"]
        traj = PlanTrajectory(plan, time_s, servos, ff_gain=ff_gain)
        names = hello["joint_names"]
        lims = {n: (r, l) for n, r, l in zip(names, hello["ctrl_range"], hello["ctrl_limited"])}

        def full(tgt):
            res = {}
            for n in names:
                v = tgt.get(n, (idle_targets or {}).get(n, 0.0))
                if not isinstance(v, list):
                    r, l = lims[n]
                    if l:
                        v = min(max(v, r[0]), r[1])
                res[n] = v
            return res

        # initial pose: plan at t=0 without feedforward offsets (zero velocity start)
        init = full(traj.initial())
        control_dt = CONTROL_TICKS * dt
        proto.send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": method,
                        "controller": controller_info},
            "requirements": {"bodies": [], "contacts": False, "control_dt_s": control_dt},
            "initial_robot": {e["episode_id"]: init for e in hello["episodes"]},
        })
        frames = proto.receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                t_next = f["time_s"] + control_dt + lead_s
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": full(traj.targets(t_next))}
            proto.send(stream, {"type": "step", "commands": cmds})
            frames = proto.receive(stream)
        result = []
        for f in frames["episodes"]:
            result.append((f["seed"], f.get("reason"), f["tick"]))
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']} {f.get('detail','')}")
        return result
