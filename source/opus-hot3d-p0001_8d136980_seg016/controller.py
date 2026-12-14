"""h2r-bench controller client: IK plan + servo feedforward + grasp squeeze, over the bench socket protocol."""

import argparse
import hashlib
import json
import socket
import struct
import sys
import time as _time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

import h2r_io
from plan import plan as make_plan
from servo_ff import Trajectory, hand_inertia
from retarget import HandModel

PROTOCOL = "h2r-evaluation-v2"


def send(stream, message):
    payload = json.dumps(message, allow_nan=False).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def receive(stream):
    def read(n):
        data = b""
        while len(data) < n:
            chunk = stream.recv(n - len(data))
            if not chunk:
                raise ConnectionError("server closed")
            data += chunk
        return data
    msg = json.loads(read(struct.unpack(">I", read(4))[0]))
    if msg.get("type") == "error":
        raise RuntimeError(msg["message"])
    return msg


class Controller:
    def __init__(self, task_dir, cfg):
        self.cfg = cfg
        self.task = h2r_io.load_task(task_dir)
        demo = self.task.demo
        sem = self.task.robot.semantics
        cache = cfg.get("plan_cache")
        if cache and Path(cache).is_file():
            p = dict(np.load(cache))
        else:
            p = make_plan(task_dir, verbose=False, **cfg.get("plan", {}))
            if cache:
                np.savez(cache, **p)
        self.plan = p
        hm = HandModel(self.task.scene_xml, sem)
        self.hm = hm
        t = np.asarray(demo.time_s)
        self.sides = list(self.task.hand_sides)
        self.traj, self.servo, self.inertia, self.finger_names = {}, {}, {}, {}
        for side in self.sides:
            fingers = p[f"{side}_fingers"] + self.squeeze(side)
            wrist = p[f"{side}_wrist"].copy()
            # wrist_rules: [side, first_frame, last_frame, dx, dy, dz] world offset of the planned wrist, ramped
            ramp = cfg.get("rule_ramp", 3)
            fr = np.arange(len(wrist))
            for sd, f0, f1, dx, dy, dz in cfg.get("wrist_rules", []):
                if sd == side:
                    w = np.clip(np.minimum((fr - f0 + ramp) / ramp, (f1 + ramp - fr) / ramp), 0, 1)
                    wrist[:, :3] += w[:, None] * np.array([dx, dy, dz])
            self.traj[side] = Trajectory(t, wrist, fingers, smooth_k=cfg.get("smooth_k", 1))
            wj = sem["hands"][side]["arm"]["joints"][0]
            self.servo[side] = sem["pose_servos"][wj]
            self.inertia[side] = hand_inertia(hm.model, wj, self.servo[side]["body"])
            self.finger_names[side] = sem["hands"][side]["fingers"]["joints"]
        self.wrist_joint = {s: sem["hands"][s]["arm"]["joints"][0] for s in self.sides}
        # object reference and per-hand grasp role (holder share of contact) on the 300 Hz grid
        tt = self.traj[self.sides[0]].t
        opos, oquat = demo.part_pose(demo.part_order[0])
        self.obj_pos = np.stack([np.interp(tt, t, opos[:, i]) for i in range(3)], 1)
        oq = np.asarray(oquat).copy()
        for i in range(1, len(oq)):
            if oq[i] @ oq[i - 1] < 0:
                oq[i] = -oq[i]
        from scipy.spatial.transform import Slerp
        self.obj_rot = Slerp(t, R.from_quat(oq, scalar_first=True))(tt)
        w = {sd: np.convolve(np.clip(p[f"{sd}_near"].sum(1), 0, 2) / 2, np.ones(5) / 5, mode="same") for sd in self.sides}
        self.contact = {sd: np.interp(tt, t, w[sd]) for sd in self.sides}
        # receiver phase: a window after each contact onset during which the hand chases the observed object
        self.state = {}
        self.recv = {}
        rs = cfg.get("recv_s", 0.3)
        for sd in self.sides:
            c = self.contact[sd] > cfg.get("onset_level", 0.5)
            r = np.zeros(len(tt))
            on = np.flatnonzero(c[1:] & ~c[:-1]) + 1
            if c[0]:
                on = np.r_[0, on]
            for o in on:
                others = [self.contact[x][o] for x in self.sides if x != sd]
                if not others or max(others) < 0.5 or sd not in cfg.get("recv_sides", self.sides):
                    continue  # not a handover: the object is not held by the other hand
                k = (tt >= tt[o] - cfg.get("recv_pre_s", 0.1)) & (tt <= tt[o] + rs)
                r[k] = 1.0
            self.recv[sd] = r
        # after a receiver window, until contact ends: integral holder seeded with the receiver correction
        self.after_recv = {}
        for sd in self.sides:
            ar = np.zeros(len(tt))
            r = self.recv[sd]
            ends = np.flatnonzero((r[:-1] > 0.5) & (r[1:] < 0.5)) + 1
            for e0 in ends:
                k = e0
                while k < len(tt) and self.contact[sd][k] > 0.05:
                    ar[k] = 1.0
                    k += 1
            self.after_recv[sd] = ar

    def squeeze(self, side):
        """Extra flexion (T,22) on fingers whose planned phalanges are near the object."""
        cfg = self.cfg
        amount = cfg.get("squeeze", 0.0)
        p = self.plan
        T = len(p[f"{side}_fingers"])
        out = np.zeros((T, 22))
        # finger_rules: [side, first_frame, last_frame, finger (0 thumb .. 4 pinky), delta_rad] extra flexion on the
        # proximal flexion joints of one finger, ramped in and out over ramp frames
        ramp = cfg.get("rule_ramp", 3)
        flexj = {0: [0, 2], 1: [5, 7], 2: [9, 11], 3: [13, 15], 4: [19]}
        for sd, f0, f1, k, delta in cfg.get("finger_rules", []):
            if sd != side:
                continue
            fr = np.arange(T)
            w = np.clip(np.minimum((fr - f0 + ramp) / ramp, (f1 + ramp - fr) / ramp), 0, 1)
            for j in flexj[k]:
                out[:, j] += delta * w
        if amount <= 0:
            return out
        near = p.get(f"{side}_near")
        if near is None:
            return out
        # joint layout per finger: thumb 0-4, index 5-8, middle 9-12, ring 13-16, pinky 17-21
        # proximal flexion joints carry the squeeze (distal joints are weak and buckle)
        flex = {0: [0, 2], 1: [5, 7], 2: [9, 11], 3: [13, 15], 4: [19]}
        dist = cfg.get("squeeze_distal", 0.0)
        distal = {0: [4], 1: [8], 2: [12], 3: [16], 4: [21]}
        thumb_scale = cfg.get("thumb_scale", 1.0)
        for k, idx in flex.items():
            sc = thumb_scale if k == 0 else 1.0
            for j in idx:
                out[:, j] = sc * amount * near[:, k]
            for j in distal[k]:
                out[:, j] = sc * dist * near[:, k]
        return out

    def bind_layout(self, hello):
        """Column offsets of the pose joints in robot_q (7 wide) and robot_dq (6 wide)."""
        q = dq = 0
        self.layout = {}
        for name, unit in zip(hello["joint_names"], hello["joint_units"]):
            self.layout[name] = (q, dq)
            w = 7 if unit == "pose_wxyz" else 1
            q += w
            dq += 6 if unit == "pose_wxyz" else 1

    def observe(self, frame):
        out = {}
        rq, rdq = frame.get("robot_q"), frame.get("robot_dq")
        if rq is None or rdq is None:
            return None
        for side in self.sides:
            a, b = self.layout[self.wrist_joint[side]]
            out[side] = (np.asarray(rq[a:a + 3]), np.asarray(rq[a + 3:a + 7]), np.asarray(rdq[b:b + 3]),
                         np.asarray(rdq[b + 3:b + 6]))
        body = (frame.get("bodies") or {}).get("object_target")
        if body is not None:
            out["object"] = (np.asarray(body[:3]), np.asarray(body[3:7]))
        return out

    def initial(self, hello):
        pose = {}
        for name, bounds, limited, ctrl in zip(hello["joint_names"], hello["ctrl_range"], hello["ctrl_limited"],
                                               hello["joint_controls"]):
            pose[name] = 0.0
        for side in self.sides:
            tr = self.traj[side]
            pose[self.wrist_joint[side]] = [*tr.pos[0].tolist(), *tr.rot[0].as_quat(scalar_first=True).tolist()]
            for n, v in zip(self.finger_names[side], self.plan[f"{side}_fingers"][0]):
                pose[n] = float(v)
        return pose

    def update_correction(self, side, ic, obs, C, dt):
        """Per-hand rigid world correction C = (Rotation, translation) applied to the planned wrist.

        Receiver (handover window): C maps the reference object pose onto the observed one, so the hand approaches
        the object where it is. Holder: C is integrated with the observed object error, C <- D^(k dt) C with
        D = T_ref T_obs^-1, which moves the measured grasp so the object goes to its reference. Without contact C
        decays to identity. Rotation and translation (measured at the object) are clipped.
        """
        cfg = self.cfg
        Rc, tc = C
        valid = (obs is not None and "object" in obs and np.linalg.norm(obs["object"][1]) > 0.5)
        cw = self.contact[side][ic]
        receiving = self.recv[side][ic] >= 0.5
        pref, Rref = self.obj_pos[ic], self.obj_rot[ic]
        # corr_frames: {side: [first, last]} frames where this hand may use object corrections
        win = cfg.get("corr_frames", {}).get(side)
        if win is not None and not (win[0] * 10 <= ic <= win[1] * 10):
            valid = False
        if valid and receiving and cfg.get("recv_gain", 0.0) > 0:
            po, Ro = obs["object"][0], R.from_quat(obs["object"][1], scalar_first=True)
            Rt = R.from_rotvec((Ro * Rref.inv()).as_rotvec() * cfg["recv_gain"])
            tt = po - Rt.apply(pref)
            tt = tt + (1 - cfg["recv_gain"]) * (pref - (Rt.apply(pref) + tt))
            a = min(1.0, dt * cfg.get("recv_rate", 20.0))
            Rc = R.from_rotvec((Rc.as_rotvec() * (1 - a) + Rt.as_rotvec() * a))
            tc = tc * (1 - a) + tt * a
        elif valid and cw > 0.05 and cfg.get("obj_gain", 0.0) > 0 and self.after_recv[side][ic] < 0.5:
            # proportional holder: C = D^g, low-pass filtered
            po, Ro = obs["object"][0], R.from_quat(obs["object"][1], scalar_first=True)
            other = [o for o in self.sides if o != side]
            ow_ = self.contact[other[0]][ic] if other else 0.0
            g = cfg["obj_gain"] * min(1.0, cw / 0.5) * cw / (cw + ow_ + 1e-9)
            Rt = R.from_rotvec((Rref * Ro.inv()).as_rotvec() * g)
            tt = Rt.apply(-po) + po + g * (pref - po)
            a = min(1.0, dt * cfg.get("prop_rate", 60.0))
            Rc = R.from_rotvec(Rc.as_rotvec() * (1 - a) + Rt.as_rotvec() * a)
            tc = tc * (1 - a) + tt * a
        elif valid and cw > 0.05 and cfg.get("int_gain", 0.0) > 0:
            # integral holder after a handover reception
            po, Ro = obs["object"][0], R.from_quat(obs["object"][1], scalar_first=True)
            a = min(1.0, dt * cfg["int_gain"])
            Ra = R.from_rotvec((Rref * Ro.inv()).as_rotvec() * a)
            # x -> Ra (x - po) + po + a (pref - po), composed after C
            Rc = Ra * Rc
            tc = Ra.apply(tc - po) + po + a * (pref - po)
        else:
            a = min(1.0, dt * cfg.get("corr_decay", 2.0))
            Rc = R.from_rotvec(Rc.as_rotvec() * (1 - a))
            tc = tc * (1 - a)
        # clip: rotation angle, and displacement of the reference object point
        rv = Rc.as_rotvec()
        mr = np.radians(cfg.get("recv_max_rot_deg" if receiving else "obj_max_rot_deg", 15.0))
        if np.linalg.norm(rv) > mr:
            Rc = R.from_rotvec(rv * mr / np.linalg.norm(rv))
            tc = tc  # translation re-clipped below
        disp = Rc.apply(pref) + tc - pref
        mt = cfg.get("recv_max_tr" if receiving else "obj_max_tr", 0.03)
        if np.linalg.norm(disp) > mt:
            tc = tc - disp * (1 - mt / np.linalg.norm(disp))
        return Rc, tc

    def targets(self, time_s, base, obs=None, episode=None):
        """obs: optional {side: (pos3, quat_wxyz, linvel_world3, angvel_local3), "object": (pos3, quat_wxyz)}."""
        cfg = self.cfg
        out = dict(base)
        state = self.state.setdefault(episode, {})
        for side in self.sides:
            tr = self.traj[side]
            sv = self.servo[side]
            mass, Irot, Mtr = self.inertia[side]
            i = tr.index(time_s + cfg.get("wrist_lead_s", 0.0))
            ic = tr.index(time_s)
            m_eff = float(np.mean(np.diag(Mtr)))
            ff = cfg.get("ff", 1.0)
            # feedforward through the servo law: target = x + (kd v + M a) / kp
            pos = tr.pos[i] + ff * (sv["kd_translation"] * tr.vel[i] + m_eff * tr.acc[i] * cfg.get("ff_acc", 1.0)) / sv["kp_translation"]
            err = ff * (sv["kd_rotation"] * tr.omega[i] + cfg.get("ff_acc", 1.0) * Irot @ tr.alpha[i]) / sv["kp_rotation"]
            rot = tr.rot[i] * R.from_rotvec(err)
            ref_p, ref_r = tr.pos[ic], tr.rot[ic]
            # object-pose correction (per episode and hand), see update_correction
            C, last_t = state.get(side, ((R.identity(), np.zeros(3)), None))
            dt = 0.0 if last_t is None else max(0.0, time_s - last_t)
            if cfg.get("obj_gain", 0.0) > 0 or cfg.get("recv_gain", 0.0) > 0:
                C = self.update_correction(side, ic, obs, C, dt)
            state[side] = (C, time_s)
            Ra, tcorr = C
            pos = Ra.apply(pos) + tcorr
            rot = Ra * rot
            ref_p = Ra.apply(ref_p) + tcorr
            ref_r = Ra * ref_r
            # wrist feedback on the observed wrist state, towards the corrected reference
            kfb, dfb = cfg.get("fb_kp", 0.0), cfg.get("fb_kd", 0.0)
            kfbr, dfbr = cfg.get("fb_kp_rot", 0.0), cfg.get("fb_kd_rot", 0.0)
            if obs is not None and side in obs and (kfb or dfb or kfbr or dfbr):
                op, oq, ov, ow = obs[side]
                pos = pos + kfb * (ref_p - op) + dfb * (Ra.apply(tr.vel[ic]) - ov) * sv["kd_translation"] / sv["kp_translation"]
                ro = R.from_quat(oq, scalar_first=True)
                rerr = (ro.inv() * ref_r).as_rotvec()  # local frame of the observed wrist
                rot = rot * R.from_rotvec(kfbr * rerr + dfbr * (tr.omega[ic] - ow) * sv["kd_rotation"] / sv["kp_rotation"])
            out[self.wrist_joint[side]] = [*pos.tolist(), *rot.as_quat(scalar_first=True).tolist()]
            j = tr.index(time_s + cfg.get("finger_lead_s", 0.05))
            for n, v in zip(self.finger_names[side], tr.fingers[j]):
                out[n] = float(v)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", default="ik-ff-squeeze")
    ap.add_argument("--config", default=None, help="JSON config file")
    ap.add_argument("--set", action="append", default=[], help="key=value (JSON value)")
    args = ap.parse_args()
    cfg = {}
    if args.config:
        cfg.update(json.load(open(args.config)))
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)
    ctl = Controller(args.task, cfg)
    control_ticks = int(cfg.get("control_ticks", 2))
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        assert hello["protocol"] == PROTOCOL, hello.get("protocol")
        pose = ctl.initial(hello)
        ctl.bind_layout(hello)
        digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()
                                + b"".join(Path(__file__).with_name(f).read_bytes()
                                           for f in ("retarget.py", "plan.py", "servo_ff.py", "controller.py", "main.py"))).hexdigest()
        send(stream, {"type": "start", "task_id": hello["task_id"],
                      "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                                  "controller": {"name": "ik-ff-squeeze", "config": cfg, "code_sha256": digest}},
                      "requirements": {"bodies": ["object_target"], "contacts": False,
                                       "control_dt_s": control_ticks * hello["dt_s"]},
                      "initial_robot": {e["episode_id"]: pose for e in hello["episodes"]}})
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": ctl.targets(f["time_s"], pose, ctl.observe(f), f["episode_id"])}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']}", flush=True)


if __name__ == "__main__":
    main()
