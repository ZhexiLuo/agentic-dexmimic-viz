"""DexRetargetBench controller: keypoint-IK replay with servo feed-forward and contact-gated bimanual squeeze.

    python main.py --task <task dir> --socket /tmp/h2r_x.sock --method <method>

The plan (IK + contact gates) is computed by plan.py from the task's demo and cached next to this file.
"""
import argparse
import hashlib
import json
import os
import socket
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
FLEX = {"thumb_MCP_FE": 1.0, "thumb_IP": 1.0, "thumb_CMC_FE": 0.5,
        "index_MCP_FE": 1.0, "index_PIP": 1.0, "index_DIP": 0.7,
        "middle_MCP_FE": 1.0, "middle_PIP": 1.0, "middle_DIP": 0.7,
        "ring_MCP_FE": 1.0, "ring_PIP": 1.0, "ring_DIP": 0.7,
        "pinky_MCP_FE": 1.0, "pinky_PIP": 1.0, "pinky_DIP": 0.7}
FINGER_OF = {"thumb": 0, "index": 1, "middle": 2, "ring": 3, "pinky": 4}

DEFAULTS = dict(control_hz=30.0, squeeze_m=0.10, close_rad=0.3, lead_s=None, bottom_min=8.0,
                lift_ff=1.0, inter=1.0, fb_pos=1.0, fb_rot=1.0, fb_max=0.08, fb_rot_max=0.6,
                grav=0.0, obj_mass=1.09, squeeze_single=0.0, grav_single=1.0, close_single=0.3,
                lid_gain=0.0, lid_max=0.06, lid_min=5.0, fb_int=0.0, int_max=0.04, lift_z=0.84)


def load_plan(task_path, cache):
    if cache.is_file():
        return dict(np.load(cache))
    import mujoco
    import h2r_io
    from plan import build_plan
    task = h2r_io.load_task(task_path)
    model = mujoco.MjModel.from_xml_path(str(Path(task_path) / "scene.xml"))
    plan = build_plan(model, task.demo.arrays, task.robot.semantics)
    np.savez(cache, **plan)
    return plan


class Controller:
    def __init__(self, plan, hello, params):
        self.p = params
        self.plan = plan
        self.t_ref = plan["time_s"]
        self.names = hello["joint_names"]
        self.controls = dict(zip(self.names, hello["joint_controls"]))
        self.ctrl_range = dict(zip(self.names, hello["ctrl_range"]))
        self.dt = 1.0 / params["control_hz"]
        T = len(self.t_ref)
        fs = 1.0 / (self.t_ref[1] - self.t_ref[0])
        self.hands = {}
        for side in ("left", "right"):
            W = plan[f"{side}_wrist"]
            pos = W[:, :3]
            rot = R.from_quat(W[:, 3:], scalar_first=True)
            # smooth velocities/accelerations for feed-forward
            vel = np.gradient(pos, axis=0) * fs
            acc = np.gradient(vel, axis=0) * fs
            rv = (rot[1:] * rot[:-1].inv()).as_rotvec() * fs  # world-frame angular velocity
            w = np.vstack([rv[:1], 0.5 * (rv[1:] + rv[:-1]), rv[-1:]])
            alpha = np.gradient(w, axis=0) * fs
            fjoints = [n for n in self.names if n.startswith(side + "_") and self.controls[n] == "position"]
            flex = np.zeros(len(fjoints))
            fidx = np.zeros(len(fjoints), dtype=int)
            for k, n in enumerate(fjoints):
                short = n[len(side) + 1:]
                flex[k] = FLEX.get(short, 0.0)
                fidx[k] = FINGER_OF[short.split("_")[0]]
            part = plan[f"{side}_part"]
            from scipy.ndimage import uniform_filter1d
            bottom = uniform_filter1d((part[:, 0] >= params["bottom_min"]).astype(float), 9)
            sq = plan[f"{side}_contact"] * bottom
            lid = uniform_filter1d(((part[:, 1] > part[:, 0]) & (part[:, 1] >= params["lid_min"])).astype(float), 9)
            self.hands[side] = dict(pos=pos, rot=rot, vel=vel, acc=acc, w=w, alpha=alpha, fjoints=fjoints,
                                    flex=flex, fidx=fidx, fing=plan[f"{side}_fingers"],
                                    gate=plan[f"{side}_contact"], tipgate=plan[f"{side}_tipcontact"],
                                    sq=sq, push=plan[f"{side}_push"], lid=lid)
        self.ptrans = {s: hello_servo for s, hello_servo in []}

    def interp(self, arr, t):
        x = np.clip(t, self.t_ref[0], self.t_ref[-1])
        i = int(np.clip(np.searchsorted(self.t_ref, x) - 1, 0, len(self.t_ref) - 2))
        a = (x - self.t_ref[i]) / (self.t_ref[i + 1] - self.t_ref[i])
        return (1 - a) * arr[i] + a * arr[i + 1], i, a

    def feedback(self, frame, t_now):
        """Object pose error (reference - observed) of the bottom part: position error and rotation."""
        if frame is None or not frame.get("bodies") or "object_bottom" not in frame["bodies"]:
            return None
        b = frame["bodies"]["object_bottom"]
        p_obs = np.array(b[:3])
        R_obs = R.from_quat(b[3:7], scalar_first=True)
        p_ref = self.interp(self.obj_pos, t_now)[0]
        i = int(np.clip(round(t_now * 30.0), 0, len(self.obj_pos) - 1))
        R_ref = self.obj_rot[i]
        com_local = self.obj_com
        c_obs = p_obs + R_obs.apply(com_local)
        c_ref = p_ref + R_ref.apply(com_local)
        rv = (R_ref * R_obs.inv()).as_rotvec()
        lidinfo = None
        if "object_top" in frame["bodies"] and frame.get("object_q"):
            tb = frame["bodies"]["object_top"]
            o = np.array(tb[:3])
            axis = -R.from_quat(tb[3:7], scalar_first=True).apply([0.0, 0.0, 1.0])
            h_ref = float(np.interp(np.clip(t_now, self.t_ref[0], self.t_ref[-1]), self.t_ref, self.hinge_ref))
            tips = {}
            for side in ("left", "right"):
                pts = [frame["bodies"][f"{side}_{f}_fingertip"][:3] for f in ("thumb", "index", "middle")
                       if f"{side}_{f}_fingertip" in frame["bodies"]]
                if pts:
                    tips[side] = np.mean(pts, axis=0)
            lidinfo = (o, axis, h_ref - float(frame["object_q"][0]), tips)
        return c_ref - c_obs, rv, c_obs, lidinfo

    def targets(self, t_next, servo, fb=None, state=None):
        out = {}
        if fb is not None and state is not None:
            ep = fb[0]
            sqsum = sum(self.interp(hh["sq"], t_next)[0] for hh in self.hands.values())
            if sqsum > 0.5:
                state["int"] = np.clip(state.get("int", np.zeros(3)) + self.p["fb_int"] * ep * self.dt,
                                       -self.p["int_max"], self.p["int_max"])
            else:
                state["int"] = state.get("int", np.zeros(3)) * 0.95
            fb = (fb[0], fb[1], fb[2], state["int"], fb[3])
        sqs = {sd: self.interp(hh["sq"], t_next)[0] for sd, hh in self.hands.items()}
        poss = {sd: self.interp(hh["pos"], t_next)[0] for sd, hh in self.hands.items()}
        for side, h in self.hands.items():
            pos, i, a = self.interp(h["pos"], t_next)
            vel = self.interp(h["vel"], t_next)[0]
            acc = self.interp(h["acc"], t_next)[0]
            w = self.interp(h["w"], t_next)[0]
            alpha = self.interp(h["alpha"], t_next)[0]
            rot = R.from_quat(h["rot"][i].as_quat(), ) if a < 0.5 else h["rot"][i + 1]
            rot = (h["rot"][i + 1] * h["rot"][i].inv()) ** a * h["rot"][i] if True else rot
            s = servo[side]
            tau_t = s["kd_translation"] / s["kp_translation"]
            tau_r = s["kd_rotation"] / s["kp_rotation"]
            m_t = s["mass"] / s["kp_translation"]
            i_r = s["inertia"] / s["kp_rotation"]
            sq = self.interp(h["sq"], t_next)[0]
            push = self.interp(h["push"], t_next)[0]
            push /= np.linalg.norm(push) + 1e-9
            other = "right" if side == "left" else "left"
            both = min(sq, sqs[other]) * self.p["inter"]
            if both > 0:
                inter = poss[other] - poss[side]
                inter /= np.linalg.norm(inter) + 1e-9
                push = (1 - both) * push + both * inter
                push /= np.linalg.norm(push) + 1e-9
            single = max(sq - min(sq, sqs[other]), 0.0)
            sq_single = self.p["squeeze_m"] if self.p["squeeze_single"] is None else self.p["squeeze_single"]
            sq_amt = self.p["squeeze_m"] * (sq - single) + sq_single * single
            cmd_pos = pos + tau_t * vel + m_t * acc + sq_amt * push
            # carry the object's weight: share of m g on this hand, through the translation servo stiffness
            lifted = float(np.clip((self.interp(self.obj_pos, t_next)[0][2] - self.p["lift_z"]) / 0.02, 0, 1))
            sqo = sqs[other]
            if sq + sqo > 1e-3:
                share = sq / (sq + sqo) * min(1.0, sq + sqo)
                cmd_pos[2] += self.p["grav"] * lifted * share * self.p["obj_mass"] * 9.81 / s["kp_translation"]
            if fb is not None and len(fb) > 4 and fb[4] is not None and self.p["lid_gain"] > 0:
                lg = self.interp(h["lid"], t_next)[0]
                o, axis, herr, tips = fb[4]
                if lg > 0 and side in tips:
                    u = np.cross(axis, tips[side] - o)
                    dl = self.p["lid_gain"] * lg * herr * u
                    nl = np.linalg.norm(dl)
                    if nl > self.p["lid_max"]:
                        dl *= self.p["lid_max"] / nl
                    cmd_pos = cmd_pos + dl
            cmd_pos[2] += self.p["grav_single"] * lifted * single * self.p["obj_mass"] * 9.81 / s["kp_translation"]
            cmd_rot = R.from_rotvec(tau_r * w + i_r * alpha) * rot
            if fb is not None and sq > 0:
                ep, rv, c_obs = fb[:3]
                n = np.linalg.norm(rv)
                if n > self.p["fb_rot_max"]:
                    rv = rv * self.p["fb_rot_max"] / n
                Rc = R.from_rotvec(self.p["fb_rot"] * sq * rv)
                d = self.p["fb_pos"] * sq * ep + (Rc.apply(pos - c_obs) - (pos - c_obs))
                if len(fb) > 3:
                    d = d + sq * fb[3]
                nd = np.linalg.norm(d)
                if nd > self.p["fb_max"]:
                    d *= self.p["fb_max"] / nd
                cmd_pos = cmd_pos + d
                cmd_rot = Rc * cmd_rot
            q = cmd_rot.as_quat(scalar_first=True)
            out[f"{side}_wrist_joint"] = [float(v) for v in cmd_pos] + [float(v) for v in q]
            fing = self.interp(h["fing"], t_next)[0]
            tg = self.interp(h["tipgate"], t_next)[0]
            g = self.interp(h["gate"], t_next)[0]
            close = (self.p["close_rad"] + self.p["close_single"] * single) * h["flex"] * np.maximum(tg[h["fidx"]], 0.0) * g
            fing = fing + close
            for n, v in zip(h["fjoints"], fing):
                lo, hi = self.ctrl_range[n]
                out[n] = float(np.clip(v, lo, hi))
        return out


def controller_hash():
    hsh = hashlib.sha256()
    for name in ("main.py", "plan.py", "ik.py"):
        f = HERE / name
        if f.is_file():
            hsh.update(f.read_bytes())
    return hsh.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default="ik-ff-squeeze")
    ap.add_argument("--plan", default=None, help="plan cache (npz); default plan_cache.npz next to main.py")
    ap.add_argument("--params", default=None, help="JSON overrides of DEFAULTS")
    args = ap.parse_args()
    params = dict(DEFAULTS)
    if args.params:
        params.update(json.loads(args.params))
    import sys
    sys.path.insert(0, str(HERE))
    from h2r_io import client
    import h2r_io
    task = h2r_io.load_task(args.task)
    plan = load_plan(args.task, Path(args.plan) if args.plan else HERE / "plan_cache.npz")
    servo = {}
    for side in ("left", "right"):
        s = dict(task.robot.semantics["pose_servos"][f"{side}_wrist_joint"])
        s["mass"] = 2.0 + 0.6506 + 0.15  # carriage + palm + fingers (approx.)
        s["inertia"] = 0.2
        servo[side] = s

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = client.receive(stream)
        if os.environ.get("H2R_DUMP_HELLO"):
            Path(os.environ["H2R_DUMP_HELLO"]).write_text(json.dumps(hello))
        ctl = Controller(plan, hello, params)
        A = task.demo.arrays
        ctl.obj_pos = np.asarray(A["part_pos_m"])[:, 0]
        ctl.obj_rot = R.from_quat(np.asarray(A["part_quat_wxyz"])[:, 0], scalar_first=True)
        ctl.hinge_ref = np.asarray(A["joint_hinge_rad"]).reshape(-1)
        ctl.obj_com = np.array([0.064, 0.124, 0.072])  # bottom-part centre of mass in its body frame (scene.xml)
        init = ctl.targets(0.0, servo)
        # initial pose: plan frame 0 without feed-forward
        for side, h in ctl.hands.items():
            init[f"{side}_wrist_joint"] = [float(v) for v in h["pos"][0]] + [float(v) for v in h["rot"][0].as_quat(scalar_first=True)]
        controller = {"name": "ik-ff-squeeze", "sha256": controller_hash(), "params": params}
        req = client.start_request(hello, method=args.method, controller=controller,
                                   initial_robot={e["episode_id"]: init for e in hello["episodes"]},
                                   control_dt_s=ctl.dt, bodies=["object_bottom", "object_top"] + [
                                       f"{sd}_{f}_fingertip" for sd in ("left", "right") for f in ("thumb", "index", "middle")])
        client.send(stream, req)
        frames = client.receive(stream)
        states = {}
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                cmds[f["episode_id"]] = {"tick": f["tick"],
                                         "joint_targets": ctl.targets(f["time_s"] + ctl.dt, servo,
                                                                       ctl.feedback(f, f["time_s"]),
                                                                       states.setdefault(f["episode_id"], {}))}
            client.send(stream, {"type": "step", "commands": cmds})
            frames = client.receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} {f.get('detail')} tick {f['tick']}")


if __name__ == "__main__":
    main()
