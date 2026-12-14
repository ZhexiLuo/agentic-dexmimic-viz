"""Closed-loop analytic retargeting controller for one h2r-bench task.

The controller connects to `h2r-bench evaluate-server`, proposes an initial robot pose, and then, once per
control period, solves the robot hand IK against the human MANO reference of the task at the current time and
sends the wrist pose and finger joint targets.  Feedback on the observed joint state (the frames the server
sends) rejects servo error, observation bias and action delay; the reference itself is fixed by the task.

    python main.py --socket /tmp/h2r.sock --task /path/to/task --method my-method
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time

import numpy as np

import h2r_io
from h2r_io import client as h2r_client

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import retarget as rt  # noqa: E402  (after the path fix so `python main.py` works from anywhere)


def log(message):
    print(f"[controller] {message}", file=sys.stderr, flush=True)


class Policy:
    """Reference tracking policy: wrist pose + finger IK, with feedback on the observed state."""

    def __init__(self, task, args):
        self.args = args
        import mujoco
        self.task = task
        self.model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        self.hands = task.hand_sides
        self.semantics = task.robot.semantics
        self.layout = h2r_io.joint_layout(self.semantics)
        self.retarget = rt.Retargeter(self.model, self.semantics, task.demo.arrays,
                                      self.hands, task.demo.time_s)
        self.t_last = float(task.demo.time_s[-1])
        self._squeeze = None
        part = task.demo.part_order[0]
        self._object_positions = np.asarray(task.demo.part_pose(part)[0], float)
        self.plan = self._plan()
        self.initial = self._initial_pose()

    # -- offline reference plan ------------------------------------------------------------------
    def _plan(self):
        t0 = time.time()
        plan = {}
        for side in self.hands:
            q = np.zeros(self.retarget.n_joints[side])
            side_plan = []
            for i in range(len(self.retarget.time_s)):
                wrist, fingers, pads = self.retarget.sample(side, self.retarget.time_s[i])
                q = self.retarget.ik(side, wrist, fingers, q, pads, iterations=self.args.plan_iters,
                                    pad_weight=self.args.pad_weight)
                side_plan.append(q.copy())
            plan[side] = np.asarray(side_plan)
        log(f"reference plan for {len(self.hands)} hands in {time.time() - t0:.1f} s")
        return plan

    def plan_at(self, side, t):
        grid = self.retarget.time_s
        t = min(max(t, grid[0]), grid[-1])
        i = min(int(np.searchsorted(grid, t, side="right") - 1), len(grid) - 2)
        a = min(max((t - grid[i]) / (grid[i + 1] - grid[i]), 0.0), 1.0)
        return (1 - a) * self.plan[side][i] + a * self.plan[side][i + 1]

    # -- initial pose ----------------------------------------------------------------------------
    def _initial_pose(self):
        import mujoco
        pose = {}
        lifts = {}
        for side in self.hands:
            wrist, fingers, _ = self.retarget.sample(side, 0.0)
            q = self.plan[side][0].copy()
            wrist_joint = f"{side}_wrist_joint"
            pose[wrist_joint] = list(np.asarray(wrist, float))
            for name, value in zip(self.retarget.joint_names[side], q):
                pose[name] = float(value)
            lifts[side] = 0.0
        # Admission is checked on the assembled scene: lift a hand only as far as needed to stay out of
        # the object and the table at the first frame.
        model, data = self.model, mujoco.MjData(self.model)
        limit = self.args.init_penetration
        for _ in range(40):
            self._set_state(data, pose)
            depth, worst = self._penetration(mujoco, model, data)
            if depth <= limit:
                break
            side = worst
            lifts[side] += 0.005
            wrist_joint = f"{side}_wrist_joint"
            pose[wrist_joint] = list(self._lift(pose[wrist_joint], lifts[side]))
        log(f"initial pose penetration {depth * 1000:.1f} mm (limit {limit * 1000:.0f} mm), "
            f"lifts {[(s, round(v * 1000, 1)) for s, v in lifts.items()]}")
        self.initial_lift = lifts
        return pose

    @staticmethod
    def _lift(wrist, dz):
        wrist = list(wrist)
        wrist[2] += dz
        return wrist

    def _set_state(self, data, pose):
        import mujoco
        mujoco.mj_resetData(self.model, data)
        roots = self.task.initial_object_state["object_roots"]
        for name, value in roots.items():
            joint_name = self.task.object_binding["roots"][name]["joint"]
            adr = self.model.joint(joint_name).qposadr[0]
            data.qpos[adr:adr + 3] = value[:3]
            data.qpos[adr + 3:adr + 7] = value[3:]
        for name, value in pose.items():
            joint = self.model.joint(name)
            adr = joint.qposadr[0]
            data.qpos[adr:adr + 7] = np.asarray(value, float)
        mujoco.mj_forward(self.model, data)
        return data

    def _penetration(self, mujoco, model, data):
        """Deepest penetration of a robot geom against the scene, and which hand it belongs to."""
        depth, worst = 0.0, self.hands[0]
        for i in range(data.ncon):
            contact = data.contact[i]
            dist = float(contact.dist)
            if dist >= 0:
                continue
            for geom in (contact.geom1, contact.geom2):
                body = model.geom_bodyid[geom]
                name = model.body(body).name
                for side in self.hands:
                    if name.startswith(f"{side}_") and -dist > depth:
                        depth, worst = -dist, side
        return depth, worst

    # -- online control --------------------------------------------------------------------------
    def command(self, episode, controls):
        dt = self.args.dt_s
        t = float(episode["tick"]) * dt
        q_obs = np.asarray(episode["robot_q"], float)
        targets = {}
        for side in self.hands:
            wrist_joint = f"{side}_wrist_joint"
            names = self.retarget.joint_names[side]
            slices = [self.layout[name][0] for name in names]
            obs_fingers = np.array([q_obs[s.start] for s in slices])
            wj = self.layout[wrist_joint][0]
            obs_wrist = q_obs[wj]
            wrist_ref, finger_ref, pads = self.retarget.sample(side, t + self.args.lead_s)
            shift = self._object_shift(episode, t + self.args.lead_s)
            if shift is not None:
                wrist_ref = wrist_ref.copy()
                wrist_ref[:3] += shift
                finger_ref = finger_ref + shift
                pads = None if pads is None else pads + shift
            targets[wrist_joint] = self._wrist_command(wrist_ref, obs_wrist)
            q_star = self.retarget.ik(
                side, obs_wrist, finger_ref, obs_fingers, pads,
                iterations=self.args.ik_iters, prior=self.plan_at(side, t + self.args.lead_s),
                prior_weight=self.args.prior_weight, damping=self.args.damping,
                pad_weight=self.args.pad_weight)
            command = q_star + self.args.finger_gain * (q_star - obs_fingers)
            if self.args.squeeze:
                command = command + self.args.squeeze * self._squeeze_weights(side)
            command = np.clip(command, self.retarget.lo[side], self.retarget.hi[side])
            for name, value in zip(names, command):
                targets[name] = float(value)
        # joints outside the tracked hands (a base, a body, a second hand) hold their observed value
        for name, control in controls.items():
            if name in targets:
                continue
            if control == "pose":
                s = self.layout[name][0]
                targets[name] = [float(v) for v in q_obs[s]]
            elif control == "position":
                s = self.layout[name][0]
                targets[name] = float(q_obs[s.start])
            else:
                targets[name] = 0.0
        return targets

    def _squeeze_weights(self, side):
        """Extra flexion per finger joint: a firmer grasp than the reference alone."""
        if self._squeeze is None:
            self._squeeze = {}
        if side not in self._squeeze:
            weights = np.zeros(self.retarget.n_joints[side])
            for i, name in enumerate(self.retarget.joint_names[side]):
                short = name[len(side) + 1:]
                if short in ("thumb_CMC_FE", "thumb_MCP_FE", "thumb_IP"):
                    weights[i] = 1.0
                elif short.endswith(("_MCP_FE", "_PIP", "_DIP")) and not short.startswith("thumb"):
                    weights[i] = 0.5
            self._squeeze[side] = weights
        return self._squeeze[side]

    def _object_shift(self, episode, t):
        """Carry the grasped object back toward the reference: shift the whole hand by the object error."""
        gain = self.args.object_gain
        bodies = episode.get("bodies") or {}
        if gain <= 0 or "object_target" not in bodies:
            return None
        observed = np.asarray(bodies["object_target"][:3], float)
        reference = self._object_reference(t)
        error = reference - observed
        if np.linalg.norm(error) > self.args.object_gate:
            return None  # the object is not being carried: follow the reference hand instead
        return gain * np.clip(error, -self.args.object_clip, self.args.object_clip)

    def _object_reference(self, t):
        demo = self.task.demo
        grid = np.asarray(demo.time_s, float)
        t = min(max(t, grid[0]), grid[-1])
        i = min(int(np.searchsorted(grid, t, side="right") - 1), len(grid) - 2)
        a = min(max((t - grid[i]) / (grid[i + 1] - grid[i]), 0.0), 1.0)
        positions = self._object_positions
        return (1 - a) * positions[i] + a * positions[i + 1]

    def _wrist_command(self, wrist_ref, obs):
        gain_pos, gain_rot = self.args.wrist_gain, self.args.wrist_rot_gain
        position = np.asarray(wrist_ref[:3], float) + gain_pos * (np.asarray(wrist_ref[:3], float) - obs[:3])
        r_ref = rt.quat_to_mat(wrist_ref[3:])
        r_obs = rt.quat_to_mat(obs[3:])
        error = rt.mat_to_rotvec(r_ref @ r_obs.T)
        quat = rt.mat_to_quat(rt.rotvec_to_mat(gain_rot * error) @ r_ref)
        return [float(v) for v in np.concatenate([position, quat])]


def main():
    parser = argparse.ArgumentParser(description="analytic MANO-to-robot retargeting controller")
    parser.add_argument("--socket", required=True, help="socket path printed by evaluate-server")
    parser.add_argument("--task", required=True, help="task package the evaluation runs")
    parser.add_argument("--method", default="claude-opus-5.5-dr")
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--plan-iters", type=int, default=10, help="IK iterations of the offline reference plan")
    parser.add_argument("--ik-iters", type=int, default=4, help="IK iterations per control tick")
    parser.add_argument("--prior-weight", type=float, default=2e-3)
    parser.add_argument("--damping", type=float, default=1e-4)
    parser.add_argument("--finger-gain", type=float, default=1.0, help="extra feedback on the finger joints")
    parser.add_argument("--wrist-gain", type=float, default=1.0, help="extra feedback on the wrist position")
    parser.add_argument("--wrist-rot-gain", type=float, default=1.0)
    parser.add_argument("--lead-s", type=float, default=0.0, help="evaluate the reference this much later")
    parser.add_argument("--squeeze", type=float, default=0.0,
                        help="extra flexion (rad) added to the finger joints for a firmer grasp")
    parser.add_argument("--pad-weight", type=float, default=1.0,
                        help="weight of the bench fingertip pad correspondence in the IK")
    parser.add_argument("--object-gain", type=float, default=1.0,
                        help="carry the grasped object by this fraction of its observed error")
    parser.add_argument("--object-clip", type=float, default=0.03, help="largest object-error shift in m")
    parser.add_argument("--object-gate", type=float, default=0.09,
                        help="only carry the object while its error stays below this distance")
    parser.add_argument("--init-penetration", type=float, default=0.010,
                        help="accepted initial hand-scene penetration in m (bench limit is 0.02)")
    args = parser.parse_args()

    task = h2r_io.load_task(args.task)
    args.dt_s = task.timestep_s
    policy = Policy(task, args)

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = h2r_client.receive(stream)
        if hello.get("protocol") != h2r_client.PROTOCOL:
            raise RuntimeError(f"unsupported protocol {hello.get('protocol')}")
        args.dt_s = float(hello["dt_s"])
        controls = dict(zip(hello["joint_names"], hello["joint_controls"]))
        request = h2r_client.start_request(
            hello, method=args.method,
            controller={"name": "release/main.py", "sha256": task_sha256(args.task),
                        "detail": "analytic MANO-to-robot retargeting + closed-loop IK"},
            initial_robot={episode["episode_id"]: policy.initial for episode in hello["episodes"]},
            control_dt_s=1.0 / args.control_hz, bodies=["object_target"])
        h2r_client.send(stream, request)
        frames = h2r_client.receive(stream)
        ticks = 0
        started = time.time()
        while not frames["done"]:
            commands = {}
            for episode in frames["episodes"]:
                if episode["done"]:
                    continue
                commands[episode["episode_id"]] = {
                    "tick": episode["tick"], "joint_targets": policy.command(episode, controls)}
            h2r_client.send(stream, {"type": "step", "commands": commands})
            frames = h2r_client.receive(stream)
            ticks += 1
        log(f"{ticks} control ticks in {time.time() - started:.1f} s")
        for episode in frames["episodes"]:
            log(f"episode {episode['episode_id']} seed {episode['seed']}: "
                f"{episode.get('reason')} at tick {episode['tick']}")


def task_sha256(path):
    import hashlib
    from pathlib import Path
    digest = hashlib.sha256()
    for item in ("main.py", "retarget.py"):
        digest.update(Path(__file__).with_name(item).read_bytes())
    return digest.hexdigest()


if __name__ == "__main__":
    main()
