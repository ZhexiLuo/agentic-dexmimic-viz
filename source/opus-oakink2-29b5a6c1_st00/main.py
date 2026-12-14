"""h2r-evaluation-v2 controller: replay of the retargeted joint-space plan.

The plan (plan.npz) holds, per reference frame, the world wrist pose of both hands and the 22
finger joint angles of each hand. The controller

* samples the plan at the current control time plus a fixed servo lead (the free-wrist pose servo is
  a ~10 rad/s spring-damper, so the command has to run ahead of the target),
* adds a proportional correction on the *measured* wrist pose read back from robot_q, which removes
  the residual lag and the effect of the DR servo-gain and observation perturbations, and
* sends the finger positions of the plan unchanged.

Only NumPy and the standard library are used; nothing from the benchmark is imported.
"""
import argparse, json, math, socket, struct, sys
import numpy as np

PROTOCOL = "h2r-evaluation-v2"


def send(stream, message):
    payload = json.dumps(message, allow_nan=False).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def receive(stream):
    def read(count):
        data = b""
        while len(data) < count:
            chunk = stream.recv(count - len(data))
            if not chunk:
                raise ConnectionError("Evaluation server closed the connection")
            data += chunk
        return data
    message = json.loads(read(struct.unpack(">I", read(4))[0]))
    if message.get("type") == "error":
        raise RuntimeError(f"Server rejected the request: {message['message']}")
    return message


def quat_norm(q):
    n = math.sqrt(float(np.dot(q, q)))
    return np.asarray(q, dtype=float) / n


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_to_mat(q):
    w, x, y, z = quat_norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    return quat_norm(q)


def slerp(q0, q1, f):
    q0, q1 = quat_norm(q0), quat_norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        return quat_norm(q0 + f * (q1 - q0))
    th = math.acos(max(-1.0, min(1.0, d)))
    s = math.sin(th)
    return (math.sin((1 - f) * th) / s) * q0 + (math.sin(f * th) / s) * q1


class Plan:
    def __init__(self, path, sides):
        z = np.load(path)
        self.t = z["time_s"]
        self.sides = sides
        self.pos = {s: z[f"wrist_pos_{s}"] for s in sides}
        self.quat = {s: z[f"wrist_quat_{s}"] for s in sides}
        self.fing = {s: z[f"finger_q_{s}"] for s in sides}
        self.T = len(self.t)

    def at(self, s, t):
        x = min(max(t * 30.0, 0.0), self.T - 1.000001)
        i = int(math.floor(x))
        f = x - i
        i1 = min(i + 1, self.T - 1)
        p = (1 - f) * self.pos[s][i] + f * self.pos[s][i1]
        q = slerp(self.quat[s][i], self.quat[s][i1], f)
        qf = (1 - f) * self.fing[s][i] + f * self.fing[s][i1]
        return p, q, qf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default="retarget-replay")
    ap.add_argument("--plan", default=None, help="planned trajectory npz (default: plan.npz next to this file)")
    ap.add_argument("--control-hz", type=float, default=150.0)
    ap.add_argument("--lead-s", type=float, default=0.14, help="servo lead of the commanded pose")
    ap.add_argument("--kp-pos", type=float, default=1.0, help="proportional gain on measured wrist position error")
    ap.add_argument("--kp-rot", type=float, default=1.0)
    ap.add_argument("--obj-gain", type=float, default=0.0, help="fraction of observed object error fed back")
    ap.add_argument("--obj-clip", type=float, default=0.03)
    ap.add_argument("--obj-smooth", type=float, default=0.5, help="EMA factor for the object error")
    ap.add_argument("--height-m", type=float, default=0.35)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()
    if args.plan is None:
        import os
        args.plan = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan.npz")

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"Unsupported protocol: {hello.get('protocol')}")
        names = hello["joint_names"]
        controls = dict(zip(names, hello["joint_controls"]))
        ranges = dict(zip(names, hello["ctrl_range"]))
        limited = dict(zip(names, hello["ctrl_limited"]))
        pose_joints = [n for n in names if controls[n] == "pose"]
        sides = list(hello["hand_sides"])
        plan = Plan(args.plan, sides)
        dt = float(hello["dt_s"])
        period = 1.0 / args.control_hz
        steps = max(1, int(round(period / dt)))
        control_dt = steps * dt
        # qpos layout: a pose joint takes 7 columns, a scalar joint 1
        qoff, off = {}, 0
        for n in names:
            qoff[n] = off
            off += 7 if controls[n] == "pose" else 1
        wrist_side = {}
        for s in sides:
            for n in pose_joints:
                if n.startswith(s):
                    wrist_side[s] = n
        finger_of = {}
        for s in sides:
            finger_of[s] = [n for n in names if n.startswith(s) and controls[n] == "position"]
        # object joints (free roots) -> reference part poses are read from the plan file when present
        obj = hello.get("object") or {}
        obj_joints = list(obj.get("joints") or [])
        if args.log:
            json.dump({"hello": hello, "steps": steps, "control_dt": control_dt}, open(args.log + ".json", "w"), indent=1)
        initial = {}
        for e in hello["episodes"]:
            tgt = {}
            for s in sides:
                p, q, qf = plan.at(s, 0.0)
                tgt[wrist_side[s]] = [float(p[0]), float(p[1]), float(p[2]), float(q[0]), float(q[1]),
                                      float(q[2]), float(q[3])]
                for n, v in zip(finger_of[s], qf):
                    tgt[n] = float(v)
            initial[e["episode_id"]] = tgt
        send(stream, {"type": "start", "task_id": hello["task_id"],
                      "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"],
                                  "method": args.method, "controller": {"name": "retarget-replay",
                                                                       "plan": args.plan}},
                      "requirements": {"bodies": [], "contacts": False, "control_dt_s": control_dt},
                      "initial_robot": initial})
        frames = receive(stream)
        obj_err = {s: np.zeros(3) for s in sides}
        n_ctl = 0
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                eid = f["episode_id"]
                t = f["tick"] * dt
                qpos = f["robot_q"]
                tgt = {}
                for s in sides:
                    p, q, qf = plan.at(s, t + args.lead_s)
                    p_act, q_act = None, None
                    j = qoff[wrist_side[s]]
                    if controls[wrist_side[s]] == "pose":
                        p_act = np.array(qpos[j:j + 3])
                        q_act = np.array(qpos[j + 3:j + 7])
                    # closed-loop correction on the measured wrist pose
                    if p_act is not None and args.kp_pos > 0:
                        p0, q0, _ = plan.at(s, t)
                        p = p + args.kp_pos * (p0 - p_act)
                        Rref = quat_to_mat(q0)
                        Ract = quat_to_mat(q_act)
                        dR = Rref @ Ract.T
                        corr = mat_to_quat(dR)
                        if corr[0] < 0:
                            corr = -corr
                        ang = 2 * math.acos(max(-1.0, min(1.0, corr[0])))
                        if ang > 1e-6:
                            axis = corr[1:] / max(1e-9, math.sin(ang / 2))
                            frac = min(1.0, args.kp_rot * ang)
                            half = 0.5 * frac * ang
                            q = quat_norm(quat_mul(np.array([math.cos(half), *(math.sin(half) * axis)]), q))
                    tgt[wrist_side[s]] = [float(x) for x in (*p, *q)]
                    for n, v in zip(finger_of[s], qf):
                        tgt[n] = float(v)
                for n in names:
                    if n not in tgt:
                        tgt[n] = 0.0 if controls[n] == "velocity" else max(ranges[n][0], min(ranges[n][1], 0.0))
                cmds[eid] = {"tick": f["tick"], "joint_targets": tgt}
            n_ctl += 1
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} (seed {f['seed']}): {f.get('reason')} at tick {f['tick']} "
                  f"detail={f.get('detail')}", flush=True)


if __name__ == "__main__":
    main()
