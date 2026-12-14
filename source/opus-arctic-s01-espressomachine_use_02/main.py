"""DexRetargetBench controller client: keypoint-IK retargeting + feed-forward pose-servo tracking (+ optional squeeze).

    python main.py --task <task_dir> --socket /tmp/x.sock --method <method>
"""
import argparse, hashlib, json, os, socket, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mujoco  # noqa: E402
import h2r_io  # noqa: E402
from retarget import retarget_demo  # noqa: E402
from policy import Reference, WristController, DEFAULT_PARAMS  # noqa: E402
from grasp import Squeezer  # noqa: E402

PROTOCOL = "h2r-evaluation-v2"
CONTROL_HZ = 150.0


def send(stream, message):
    payload = json.dumps(message, allow_nan=False).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def receive(stream):
    def read(n):
        b = b""
        while len(b) < n:
            c = stream.recv(n - len(b))
            if not c:
                raise ConnectionError("server closed")
            b += c
        return b
    msg = json.loads(read(struct.unpack(">I", read(4))[0]))
    if msg.get("type") == "error":
        raise RuntimeError(msg["message"])
    return msg


def source_sha256():
    h = hashlib.sha256()
    for name in ("retarget.py", "policy.py", "grasp.py", "main.py"):
        h.update(open(os.path.join(HERE, name), "rb").read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default="kpik-ff-squeeze")
    args = ap.parse_args()

    task = h2r_io.load_task(args.task)
    model = mujoco.MjModel.from_xml_path(os.path.join(args.task, "scene.xml"))
    sides = list(task.hand_sides)
    ik = retarget_demo(model, task.demo, sides)
    ref = Reference(ik)
    servos = task.robot.semantics["pose_servos"]
    squeezer = Squeezer(model, task)
    for s in sides:
        squeezer.set_finger_names(s, ik[s]["finger_names"])
    params = dict(DEFAULT_PARAMS)

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        assert hello["protocol"] == PROTOCOL, hello.get("protocol")
        names = hello["joint_names"]
        layout = []  # (name, start, width) in robot_q
        k = 0
        for n, u in zip(names, hello["joint_units"]):
            w = 7 if u == "pose_wxyz" else 1
            layout.append((n, k, w)); k += w
        qidx = {n: (s, w) for n, s, w in layout}
        dt_ctrl = round((1.0 / CONTROL_HZ) / hello["dt_s"]) * hello["dt_s"]

        def pose_for(time_s):
            out = {}
            for s in sides:
                p, q, fing, *_ = ref.sample(s, time_s)
                out[f"{s}_wrist_joint"] = [*map(float, p), *map(float, q)]
                for n, v in zip(ik[s]["finger_names"], fing):
                    out[n] = float(v)
            for n in names:  # any joint not driven (none for bimanual tasks)
                if n not in out:
                    out[n] = 0.0
            return out

        rng = dict(zip(names, hello["ctrl_range"]))
        lo = {s: np.array([rng[n][0] for n in ik[s]["finger_names"]]) for s in sides}
        hi = {s: np.array([rng[n][1] for n in ik[s]["finger_names"]]) for s in sides}
        init = pose_for(0.0)
        ctrls = {}
        for e in hello["episodes"]:
            ctrls[e["episode_id"]] = {s: WristController(servos[f"{s}_wrist_joint"],
                                                         float(model.body_subtreemass[model.body(f"{s}_wrist_carriage").id]),
                                                         params) for s in sides}
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                        "controller": {"name": "kpik-ff-squeeze", "source_sha256": source_sha256()}},
            "requirements": {"bodies": [], "contacts": False, "control_dt_s": dt_ctrl},
            "initial_robot": {e["episode_id"]: init for e in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                t = f["time_s"]; rq = np.asarray(f["robot_q"], float)
                tg = {}
                for s in sides:
                    p, q, fing, v, a, w = ref.sample(s, t + params["lead_s"])
                    p, fing = squeezer(s, t, p, q, fing)
                    fing = np.clip(fing, lo[s], hi[s])
                    st, _ = qidx[f"{s}_wrist_joint"]
                    pt, qt = ctrls[f["episode_id"]][s].target(p, q, v, a, w, rq[st:st + 3], rq[st + 3:st + 7], dt_ctrl)
                    tg[f"{s}_wrist_joint"] = [*map(float, pt), *map(float, qt)]
                    for n, val in zip(ik[s]["finger_names"], fing):
                        tg[n] = float(val)
                for n in names:
                    tg.setdefault(n, init[n])
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": tg}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} {f.get('detail', '')}")


if __name__ == "__main__":
    main()
