"""Evaluation client: connect to the bench, stream joint targets, optionally record diagnostics."""

import json
import socket
import struct


PROTOCOL = "h2r-evaluation-v2"


def send(stream, message):
    payload = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def receive(stream):
    def read(count):
        data = b""
        while len(data) < count:
            chunk = stream.recv(count - len(data))
            if not chunk:
                raise ConnectionError("evaluation server closed the connection")
            data += chunk
        return data

    message = json.loads(read(struct.unpack(">I", read(4))[0]))
    if message.get("type") == "error":
        raise RuntimeError(f"server rejected the request: {message['message']}")
    return message


def run(socket_path, method, controller, policy, control_dt_s):
    """Connect, start, and answer every frame until the episodes end. Returns the last frames."""
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(socket_path)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"unsupported protocol {hello.get('protocol')}")
        setup = policy.setup(hello)
        initial = {episode["episode_id"]: setup["initial"][episode["episode_id"]]
                   for episode in hello["episodes"]}
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"],
                        "method": method, "controller": controller},
            "requirements": {"bodies": list(setup.get("bodies", [])), "contacts": False,
                             "control_dt_s": control_dt_s},
            "initial_robot": initial,
        })
        frames = receive(stream)
        while not frames["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if frame["done"]:
                    continue
                commands[frame["episode_id"]] = {"tick": frame["tick"],
                                                 "joint_targets": policy.targets(frame, hello)}
            policy.observe(frames, hello)
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        policy.observe(frames, hello)
        policy.finish(frames, hello)
        return frames
