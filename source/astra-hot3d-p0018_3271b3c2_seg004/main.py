import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request
from plan import R, quat, rot


def interpolate(x: np.ndarray) -> np.ndarray:
    a = x[:-1].copy()
    b = x[1:].copy()
    b[:, :, 3:7] *= np.sign(np.sum(a[:, :, 3:7] * b[:, :, 3:7], axis=2, keepdims=True))
    t = np.arange(10)[None, :, None, None] / 10
    out = (a[:, None] * (1 - t) + t * b[:, None]).reshape(-1, 2, x.shape[-1])
    out[:, :, 3:7] /= np.linalg.norm(out[:, :, 3:7], axis=2, keepdims=True)
    return np.concatenate([out, np.repeat(x[-1:], 20, axis=0)])


def targets(f: dict, q: np.ndarray, u: np.ndarray, obj: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Track the delayed wrist and distribute plate corrections between grips."""
    k = f["tick"]
    a = u[k + 4].copy()
    # Estimate observation delays from the initially stationary readings.
    if k == 0:
        bias[2, :3] = f["robot_q"][:3]
        bias[2, 3:5] = 5
    if k <= 11:
        if np.linalg.norm(bias[2, :3] - f["robot_q"][:3]) < 1.0e-9:
            bias[2, 3] = k
        if np.linalg.norm(f["bodies"]["object_target"][7:]) < 1.0e-9:
            bias[2, 4] = k
    w = max(k - int(bias[2, 3]), 0)
    j = max(k - int(bias[2, 4]), 0)
    lag = np.clip(bias[2, 3] - 4, 0.0, 1.0)
    long_lag = np.clip((bias[2, 3] - 5) / 5, 0.0, 1.0)
    bias_rate = bias[3]
    bias = bias[:2]
    b = q[w]
    x = np.asarray(f["robot_q"]).reshape(2, 29)
    v = np.asarray(f["robot_dq"]).reshape(2, 28)
    ref = (q[w + 1, :, :3] - q[max(w - 1, 0), :, :3]) * 150
    a[:, :3] += 3 * (b[:, :3] - x[:, :3]) + 0.045 * (ref - v[:, :3])
    e = (rot(x[:, 3:7]).inv() * rot(b[:, 3:7])).as_rotvec()
    a[:, 3:7] = quat(rot(a[:, 3:7]) * R.from_rotvec(2 * e))
    actual = np.asarray(f["bodies"]["object_target"][:7])
    dp = obj[j, :3] - actual[:3]
    dr = (rot(obj[j, 3:]) * rot(actual[3:]).inv()).as_rotvec()
    weight = np.array(
        [
            np.interp(
                k / 10,
                [0, 16, 24, 36, 44, 64, 71, 102, 108, 143, 150, 192],
                [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
            ),
            np.interp(k / 10, [0, 12, 22, 67, 73, 104, 110, 148, 155], [0, 0, 1, 1, 0, 0, 1, 1, 0]),
        ]
    )[:, None]
    factor = np.interp(k / 10, [0, 102, 112, 192], [1, 1, 0.12, 0.12])
    factor *= 1 - (0.36 * lag - long_lag * 0.04) * np.interp(k / 10, [50, 62, 104, 117], [0, 1, 1, 0])
    gain = 3.5 * factor
    alpha = np.clip((k / 10 - 59) / 8, 0, 1)
    error = np.r_[dp, dr]
    bias_rate += 0.1 * (error - bias_rate)
    lead = (error - bias_rate) * alpha
    dp = dp + np.clip(lead[:3], -0.016, 0.016)
    dr = dr + np.clip(lead[3:], -0.13, 0.13)
    relative = b[:, :3] - obj[j, :3]
    correction = dp + np.cross(dr, relative)
    correction = np.clip(correction, -0.06, 0.06)
    err = np.hstack(
        [
            correction + x[:, :3] - b[:, :3],
            np.broadcast_to(dr, (2, 3)) - (rot(b[:, 3:7]) * rot(x[:, 3:7]).inv()).as_rotvec(),
        ]
    )
    bias += 0.026 * (weight * err - bias)
    scale = np.interp(k / 10, [0, 60, 72, 102, 110, 119, 192], [0, 0, 2.6, 2.6, 0, 1.4, 1.4])
    turn = weight * dr * 4 * factor + scale * factor * bias[:, 3:]
    shift = weight * gain * correction + scale * factor * bias[:, :3]
    # Limit the correction at the approximate grip center.
    lever = -relative * 0.52
    tip = shift + np.cross(turn * 1.3, lever)
    shift -= tip * np.maximum(0, 1 - 0.07 / (np.linalg.norm(tip, axis=1, keepdims=True) + 1e-8))
    a[:, :3] += shift.clip(-0.16, 0.16)
    a[:, 3:7] = quat(R.from_rotvec(turn.clip(-1.3, 1.3)) * rot(a[:, 3:7]))
    reach = long_lag * np.interp(k / 10, [125, 134, 145, 192], [0, 0.058, 0.038, 0.038])
    a[0, :3] += reach * rot(obj[k, 3:]).as_matrix()[:, 2]
    return a


def main(address: str) -> None:
    path = Path(__file__).with_name("plan.npz")
    data = np.load(path)
    q, u = interpolate(data["q"]), interpolate(data["u"])
    obj = interpolate(np.repeat(data["obj"][:, None], 2, axis=1))[:, 0]
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(address)
        hello = receive(stream)
        names = hello["joint_names"]
        bias = {e["episode_id"]: np.zeros((4, 6)) for e in hello["episodes"]}

        def named(x):
            return dict(zip(names, [item for row in x for item in [row[:7].tolist(), *row[7:].tolist()]]))

        send(
            stream,
            start_request(
                hello,
                method="rim",
                controller={"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
                initial_robot={e["episode_id"]: named(q[0]) for e in hello["episodes"]},
                control_dt_s=hello["dt_s"],
                bodies=["object_target"],
            ),
        )
        while not (msg := receive(stream))["done"]:
            send(
                stream,
                {
                    "type": "step",
                    "commands": {
                        f["episode_id"]: {
                            "tick": f["tick"],
                            "joint_targets": named(targets(f, q, u, obj, bias[f["episode_id"]])),
                        }
                        for f in msg["episodes"]
                        if not f["done"]
                    },
                },
            )
        print(msg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    main(parser.parse_args().socket)
