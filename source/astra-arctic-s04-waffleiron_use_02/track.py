"""Construct a feedback reference by rolling out the optimized wrist targets."""

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).parent
OFFSET = np.array([0.096, 0.024, 0.046])


def anchors(pos, quat):
    return pos + Rotation.from_quat(quat, scalar_first=True).apply(OFFSET)


def prepare(task):
    import optimize as opt

    opt.load(task)
    opt.variants()
    cmd = opt.control(np.load(HERE / "force.npy"))
    path, _ = opt.advance(opt.initial(), cmd, 0, 161)
    index = np.arange(len(path)) * 10
    ticks = np.arange(index[-1] + 1)
    bottom = Slerp(index, Rotation.from_quat(path[:, 3:7], scalar_first=True))(ticks)
    com = CubicSpline(index, anchors(path[:, :3], path[:, 3:7]))(ticks)
    wrists = CubicSpline(index, path[:, 8:].reshape(-1, 2, 29)[:, :, :3])(ticks)
    np.savez(
        HERE / "tracking.npz",
        cmd=cmd,
        com=com,
        wrists=wrists,
        rotation=bottom.as_quat(scalar_first=True),
        start=opt.pose[0],
    )


def correct(plan, tick, hands, obj):
    k = max(0, tick - 5)
    gain = np.interp(tick, [250, 395, 720, 820, 1480, 1550], [0, 1, 1, 1, 1, 0])
    drift = plan["wrists"][k] - hands[:, :3]
    wrist = 1.65 * drift
    if tick < 420:
        return gain * wrist
    rot = Rotation.from_quat(obj[3:7], scalar_first=True)
    target = Rotation.from_quat(plan["rotation"][k], scalar_first=True)
    error = plan["com"][k] - obj[:3] - rot.apply(OFFSET)
    tilt = (target * rot.inv()).as_rotvec()
    lever = target.apply([[0.08, 0, 0], [-0.08, 0, 0]])
    motion = error + np.cross(tilt, lever)
    motion[1] *= np.interp(tick, [765, 845, 900, 1470], [1, 0, 0, 0])
    return gain * (wrist + np.clip(motion, -0.018, 0.018) * 1.3)


if __name__ == "__main__":
    import h2r_io

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    prepare(h2r_io.load_task(parser.parse_args().task))
