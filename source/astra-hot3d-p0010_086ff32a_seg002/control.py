import ctypes as ct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from kinematics import Hand, Rotation


def compile_predictor(output):
    base = Path(mj.__file__).parent
    lib = next(base.glob("libmujoco.so.*"))
    src = Path(__file__).with_name("predict.cpp")
    subprocess.run(
        [
            "g++",
            "-O3",
            "-shared",
            "-fPIC",
            "-std=c++17",
            str(src),
            "-I",
            str(base / "include"),
            str(lib),
            f"-Wl,-rpath,{base}",
            "-o",
            str(output),
        ],
        check=True,
    )
    predict = ct.CDLL(str(output.resolve())).predict
    predict.restype = None
    predict.argtypes = (
        [ct.c_void_p] * 2 + [ct.c_int] * 2 + [ct.c_void_p] * 6 + [ct.c_int]
    )
    return predict


class Dynamics:
    def __init__(self, task, lib, threads):
        self.m = mj.MjModel.from_xml_path(str(task.scene_xml))
        self.data = [mj.MjData(self.m) for _ in range(threads)]
        self.pool = ThreadPoolExecutor(threads)
        hands = [Hand(task, self.m, s) for s in task.hand_sides]
        self.ids = np.concatenate([h.ids for h in hands]).astype(np.int32)
        p, q = task.demo.part_pose("target")
        self.goal = np.ascontiguousarray(
            np.hstack([p, q] + [h.human.reshape(len(p), 63) for h in hands])
        )
        self.predict = lib

    def run(self, state, commands, frame=None):
        n, horizon = commands.shape[:2]
        state = np.ascontiguousarray(state)
        commands = np.ascontiguousarray(commands)
        loss = np.empty(n)
        path = None
        if frame is None:
            path = np.empty((n, horizon, len(state)))

        def simulate(i, idx):
            self.predict(
                self.m._address,
                self.data[i]._address,
                len(idx),
                horizon,
                state.ctypes.data,
                commands[idx[0]].ctypes.data,
                None if frame is None else self.goal[frame + 1].ctypes.data,
                self.ids.ctypes.data,
                loss[idx[0] :].ctypes.data,
                None if path is None else path[idx[0]].ctypes.data,
                frame or 0,
            )

        if n == 1:
            simulate(0, [0])
        else:
            chunks = np.array_split(np.arange(n), min(len(self.data), n))
            list(self.pool.map(simulate, range(len(chunks)), chunks))
        return loss if path is None else path[0]


class Controller:
    def __init__(self, sys, cmd, seed):
        self.sys = sys
        self.cmd = cmd
        self.rng = np.random.default_rng(seed)
        self.horizon = 5
        self.warm = np.zeros((self.horizon, 2, 28))

    def candidates(self, u, frame):
        n, h = u.shape[:2]
        base = self.cmd[frame * 10 + 1 : (frame + h) * 10 + 1].reshape(h, 10, 2, 29)
        commands = np.broadcast_to(base, (n, *base.shape)).copy()
        commands[..., :3] += u[:, :, None, :, :3]
        commands[..., 7:] += u[:, :, None, :, 6:]
        angle = (
            Rotation.from_rotvec(u[:, :, :, 3:6].reshape(-1, 3))
            .as_quat(scalar_first=True)
            .reshape(n, h, 1, 2, 4)
        )
        a, b = angle, commands[..., 3:7]
        w = a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(axis=-1)
        b[..., 1:] = (
            a[..., :1] * b[..., 1:]
            + b[..., :1] * a[..., 1:]
            + np.cross(a[..., 1:], b[..., 1:])
        )
        b[..., 0] = w
        return commands.reshape(n, h * 10, 58)

    def act(self, state, frame, count=40, iters=2):
        h = min(self.horizon, len(self.sys.goal) - frame - 1)
        mean = self.warm[:h].copy()
        scale = np.r_[np.full(3, 0.076), np.full(3, 0.16), np.full(22, 0.055)]
        for j in range(iters):
            noise = self.rng.normal(size=(count, h, 2, 28))
            noise[:, 1:] += 0.5 * noise[:, :-1]
            trials = mean + noise * (0.65**j) * scale
            trials[0] = mean
            trials[1] = 0
            trials[2] = self.warm[:h]
            cmds = self.candidates(trials, frame)
            losses = self.sys.run(state, cmds, frame)
            losses += 0.012 * np.sum(
                (trials[:, :, :, :6] / scale[:6]) ** 2, axis=(1, 2, 3)
            )
            losses += 0.001 * np.sum(
                (trials[:, :, :, 6:] / scale[6:]) ** 2, axis=(1, 2, 3)
            )
            elite = np.argsort(losses)[:6]
            mean = np.average(trials[elite], axis=0, weights=[5, 3, 2, 1, 1, 1])
        best = trials[elite[0]]
        out = 0.6 * mean + 0.4 * best
        self.warm[: h - 1] = out[1:]
        self.warm[h - 1] = out[-1] * 0.5
        return self.candidates(out[None], frame)[0, :10]
