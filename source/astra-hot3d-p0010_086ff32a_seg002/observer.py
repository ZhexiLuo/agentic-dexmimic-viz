import mujoco as mj
import numpy as np
from kinematics import rotation

Q_GROUPS = [np.arange(7), np.r_[7:14, 36:43], np.r_[14:36, 43:65]]
V_GROUPS = [np.arange(6), np.r_[6:12, 34:40], np.r_[12:34, 40:62]]


class Observer:
    def __init__(self, sys, initial):
        self.sys = sys
        self.q = np.r_[sys.goal[0, :7], initial]
        self.states = []
        self.actions = []
        self.delay = None

    def add(self, obs):
        body = obs["bodies"]["object_target"]
        vel = np.r_[
            body[7:10], rotation(self.q[3:7]).inv().apply(body[10:]), obs["robot_dq"]
        ]
        mj.mj_integratePos(self.sys.m, self.q, vel, 1 / 300)
        self.states.append(np.r_[self.q, vel])
        self.actions.append(obs["effective_target"])

    def calibrate(self):
        pred = self.sys.run(self.states[0], np.array([self.actions[1:22]]))
        self.delay = []
        for idx in V_GROUPS:
            v = np.stack(self.states[:22])[:, 65 + idx]
            t = np.flatnonzero(np.linalg.norm(v, axis=1) > 1e-7)[0]
            x = pred[0, 65 + idx]
            ratio = v[t] @ x / (x @ x)
            self.delay.append(t - np.clip(ratio, 0, 1))

    def now(self):
        if self.delay is None:
            self.calibrate()
        n = int(np.ceil(max(self.delay)))
        state = self.states[-n - 1].copy()
        for delay, qs, vs in zip(self.delay, Q_GROUPS, V_GROUPS):
            i = int(delay) - n - 1
            alpha = delay - int(delay)
            idx = np.r_[qs, 65 + vs]
            state[idx] = (1 - alpha) * self.states[i][idx] + alpha * self.states[i + 1][
                idx
            ]
        mj.mj_normalizeQuat(self.sys.m, state[:65])
        return self.sys.run(state, np.array([self.actions[-n:]]))[-1].copy()
