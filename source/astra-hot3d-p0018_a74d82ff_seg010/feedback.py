import numpy as np
from kinematics import matrix, quat
from plan import log, ramp, rot


def bounded(x, limit):
    return x * (limit / max(limit, np.linalg.norm(x)))


class Tracker:
    def __init__(self, q, v, targets):
        self.q = q
        self.v = v[:, 6:].reshape(len(v), 2, 28)
        self.targets = targets
        self.path = q[:, 7:].reshape(len(q), 2, 29)
        self.r = matrix(q[:, 3:7])
        self.wr = np.stack([matrix(self.path[:, j, 3:7]) for j in range(2)], axis=1)
        self.obj_delay = self.wrist_delay = None
        self.shift = np.zeros(3)
        self.spin = np.zeros(3)
        self.weights = self.schedule(np.arange(len(q)) / 10)

    def schedule(self, t):
        a = ramp(t, 15, 25)
        b = ramp(t, 50, 57)
        c = ramp(t, 78, 84)
        d = ramp(t, 97, 105)
        hold = np.stack([b - c + d, a - b + c - d], axis=1)
        receive = np.stack(
            [ramp(t, 40, 49) - b + ramp(t, 88, 96) - d, ramp(t, 67, 77) - c], axis=1
        )
        return np.stack([hold, receive], axis=-1)

    def step(self, k, robot, vel, body):
        # At rest the first motion provides a timestamp for each observation stream.
        if self.wrist_delay is None and np.linalg.norm(vel[:3]) > 1e-8:
            self.wrist_delay = k - 1
        if self.obj_delay is None and np.linalg.norm(body[7:10]) > 1e-8:
            self.obj_delay = k - 1
        wi = max(0, k - (self.wrist_delay or 0))
        oi = max(0, k - (self.obj_delay or 0))
        pose = robot.reshape(2, 29)
        speed = vel.reshape(2, 28)
        r = self.r[oi]
        delta = r.T @ matrix(body[3:7])
        drift = r.T @ (body[:3] - self.q[oi, :3])
        self.shift += 0.26 * (drift - self.shift)
        self.spin += 0.26 * (log(delta) - self.spin)
        target = self.targets[k + 1].copy()
        for j in range(2):
            pos = self.path[wi, j, :3] - pose[j, :3]
            turn = log(self.wr[wi, j] @ matrix(pose[j, 3:7]).T)
            dv = self.v[wi, j, :6] - speed[j, :6]
            dp = 3.1 * pos + 0.11 * dv[:3]
            dr = 3.1 * turn + 0.11 * (self.wr[wi, j] @ dv[3:])
            w, u = self.weights[k, j]
            if w + u > 0:
                center = np.array(
                    [
                        -0.014,
                        (0.097 if k < 860 else 0.15)
                        if j == 0
                        else (0.172 if k < 650 else 0.218),
                        -0.002,
                    ]
                )
                err = self.r[k] @ (self.shift + (rot(self.spin) - np.eye(3)) @ center)
                angle = self.r[k] @ self.spin
                lever = self.path[k, j, :3] - self.q[k, :3] - self.r[k] @ center
                # Meet the displaced shaft with the receiving hand and correct it with the holding hand.
                adjust = u * bounded(angle, 0.15) - w * bounded(angle, 0.24)
                dp += 2.3 * (
                    u * bounded(err, 0.018)
                    - w * bounded(err, 0.017)
                    + np.cross(adjust, lever)
                )
                dr += 2.3 * adjust
            target[j, :3] += bounded(dp, 0.19)
            rv = log(self.wr[k, j].T @ matrix(target[j, 3:7])) + self.wr[k, j].T @ dr
            target[j, 3:7] = quat(self.wr[k, j] @ rot(bounded(rv, 3.12)))
        return target
