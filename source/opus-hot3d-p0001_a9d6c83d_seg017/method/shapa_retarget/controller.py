"""Controller shared by the local simulator and the benchmark client.

Per hand the wrist pose is the plan's feedforward command (servo lead compensation) plus a closed-loop correction
that steers the *object* back onto its reference path: the observed object position minus the reference is added to
the hand target with a first-order gain, weighted by which hand is near the object (the grasp hands). Fingers follow
the planned (closure-refined) joint targets, which are what keep the fingers pressed into the object.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R


class Controller:
    def __init__(self, plans, object_plan=None, ki=3.0, ki_limit=0.05, ff=1.0, hand_radius=0.14):
        self.plans = plans          # side -> HandPlan
        self.object_plan = object_plan  # callable t -> (ref_pos(3), ref_quat wxyz(4)) of the object, or None
        self.ki, self.ki_limit, self.ff, self.hand_radius = ki, ki_limit, ff, hand_radius
        self.I = {s: np.zeros(3) for s in plans}

    def initial(self):
        out = {}
        for s, p in self.plans.items():
            x, rot, f = p.reference(0.0)
            out[s] = (x, rot.as_quat(scalar_first=True), f)
        return out

    def step(self, t, dt, observed=None, object_pose=None):
        """observed: side -> (pos(3), quat wxyz(4)) wrist; object_pose: (pos(3), quat wxyz(4)) or None."""
        out = {}
        weights = {}
        if object_pose is not None and self.object_plan is not None and self.ki > 0:
            opos, _ = object_pose
            rpos, _ = self.object_plan(t)
            err = np.asarray(rpos) - np.asarray(opos)
            err = np.clip(err, -self.ki_limit / max(self.ki, 1e-9), self.ki_limit / max(self.ki, 1e-9))
            for s, p in self.plans.items():
                if observed is not None and s in observed:
                    d = np.linalg.norm(observed[s][0] - opos)
                else:
                    d = np.linalg.norm(p.reference(t)[0] - opos)
                weights[s] = np.exp(-(max(d - 0.05, 0.0) / self.hand_radius) ** 2)
            total = sum(weights.values())
            for s in self.plans:
                self.I[s] = np.clip(self.I[s] + self.ki * (weights[s] / total) * err * dt,
                                    -self.ki_limit, self.ki_limit) if total > 0 else self.I[s]
        for s, p in self.plans.items():
            u, q, f = p.command(t, ff=self.ff)
            u = u + self.I[s]
            out[s] = (u, q, f)
        return out
