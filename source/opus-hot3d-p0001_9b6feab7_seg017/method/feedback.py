"""Runtime closed-loop correction of the wrist targets from the observed robot state.

Each control step: forward kinematics of the observed joint positions gives the robot's 21 tracking points per hand;
their mean offset from the human reference (blend of all keypoints and fingertips) is integrated into a bounded
world-frame correction of that hand's wrist target (integral control with leak). This regulates the scored hand
fidelity under unknown contact forces, gains and friction, while the plan's squeeze offset keeps the grip.
"""

import numpy as np
import mujoco

from .retarget_ik import HandModel, TIP_IDX


class HandFeedback:
    def __init__(self, scene_xml, semantics, joint_names, ref_time, ref_keypoints, ki=4.0, tip_weight=0.5,
                 limit=0.04, leak=0.5, obs_lag_s=0.015, start_s=0.1, squeeze_dir=None, squeeze_weight=None,
                 mute_during_squeeze=False):
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        self.sides = ("left", "right")
        self.hands = [HandModel(self.model, s, semantics["hands"][s]["fingers"]["joints"]) for s in self.sides]
        # observed robot_q layout -> qpos addresses (pose joints take 7 columns)
        self.layout = []
        for n in joint_names:
            j = self.model.joint(n)
            width = 7 if self.model.jnt_type[j.id] == mujoco.mjtJoint.mjJNT_FREE else 1
            self.layout.append((int(j.qposadr[0]), width))
        self.ref_time = np.asarray(ref_time)
        self.ref = {s: np.asarray(ref_keypoints[s]) for s in self.sides}
        self.ki, self.tip_weight, self.limit, self.leak = ki, tip_weight, limit, leak
        self.obs_lag_s, self.start_s = obs_lag_s, start_s
        self.corr = {}
        # per frame unit squeeze direction (T,2,3) and weight (T,): that component of the error is not corrected
        self.squeeze_dir = None if squeeze_dir is None else np.asarray(squeeze_dir)
        self.squeeze_weight = None if squeeze_weight is None else np.asarray(squeeze_weight)
        self.mute_during_squeeze = bool(mute_during_squeeze)

    def _reference(self, side, t):
        t = float(np.clip(t, self.ref_time[0], self.ref_time[-1]))
        i = int(np.clip(np.searchsorted(self.ref_time, t, side="right") - 1, 0, len(self.ref_time) - 2))
        a = (t - self.ref_time[i]) / (self.ref_time[i + 1] - self.ref_time[i])
        return (1 - a) * self.ref[side][i] + a * self.ref[side][i + 1]

    def update(self, episode, time_s, robot_q, dt):
        corr = self.corr.setdefault(episode, np.zeros((2, 3)))
        if time_s < self.start_s:
            return corr
        k = 0
        for adr, width in self.layout:
            self.data.qpos[adr:adr + width] = robot_q[k:k + width]
            k += width
        mujoco.mj_kinematics(self.model, self.data)
        t_obs = time_s - self.obs_lag_s
        for h_i, h in enumerate(self.hands):
            diff = h.points(self.data) - self._reference(h.side, t_obs)
            err = (1 - self.tip_weight) * diff.mean(0) + self.tip_weight * diff[TIP_IDX].mean(0)
            if self.squeeze_dir is not None:
                i = int(np.clip(np.searchsorted(self.ref_time, t_obs), 0, len(self.ref_time) - 1))
                u, w = self.squeeze_dir[i, h_i], self.squeeze_weight[i]
                if self.mute_during_squeeze:
                    err = (1.0 - w) * err
                else:
                    err = err - w * np.dot(err, u) * u
            corr[h_i] += dt * (-self.ki * err - self.leak * corr[h_i])
            n = np.linalg.norm(corr[h_i])
            if n > self.limit:
                corr[h_i] *= self.limit / n
        return corr
