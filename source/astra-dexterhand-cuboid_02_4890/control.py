import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R, Slerp

from grasp import REST, POINTS, initial_grasp, preload, reference


def bounded(v, radius):
    return v * np.minimum(1., radius / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9))


def align(p, r, hand, points, distance=.028, angle=.28):
    relative = r * r[0].inv()
    cloud = relative.as_matrix() @ (points - p[0]).T
    desired = hand - p[:, None]
    weights = np.ones(21)
    weights[4::4] = 3.
    dr = R.identity(len(p))
    for _ in range(8):
        rotated = (dr.as_matrix() @ cloud).transpose(0, 2, 1)
        delta = bounded(np.average(desired - rotated, axis=1, weights=weights), distance)
        error = desired - delta[:, None] - rotated
        step = np.average(np.cross(rotated, error), axis=1, weights=weights) * 160
        dr = R.from_rotvec(bounded((R.from_rotvec(step)*dr).as_rotvec(), angle))
    fraction = np.clip(np.arange(len(p)) / 8., 0, 1)[:, None]
    return p + delta*fraction, R.from_rotvec(dr.as_rotvec()*fraction)*r


def plan(task, q=None, strength=8, distance=.026, angle=.23):
    p, r, hand = reference(task)
    if q is None:
        q = initial_grasp(task)
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    d = mj.MjData(model)
    d.qpos[7:36] = q
    d.qpos[36:43] = REST
    mj.mj_forward(model, d)
    targets = preload(model, d, p[0], strength)
    p, r = align(p, r, hand, d.xpos[POINTS], distance, angle)
    t = np.arange(5991) / 300
    a = np.arange(len(p)) / 30
    xyz = np.stack([np.interp(t, a, col) for col in p.T], axis=1)
    rot = Slerp(a, r)(t)
    rel = rot * r[0].inv()
    wrist = xyz + rel.apply(q[:3] - p[0])
    smooth = lambda x: gaussian_filter1d(x, 26, axis=0, mode='nearest')
    pos = smooth(wrist)
    vel = np.gradient(pos, axis=0)*300
    acc = np.gradient(vel, axis=0)*300
    ori = R.from_matrix(smooth(rel.as_matrix())) * R.from_quat(q[3:7], scalar_first=True)
    w = (ori[1:]*ori[:-1].inv()).as_rotvec()*300
    w = np.vstack((w, w[-1]))
    alpha = np.gradient(w, axis=0)*300
    pos += .211*vel + .011*acc + [0, 0, .00327]
    ori = R.from_rotvec(.205*w + .0105*alpha)*ori
    return q, targets, pos, ori, xyz, rot


class Tracker:
    def __init__(self, trajectory):
        self.q, self.fingers, self.pos, self.ori, self.xyz, self.rot = trajectory
        self.shift = np.zeros(3)
        self.offset = np.zeros(3)

    def command(self, tick, obj):
        i = max(0, tick-5)
        j = min(len(self.pos)-1, tick+3)
        err = (self.rot[i]*R.from_quat(obj[3:7], scalar_first=True).inv()).as_rotvec()
        delta = self.xyz[i] - obj[:3]
        self.offset = np.clip(self.offset + .011*err, -.7, .7)
        self.shift = np.clip(self.shift + .018*delta, -.08, .08)
        dr = R.from_rotvec(self.offset + 1.1*err)
        ref = self.xyz[j]
        pos = ref + self.shift + 1.65*delta + dr.apply(self.pos[j]-ref)
        return np.r_[pos, (dr*self.ori[j]).as_quat(scalar_first=True), self.fingers]
