import numpy as np
from grasp import Reference
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def limited(x, scale):
    return x * np.minimum(1, scale / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9))


def align_hand(ref: Reference, pts):
    target = ref.aligned
    a = Rotation.identity(len(target))
    shift = np.zeros((len(target), 3))
    importance = np.ones((21, 1))
    importance[4::4] = 7
    for _ in range(10):
        y = pts @ a.as_matrix().transpose(0, 2, 1)
        delta = target - shift[:, None] - y
        w = importance / np.sqrt((delta**2).sum(2, keepdims=True) + 0.012**2)
        w /= w.sum(1, keepdims=True)
        center = (y * w).sum(1, keepdims=True)
        z = y - center
        h = np.einsum("tnj,tnk->tjk", z * w, z)
        inertia = (np.trace(h, axis1=1, axis2=2)[:, None, None] + 0.00045) * np.eye(3) - h
        vec = (np.cross(z, delta) * w).sum(1) - 0.00035 * a.as_rotvec()
        inc = np.linalg.solve(inertia, vec[..., None])[..., 0]
        a = Rotation.from_rotvec(inc) * a
        shift = limited(shift + (delta * w).sum(1) - np.cross(inc, center[:, 0]), 0.033)
    return a, shift


def smooth_rot(r: Rotation, sigma: float) -> Rotation:
    q = r.as_quat()
    q[1:] *= np.cumprod(np.sign((q[:-1] * q[1:]).sum(1)))[:, None]
    return Rotation.from_quat(gaussian_filter1d(q, sigma, axis=0, mode="nearest"))


def path(ref, pts, start, spin, center):
    a, shift = align_hand(ref, pts)
    pref = ref.basis * a
    ring = ref.r * Rotation.from_rotvec([0, ref.spin[0], 0])
    rel = Rotation.from_rotvec(spin[:, None] * [0, 1, 0])
    exact = ring * rel.inv()
    # Fade the hand alignment near the half-turn where the shortest arc changes sign.
    avoid_flip = np.interp(np.arange(len(pts)), [145, 192, 255, 300, 420, 445], [0.38, 0, 0, 0.38, 0.38, 0.46])
    rot = Rotation.from_rotvec(limited((pref * exact.inv()).as_rotvec(), 1.0) * avoid_flip[:, None]) * exact
    delta = ref.basis.apply(shift)
    delta += pref.apply(pts[:, 4::4].mean(1)) - rot.apply(pts[:, 4::4].mean(1))
    c = rot.apply(center)
    pos = ref.p + limited(delta + c, 0.03) - c
    w = np.clip(np.arange(len(ref.p)) / 9, 0, 1)[:, None]
    initial = ref.basis[0] * Rotation.from_rotvec([0, start, 0])
    rot = Rotation.from_rotvec(w * (rot * initial.inv()).as_rotvec()) * initial
    pos = ref.p + w * (pos - ref.p)
    return rot, pos, ring
