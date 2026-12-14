"""Reference extraction, robot hand kinematics and inverse kinematics for the h2r task.

Everything here is analytic/numerical (no learning): the human MANO reference is mapped to the robot
through the bench's own wrist/finger correspondence, and a damped least-squares IK on the robot hand
reproduces the resulting keypoint targets.

The scoring keypoints are the wrist measurement frame origin plus the origins of four bodies per
finger, in thumb, index, middle, ring, pinky order (bench `keypoints.yaml`).  The MANO reference is
reordered with the bench's `mano_indices`.  The wrist target orientation follows the bench
`correspondence.yaml` axis map; the finger joint targets are the damped least squares solution of the
20 keypoint matches, which is what the success metric measures.
"""
from __future__ import annotations

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ("thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"),
    "index": ("index_PP", "index_MP", "index_DP", "index_fingertip"),
    "middle": ("middle_PP", "middle_MP", "middle_DP", "middle_fingertip"),
    "ring": ("ring_PP", "ring_MP", "ring_DP", "ring_fingertip"),
    "pinky": ("pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"),
}
# conf/evaluation/hands/sharpa_wave/correspondence.yaml: the MANO x/y/z axes in the wrist frame are the
# matrix columns, so a wrist frame R_w and the MANO frame R_mano satisfy R_mano = R_w @ M, i.e.
# R_w = R_mano @ M.T (validated against the reference: 0.02 m vs 0.14 m keypoint fit error).
MANO_AXES_IN_WRIST = {
    "right": np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]),
    "left": np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]),
}
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
# conf/evaluation/hands/sharpa_wave/correspondence.yaml: the pad point of each fingertip, as a MANO mesh
# vertex id and as an offset in the robot fingertip body. Matching these places the robot pads where the
# human pads were, which is what makes the reference grasp transfer.
MANO_PAD_VERTICES = (766, 327, 442, 578, 694)
PAD_OFFSETS = (
    (0.001396, 0.0, 0.000319),
    (0.003567, 0.0, -0.001245),
    (0.003567, 0.0, -0.001245),
    (0.003567, 0.0, -0.001245),
    (0.003567, 0.0, -0.001245),
)
FINGER_JOINTS = {
    "thumb": ("thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP"),
    "index": ("index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP"),
    "middle": ("middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP"),
    "ring": ("ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP"),
    "pinky": ("pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP"),
}


def quat_to_mat(q):
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - w * z)
    m[..., 0, 2] = 2 * (x * z + w * y)
    m[..., 1, 0] = 2 * (x * y + w * z)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - w * x)
    m[..., 2, 0] = 2 * (x * z - w * y)
    m[..., 2, 1] = 2 * (y * z + w * x)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def mat_to_quat(m):
    m = np.asarray(m, dtype=float)
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=float)
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def rotvec_to_mat(r):
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = np.asarray(r, dtype=float) / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * kx + (1 - np.cos(theta)) * (kx @ kx)


def mat_to_rotvec(m):
    """Rotation matrix -> rotation vector (axis * angle)."""
    m = np.asarray(m, dtype=float)
    cos = np.clip((np.trace(m) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cos))
    w = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    if angle < 1e-9:
        return 0.5 * w
    if np.pi - angle < 1e-6:
        # near pi: take the axis from the symmetric part
        axis = np.sqrt(np.maximum((np.diag(m) + 1.0) / 2.0, 0.0))
        i = int(np.argmax(axis))
        axis = axis * np.sign(w[i] if abs(w[i]) > 1e-9 else 1.0)
        return axis / max(np.linalg.norm(axis), 1e-12) * angle
    return w * (angle / (2.0 * np.sin(angle)))


def slerp_quat(q0, q1, t):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dot = float(q0 @ q1)
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = (1 - t) * q0 + t * q1
        return q / np.linalg.norm(q)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    s = np.sin(theta)
    return (np.sin((1 - t) * theta) / s) * q0 + (np.sin(t * theta) / s) * q1


class Chain:
    """A serial chain from the palm to the deepest body of one finger."""

    def __init__(self, pos, quat, axes, anchors, dof, lo, hi):
        self.pos = np.asarray(pos, float)      # (n,3) body offset in the parent frame
        self.quat = np.asarray(quat, float)    # (n,4) wxyz body rotation in the parent frame
        self.axes = np.asarray(axes, float)    # (n,3) hinge axis in the body frame
        self.anchors = np.asarray(anchors, float)
        self.dof = np.asarray(dof, int)        # (n,) index into the hand joint vector, -1 = fixed
        self.lo = np.asarray(lo, float)
        self.hi = np.asarray(hi, float)
        self.rot_quat = [quat_to_mat(q) for q in self.quat]

    def fk(self, wrist_pos, wrist_rot, q, with_joints=False):
        n = len(self.pos)
        pos = np.empty((n, 3))
        rot = np.empty((n, 3, 3))
        anchors = np.empty((n, 3))
        axes = np.empty((n, 3))
        for i in range(n):
            if i == 0:
                base = wrist_pos + wrist_rot @ self.pos[0]
                base_rot = wrist_rot @ self.rot_quat[0]
            else:
                base = pos[i - 1] + rot[i - 1] @ self.pos[i]
                base_rot = rot[i - 1] @ self.rot_quat[i]
            j = self.dof[i]
            if j < 0:
                pos[i], rot[i] = base, base_rot
            else:
                r = rotvec_to_mat(self.axes[i] * q[j])
                anchors[i] = base + base_rot @ self.anchors[i]
                axes[i] = base_rot @ self.axes[i]
                pos[i] = anchors[i] - (base_rot @ r) @ self.anchors[i]
                rot[i] = base_rot @ r
        return (pos, rot, anchors, axes) if with_joints else (pos, rot)


class Retargeter:
    """MANO reference -> robot wrist pose and finger joint targets, per hand."""

    def __init__(self, model, semantics, demo_arrays, hand_sides, time_s):
        import mujoco
        self.mujoco = mujoco
        self.hands = tuple(hand_sides)
        self.time_s = np.asarray(time_s, float)
        self.chains, self.keypoint_in_chain = {}, {}
        self.lo, self.hi = {}, {}
        self.joint_names = {}
        for side in self.hands:
            hand = semantics["hands"][side]
            finger_joints = {finger: [f"{side}_{n}" for n in FINGER_JOINTS[finger]] for finger in FINGERS}
            dof_of = {name: i for finger in FINGERS for i, name in enumerate(finger_joints[finger])}
            offset = 0
            self.joint_names[side] = []
            chains, keypoint_in_chain = [], {}
            for finger in FINGERS:
                names = finger_joints[finger]
                self.joint_names[side].extend(names)
                bodies = [f"{side}_{n}" for n in KEYPOINT_BODIES[finger]]
                leaf = model.body(bodies[-1]).id
                path = []
                b = leaf
                while model.body(b).name != hand["wrist_body"]:
                    path.append(b)
                    b = int(model.body_parentid[b])
                path.reverse()
                pos, quat, axes, anchors, dof, lo, hi = [], [], [], [], [], [], []
                for body_id in path:
                    pos.append(model.body_pos[body_id])
                    quat.append(model.body_quat[body_id])
                    joint = int(model.body_jntadr[body_id])
                    if joint >= 0 and model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                        raise ValueError(f"non-hinge joint below the palm: {model.body(body_id).name}")
                    if joint >= 0:
                        name = model.joint(joint).name
                        axes.append(model.jnt_axis[joint])
                        anchors.append(model.jnt_pos[joint])
                        dof.append(offset + dof_of[name])
                        if model.jnt_limited[joint]:
                            lo.append(model.jnt_range[joint][0])
                            hi.append(model.jnt_range[joint][1])
                        else:
                            lo.append(-np.pi)
                            hi.append(np.pi)
                    else:
                        axes.append([0.0, 0.0, 0.0])
                        anchors.append([0.0, 0.0, 0.0])
                        dof.append(-1)
                        lo.append(-np.pi)
                        hi.append(np.pi)
                chains.append(Chain(pos, quat, axes, anchors, dof, lo, hi))
                for k, body in enumerate(bodies):
                    keypoint_in_chain[(finger, k)] = [model.body(b).name for b in path].index(model.body(body).name)
                offset += len(names)
            self.chains[side] = chains
            self.keypoint_in_chain[side] = keypoint_in_chain
            lo_vec, hi_vec = [], []
            for chain in chains:
                for k, j in enumerate(chain.dof):
                    if j >= 0:
                        lo_vec.append(chain.lo[k])
                        hi_vec.append(chain.hi[k])
            self.lo[side], self.hi[side] = np.asarray(lo_vec), np.asarray(hi_vec)
        self.axes = {side: MANO_AXES_IN_WRIST[side] for side in self.hands}
        self.n_joints = {side: len(self.joint_names[side]) for side in self.hands}
        self.reference = self._reference(demo_arrays)

    def _reference(self, arrays):
        out = {}
        for side in self.hands:
            trans = np.asarray(arrays[f"{side}_mano_trans"], float)
            quat = np.asarray(arrays[f"{side}_mano_quat"], float)[:, 0]
            joints = np.asarray(arrays[f"{side}_joints_m"], float)
            rot = quat_to_mat(quat) @ self.axes[side].T
            quat_w = np.array([mat_to_quat(r) for r in rot])
            vertices = arrays.get(f"{side}_vertices_m")
            pads = (None if vertices is None
                    else np.asarray(vertices, float)[:, list(MANO_PAD_VERTICES), :])
            out[side] = {"wrist": np.concatenate([trans, quat_w], axis=1),
                         "fingers": joints[:, list(MANO_KEYPOINT_INDICES[1:]), :],
                         "pads": pads}
        return out

    def sample(self, side, t):
        """Reference wrist pose (7,) and 20 finger keypoints (20,3) of one hand at time t."""
        ref, grid = self.reference[side], self.time_s
        t = min(max(t, grid[0]), grid[-1])
        i = min(int(np.searchsorted(grid, t, side="right") - 1), len(grid) - 2)
        a = min(max((t - grid[i]) / (grid[i + 1] - grid[i]), 0.0), 1.0)
        w0, w1 = ref["wrist"][i], ref["wrist"][i + 1]
        wrist = np.concatenate([(1 - a) * w0[:3] + a * w1[:3], slerp_quat(w0[3:], w1[3:], a)])
        fingers = (1 - a) * ref["fingers"][i] + a * ref["fingers"][i + 1]
        if ref["pads"] is None:
            return wrist, fingers, None
        return wrist, fingers, (1 - a) * ref["pads"][i] + a * ref["pads"][i + 1]

    def fk(self, side, wrist_pose, q):
        """World keypoints (20,3) in FINGERS order from the wrist pose (7,) and the finger joints."""
        pos, rot = np.asarray(wrist_pose[:3], float), quat_to_mat(wrist_pose[3:])
        points = []
        for fi, chain in enumerate(self.chains[side]):
            bodies, _ = chain.fk(pos, rot, q)
            for k in range(4):
                points.append(bodies[self.keypoint_in_chain[side][(FINGERS[fi], k)]])
        return np.asarray(points)

    def _finger_state(self, side, fi, wrist_pos, wrist_rot, q):
        chain = self.chains[side][fi]
        pos, rot, anchors, axes = chain.fk(wrist_pos, wrist_rot, q, with_joints=True)
        index = self.keypoint_in_chain[side]
        bodies = np.array([pos[index[(FINGERS[fi], k)]] for k in range(4)])
        pad = pos[-1] + rot[-1] @ np.asarray(PAD_OFFSETS[fi], float)
        joint_bodies = [m for m in range(len(chain.dof)) if chain.dof[m] >= 0]
        dofs = np.array([chain.dof[m] for m in joint_bodies])
        jac = np.zeros((12, len(dofs)))
        for k in range(4):
            i = index[(FINGERS[fi], k)]
            for c, jj in enumerate(joint_bodies):
                if jj > i:
                    continue
                jac[3 * k:3 * k + 3, c] = np.cross(axes[jj], bodies[k] - anchors[jj])
        pad_jac = np.zeros((3, len(dofs)))
        for c, jj in enumerate(joint_bodies):
            pad_jac[:, c] = np.cross(axes[jj], pad - anchors[jj])
        return bodies, jac, pad, pad_jac, dofs

    def ik(self, side, wrist_pose, target, q0, pads=None, *, iterations=12, damping=1e-4,
           prior_weight=1e-3, max_step=0.6, prior=None, weights=None, pad_weight=0.0):
        """Damped least squares IK of one hand; returns finger joints inside the model limits."""
        pos, rot = np.asarray(wrist_pose[:3], float), quat_to_mat(wrist_pose[3:])
        lo, hi = self.lo[side], self.hi[side]
        q = np.clip(np.asarray(q0, float).copy(), lo, hi)
        prior = q.copy() if prior is None else np.clip(np.asarray(prior, float), lo, hi)
        target = np.asarray(target, float)
        w = np.ones(5) if weights is None else np.asarray(weights, float)
        for _ in range(iterations):
            step = np.zeros_like(q)
            error = 0.0
            for fi in range(5):
                bodies, jac, pad, pad_jac, dofs = self._finger_state(side, fi, pos, rot, q)
                delta = bodies - target[4 * fi:4 * fi + 4]
                r = delta.reshape(-1) * w[fi]
                error += float(w[fi] ** 2 * np.mean(np.sum(delta ** 2, axis=1)))
                j = jac * w[fi]
                if pads is not None and pad_weight > 0:
                    pad_delta = pad - pads[fi]
                    r = np.concatenate([r, pad_delta * pad_weight])
                    j = np.vstack([j, pad_jac * pad_weight])
                hessian = j.T @ j
                hessian[np.diag_indices_from(hessian)] += damping + prior_weight
                grad = j.T @ r + prior_weight * (q[dofs] - prior[dofs])
                update = -np.linalg.solve(hessian, grad)
                scale = np.max(np.abs(update))
                if scale > max_step:
                    update *= max_step / scale
                step[dofs] = update
            q = np.clip(q + step, lo, hi)
            if np.sqrt(error / 5) < 1e-4:
                break
        return q
