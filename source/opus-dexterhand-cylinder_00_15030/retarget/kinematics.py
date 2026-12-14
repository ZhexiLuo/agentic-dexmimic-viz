"""Vectorised forward kinematics and Gauss-Newton IK for one Sharpa Wave hand.

The module needs only NumPy plus a MuJoCo model used as a source of kinematics constants; it
never steps physics.  Every body transform is carried as a rotation matrix and a translation, so
the same code solves many frames at once.

Conventions
-----------
* A hinge joint rotates its body about ``jnt_pos`` (expressed in the body frame) around
  ``jnt_axis`` (also in the body frame), exactly as MuJoCo composes a body frame:
  ``x_body = x_parent * T(body_pos, body_quat) * T(jnt_pos) * R(axis, q) * T(-jnt_pos)``.
* A free joint is not solved here: the wrist pose is given directly.
"""

import numpy as np

IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0])


def quat_to_matrix(quat):
    """wxyz (..., 4) -> (..., 3, 3)."""
    quat = np.asarray(quat, dtype=float)
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    w, x, y, z = (quat[..., i] for i in range(4))
    matrix = np.empty(quat.shape[:-1] + (3, 3))
    matrix[..., 0, 0] = 1 - 2 * (y * y + z * z)
    matrix[..., 0, 1] = 2 * (x * y - z * w)
    matrix[..., 0, 2] = 2 * (x * z + y * w)
    matrix[..., 1, 0] = 2 * (x * y + z * w)
    matrix[..., 1, 1] = 1 - 2 * (x * x + z * z)
    matrix[..., 1, 2] = 2 * (y * z - x * w)
    matrix[..., 2, 0] = 2 * (x * z - y * w)
    matrix[..., 2, 1] = 2 * (y * z + x * w)
    matrix[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return matrix


def matrix_to_quat(matrix):
    """(..., 3, 3) -> wxyz (..., 4), with a non-negative w."""
    matrix = np.asarray(matrix, dtype=float)
    m00, m11, m22 = matrix[..., 0, 0], matrix[..., 1, 1], matrix[..., 2, 2]
    trace = m00 + m11 + m22
    quat = np.zeros(matrix.shape[:-2] + (4,))
    picks = np.stack([trace, m00, m11, m22], axis=-1)
    choice = np.argmax(picks, axis=-1)
    for index in range(4):
        mask = choice == index
        if not mask.any():
            continue
        sub = matrix[mask]
        if index == 0:
            s = np.sqrt(np.maximum(1.0 + trace[mask], 1e-12)) * 2
            quat[mask] = np.stack([0.25 * s,
                                   (sub[..., 2, 1] - sub[..., 1, 2]) / s,
                                   (sub[..., 0, 2] - sub[..., 2, 0]) / s,
                                   (sub[..., 1, 0] - sub[..., 0, 1]) / s], axis=-1)
        elif index == 1:
            s = np.sqrt(np.maximum(1.0 + m00[mask] - m11[mask] - m22[mask], 1e-12)) * 2
            quat[mask] = np.stack([(sub[..., 2, 1] - sub[..., 1, 2]) / s,
                                   0.25 * s,
                                   (sub[..., 0, 1] + sub[..., 1, 0]) / s,
                                   (sub[..., 0, 2] + sub[..., 2, 0]) / s], axis=-1)
        elif index == 2:
            s = np.sqrt(np.maximum(1.0 + m11[mask] - m00[mask] - m22[mask], 1e-12)) * 2
            quat[mask] = np.stack([(sub[..., 0, 2] - sub[..., 2, 0]) / s,
                                   (sub[..., 0, 1] + sub[..., 1, 0]) / s,
                                   0.25 * s,
                                   (sub[..., 1, 2] + sub[..., 2, 1]) / s], axis=-1)
        else:
            s = np.sqrt(np.maximum(1.0 + m22[mask] - m00[mask] - m11[mask], 1e-12)) * 2
            quat[mask] = np.stack([(sub[..., 1, 0] - sub[..., 0, 1]) / s,
                                   (sub[..., 0, 2] + sub[..., 2, 0]) / s,
                                   (sub[..., 1, 2] + sub[..., 2, 1]) / s,
                                   0.25 * s], axis=-1)
    quat[quat[..., 0] < 0] *= -1.0
    return quat / np.linalg.norm(quat, axis=-1, keepdims=True)


def axis_angle(axis, angle):
    """Rotation matrices for a unit axis (..., 3) and angles (...)."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-12)
    angle = np.asarray(angle, dtype=float)
    sin, cos = np.sin(angle), np.cos(angle)
    one = 1.0 - cos
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    out = np.empty(np.broadcast_shapes(axis.shape, angle.shape + (1,))[:-1] + (3, 3))
    out[..., 0, 0] = cos + x * x * one
    out[..., 0, 1] = x * y * one - z * sin
    out[..., 0, 2] = x * z * one + y * sin
    out[..., 1, 0] = y * x * one + z * sin
    out[..., 1, 1] = cos + y * y * one
    out[..., 1, 2] = y * z * one - x * sin
    out[..., 2, 0] = z * x * one - y * sin
    out[..., 2, 1] = z * y * one + x * sin
    out[..., 2, 2] = cos + z * z * one
    return out


def slerp(quat_a, quat_b, s):
    """Shortest-arc interpolation between wxyz quaternions, s broadcast over the leading axis."""
    a = np.asarray(quat_a, dtype=float)
    b = np.asarray(quat_b, dtype=float)
    s = np.asarray(s, dtype=float)
    dot = np.sum(a * b, axis=-1)
    b = np.where((dot < 0)[..., None], -b, b)
    dot = np.abs(dot)
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    close = dot > 0.9995
    w = (1.0 - s)[..., None] if s.ndim else (1.0 - s)
    if np.any(close):
        out[close] = (1.0 - s[close])[..., None] * a[close] + s[close][..., None] * b[close]
        out[close] /= np.linalg.norm(out[close], axis=-1, keepdims=True)
    if np.any(~close):
        theta = np.arccos(np.clip(dot[~close], -1.0, 1.0))
        sin = np.sin(theta)
        wa = (np.sin((1.0 - s[~close]) * theta) / sin)[..., None]
        wb = (np.sin(s[~close] * theta) / sin)[..., None]
        out[~close] = wa * a[~close] + wb * b[~close]
    del w
    return out


class HandChain:
    """Kinematic tree of one hand, rooted at its wrist body.

    ``q`` holds the hinge angles of the chain in ``joint_names`` order; every body's world pose
    follows from ``(base_pos, base_quat)`` and ``q``.  All public methods broadcast over leading
    frame dimensions.
    """

    def __init__(self, model, wrist_body, root_pos, root_quat):
        import mujoco

        self.model = model
        self.wrist_body = wrist_body
        wrist = model.body(wrist_body).id
        order, stack = [], [wrist]
        while stack:  # depth-first over the subtree, parents before children
            body = stack.pop(0)
            order.append(body)
            stack = [c for c in range(model.nbody) if model.body_parentid[c] == body] + stack
        self.bodies = order
        index = {body: i for i, body in enumerate(order)}
        self.names = [model.body(body).name for body in order]
        self.parent = np.array([index[int(model.body_parentid[b])] if b != wrist else -1 for b in order])
        self.local_pos = np.array([model.body_pos[b] for b in order])
        self.local_rot = quat_to_matrix(np.array([model.body_quat[b] for b in order]))
        self.joint_name, self.joint_axis, self.joint_pos, self.joint_index = [], [], [], []
        self.joint_names = []
        for body in order:
            count = int(model.body_jntnum[body])
            if count:
                joint = int(model.body_jntadr[body])
                self.joint_names.append(model.joint(joint).name)
                self.joint_name.append(model.joint(joint).name)
                self.joint_axis.append(np.array(model.jnt_axis[joint], dtype=float))
                self.joint_pos.append(np.array(model.jnt_pos[joint], dtype=float))
                self.joint_index.append(len(self.joint_names) - 1)
            else:
                self.joint_name.append(None)
                self.joint_axis.append(np.zeros(3))
                self.joint_pos.append(np.zeros(3))
                self.joint_index.append(-1)
        self.joint_axis = np.array(self.joint_axis)
        self.joint_pos = np.array(self.joint_pos)
        self.joint_index = np.array(self.joint_index)
        self.joint_of_body = self.joint_index
        # Root offset: the wrist body frame is placed at (root_pos, root_quat).
        self.root_pos = np.asarray(root_pos, dtype=float)
        self.root_rot = np.asarray(root_quat, dtype=float)
        self.lower = np.array([model.jnt_range[int(model.body_jntadr[b])][0] if model.body_jntnum[b] else 0.0
                               for b in order])
        self.upper = np.array([model.jnt_range[int(model.body_jntadr[b])][1] if model.body_jntnum[b] else 0.0
                               for b in order])
        self.joint_limits = {}
        for i, body in enumerate(order):
            if self.joint_index[i] >= 0:
                self.joint_limits[self.joint_names[self.joint_index[i]]] = (self.lower[i], self.upper[i])

    # -- forward kinematics -------------------------------------------------------------
    def forward(self, q, base_pos, base_rot):
        """World poses of every body. q (..., n_joints), base_pos (..., 3), base_rot (..., 3, 3)."""
        q = np.asarray(q, dtype=float)
        dtype = np.result_type(q, base_pos, base_rot)
        q = q.astype(dtype)
        position = np.empty(q.shape[:-1] + (len(self.bodies), 3), dtype=dtype)
        rotation = np.empty(q.shape[:-1] + (len(self.bodies), 3, 3), dtype=dtype)
        for i, body in enumerate(self.bodies):
            local_rot = self.local_rot[i]
            local_pos = self.local_pos[i]
            if self.parent[i] < 0:
                car_rot = np.asarray(base_rot, dtype=dtype)
                car_pos = np.asarray(base_pos, dtype=dtype)
            else:
                car_rot = rotation[:, self.parent[i]]
                car_pos = position[:, self.parent[i]]
            anchor = self.joint_pos[i]
            body_rot = car_rot @ local_rot
            body_pos = car_pos + car_rot @ local_pos
            if self.joint_index[i] >= 0:
                angle = q[..., self.joint_index[i]]
                rot = axis_angle(self.joint_axis[i], angle)
                body_rot = body_rot @ rot
                body_pos = body_pos + (body_rot @ anchor) - (car_rot @ local_rot @ anchor)
            rotation[:, i] = body_rot
            position[:, i] = body_pos
        return position, rotation

    def body_index(self, name):
        return self.bodies.index(self.model.body(name).id)

    def body_positions(self, q, base_pos, base_rot, names):
        position, _ = self.forward(q, base_pos, base_rot)
        return np.stack([position[..., self.body_index(n), :] for n in names], axis=-2)


class FingerIk:
    """Gauss-Newton IK of one finger on a set of target keypoints."""

    def __init__(self, chain, joint_names, keypoint_bodies, lower, upper, iterations=24):
        self.chain = chain
        self.joint_names = list(joint_names)
        self.dof = np.array([chain.joint_names.index(name) for name in joint_names])
        self.keypoints = [chain.body_index(name) for name in keypoint_bodies]
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.iterations = iterations

    def solve(self, target_local, base_rot, q0=None, damping=1e-3, step_limit=0.35):
        """Targets are given in the wrist frame: (..., n_keypoints, 3). Returns q (..., n_dof)."""
        shape = np.shape(target_local)[:-2]
        n_dof = len(self.dof)
        q = np.zeros(shape + (n_dof,)) if q0 is None else np.array(q0, dtype=float)
        targets = np.asarray(target_local, dtype=float)
        base_pos = np.zeros(shape + (3,))
        base_rot = np.broadcast_to(np.asarray(base_rot, dtype=float), shape + (3, 3))
        q_full = np.zeros(shape + (len(self.chain.joint_names),))
        for _ in range(self.iterations):
            q_full[..., self.dof] = q
            position, rotation = self.chain.forward(q_full, base_pos, base_rot)
            error, jacobian = [], []
            for slot, body in enumerate(self.keypoints):
                body_pos = position[..., body, :]
                error.append(body_pos - targets[..., slot, :])
                column = []
                # Chain from the wrist down to this body: every joint on the path moves the point.
                node, path = body, []
                while node >= 0:
                    if self.chain.joint_index[node] >= 0:
                        path.append(node)
                    node = int(self.chain.parent[node])
                path = path[::-1]
                for dof_slot, dof in enumerate(self.dof):
                    hit = [n for n in path if self.chain.joint_index[n] == dof]
                    if not hit:
                        column.append(np.zeros(shape + (3,)))
                        continue
                    joint_body = hit[0]
                    axis = rotation[..., joint_body, :, :] @ self.chain.joint_axis[joint_body]
                    origin = position[..., joint_body, :] + rotation[..., joint_body, :, :] @ self.chain.joint_pos[joint_body]
                    column.append(np.cross(axis, body_pos - origin))
                jacobian.append(np.stack(column, axis=-1))
            residual = np.concatenate(error, axis=-1)
            jac = np.concatenate(jacobian, axis=-2)  # (..., 3K, n_dof)
            jtj = np.einsum('...mi,...mj->...ij', jac, jac)
            jtr = np.einsum('...mi,...m->...i', jac, residual)
            jtj = jtj + damping * np.eye(n_dof)
            delta = -np.linalg.solve(jtj, jtr[..., None])[..., 0]
            norm = np.linalg.norm(delta, axis=-1, keepdims=True)
            delta = delta * np.minimum(1.0, step_limit / np.maximum(norm, 1e-9))
            q = np.clip(q + delta, self.lower, self.upper)
        return q
