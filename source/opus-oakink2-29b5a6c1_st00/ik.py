"""Full 6-DoF wrist + finger IK of the Sharpa hand onto MANO-21, with tunable metric weights."""
import numpy as np, json, sys, time
import h2r_io, mujoco

TIP_IDX = np.array([4, 8, 12, 16, 20])


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def log_so3(R):
    tr = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(tr)
    if th < 1e-9:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q / np.linalg.norm(q)


class HandIK:
    def __init__(self, model, data, side, sem):
        self.model, self.data, self.side = model, data, side
        self.bodies = [sem["hands"][side]["wrist_body"]] + [
            b.format(s=side) for f in FINGERS for b in KEYPOINT_BODIES[f]]
        self.kid = np.array([model.body(b).id for b in self.bodies])
        js = sem["hands"][side]["fingers"]["joints"]
        self.fdof = np.array([model.jnt_dofadr[model.joint(j).id] for j in js])
        self.fqadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in js])
        self.flim = np.array([model.jnt_range[model.joint(j).id] for j in js])
        self.wqadr = model.jnt_qposadr[model.joint(sem["hands"][side]["arm"]["joints"][0]).id]

    def keypoints(self, q7, qf):
        d = self.data
        d.qpos[self.wqadr:self.wqadr + 3] = q7[0]
        d.qpos[self.wqadr + 3:self.wqadr + 7] = mat_to_quat(q7[1])
        d.qpos[self.fqadr] = qf
        mujoco.mj_kinematics(self.model, d)
        return d.xpos[self.kid].copy()

    def solve(self, target, pos0, rot0, qf0, weights, pen=(0.0, 0.0, 0.0), iters=60, tol=1e-5):
        """target (21,3); pos0 (3,), rot0 (3,3) wrist seed; pen = (wrist_pos, wrist_rot, joint_reg)."""
        p = np.array(pos0, dtype=float)
        R = np.array(rot0, dtype=float)
        qf = np.array(qf0, dtype=float)
        nf = len(self.fdof)
        J = np.zeros((21 * 3, 6 + nf))
        W = np.repeat(np.asarray(weights, dtype=float), 3)
        lam = 1e-4
        for it in range(iters):
            cur = self.keypoints((p, R), qf)
            err = (target - cur).reshape(-1)
            # translation columns
            J[:, 0:3] = np.tile(np.eye(3), (21, 1))
            # rotation columns: dp = w x (p_i - wrist)
            for k in range(21):
                J[3 * k:3 * k + 3, 3:6] = -skew(cur[k] - p)
            J[:, 6:] = 0.0
            for k, bid in enumerate(self.kid):
                jp = np.zeros((3, self.model.nv))
                jr = np.zeros((3, self.model.nv))
                mujoco.mj_jacBody(self.model, self.data, jp, jr, int(bid))
                J[3 * k:3 * k + 3, 6:] = jp[:, self.fdof]
            A = J * W[:, None]
            b = err * W
            H = A.T @ A
            g = A.T @ b
            # priors
            wp, wr, wj = pen
            if wj > 0:
                H[6:, 6:] += wj * np.eye(nf)
            if wp > 0:
                H[0:3, 0:3] += wp * np.eye(3)
            if wr > 0:
                H[3:6, 3:6] += wr * np.eye(3)
            H += lam * np.eye(H.shape[0])
            dq = np.linalg.solve(H, g)
            dq[:6] = np.clip(dq[:6], -0.05, 0.05)
            dq[6:] = np.clip(dq[6:], -0.4, 0.4)
            p = p + dq[0:3]
            R = exp_so3(dq[3:6]) @ R
            qf = np.clip(qf + dq[6:], self.flim[:, 0], self.flim[:, 1])
            if np.abs(dq).max() < tol:
                break
        cur = self.keypoints((p, R), qf)
        return p, R, qf, np.linalg.norm(cur - target, axis=-1)


def load():
    task = h2r_io.load_task(TASK)
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    data = mujoco.MjData(model)
    return task, model, data


def reference(task):
    demo = task.demo
    kp, wp, wR = {}, {}, {}
    out = {}
    for s in task.hand_sides:
        kp[s] = demo.arrays[f"{s}_joints_m"][:, list(MANO_KEYPOINT_INDICES)]
        mq = demo.arrays[f"{s}_mano_quat"]
        axes = np.array(MANO_AXES_IN_WRIST[s], dtype=float)
        wR[s] = np.stack([quat_to_mat(q) for q in mq[:, 0]]) @ axes.T
        wp[s] = kp[s][:, 0].copy()
    return kp, wp, wR


def run(weights=None, pen=(0.0, 0.0, 1e-3), verbose=True, tag=""):
    task, model, data = load()
    kp, wp, wR = reference(task)
    sem = task.robot.semantics
    T = len(task.demo.time_s)
    res = {}
    for s in task.hand_sides:
        ik = HandIK(model, data, s, sem)
        w = np.ones(21) if weights is None else np.asarray(weights, dtype=float)
        q7 = np.zeros((T, 7)); qR = np.zeros((T, 3, 3)); qf = np.zeros((T, len(ik.fdof)))
        err = np.zeros((T, 21))
        pf = np.clip(0.0, ik.flim[:, 0], ik.flim[:, 1])
        pp, pR = wp[s][0], wR[s][0]
        for i in range(T):
            pp, pR, pf, e = ik.solve(kp[s][i], pp, pR, pf, w, pen=pen)
            q7[i, :3] = pp
            qR[i] = pR
            qf[i] = pf
            err[i] = e
        res[s] = dict(q7=q7, R=qR, qf=qf, err=err)
        if verbose:
            print(f"{tag}{s}: mean {err.mean()*100:.2f} cm | hand-mean max-frame {err.mean(1).max()*100:.2f}"
                  f" | tip mean {err[:, TIP_IDX].mean()*100:.2f} max-frame {err[:, TIP_IDX].mean(1).max()*100:.2f}"
                  f" | per-keypoint {np.round(err.mean(0)*100,1)}")
    return res


if __name__ == "__main__":
    for tag, wts, pen in [("equal+free ", None, (0.0, 0.0, 1e-3)),
                          ("equal+pospen", None, (1.0, 1.0, 1e-3)),
                          ("tippri ", [1, 1, 1, 1, 4, 1, 1, 1, 4, 1, 1, 1, 4, 1, 1, 1, 4, 1, 1, 1, 4], (0.5, 0.5, 1e-3)),
                          ("tip4-mid0.3", [0.3, 1, 1, 1, 4, 1, 1, 1, 4, 1, 1, 1, 4, 1, 1, 1, 4, 1, 1, 1, 4], (0.5, 0.5, 1e-3))]:
        run(wts, pen, tag=tag)
