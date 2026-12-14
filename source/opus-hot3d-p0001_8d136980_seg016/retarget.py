"""Keypoint IK retargeting of the MANO reference onto the free-wrist Sharpa Wave hands.

Per frame, damped least squares on the 21 benchmark keypoints of each hand (wrist frame + 20 finger body
origins) against MANO joints in the benchmark order, warm-started from the previous frame, with a soft
penetration penalty against the object at its reference pose and the table.
"""

import numpy as np
import mujoco

# MANO native order (wrist, index, middle, pinky, ring, thumb, tips) -> wrist then thumb..pinky, 4 points each.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
FINGERTIP_INDICES = (4, 8, 12, 16, 20)


def reference_keypoints(demo, side):
    return np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]


class HandModel:
    """Kinematic view of the task scene for one or both hands."""

    def __init__(self, scene_xml, semantics):
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.semantics = semantics
        self.sides = {}
        for side, hand in semantics["hands"].items():
            wrist_joint = hand["arm"]["joints"][0]
            jid = m.joint(wrist_joint).id
            fingers = hand["fingers"]["joints"]
            fj = [m.joint(n).id for n in fingers]
            bodies = [m.body(hand["wrist_body"]).id] + [m.body(f"{side}_{b}").id for f in FINGERS
                                                         for b in KEYPOINT_BODIES[f]]
            dofs = [int(m.jnt_dofadr[jid]) + k for k in range(6)] + [int(m.jnt_dofadr[j]) for j in fj]
            hand_bodies = set()
            root = m.body(hand["wrist_body"]).id
            for b in range(m.nbody):
                p = b
                while p and p != root:
                    p = int(m.body_parentid[p])
                if p == root or b == int(m.body_parentid[root]):
                    hand_bodies.add(b)
            self.sides[side] = dict(
                wrist_qadr=int(m.jnt_qposadr[jid]), finger_qadr=np.array([m.jnt_qposadr[j] for j in fj]),
                finger_names=list(fingers), wrist_joint=wrist_joint,
                lo=np.array([m.jnt_range[j][0] for j in fj]), hi=np.array([m.jnt_range[j][1] for j in fj]),
                bodies=np.array(bodies), dofs=np.array(dofs), hand_bodies=hand_bodies)
        obj_jnt = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                   and m.body(m.jnt_bodyid[j]).name.startswith("object_")]
        self.object_qadr = int(m.jnt_qposadr[obj_jnt[0]]) if obj_jnt else None
        self.object_body = int(m.jnt_bodyid[obj_jnt[0]]) if obj_jnt else None

    def set_object(self, pose7):
        if self.object_qadr is not None:
            self.data.qpos[self.object_qadr:self.object_qadr + 7] = pose7

    def keypoints(self, side):
        return self.data.xpos[self.sides[side]["bodies"]].copy()

    def get_hand(self, side):
        s = self.sides[side]
        q = self.data.qpos
        return q[s["wrist_qadr"]:s["wrist_qadr"] + 7].copy(), q[s["finger_qadr"]].copy()

    def set_hand(self, side, wrist7, fingers):
        s = self.sides[side]
        self.data.qpos[s["wrist_qadr"]:s["wrist_qadr"] + 7] = wrist7
        self.data.qpos[s["finger_qadr"]] = fingers

    def solve(self, side, target, iters=60, damping=1e-3, weights=None, prev=None, smooth=0.0,
              contact_weight=0.0, contact_margin=0.0, points=(), skip=()):
        """Fit the hand keypoints (21,3) to target. Returns final keypoint distances (21,)."""
        m, d = self.model, self.data
        s = self.sides[side]
        w = np.ones(21) if weights is None else np.asarray(weights)
        nv = len(s["dofs"])
        jacp = np.zeros((3, m.nv))
        skip_bodies = set(skip)
        for it in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            x = d.xpos[s["bodies"]]
            err = (target - x)
            rows, rhs = [], []
            for k, b in enumerate(s["bodies"]):
                mujoco.mj_jacBody(m, d, jacp, None, int(b))
                rows.append(w[k] * jacp[:, s["dofs"]])
                rhs.append(w[k] * err[k])
            for body, offset, goal, pw in points:
                xb = d.xpos[body] + d.xmat[body].reshape(3, 3) @ offset
                mujoco.mj_jac(m, d, jacp, None, xb, body)
                rows.append(pw * jacp[:, s["dofs"]])
                rhs.append(pw * (goal - xb))
            if contact_weight > 0:
                mujoco.mj_collision(m, d)
                for c in d.contact[:d.ncon]:
                    b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                    mine1, mine2 = b1 in s["hand_bodies"], b2 in s["hand_bodies"]
                    if mine1 == mine2:
                        continue
                    if (b1 if mine1 else b2) in skip_bodies:
                        continue
                    pen = contact_margin - c.dist
                    if pen <= 0:
                        continue
                    hb = b1 if mine1 else b2
                    n = c.frame[:3] * (1 if mine2 else -1)  # normal from geom1 to geom2; push hand body away
                    # hand body moves along -n if hand is geom1, +n if hand is geom2
                    jc = np.zeros((3, m.nv))
                    mujoco.mj_jac(m, d, jc, None, c.pos, hb)
                    direction = -c.frame[:3] if mine1 else c.frame[:3]
                    rows.append(contact_weight * (direction @ jc[:, s["dofs"]])[None])
                    rhs.append(contact_weight * np.array([pen]))
            J = np.vstack(rows)
            e = np.concatenate(rhs)
            H = J.T @ J + damping * np.eye(nv)
            g = J.T @ e
            if prev is not None and smooth > 0:
                pw, pf = prev
                cw, cf = self.get_hand(side)
                dq_prev = np.zeros(nv)
                tmp = np.zeros(6)
                mujoco.mju_subQuat(tmp[3:], pw[3:], cw[3:])
                dq_prev[:3] = pw[:3] - cw[:3]
                # free joint angular dofs are in the body (local) frame
                R = d.xmat[s["bodies"][0]].reshape(3, 3)
                dq_prev[3:6] = tmp[3:]
                dq_prev[6:] = pf - cf
                H += smooth * np.eye(nv)
                g += smooth * dq_prev
            dq = np.linalg.solve(H, g)
            step = np.zeros(m.nv)
            step[s["dofs"]] = dq
            mujoco.mj_integratePos(m, d.qpos, step, 1.0)
            qa = s["finger_qadr"]
            d.qpos[qa] = np.clip(d.qpos[qa], s["lo"], s["hi"])
            if np.abs(dq).max() < 1e-6:
                break
        mujoco.mj_kinematics(m, d)
        return np.linalg.norm(d.xpos[s["bodies"]] - target, axis=1)
