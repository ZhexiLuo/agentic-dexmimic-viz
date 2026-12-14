"""Offline plan: per reference frame, the wrist measurement-frame pose from MANO and finger joint angles from
bounded least-squares keypoint IK onto the bench's 21-keypoint human reference (warm-started, smoothed)."""
import numpy as np
import mujoco
from scipy.optimize import least_squares

import kinematics as K

SIDES = ('left', 'right')


def fit_fingers(model, data, hand, wrist_poses, targets, reg=0.002):
    """Finger angles (T,22) that place the 20 finger keypoints on the human ones for given wrist poses."""
    q = np.clip(np.zeros(22), hand.lo, hand.hi)
    out = np.zeros((len(targets), 22))
    for f in range(len(targets)):
        K.set_wrist(model, data, hand.side, wrist_poses[f])
        prev = q.copy()

        def resid(x):
            data.qpos[hand.qpos_adr] = x
            mujoco.mj_kinematics(model, data)
            pts = data.xpos[hand.keypoint_bodies]
            return np.concatenate(((pts - targets[f, 1:]).ravel(), reg * (x - prev)))

        sol = least_squares(resid, q, bounds=(hand.lo, hand.hi), xtol=1e-8, ftol=1e-8, gtol=1e-8,
                            diff_step=1e-4, max_nfev=200)
        q = sol.x
        out[f] = q
    return out


def pad_points(data, hand):
    return K.hand_tips(None, data, hand)


def fit_contact(model, data, hand, wrist_poses, fingers, targets, pads, frames, *, w_pad, w_kp=1.0,
                w_wrist_pos=0.5, w_wrist_rot=0.02, w_smooth=0.05):
    """Refine wrist pose and fingers on given frames: pads (F,5,3) on the human pads with weights w_pad (5,),
    all keypoints near the human ones, the wrist regularized to the human wrist. Returns new poses, fingers."""
    from scipy.spatial.transform import Rotation as Rot
    poses, q_all = wrist_poses.copy(), fingers.copy()
    x = np.zeros(6 + 22)
    x[6:] = fingers[frames[0]]
    lo = np.concatenate((-np.full(6, np.inf), hand.lo))
    hi = np.concatenate((np.full(6, np.inf), hand.hi))
    w_pad = np.asarray(w_pad, float)
    for f in frames:
        base = wrist_poses[f]
        r0 = Rot.from_quat(base[3:], scalar_first=True)
        prev = x.copy()

        def apply(z):
            pose = np.concatenate((base[:3] + z[:3], (Rot.from_rotvec(z[3:6]) * r0).as_quat(scalar_first=True)))
            K.set_wrist(model, data, hand.side, pose)
            data.qpos[hand.qpos_adr] = z[6:]
            mujoco.mj_kinematics(model, data)
            return pose

        def resid(z):
            apply(z)
            kp = K.hand_keypoints(model, data, hand)
            pd = K.hand_tips(model, data, hand)
            return np.concatenate((
                (w_kp * (kp - targets[f])).ravel(),
                ((pd - pads[f]) * w_pad[:, None]).ravel(),
                w_wrist_pos * z[:3] * 10, w_wrist_rot * z[3:6] * 10,
                w_smooth * (z - prev)))

        sol = least_squares(resid, x, bounds=(lo, hi), xtol=1e-8, ftol=1e-8, gtol=1e-8, diff_step=1e-4, max_nfev=200)
        x = sol.x
        poses[f] = apply(x)
        q_all[f] = x[6:]
    return poses, q_all


def build_plan(task, contact=None):
    """contact: {side: {'frames': (a, b), 'w_pad': [5 weights], 'blend': n}} refines those frames."""
    model = K.build_model(task)
    data = mujoco.MjData(model)
    demo = task.demo
    T = len(demo.time_s)
    plan = {'time_s': np.asarray(demo.time_s, float)}
    for side in SIDES:
        hand = K.HandModel(model, side)
        hd = demo.hands[side]
        poses = np.stack([K.mano_wrist_pose(hd, side, f) for f in range(T)])
        # Continuous quaternion sign.
        for f in range(1, T):
            if np.dot(poses[f, 3:], poses[f - 1, 3:]) < 0:
                poses[f, 3:] *= -1
        targets = K.reference_keypoints(hd, np.arange(T))
        q = fit_fingers(model, data, hand, poses, targets)
        if contact and side in contact:
            c = contact[side]
            pads = np.array(hd.vertices_m)[:, list(K.PAD_VERTICES)]
            # Optional designed pad targets in an object part frame: {finger index: [x, y, z]}.
            if c.get('pad_local'):
                from scipy.spatial.transform import Rotation as Rot
                opos, oquat = demo.part_pose(c['object'])
                orot = Rot.from_quat(oquat, scalar_first=True)
                # Optional pre-grasp targets, blended into pad_local over close_frames [a, b].
                pre = c.get('pad_local_pre', {})
                a, b = c.get('close_frames', [0, 0])
                w = np.clip((np.arange(T) - a) / max(b - a, 1e-6), 0.0, 1.0)[:, None]
                for k, local in c['pad_local'].items():
                    local = np.tile(np.asarray(local, float), (T, 1))
                    if k in pre:
                        local = (1 - w) * np.asarray(pre[k], float) + w * local
                    pads[:, int(k)] = opos + orot.apply(local)
            frames = np.arange(c['frames'][0], min(c['frames'][1], T))
            poses2, q2 = fit_contact(model, data, hand, poses, q, targets, pads, frames, w_pad=c['w_pad'],
                                     **c.get('weights', {}))
            # Blend in over the first `blend` frames.
            n = c.get('blend', 0)
            from scipy.spatial.transform import Rotation as Rot, Slerp
            for i, f in enumerate(frames):
                w = min(1.0, (i + 1) / (n + 1)) if n else 1.0
                rr = Slerp([0, 1], Rot.from_quat([poses[f, 3:], poses2[f, 3:]], scalar_first=True))(w)
                poses[f] = np.concatenate(((1 - w) * poses[f, :3] + w * poses2[f, :3], rr.as_quat(scalar_first=True)))
                q[f] = (1 - w) * q[f] + w * q2[f]
            for f in range(1, T):
                if np.dot(poses[f, 3:], poses[f - 1, 3:]) < 0:
                    poses[f, 3:] *= -1
        plan[f'{side}_wrist'] = poses
        plan[f'{side}_fingers'] = q
        plan[f'{side}_keypoints'] = targets
    for part in demo.part_order:
        pos, quat = demo.part_pose(part)
        plan[f'obj_{part}_pos'] = np.asarray(pos, float)
        plan[f'obj_{part}_quat'] = np.asarray(quat, float)
    return plan
