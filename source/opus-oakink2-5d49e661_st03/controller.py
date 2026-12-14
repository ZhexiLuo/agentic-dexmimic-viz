"""Closed-loop controller: tracks the offline plan with servo-model feed-forward on the wrists, integral wrist
feedback from the observed wrist poses, and grasp-closure offsets on the finger flexion joints."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

SIDES = ('left', 'right')
FINGER_NAMES = (
    'thumb_CMC_FE', 'thumb_CMC_AA', 'thumb_MCP_FE', 'thumb_MCP_AA', 'thumb_IP',
    'index_MCP_FE', 'index_MCP_AA', 'index_PIP', 'index_DIP',
    'middle_MCP_FE', 'middle_MCP_AA', 'middle_PIP', 'middle_DIP',
    'ring_MCP_FE', 'ring_MCP_AA', 'ring_PIP', 'ring_DIP',
    'pinky_CMC', 'pinky_MCP_FE', 'pinky_MCP_AA', 'pinky_PIP', 'pinky_DIP')
# Which finger (0 thumb .. 4 pinky) each joint belongs to, and whether it is a flexion joint.
FINGER_OF = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4])
FLEX = np.array(['AA' not in n and n != 'pinky_CMC' for n in FINGER_NAMES])

DEFAULT = {
    'mass': 3.3,            # effective translational mass of carriage + hand (kg)
    'inertia': 0.21,        # effective rotational inertia about the carriage (kg m^2)
    'ki': 6.0,              # integral gain on wrist position error (1/s)
    'i_max': 0.03,          # integral clamp (m)
    'kr_i': 3.0,            # integral gain on wrist rotation error (1/s)
    'ir_max': 0.15,         # rotation integral clamp (rad)
    'finger_lead_s': 0.03,  # finger targets lead the reference (servo lag)
    'grasp': {               # per side: (start frame, full frame, end frame, release frame, per-finger offsets)
        'left': [0, 0, 10_000, 10_000, [0.25, 0.35, 0.35, 0.35, 0.35]],
        'right': [38, 52, 10_000, 10_000, [0.30, 0.40, 0.30, 0.30, 0.30]],
    },
    'thumb_joint_scale': [1.0, 0.0, 1.0, 0.0, 1.0],  # thumb joints receiving the thumb offset
    # Approach shaping per side: frames (a, b, c): full offset on [a, b], ramps in before a over ramp_in and
    # out to zero at c. Wrist world offset (m) and finger flexion offsets (rad, negative opens) while active.
    'approach': {
        'right': {'frames': [32, 42, 52], 'ramp_in': 6, 'dpos': [0.0, 0.0, 0.01],
                  'open': [-0.15, 0.0, 0.0, 0.0, 0.0]},
    },
    # Object feedback: per side, the held object root body, active frame window, integral gains on the object's
    # position (1/s) and orientation (1/s) errors, clamps (m, rad). The wrist is moved by the correction and
    # rotated about the object centre.
    'object_feedback': {
        'left': {'body': 'object_o02_0003_00005', 'part': 'o02_0003_00005', 'frames': [3, 10_000],
                 'kp': 0.5, 'ki': 4.0, 'max_pos': 0.025, 'kr': 0.5, 'kri': 3.0, 'max_rot': 0.2},
        'right': {'body': 'object_o02_0025_00001', 'part': 'o02_0025_00001', 'frames': [62, 10_000],
                  'kp': 0.5, 'ki': 4.0, 'max_pos': 0.025, 'kr': 0.3, 'kri': 2.0, 'max_rot': 0.2},
    },
    'time_lead_s': 0.0,      # wrist targets lead the reference by this time (actuation latency compensation)
}


def _window(frame, a, b, c, ramp_in):
    if frame < a - ramp_in or frame > c:
        return 0.0
    if frame < a:
        return (frame - (a - ramp_in)) / max(ramp_in, 1e-6)
    if frame <= b:
        return 1.0
    return 1.0 - (frame - b) / max(c - b, 1e-6)


def _deriv(x, dt):
    v = np.gradient(x, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    return v, a


class Plan:
    """Interpolated reference: wrist poses, their velocities / accelerations, finger angles."""

    def __init__(self, arrays):
        self.t = np.asarray(arrays['time_s'], float)
        self.dt = float(self.t[1] - self.t[0])
        self.T = len(self.t)
        self.wrist_pos, self.wrist_rot, self.slerp, self.vel, self.acc = {}, {}, {}, {}, {}
        self.omega, self.alpha, self.fingers = {}, {}, {}
        for side in SIDES:
            pose = np.asarray(arrays[f'{side}_wrist'], float)
            self.wrist_pos[side] = pose[:, :3]
            rot = Rot.from_quat(pose[:, 3:], scalar_first=True)
            self.wrist_rot[side] = rot
            self.slerp[side] = Slerp(self.t, rot)
            self.vel[side], self.acc[side] = _deriv(pose[:, :3], self.dt)
            # Body-frame angular velocity from consecutive rotations (central differences).
            rv = (rot[1:] * rot[:-1].inv()).as_rotvec() / self.dt   # world frame, at midpoints
            w_world = np.vstack((rv[:1], 0.5 * (rv[1:] + rv[:-1]), rv[-1:]))
            self.omega[side] = w_world
            self.alpha[side] = np.gradient(w_world, self.dt, axis=0)
            self.fingers[side] = np.asarray(arrays[f'{side}_fingers'], float)
        self.obj_pos, self.obj_slerp = {}, {}
        for key in arrays:
            if key.startswith('obj_') and key.endswith('_pos'):
                part = key[4:-4]
                self.obj_pos[part] = np.asarray(arrays[key], float)
                self.obj_slerp[part] = Slerp(self.t, Rot.from_quat(arrays[f'obj_{part}_quat'], scalar_first=True))

    def obj_rot(self, part, t):
        return self.obj_slerp[part](float(np.clip(t, self.t[0], self.t[-1])))

    def interp(self, x, t):
        t = float(np.clip(t, self.t[0], self.t[-1]))
        return np.array([np.interp(t, self.t, col) for col in np.asarray(x).T]).T

    def rot(self, side, t):
        return self.slerp[side](float(np.clip(t, self.t[0], self.t[-1])))


class Controller:
    def __init__(self, plan_arrays, joint_names, params=None):
        self.plan = Plan(plan_arrays)
        self.p = {**DEFAULT, **(params or {})}
        self.names = list(joint_names)
        self.integ = {s: np.zeros(3) for s in SIDES}
        self.integ_r = {s: np.zeros(3) for s in SIDES}
        self.obj_state = {s: {'ip': np.zeros(3), 'ir': np.zeros(3)} for s in SIDES}
        self.last_desired = {}
        self.last_t = None

    # ---- finger targets ----
    def grasp_offset(self, side, frame):
        start, full, end, release, offs = self.p['grasp'][side]
        if frame < start or frame > release:
            w = 0.0
        elif frame < full:
            w = (frame - start) / max(full - start, 1e-6)
        elif frame <= end:
            w = 1.0
        else:
            w = 1.0 - (frame - end) / max(release - end, 1e-6)
        offs = np.asarray(offs, float)
        delta = np.where(FLEX, offs[FINGER_OF], 0.0)
        thumb = np.asarray(self.p['thumb_joint_scale'], float)
        delta[:5] = offs[0] * thumb
        return w * delta

    def finger_targets(self, side, t):
        q = self.plan.interp(self.plan.fingers[side], t + self.p['finger_lead_s'])
        frame = t / self.plan.dt
        q = q + self.grasp_offset(side, frame)
        ap = self.p['approach'].get(side)
        if ap is not None:
            w = _window(frame, *ap['frames'], ap['ramp_in'])
            offs = np.asarray(ap['open'], float)
            delta = np.where(FLEX, offs[FINGER_OF], 0.0)
            delta[:5] = offs[0] * np.asarray(self.p['thumb_joint_scale'], float)
            q = q + w * delta
        return q

    def approach_dpos(self, side, t):
        ap = self.p['approach'].get(side)
        if ap is None:
            return np.zeros(3)
        return _window(t / self.plan.dt, *ap['frames'], ap['ramp_in']) * np.asarray(ap['dpos'], float)

    # ---- wrist targets ----
    def object_correction(self, side, t_obs, obj_obs, dt):
        """World translation dp and rotation vector dr (about the object centre) that cancel the held object's
        drift; integral + proportional, clamped. Returns (dp, dr, centre) or None."""
        fb = self.p['object_feedback'].get(side)
        if fb is None or obj_obs is None or fb['body'] not in obj_obs:
            return None
        frame = t_obs / self.plan.dt
        st = self.obj_state[side]
        if not (fb['frames'][0] <= frame <= fb['frames'][1]):
            st['ip'][:] *= 0.9
            st['ir'][:] *= 0.9
            return None
        obs = np.asarray(obj_obs[fb['body']], float)
        ref_p = self.plan.interp(self.plan.obj_pos[fb['part']], t_obs)
        ref_r = self.plan.obj_rot(fb['part'], t_obs)
        e_p = ref_p - obs[:3]
        e_r = (ref_r * Rot.from_quat(obs[3:7], scalar_first=True).inv()).as_rotvec()
        if np.linalg.norm(e_p) > 0.1:      # lost object: do not chase it
            return None
        st['ip'] = np.clip(st['ip'] + fb['ki'] * e_p * dt, -fb['max_pos'], fb['max_pos'])
        st['ir'] = np.clip(st['ir'] + fb['kri'] * e_r * dt, -fb['max_rot'], fb['max_rot'])
        dp = fb['kp'] * e_p + st['ip']
        n = np.linalg.norm(dp)
        if n > fb['max_pos']:
            dp *= fb['max_pos'] / n
        dr = fb['kr'] * e_r + st['ir']
        n = np.linalg.norm(dr)
        if n > fb['max_rot']:
            dr *= fb['max_rot'] / n
        return dp, dr, obs[:3]

    def wrist_target(self, side, t, observed=None, dt=None, obj_obs=None):
        P, p = self.plan, self.p
        pos = P.interp(P.wrist_pos[side], t) + self.approach_dpos(side, t)
        vel = P.interp(P.vel[side], t)
        acc = P.interp(P.acc[side], t)
        rot = P.rot(side, t)
        omega_w = P.interp(P.omega[side], t)
        alpha_w = P.interp(P.alpha[side], t)
        if dt is not None:
            corr_obj = self.object_correction(side, t - dt, obj_obs, dt)
            if corr_obj is not None:
                dp, dr, centre = corr_obj
                Rc = Rot.from_rotvec(dr)
                pos = centre + Rc.apply(pos - centre) + dp
                rot = Rc * rot
        # Servo: F = kp (x* - x) - kd v ; m a = F  => x* = x + (kd v + m a) / kp
        kp_t, kd_t, kp_r, kd_r = self.gains[side]
        target_pos = pos + (kd_t * vel + p['mass'] * acc) / kp_t
        # Rotation: tau_body = kp_r * log(q^-1 q*) - kd_r w_body ; I alpha = tau
        omega_b = rot.inv().apply(omega_w)
        alpha_b = rot.inv().apply(alpha_w)
        corr = (kd_r * omega_b + p['inertia'] * alpha_b) / kp_r
        if observed is not None and dt is not None:
            prev_pos, prev_rot = self.last_desired.get(side, (pos, rot))
            err = prev_pos - observed[:3]
            self.integ[side] = np.clip(self.integ[side] + p['ki'] * err * dt, -p['i_max'], p['i_max'])
            obs_rot = Rot.from_quat(observed[3:], scalar_first=True)
            err_r = (obs_rot.inv() * prev_rot).as_rotvec()
            self.integ_r[side] = np.clip(self.integ_r[side] + p['kr_i'] * err_r * dt, -p['ir_max'], p['ir_max'])
        self.last_desired[side] = (pos, rot)
        target_pos = target_pos + self.integ[side]
        target_rot = rot * Rot.from_rotvec(corr + self.integ_r[side])
        return np.concatenate((target_pos, target_rot.as_quat(scalar_first=True)))

    def set_gains(self, servos):
        self.gains = {side: (servos[f'{side}_wrist_joint']['kp_translation'], servos[f'{side}_wrist_joint']['kd_translation'],
                             servos[f'{side}_wrist_joint']['kp_rotation'], servos[f'{side}_wrist_joint']['kd_rotation'])
                      for side in SIDES}

    def initial(self):
        out = {}
        for side in SIDES:
            pose = np.concatenate((self.plan.wrist_pos[side][0], self.plan.wrist_rot[side][0].as_quat(scalar_first=True)))
            out[f'{side}_wrist_joint'] = pose
            q = self.plan.fingers[side][0] + self.grasp_offset(side, 0)
            for n, v in zip(FINGER_NAMES, q):
                out[f'{side}_{n}'] = float(v)
        return out

    def targets(self, t, wrist_obs=None, dt=None, lo=None, hi=None, obj_obs=None):
        """Joint targets for time t (s), the time at which they take effect."""
        out = {}
        for side in SIDES:
            obs = None if wrist_obs is None else wrist_obs.get(side)
            out[f'{side}_wrist_joint'] = self.wrist_target(side, t + self.p['time_lead_s'], obs, dt, obj_obs)
            q = self.finger_targets(side, t)
            for i, (n, v) in enumerate(zip(FINGER_NAMES, q)):
                name = f'{side}_{n}'
                if lo is not None and name in lo:
                    v = min(max(v, lo[name]), hi[name])
                out[name] = float(v)
        return out
