"""Grasp shaping and online wrist compensation for the retargeted plan.

* `augment_plan`: offline, per frame, flexes the fingers of a hand that is in contact range of the object
  (contact-gated squeeze) so that the weak finger servos press into the object instead of resting on it.
* `Controller`: online, interpolates the plan at the episode time and adds an integral correction to each
  wrist pose target from the observed wrist body pose, cancelling the steady sag of the compliant wrist servo
  under the object load.
"""
import numpy as np
import mujoco

SQUEEZE = {"enabled": True, "dist_on": 0.02, "dist_full": 0.0, "flex": 0.25}
WRIST_KI = 1.5          # 1/s, integral gain on wrist position error
WRIST_KI_ROT = 2.0      # 1/s, integral gain on wrist orientation error
WRIST_MAX_OFF = 0.08    # m
WRIST_MAX_ROT = 0.5     # rad
LEAD_S = 0.0            # extra look-ahead on the plan
# Pose-servo feed-forward: the servo is a spring-damper on absolute velocity, so a moving target lags by
# (kd/kp) v + (M/kp) a.  Values from the robot's nominal pose_servos (kp 300, kd 62.4; kp_r 20, kd_r 4.07).
FF_TAU = 62.43 / 300.0
FF_M = 62.43 ** 2 / (4 * 300.0) / 300.0
FF_TAU_R = 4.07 / 20.0
FF_I = 4.07 ** 2 / (4 * 20.0) / 20.0
FF_GAIN = 1.0
SQUEEZE_M = 0.08
SQUEEZE_REST = 0.25     # fraction of the squeeze applied while the object rests on the table
OBJ_KP = 0.8            # fraction of the observed object position error added to in-contact wrist targets
OBJ_KI = 1.0            # 1/s integral on object position error
OBJ_MAX = 0.06

FLEX_KEYS = ("MCP_FE", "PIP", "DIP", "IP", "CMC_FE")


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_log(q):
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    if s < 1e-9:
        return np.zeros(3)
    return 2 * np.arctan2(s, q[0]) * q[1:] / s


def quat_exp(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.array([1.0, 0, 0, 0])
    return np.concatenate([[np.cos(a / 2)], np.sin(a / 2) * v / a])


def slerp(q0, q1, u):
    if np.dot(q0, q1) < 0:
        q1 = -q1
    return quat_mul(q0, quat_exp(u * quat_log(quat_mul(quat_conj(q0), q1))))


def hand_object_distance(model, task, plan):
    """Per frame and hand: min signed distance between finger/palm geoms and object geoms in the kinematic plan."""
    data = mujoco.MjData(model)
    demo = task.demo
    T = len(demo.time_s)
    obj_j = model.joint("object_bottom_free")
    hinge = model.joint("object_hinge")
    pos, quat = demo.part_pose("bottom")
    hinge_ref = np.asarray(demo.arrays["joint_hinge_rad"])
    obj_geoms = [g for g in range(model.ngeom)
                 if model.body(model.geom_bodyid[g]).name.startswith("object_") and model.geom_contype[g] | model.geom_conaffinity[g]]
    out = {}
    hand_geoms = {}
    for side in task.hand_sides:
        hand_geoms[side] = [g for g in range(model.ngeom)
                            if model.body(model.geom_bodyid[g]).name.startswith(side + "_")
                            and (model.geom_contype[g] | model.geom_conaffinity[g])]
        out[side] = np.full(T, 1.0)
    fromto = np.zeros(6)
    for t in range(T):
        q = model.qpos0.copy()
        q[obj_j.qposadr[0]:obj_j.qposadr[0] + 3] = pos[t]
        q[obj_j.qposadr[0] + 3:obj_j.qposadr[0] + 7] = quat[t]
        q[hinge.qposadr[0]] = hinge_ref[t]
        for side in task.hand_sides:
            j = model.joint(f"{side}_wrist_joint")
            q[j.qposadr[0]:j.qposadr[0] + 7] = plan[f"{side}_wrist"][t]
            names = [model.joint(i).name for i in range(model.njnt)]
            fj = [n for n in names if n.startswith(side + "_") and n != f"{side}_wrist_joint"]
            for k, n in enumerate(fj):
                q[model.joint(n).qposadr[0]] = plan[f"{side}_fingers"][t, k]
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        for side in task.hand_sides:
            best = 1.0
            # cheap prefilter on body distance
            for g in hand_geoms[side]:
                for o in obj_geoms:
                    if np.linalg.norm(data.geom_xpos[g] - data.geom_xpos[o]) > model.geom_rbound[g] + model.geom_rbound[o] + 0.05:
                        continue
                    d = mujoco.mj_geomDistance(model, data, g, o, 0.05, fromto)
                    best = min(best, d)
            out[side][t] = best
    return out


def _rot(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def augment_plan(model, task, plan):
    plan = dict(plan)
    dist = hand_object_distance(model, task, plan)
    for side in task.hand_sides:
        plan[f"{side}_objdist"] = dist[side]
    plan["obj_com_local"] = model.body("object_bottom").ipos.copy()
    return plan


class Controller:
    def __init__(self, hello, task, plan, control_dt):
        self.hello, self.task, self.plan, self.dt = hello, task, plan, control_dt
        self.names = hello["joint_names"]
        self.sides = list(task.hand_sides)
        self.time = plan["time_s"]
        sem = task.robot.semantics
        self.finger_names = {s: sem["hands"][s]["fingers"]["joints"] for s in ("left", "right")}
        self.bodies = [f"{s}_hand_C_MC" for s in self.sides] + ["object_bottom"]
        self.state = {}
        self.ranges = dict(zip(self.names, hello["ctrl_range"]))
        self.limited = dict(zip(self.names, hello["ctrl_limited"]))
        # squeeze per frame
        self.flex = {}
        for s in self.sides:
            names = self.finger_names[s]
            mask = np.array([any(n.endswith(k) for k in FLEX_KEYS) for n in names], float)
            if SQUEEZE["enabled"] and f"{s}_objdist" in plan:
                d = plan[f"{s}_objdist"]
                g = np.clip((SQUEEZE["dist_on"] - d) / (SQUEEZE["dist_on"] - SQUEEZE["dist_full"]), 0, 1)
                # smooth gate in time
                k = np.ones(9) / 9
                g = np.convolve(np.pad(g, 4, mode="edge"), k, mode="valid")
            else:
                g = np.zeros(len(self.time))
            self.flex[s] = g[:, None] * SQUEEZE["flex"] * mask[None, :]
        # object CoM in reference (world) and contact gates
        demo = task.demo
        opos, oquat = demo.part_pose("bottom")
        self.obj_ref = np.asarray(opos)
        com_local = np.asarray(plan.get("obj_com_local", np.array([0.0514, 0.0795, 0.0323])))
        self.com_ref = np.array([self.obj_ref[i] + _rot(oquat[i]) @ com_local for i in range(len(opos))])
        self.gate = {}
        self.sq = {}
        for s in self.sides:
            d = plan.get(f"{s}_objdist", np.ones(len(self.time)))
            g = np.clip((0.02 - d) / 0.02, 0, 1)
            g = np.convolve(np.pad(g, 7, mode="edge"), np.ones(15) / 15, mode="valid")
            # squeeze only while the reference object is off its rest pose / moving (not while it rests on the table)
            lift = np.clip((self.obj_ref[:, 2] - self.obj_ref[0, 2] - 0.005) / 0.02, 0, 1)
            lift = np.convolve(np.pad(lift, 10, mode="edge"), np.ones(21) / 21, mode="valid")
            lift = np.maximum.accumulate(lift[::-1])[::-1] if False else lift
            g = g * np.maximum(lift, SQUEEZE_REST)
            self.gate[s] = g
            dirs = self.com_ref - plan[f"{s}_wrist"][:, :3]
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9
            self.sq[s] = SQUEEZE_M * g[:, None] * dirs
        # wrist velocity / acceleration feed-forward offsets per frame
        self.ff = {}
        dt = np.diff(self.time).mean()
        ker = np.ones(5) / 5
        sm = lambda x: np.stack([np.convolve(np.pad(c, 2, mode="edge"), ker, mode="valid") for c in x.T], 1)
        for s in self.sides:
            w = plan[f"{s}_wrist"]
            v = sm(np.gradient(w[:, :3], dt, axis=0))
            a = sm(np.gradient(v, dt, axis=0))
            om = np.zeros((len(w), 3))
            for i in range(len(w) - 1):
                om[i] = quat_log(quat_mul(w[i + 1, 3:], quat_conj(w[i, 3:]))) / dt
            om[-1] = om[-2]
            om = sm(om)
            al = sm(np.gradient(om, dt, axis=0))
            self.ff[s] = (FF_GAIN * (FF_TAU * v + FF_M * a), FF_GAIN * (FF_TAU_R * om + FF_I * al))

    def _sample(self, t, ff=True):
        t = float(np.clip(t, self.time[0], self.time[-1]))
        i = int(np.clip(np.searchsorted(self.time, t) - 1, 0, len(self.time) - 2))
        u = (t - self.time[i]) / (self.time[i + 1] - self.time[i])
        out = {}
        for s in ("left", "right"):
            if s not in self.sides:
                continue
            w0, w1 = self.plan[f"{s}_wrist"][i], self.plan[f"{s}_wrist"][i + 1]
            p = (1 - u) * w0[:3] + u * w1[:3]
            q = slerp(w0[3:], w1[3:], u)
            fp = (1 - u) * self.ff[s][0][i] + u * self.ff[s][0][i + 1]
            fr = (1 - u) * self.ff[s][1][i] + u * self.ff[s][1][i + 1]
            if ff:
                p = p + fp + (1 - u) * self.sq[s][i] + u * self.sq[s][i + 1]
                q = quat_mul(quat_exp(fr), q)
            f = (1 - u) * (self.plan[f"{s}_fingers"][i] + self.flex[s][i]) + u * (
                self.plan[f"{s}_fingers"][i + 1] + self.flex[s][i + 1])
            out[s] = (p, q, f)
        return out

    def initial_pose(self):
        return self._targets_from(self._sample(0.0), None)

    def _targets_from(self, ref, st):
        tg = {}
        for s in ("left", "right"):
            if s not in ref:
                continue
            p, q, f = ref[s]
            if st is not None:
                p = p + st[s]["off"]
                q = quat_mul(quat_exp(st[s]["roff"]), q)
            tg[f"{s}_wrist_joint"] = [float(x) for x in p] + [float(x) for x in q / np.linalg.norm(q)]
            for n, v in zip(self.finger_names[s], f):
                tg[n] = float(np.clip(v, *self.ranges[n])) if self.limited[n] else float(v)
        return tg

    def targets(self, frame):
        eid = frame["episode_id"]
        st = self.state.setdefault(eid, {s: {"off": np.zeros(3), "roff": np.zeros(3)} for s in self.sides})
        st.setdefault("obj_i", np.zeros(3))
        t = frame["time_s"]
        bodies = frame.get("bodies") or {}
        ob = bodies.get("object_bottom")
        obj_corr = np.zeros(3)
        if ob is not None:
            ti = float(np.clip(t, self.time[0], self.time[-1]))
            ref_o = np.array([np.interp(ti, self.time, self.obj_ref[:, k]) for k in range(3)])
            e = ref_o - np.array(ob[:3])
            if np.linalg.norm(e) > 0.3:
                e = np.zeros(3)
            st["obj_i"] = np.clip(st["obj_i"] + OBJ_KI * self.dt * e, -OBJ_MAX, OBJ_MAX)
            obj_corr = np.clip(OBJ_KP * e + st["obj_i"], -OBJ_MAX, OBJ_MAX)
        for s in self.sides:
            b = bodies.get(f"{s}_hand_C_MC")
            if b is None:
                continue
            obs_p, obs_q = np.array(b[:3]), np.array(b[3:7])
            p, q, _ = self._sample(t, ff=False)[s]
            st[s]["off"] = np.clip(st[s]["off"] + WRIST_KI * self.dt * (p - obs_p), -WRIST_MAX_OFF, WRIST_MAX_OFF)
            rerr = quat_log(quat_mul(q, quat_conj(obs_q)))
            r = st[s]["roff"] + WRIST_KI_ROT * self.dt * rerr
            n = np.linalg.norm(r)
            st[s]["roff"] = r if n < WRIST_MAX_ROT else r * WRIST_MAX_ROT / n
        ref = self._sample(t + 0.5 * self.dt + LEAD_S)
        ti = float(np.clip(t, self.time[0], self.time[-1]))
        for s in self.sides:
            g = np.interp(ti, self.time, self.gate[s])
            p, q, f = ref[s]
            ref[s] = (p + g * obj_corr, q, f)
        return self._targets_from(ref, st)
