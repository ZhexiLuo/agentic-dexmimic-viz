"""Segment-wise random-shooting optimisation of residual wrist offsets (local MuJoCo replica, nominal physics).

On top of the v3 controller (plan + feed-forward + squeeze + object feedback), each hand gets a residual wrist
translation (<= max_m) and rotation (<= max_rad), piecewise-linear between knots every `seg` frames. Knots are chosen
greedily: for every segment, sample candidates, roll the replica forward `seg + look` frames from the saved state and
keep the candidate with the lowest object error plus a penalty on hand keypoint / fingertip errors above margins.
The result is stored in the plan as `{side}_res_pos` / `{side}_res_rot` (per reference frame) and is replayed open loop
by controller.py.
"""

import argparse
import json
from multiprocessing import Pool

import mujoco
import numpy as np

import h2r_io
from controller import PlanPolicy, ObjectFeedback, quat_exp, quat_mul
from retarget import HandIK, human_keypoints, TIP_INDICES

G = {}


class Replica:
    def __init__(self, task_dir, plan, params):
        task = h2r_io.load_task(task_dir)
        self.m = m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        self.d = mujoco.MjData(m)
        self.servos = task.robot.semantics["pose_servos"]
        self.plan, self.p = plan, params
        self.pol = PlanPolicy(plan, self.servos, params)
        self.names = list(task.robot.semantics["joint_names"])
        self.act = {m.actuator(a).trnid[0]: a for a in range(m.nu)}
        self.jid = {n: m.joint(n).id for n in self.names}
        demo = task.demo
        self.bpos, self.bquat = demo.part_pose("bottom")
        self.tpos, self.tquat = demo.part_pose("top")
        self.hinge_ref = demo.arrays["joint_hinge_rad"]
        self.hq = m.joint("object_hinge").qposadr[0]
        self.obj = m.joint("object_bottom_free").qposadr[0]
        self.top = m.body("object_top").id
        self.hk = {s: (HandIK(m, s, self.names).bodies, human_keypoints(demo.arrays, s)) for s in self.pol.sides}
        self.fb = ObjectFeedback(params)
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.T = len(plan["time_s"])

    def reset(self):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        tg = self.targets(0.0, None)
        for s in self.pol.sides:
            f = self.pol.ff[s]
            tg[f"{s}_wrist_joint"] = list(f["pos"][0]) + list(f["quat"][0])
        for n, v in tg.items():
            j = m.joint(n)
            if n.endswith("wrist_joint"):
                d.qpos[j.qposadr[0]:j.qposadr[0] + 7] = v
            else:
                d.qpos[j.qposadr[0]] = v
        mujoco.mj_forward(m, d)
        self.tg = tg
        self.fb = ObjectFeedback(self.p)

    def save(self):
        st = np.zeros(mujoco.mj_stateSize(self.m, self.spec))
        mujoco.mj_getState(self.m, self.d, st, self.spec)
        return st, dict(self.tg), self.fb.integral.copy(), self.fb.last_t

    def load(self, snap):
        st, tg, integ, last = snap
        mujoco.mj_setState(self.m, self.d, st, self.spec)
        mujoco.mj_forward(self.m, self.d)
        self.tg = dict(tg)
        self.fb.integral, self.fb.last_t = integ.copy(), last

    def targets(self, t, res):
        rp, rq = self.pol.object_reference(t)
        corr = self.fb.correction(t, rp, rq, self.d.qpos[self.obj:self.obj + 7].copy()) if self.p.get("fb_kp") else None
        out = {}
        for s in self.pol.sides:
            w = self.pol.wrist_target(s, t + self.p["lead_s"], corr)
            if res is not None:
                dp, dr = res(s, t)
                w = list(np.asarray(w[:3]) + dp) + list(quat_mul(quat_exp(dr), np.asarray(w[3:])))
            out[f"{s}_wrist_joint"] = w
            out.update(self.pol.finger_targets(s, t + self.p["lead_s"]))
        return out

    def run(self, f0, f1, res):
        """Advance from frame f0 to f1 (exclusive end handled by caller); return per-frame errors."""
        m, d = self.m, self.d
        rel, err = np.zeros(4), np.zeros(3)
        out = []
        for tick in range(f0 * 10, f1 * 10):
            if tick % self.p["control_ticks"] == 0 and tick:
                self.tg = self.targets(tick * m.opt.timestep, res)
                for n, v in self.tg.items():
                    if not n.endswith("wrist_joint"):
                        a = self.act.get(self.jid[n])
                        if a is not None:
                            d.ctrl[a] = np.clip(v, m.actuator_ctrlrange[a, 0], m.actuator_ctrlrange[a, 1])
            d.qfrc_applied[:] = 0
            for s in self.pol.sides:
                name = f"{s}_wrist_joint"
                j = m.joint(name)
                q, v = j.qposadr[0], j.dofadr[0]
                tgt = np.asarray(self.tg[name], float)
                sv = self.servos[name]
                qq = d.qpos[q + 3:q + 7] / np.linalg.norm(d.qpos[q + 3:q + 7])
                mujoco.mju_mulQuat(rel, qq * [1, -1, -1, -1], tgt[3:] / np.linalg.norm(tgt[3:]))
                mujoco.mju_quat2Vel(err, -rel if rel[0] < 0 else rel, 1.0)
                d.qfrc_applied[v:v + 3] = sv["kp_translation"] * (tgt[:3] - d.qpos[q:q + 3]) - sv["kd_translation"] * d.qvel[v:v + 3]
                d.qfrc_applied[v + 3:v + 6] = sv["kp_rotation"] * err - sv["kd_rotation"] * d.qvel[v + 3:v + 6]
            mujoco.mj_step(m, d)
            if (tick + 1) % 10 == 0:
                f = (tick + 1) // 10
                if f >= self.T:
                    break
                out.append(self.frame_error(f))
        return np.array(out)

    def frame_error(self, f):
        d = self.d
        pe = np.linalg.norm(d.qpos[self.obj:self.obj + 3] - self.bpos[f])
        ang = 2 * np.arccos(min(1.0, abs(float(np.dot(d.qpos[self.obj + 3:self.obj + 7], self.bquat[f])))))
        tq = d.xquat[self.top]
        angt = 2 * np.arccos(min(1.0, abs(float(np.dot(tq, self.tquat[f])))))
        hinge = abs(d.qpos[self.hq] - self.hinge_ref[f])
        h = []
        for s, (bodies, tgt) in self.hk.items():
            dd = np.linalg.norm(d.xpos[bodies] - tgt[f], axis=1)
            h += [dd.mean(), dd[TIP_INDICES].mean()]
        return [pe, ang, angt, hinge] + h


def cost(errs, margins):
    pe, ang, angt, hinge = errs[:, 0], errs[:, 1], errs[:, 2], errs[:, 3]
    h = errs[:, 4:]
    c = (pe / 0.05) ** 2 + (ang / 0.52) ** 2 + (angt / 0.52) ** 2 + (hinge / 0.52) ** 2
    c = c + 0.0
    lim = np.array([margins[0], margins[1]] * (h.shape[1] // 2))
    c = c + 50 * (np.maximum(0, h / lim - 1) ** 2).sum(1)
    viol = (pe > 0.05) | (ang > 0.52) | (angt > 0.52) | (hinge > 0.52) | (h > np.array([0.04, 0.03] * (h.shape[1] // 2))).any(1)
    return float(c.mean() + 10 * viol.mean())


def make_res(knots_p, knots_r, seg):
    """knots_*: dict side -> (K,3) values at frames 0, seg, 2seg, ..."""
    def res(side, t):
        x = t * 30.0 / seg
        i = int(np.clip(np.floor(x), 0, len(knots_p[side]) - 2))
        a = float(np.clip(x - i, 0, 1))
        return ((1 - a) * knots_p[side][i] + a * knots_p[side][i + 1],
                (1 - a) * knots_r[side][i] + a * knots_r[side][i + 1])
    return res


def init_worker(task_dir, plan_path, params):
    G["rep"] = Replica(task_dir, dict(np.load(plan_path)), params)


def eval_candidate(args):
    snap, f0, f1, kp, kr, seg, margins = args
    rep = G["rep"]
    rep.load(snap)
    errs = rep.run(f0, f1, make_res(kp, kr, seg))
    return cost(errs, margins) if len(errs) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seg", type=int, default=10)
    ap.add_argument("--look", type=int, default=10)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--max-m", type=float, default=0.015)
    ap.add_argument("--max-rad", type=float, default=0.12)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from main import DEFAULTS
    params = dict(DEFAULTS)
    params.update(json.load(open(args.params)))
    plan = dict(np.load(args.plan))
    rep = Replica(args.task, plan, params)
    rep.reset()
    T = rep.T if not args.frames else args.frames
    K = (rep.T - 1) // args.seg + 2
    sides = rep.pol.sides
    kp = {s: np.zeros((K, 3)) for s in sides}
    kr = {s: np.zeros((K, 3)) for s in sides}
    rng = np.random.default_rng(args.seed)
    margins = (0.034, 0.025)
    with Pool(args.workers, initializer=init_worker, initargs=(args.task, args.plan, params)) as pool:
        for k in range(0, (T - 1) // args.seg + 1):
            f0 = k * args.seg
            f1 = min(T, f0 + args.seg + args.look)
            snap = rep.save()
            cands = [(kp, kr)]
            for _ in range(args.samples - 1):
                p2 = {s: v.copy() for s, v in kp.items()}
                r2 = {s: v.copy() for s, v in kr.items()}
                scale = rng.choice([0.3, 1.0])
                for s in sides:
                    p2[s][k + 1] = np.clip(p2[s][k + 1] + rng.normal(0, scale * args.max_m / 2, 3), -args.max_m, args.max_m)
                    r2[s][k + 1] = np.clip(r2[s][k + 1] + rng.normal(0, scale * args.max_rad / 2, 3), -args.max_rad, args.max_rad)
                    if f1 > f0 + args.seg and k + 2 < K:
                        p2[s][k + 2] = p2[s][k + 1]
                        r2[s][k + 2] = r2[s][k + 1]
                cands.append((p2, r2))
            costs = pool.map(eval_candidate, [(snap, f0, f1, c[0], c[1], args.seg, margins) for c in cands])
            best = int(np.argmin(costs))
            kp, kr = cands[best]
            rep.load(snap)
            errs = rep.run(f0, min(T, f0 + args.seg), make_res(kp, kr, args.seg))
            e = errs[-1] if len(errs) else np.zeros(8)
            print(f"seg {k} frames {f0}-{f0 + args.seg} cost {costs[best]:.3f} (nominal {costs[0]:.3f}) "
                  f"obj {e[0]:.3f} ang {e[1]:.2f} top {e[2]:.2f} hinge {e[3]:.2f} hand {np.round(e[4:], 3)}", flush=True)
            if e[0] > 0.5:
                print("object lost; stopping", flush=True)
                break
    t = np.arange(rep.T)
    res = make_res(kp, kr, args.seg)
    out = dict(plan)
    for s in sides:
        vals = [res(s, ti / 30.0) for ti in t]
        out[f"{s}_res_pos"] = np.array([v[0] for v in vals])
        out[f"{s}_res_rot"] = np.array([v[1] for v in vals])
    np.savez(args.output, **out)


if __name__ == "__main__":
    main()
