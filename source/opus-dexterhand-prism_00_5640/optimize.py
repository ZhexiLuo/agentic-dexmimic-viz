"""Offline sim-in-the-loop trajectory optimisation (receding-horizon CEM) of residual offsets on the contact-IK plan.

Plan = per-frame IK targets (finger joints F[t] and wrist pose Wp[t]) from controller.Plan (contact-aware IK).
Offsets u_k (22 finger joints + 3 wrist translation + 3 wrist rotation) live on knots every K frames and are
linearly interpolated. Knot k+1 is optimised with CEM given the committed knots, rolling the local nominal MuJoCo
scene (localsim.LocalSim, same pose-servo law as the bench) over a horizon of `look` windows from the committed
state. Cost per frame: object orientation error^2 + object position error + hinge penalties on the mean hand
keypoint / fingertip error above safety margins below the success limits + offset regularisation.
Optionally each candidate is scored on several perturbed models (friction / mass) for robustness.
"""
import time
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

from localsim import LocalSim
from retarget import keypoint_bodies, FINGERTIP_IDX

NU = 28


def apply_offset(F, Wp, u, lo, hi):
    f = np.clip(F + u[:22], lo, hi)
    w = Wp.copy()
    w[:3] += u[22:25]
    w[3:] = (R.from_rotvec(u[25:28]) * R.from_quat(Wp[[4, 5, 6, 3]])).as_quat()[[3, 0, 1, 2]]
    return f, w


class Optimizer:
    def __init__(self, task, F, Wp, right, models, K=6, look=2, n_samples=24, n_iters=3, elite=6,
                 sigma=None, seed=0, kp_margin=0.03, tip_margin=0.022, w_u=0.02, w_pos=20.0):
        self.task = task
        self.F, self.Wp, self.right = F, Wp, np.asarray(right, float)
        self.T = len(F)
        self.K, self.look = K, look
        self.ns, self.ni, self.ne = n_samples, n_iters, elite
        self.sig = np.r_[np.full(22, 0.15), np.full(3, 0.006), np.full(3, 0.08)] if sigma is None else sigma
        self.rng = np.random.default_rng(seed)
        # models: list of MjModel or (MjModel, action_lag_physics_steps)
        models = [mm if isinstance(mm, tuple) else (mm, 0) for mm in models]
        self.sims = []
        for mm, lag in models:
            s = LocalSim(mm, task.robot.semantics)
            s.lag = lag
            self.sims.append(s)
        m = models[0][0]
        fj = [j for j in range(m.njnt) if m.joint(j).name.startswith("left_") and m.jnt_type[j] == 3]
        self.fq = m.jnt_qposadr[fj]
        self.wq = m.joint("left_wrist_joint").qposadr[0]
        self.lo = m.actuator_ctrlrange[:22, 0]; self.hi = m.actuator_ctrlrange[:22, 1]
        self.kb = [m.body(n).id for n in keypoint_bodies("left")]
        demo = task.demo
        p, q = demo.part_pose(demo.part_order[0])
        self.op, self.oR = np.asarray(p), R.from_quat(np.asarray(q)[:, [1, 2, 3, 0]])
        from retarget import human_keypoints
        self.H = human_keypoints(demo, "left")
        self.kp_margin, self.tip_margin, self.w_u, self.w_pos = kp_margin, tip_margin, w_u, w_pos
        self.nk = (self.T - 1 + K - 1) // K + 1
        self.U = np.zeros((self.nk, NU))

    def u_at(self, U, i):
        k = i / self.K
        a = int(np.floor(k)); b = min(a + 1, len(U) - 1); t = k - a
        return (1 - t) * U[min(a, len(U) - 1)] + t * U[b]

    def initial_qpos(self, q0, u0):
        """Initial robot pose shifted by the knot-0 offsets (fingers and wrist pose)."""
        q = q0.copy()
        f, w = apply_offset(self.F[0], self.Wp[0], u0, self.lo, self.hi)
        q[self.fq] = f
        q[self.wq:self.wq + 7] = w
        return q, f, w

    def init_state(self, q0, u0=None):
        u0 = np.zeros(NU) if u0 is None else u0
        q, f, w = self.initial_qpos(q0, u0)
        for s in self.sims:
            s.d.qpos[:] = q; s.d.qvel[:] = 0
            s.d.ctrl[:22] = f
            s.pose_targets["left_wrist_joint"] = w
            s.pose_targets["right_wrist_joint"] = self.right
            mujoco.mj_forward(s.m, s.d)
        return [self.get_state(s) for s in self.sims]

    def optimize_start(self, q0, horizon_frames, n_iters=4, scale=0.5):
        """CEM over the knot-0 offsets, which also set the initial robot pose (settling transient at t=0)."""
        mean, std = np.zeros(NU), self.sig * scale
        best_u, best_c = mean.copy(), np.inf
        for it in range(n_iters):
            cand = mean + self.rng.standard_normal((self.ns, NU)) * std
            cand[0] = mean
            costs = np.zeros(self.ns)
            for c_i, u in enumerate(cand):
                states = self.init_state(q0, u)
                U = self.U.copy(); U[:] = u
                costs[c_i] = sum(self.simulate(s, st, U, 0, horizon_frames)[0] for s, st in zip(self.sims, states)) \
                    / len(self.sims) + self.w_u * float(np.sum((u / self.sig) ** 2))
            order = np.argsort(costs)
            if costs[order[0]] < best_c:
                best_c, best_u = costs[order[0]], cand[order[0]].copy()
            el = cand[order[:self.ne]]
            mean = el.mean(0); std = np.maximum(el.std(0), 0.1 * self.sig)
        self.U[:] = best_u
        return best_u

    def frame_cost(self, s, i):
        o = s.d.qpos[s.obj_q:s.obj_q + 7]
        ang = (self.oR[i].inv() * R.from_quat(o[[4, 5, 6, 3]])).magnitude()
        pe = np.linalg.norm(o[:3] - self.op[i])
        dist = np.linalg.norm(s.d.xpos[self.kb] - self.H[i], axis=1)
        kp, tip = dist.mean(), dist[FINGERTIP_IDX].mean()
        c = ang ** 2 + self.w_pos * pe + 1e4 * max(0, kp - self.kp_margin) ** 2 + 1e4 * max(0, tip - self.tip_margin) ** 2
        c += 3.0 * max(0, np.degrees(ang) - 25) / 10 + 30 * max(0, pe - 0.04)
        return c, ang, pe, kp, tip

    def simulate(self, s, state, U, i0, i1, record=False):
        """Roll sim s from `state` (at frame i0) to frame i1 with offsets U; returns cost (and stats)."""
        mujoco.mj_setState(s.m, s.d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        cost, stats = 0.0, []
        for i in range(i0, i1):
            j = i + 1
            f, w = apply_offset(self.F[j], self.Wp[j], self.u_at(U, j), self.lo, self.hi)
            if s.lag:
                s.step(s.lag)
            s.d.ctrl[:22] = f
            s.pose_targets["left_wrist_joint"] = w
            s.step(10 - s.lag)
            c, ang, pe, kp, tip = self.frame_cost(s, j)
            cost += c
            if record:
                stats.append((ang, pe, kp, tip))
        return cost, stats

    def get_state(self, s):
        st = np.zeros(mujoco.mj_stateSize(s.m, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(s.m, s.d, st, mujoco.mjtState.mjSTATE_INTEGRATION)
        return st

    def run(self, q0, verbose=True, n_frames=None):
        T = self.T if n_frames is None else n_frames
        self.optimize_start(q0, self.K * self.look)
        self.q_start = self.initial_qpos(q0, self.U[0])[0]
        states = self.init_state(q0, self.U[0])
        if verbose:
            print("start offsets optimised", flush=True)
        # the right-hand / wrist pose targets are part of the sim object, not the state: keep them fixed per sim
        t0 = time.time()
        log = []
        for k in range(self.nk - 1):
            i0 = k * self.K
            if i0 >= T - 1:
                break
            i_commit = min(i0 + self.K, T - 1)
            i_end = min(i0 + self.K * self.look, T - 1)
            mean = self.U[k + 1].copy() if k + 1 < self.nk else np.zeros(NU)
            mean = self.U[k].copy()  # warm start from previous knot
            std = self.sig.copy()
            best_u, best_c = mean.copy(), np.inf
            for it in range(self.ni):
                cand = mean + self.rng.standard_normal((self.ns, NU)) * std
                cand[0] = mean
                if it == 0:
                    cand[1] = 0.0
                    cand[2] = self.U[k]
                costs = np.zeros(self.ns)
                for c_i, u in enumerate(cand):
                    U = self.U.copy(); U[k + 1:] = u
                    tot = 0.0
                    for s, st in zip(self.sims, states):
                        tot += self.simulate(s, st, U, i0, i_end)[0]
                    costs[c_i] = tot / len(self.sims) + self.w_u * float(np.sum((u / self.sig) ** 2))
                order = np.argsort(costs)
                if costs[order[0]] < best_c:
                    best_c, best_u = costs[order[0]], cand[order[0]].copy()
                el = cand[order[:self.ne]]
                mean = el.mean(0); std = np.maximum(el.std(0), 0.15 * self.sig)
            self.U[k + 1:] = best_u
            # commit: advance each sim to i_commit
            new_states, worst = [], np.zeros(4)
            for s, st in zip(self.sims, states):
                _, stats = self.simulate(s, st, self.U, i0, i_commit, record=True)
                new_states.append(self.get_state(s))
                worst = np.maximum(worst, np.max(stats, axis=0))
            states = new_states
            log.append(worst)
            if verbose:
                print(f"knot {k+1} frame {i_commit} worst ang {np.degrees(worst[0]):.1f} pos {worst[1]:.3f} "
                      f"kp {worst[2]:.3f} tip {worst[3]:.3f} t {time.time()-t0:.0f}s", flush=True)
        return self.U, np.array(log)

    def targets(self, U=None):
        U = self.U if U is None else U
        out_f, out_w = np.zeros_like(self.F), np.zeros_like(self.Wp)
        for j in range(self.T):
            out_f[j], out_w[j] = apply_offset(self.F[j], self.Wp[j], self.u_at(U, j), self.lo, self.hi)
        return out_f, out_w
