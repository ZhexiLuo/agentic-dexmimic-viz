"""Local closed-loop rollouts of the controller in LocalSim with benchmark-like per-frame errors."""
import numpy as np
from scipy.spatial.transform import Rotation as R

from retarget_ik import MANO_INDICES

TIP_IDX = [4, 8, 12, 16, 20]


def box_points(half, n_per_axis=4):
    """Points on the surface of a box with the given half extents (geom frame)."""
    pts = []
    g = np.linspace(-1, 1, n_per_axis)
    for ax in range(3):
        o = [a for a in range(3) if a != ax]
        for s in (-1, 1):
            for u in g:
                for v in g:
                    p = np.zeros(3)
                    p[ax] = s * half[ax]
                    p[o[0]] = u * half[o[0]]
                    p[o[1]] = v * half[o[1]]
                    pts.append(p)
    return np.array(pts)


class Evaluator:
    def __init__(self, task, sim, ctl, cfg):
        self.task, self.sim, self.ctl, self.cfg = task, sim, ctl, cfg
        demo = task.demo
        side = task.hand_sides[0]
        self.kp_ref = demo.hands[side].joints_m[:, MANO_INDICES]
        part = demo.part_order[0]
        self.obj_p, self.obj_q = demo.part_pose(part)
        m = sim.m
        g = [i for i in range(m.ngeom) if m.geom_bodyid[i] == sim.obj and (m.geom_contype[i] | m.geom_conaffinity[i])][0]
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        half = (v.max(0) - v.min(0)) / 2
        c = (v.max(0) + v.min(0)) / 2
        Rg = R.from_quat(m.geom_quat[g], scalar_first=True)
        self.pts = Rg.apply(box_points(half) + c) + m.geom_pos[g]  # body frame
        self.dt_ticks = cfg["control_dt_ticks"]
        self.names = ctl.finger_names
        self.side = side
        self.other = "right" if side == "left" else "left"
        self.hist, self.cmds = {}, {}
        self.ticks_per_frame = int(round((1 / 30) / sim.m.opt.timestep))

    def frame_errors(self, i):
        sim = self.sim
        op = sim.obj_pose()
        Ro = R.from_quat(op[3:], scalar_first=True)
        Rr = R.from_quat(self.obj_q[i], scalar_first=True)
        surf = np.linalg.norm(Ro.apply(self.pts) + op[:3] - (Rr.apply(self.pts) + self.obj_p[i]), axis=1).mean()
        ori = (Rr.inv() * Ro).magnitude()
        e = np.linalg.norm(sim.keypoints() - self.kp_ref[i], axis=1)
        return np.array([surf, ori, e.mean(), e[TIP_IDX].mean()])

    def targets(self, pc, qc, f, park):
        out = {f"{self.side}_wrist_joint": list(pc) + list(qc), f"{self.other}_wrist_joint": park}
        out.update(dict(zip(self.names, f)))
        return out

    obs_lag = 0      # control periods of object observation delay
    act_lag = 0      # control periods of command delay

    def run(self, frame_from, frame_to, ep="local", record=True):
        """Simulate from the current sim state (at frame_from) to frame_to; returns (n,4) errors at frames."""
        sim, ctl = self.sim, self.ctl
        dt = self.dt_ticks * sim.m.opt.timestep
        errs = []
        tick = frame_from * self.ticks_per_frame
        end = frame_to * self.ticks_per_frame
        while tick < end:
            ts = tick * sim.m.opt.timestep
            hist = self.hist.setdefault(ep, [])
            hist.append(sim.obj_pose())
            del hist[:-(self.obs_lag + 1)]
            op = hist[0]
            off = ctl.update_offset(ep, ts, op, dt)
            pc, qc, f = ctl.wrist_command(ts + dt, off)
            cmds = self.cmds.setdefault(ep, [])
            cmds.append(self.targets(pc, qc, f, self.park))
            del cmds[:-(self.act_lag + 1)]
            sim.set_targets(cmds[0])
            n = min(self.dt_ticks, end - tick)
            # record frames falling inside
            for k in range(n):
                sim.step(1)
                tick += 1
                if record and tick % self.ticks_per_frame == 0:
                    errs.append(self.frame_errors(tick // self.ticks_per_frame))
        return np.array(errs).reshape(-1, 4)
