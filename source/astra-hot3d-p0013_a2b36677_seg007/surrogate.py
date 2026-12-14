import json

import mujoco as mj
import numpy as np
from plan import TIPS, quat, rot


class World:
    def __init__(self, p, folder, row):
        import copy

        m = self.m = copy.copy(p.m)
        root = folder / f"seed-{100 + row}"
        config = json.loads((root / "randomization.json").read_text())
        with np.load(folder / "effective_physics.npz") as f:
            for name in [
                "body_mass",
                "body_inertia",
                "body_ipos",
                "dof_damping",
                "dof_armature",
                "dof_frictionloss",
            ]:
                getattr(m, name)[:] = f[name][row]
            m.geom_friction[m.geom_contype > 0] = f["geom_friction"][row]
            m.actuator_gainprm[:, 0] = f["kp"][row]
            m.actuator_biasprm[:, 1] = -f["kp"][row]
            m.actuator_biasprm[:, 2] = -f["kd"][row]
            self.gains = f["pose_servo_gains"][row].T[:, :, None]
        self.bias = np.array(
            [
                config["observation_bias"]["finger_joint_rad"][m.joint(j).name]
                for j in m.actuator_trnid[:, 0]
            ]
        )
        self.actions = np.maximum.accumulate(
            [i if a["actual_delay_s"] == 0 else i - 5 for i, a in enumerate(config["action_delays"])]
        )
        self.forces = np.load(root / "disturbance.npz")["wrench"][:, 0].repeat(10, axis=0)
        for event in config["force_events"]:
            k = event["start_tick"]
            self.forces[k : event["end_tick"], :3] += m.body_mass[1] * np.array(
                event["linear_acceleration"]
            )
        self.d = mj.MjData(m)
        mj.mj_setConst(m, self.d)
        self.p = p

    def start(self, x):
        d, m = self.d, self.m
        mj.mj_resetData(m, d)
        d.qpos[7:] = x[0].ravel()
        d.qpos[:7] = np.r_[self.p.c[0] - self.p.r[0].apply(self.p.com), quat(self.p.r[0])]
        self.i = 0

    def run(self, x, u, end, lead=1):
        d, m = self.d, self.m
        p = self.p
        kp, kd, kr, dr = self.gains
        q = d.qpos[7:].reshape(2, 29)
        dv = d.qvel[6:].reshape(2, 28)
        tau = d.qfrc_applied[6:].reshape(2, 28)
        out = []
        z = np.zeros(3)
        for i in range(self.i, end * 10):
            if i % 10 == 0:
                mj.mj_kinematics(m, d)
                err = np.linalg.norm(d.xpos[p.ids] - p.h[i // 10], axis=-1)
                co = d.xpos[1] + d.xmat[1].reshape(3, 3) @ p.com
                e = co - p.c[i // 10]
                angle = (p.r[i // 10].inv() * rot(d.qpos[3:7])).as_rotvec()
                out.append(
                    np.r_[
                        e * 1000,
                        angle * 57.3,
                        err.mean(1) * 1000,
                        err[:, TIPS].mean(1) * 1000,
                        d.qpos.copy(),
                    ]
                )
                if i == 1860:
                    break
            a = self.actions[i]
            v = u[min(a + lead, 1860)] if a >= 0 else x[0]
            tau[:, :3] = kp * (v[:, :3] - q[:, :3]) - kd * dv[:, :3]
            for s in range(2):
                mj.mju_subQuat(z, v[s, 3:7], q[s, 3:7])
                tau[s, 3:6] = kr[s] * z - dr[s] * dv[s, 3:6]
            d.ctrl[:] = v[:, 7:].ravel() - self.bias
            d.xfrc_applied[1] = self.forces[i]
            mj.mj_step(m, d)
        self.i = end * 10
        return np.array(out)
