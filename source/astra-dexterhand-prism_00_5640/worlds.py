from tempfile import TemporaryDirectory

import mjbatch
import mujoco as mj
import numpy as np
from h2r_bench.evaluation import randomization as dr
from h2r_bench.evaluation.backends.physics_randomization import sample_model
from h2r_bench.evaluation.backends.unisim import PhysicsBatch
from h2r_bench.evaluation.episode import finger_contact_binding
from h2r_bench.evaluation.task import load_task
from plan import POINTS


class Worlds:
    def __init__(self, task, initial, count, seeds=range(100, 105)):
        path, info = load_task(task.path)
        cfg = dr.resolve_dr(dr.default_dr(), "sim-dr", "mujoco")
        samples = [dr.Samples(info["task_id"], i, cfg) for i in seeds]
        with TemporaryDirectory(dir=".") as tmp:
            engine = PhysicsBatch(
                path,
                info,
                "mujoco",
                len(seeds),
                tmp,
                workers=min(5, len(seeds)),
                observe_robot_robot_contacts=False,
                finger_contacts=finger_contact_binding(path, info, None),
                movable_com=True,
                support_contacts=True,
            )
            engine.configure_randomization(samples, tmp)
            p, q = task.demo.part_pose("prism")
            init = np.r_[p[0], q[0], initial, 0.6, -0.2, 1.1, 1, 0, 0, 0, np.zeros(22)]
            engine.initialize(np.tile(init, (len(seeds), 1)))
            self.m = m = engine.model
            exact = engine.backend._pool.bind("state").copy()
            engine.close()
        self.size = len(seeds)
        self.ids = np.tile(np.arange(self.size), count)
        self.batch = b = mjbatch.Batch(m, len(self.ids), 8 if len(seeds) > 1 else 3)
        b.expand("body_ipos")
        self.servo = b.floating_root_servo(joint="left_wrist_joint")
        self.other = b.floating_root_servo(joint="right_wrist_joint")
        self.configure(info, samples)
        self.initial = initial
        self.state = b.bind("state")
        self.q = b.bind("qpos")
        self.v = b.bind("qvel")
        self.ctrl = b.bind("ctrl")
        self.low, self.high = engine.ctrl_range[1:23].T.copy()
        self.forces = b.bind("xfrc_applied")[:, 1]
        self.other.target[:] = np.array([0.6, -0.2, 1.1, 1, 0, 0, 0], dtype="f")
        self.servo.target[:] = initial[:7].astype("f")
        self.state[:] = exact[self.ids]
        self.start = self.state.copy()
        self.schedule(info, samples)

    def configure(self, info, samples):
        rows = [sample_model(self.m, info, s) for s in samples]
        vals = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        servos = vals.pop("pose_servo_gains").astype("f")
        self.servo.gains[:] = servos[self.ids, 0]
        self.other.gains[:] = servos[self.ids, 1]
        self.mass = vals["body_mass"][self.ids, 1, None]
        self.inertia = vals["body_inertia"][self.ids, 1]
        self.kin = mj.MjData(self.m)
        kp = vals.pop("kp")[self.ids].astype("f")
        self.batch.expand("actuator_gainprm")[:, :, 0] = kp
        bias = self.batch.expand("actuator_biasprm")
        bias[:, :, 1] = -kp
        bias[:, :, 2] = -vals.pop("kd")[self.ids].astype("f")
        for k, v in vals.items():
            self.batch.expand(k)[:] = v[self.ids].astype("f")
        self.batch.set_const()
        self.bias = np.stack([s.encoder_bias(info) for s in samples])[self.ids]
        self.ctrl_bias = self.bias[:, np.r_[7:29, 36:58]]

    def schedule(self, info, samples):
        dur = info["end_tick"]
        dist = dr.resolve_disturbance(dr.default_disturbance(), "sim-dr")
        self.delay = np.array(
            [[s.action_lag(i) > 0 for i in range(0, dur, 5)] for s in samples]
        ).T
        self.acc = np.array(
            [
                [
                    np.concatenate(s.disturbance("object_prism", i, dist))
                    for s in samples
                ]
                for i in range(dur // 10)
            ]
        )
        self.pulses = {}
        for j, s in enumerate(samples):
            for e in s.force_events(info["dt_s"], dur, "object_prism"):
                self.pulses[e["start_tick"]] = (
                    j,
                    np.r_[e["linear_acceleration"], e["angular_acceleration"]],
                )
                self.pulses[e["end_tick"]] = (j, np.zeros(6))

    def wrench(self, acc):
        R = np.empty((len(self.ids), 9))
        for mat, q in zip(R, self.q.astype("f")):
            self.kin.qpos[:] = q
            mj.mj_kinematics(self.m, self.kin)
            mat[:] = self.kin.ximat[1]
        R = R.reshape(-1, 3, 3)
        inertia = (R * self.inertia[:, None, :]) @ R.transpose(0, 2, 1)
        return np.hstack(
            [self.mass * acc[:, :3], (inertia @ acc[:, 3:, None])[:, :, 0]]
        )

    def rollout(self, state, prev, seq, start):
        self.state[:] = state
        poses = []
        hands = []
        states = []
        pulse = np.zeros((len(self.ids), 6))
        for k, u in enumerate(seq):
            j = start * 2 + k
            cmd = np.where(self.delay[j, self.ids, None], prev, u)
            self.servo.target[:] = cmd[:, :7].astype("f")
            self.ctrl[:, :22] = (
                cmd[:, 7:].clip(self.low, self.high) - self.ctrl_bias[:, :22]
            ).astype("f")
            self.ctrl[:, 22:] = (-self.ctrl_bias[:, 22:]).astype("f")
            prev = u
            if j % 2 == 0:
                held = self.wrench(self.acc[j // 2, self.ids])
            cur = j * 5
            steps = 0
            for tick in range(cur, cur + 5):
                if tick in self.pulses:
                    if steps:
                        self.forces[:] = (held + pulse).astype("f")
                        self.batch.step(nstep=steps)
                        steps = 0
                    world, a = self.pulses[tick]
                    idx = self.ids == world
                    pulse[idx] = self.wrench(np.tile(a, (len(self.ids), 1)))[idx]
                steps += 1
            self.forces[:] = (held + pulse).astype("f")
            self.batch.step(nstep=steps)
            if j % 2 == 1:
                poses.append(self.q[:, :36].copy())
                states.append(self.state.copy())
                points = []
                for row in self.q:
                    self.kin.qpos[:] = row
                    mj.mj_kinematics(self.m, self.kin)
                    points.append(self.kin.xpos[POINTS])
                hands.append(points)
        return np.array(poses), np.array(hands), np.array(states)
