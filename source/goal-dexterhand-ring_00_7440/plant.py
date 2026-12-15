import mjbatch
import mujoco as mj
import numpy as np
from h2r_bench.evaluation.backends.physics_randomization import (
    effective_model,
    sample_model,
)
from h2r_bench.evaluation.randomization import (
    Samples,
    default_dr,
    disturbance_ticks,
    resolve_disturbance,
    resolve_dr,
)
from h2r_bench.evaluation.task import load_task


class Plant:
    def __init__(self, path, seed, start, count=1, dtype=np.float64):
        path, t = load_task(path)
        self.dt = t["dt_s"]
        self.end = t["end_tick"]
        sample = Samples(
            t["task_id"], seed, resolve_dr(default_dr(), "sim-dr", "mujoco")
        )
        import tempfile

        from h2r_bench.evaluation.backends.unisim import PhysicsBatch

        with tempfile.TemporaryDirectory(dir=".") as temp:
            physics = PhysicsBatch(
                path,
                t,
                "mujoco",
                1,
                temp,
                workers=1,
                observe_contacts=False,
                movable_com=True,
            )
            nominal = physics.model
            physics.close()
        # Reproduce the benchmark precision at each physical interface.
        fields = sample_model(nominal, t, sample)
        gains = fields.pop("pose_servo_gains")
        self.nom = effective_model(nominal, fields)
        self.m = m = effective_model(
            nominal, {k: v.astype(np.float32) for k, v in fields.items()}
        )
        self.a = mj.MjData(m)
        self.pool = b = mjbatch.Batch(m, count, num_threads=1, forward=False)
        self.q = b.bind("qpos", dtype)
        self.v = b.bind("qvel", dtype)
        self.acc = b.bind("qacc_warmstart")
        self.force = b.bind("xfrc_applied")
        self.ctrl = b.bind("ctrl")
        self.time = b.bind("time", dtype)
        self.bias = sample.encoder_bias(t)
        self.start = np.r_[start, 0.65, 0.4, 1.05, 1.0, 0.0, 0.0, 0.0, np.zeros(22)]
        self.q[:] = np.r_[
            t["initialization"]["object_roots"]["ring"], self.start
        ].astype(np.float32)
        self.servos = []
        for i, name in enumerate(("left_wrist_joint", "right_wrist_joint")):
            s = b.floating_root_servo(joint=name)
            s.gains[:] = gains[i].astype(np.float32)
            self.servos.append(s)
        for i, s in enumerate(self.servos):
            s.target[:] = self.start[i * 29 : i * 29 + 7].astype(np.float32)
        self.ctrl[:] = 0
        b.forward()
        self.dr = dr = resolve_disturbance(None, "sim-dr")
        self.hold = disturbance_ticks(dr, self.dt)
        self.events = sample.force_events(self.dt, self.end, "object_ring")
        self.body = m.body("object_ring").id
        self.wind = np.zeros((count, 6))
        self.pulse = np.zeros((count, 6))
        self.parts = [self.q, self.v, self.acc, self.time, self.wind, self.pulse]
        # Apply the latest delivered target, dropping superseded commands.
        self.mapping = np.full(self.end, -1)
        for k in range(0, self.end, 3):
            tick = k + round(sample.action_lag(k) / self.dt)
            if tick < self.end:
                self.mapping[tick] = k // 3
        self.mapping = np.maximum.accumulate(self.mapping)
        self.dist = {
            k: sample.disturbance("object_ring", k // self.hold, dr)
            for k in range(0, self.end, self.hold)
        }
        self.hits = {e["start_tick"]: e for e in self.events}
        self.stops = {e["end_tick"] for e in self.events}

    def save(self):
        return [x.copy() for x in self.parts]

    def restore(self, state, idx):
        for x, v in zip(self.parts, state):
            x[:] = v[idx]

    def loads(self, lin, ang):
        m = self.nom
        out = np.empty_like(self.wind)
        out[:, :3] = m.body_mass[self.body] * np.array(lin)
        for i, q in enumerate(self.q):
            self.a.qpos[:] = q.astype(np.float32)
            mj.mj_kinematics(m, self.a)
            r = self.a.ximat[self.body].reshape(3, 3)
            out[i, 3:] = ((r * m.body_inertia[self.body]) @ r.T) @ ang
        return out

    def run(self, k0, k1, controls):
        # Controls include the two commands preceding the window.
        base = k0 // 3 - 2
        old = -2
        out = []
        self.ctrl[:, 22:] = (-self.bias[36:]).astype(np.float32)
        commands = controls.copy()
        q = commands[:, :, 3:7]
        for _ in range(2):
            q /= np.linalg.norm(q, axis=2, keepdims=True)
        commands[:, :, 7:] = (
            commands[:, :, 7:].clip(
                *self.m.actuator_ctrlrange[:22].astype(np.float32).T
            )
            - self.bias[7:29]
        )
        commands = commands.astype(np.float32)
        for k in range(k0, k1):
            j = self.mapping[k]
            if j != old:
                u = commands[:, j - base]
                self.ctrl[:, :22] = u[:, 7:]
                self.servos[0].target[:] = u[:, :7]
                old = j
            if k in self.dist:
                self.wind[:] = self.loads(*self.dist[k])
            if k in self.hits:
                ev = self.hits[k]
                self.pulse[:] = self.loads(
                    ev["linear_acceleration"], ev["angular_acceleration"]
                )
            if k in self.stops:
                self.pulse.fill(0)
            self.force[:, self.body] = (self.pulse + self.wind).astype(np.float32)
            self.pool.step()
            if (k + 1) % 10 == 0:
                out.append(self.q[:, :36].copy())
        return np.stack(out, 1)
