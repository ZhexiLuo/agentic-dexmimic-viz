from phases import *
from h2r_bench.evaluation.backends.physics_randomization import effective_model
from copy import copy

root = Path(__file__).resolve().parents[1] / "results/rollout"
models = []
with np.load(root / "effective_physics.npz") as fields:
    for i in range(5):
        new = {k: fields[k][i].copy() for k in fields.files}
        g = new.pop("pose_servo_gains")
        mm = copy(m)
        fr = mm.geom_friction.copy()
        fr[(mm.geom_contype != 0) | (mm.geom_conaffinity != 0)] = new["geom_friction"]
        new["geom_friction"] = fr
        model = effective_model(mm, new)
        config = json.loads(
            (root / f"seed-{100 + i}" / "randomization.json").read_text()
        )
        lag = round(config["observation_lag_s"]["wrist"] * 300)
        bias = np.array(
            list(config["observation_bias"]["finger_joint_rad"].values())
        ).reshape(2, 23)[:, 1:]
        models.append((model, g, lag, bias))


def rollout(q, act, c, start, end, initial=None):
    model, g, lag, bias = models[c]
    sim = mj.MjData(model)
    sim.qpos[8:] = q[start].ravel()
    sim.qpos[:3], sim.qpos[3:7], sim.qpos[7] = x[start], u[start], theta[start]
    if initial is not None:
        sim.qpos[:], sim.qvel[:] = initial
    hist = []
    result = np.zeros((end, 66))
    for k in range(start * 10, end * 10):
        if k % 10 == 0:
            result[k // 10] = sim.qpos
        hist.append(sim.qpos.copy())
        if k % 3 == 0 or k == start * 10:
            l = hist[max(-lag - 1, -len(hist))]
            frame = dict(
                tick=k, robot_q=l[8:], bodies={"object_bottom": l[:7]}, object_q=l[7:8]
            )
            target = control(frame, q, act)
            sim.ctrl[:] = (target[:, 7:] - bias).ravel()
        for j in range(2):
            p = sim.qpos[8 + j * 29 : 15 + j * 29]
            f = sim.qfrc_applied[7 + j * 28 : 13 + j * 28]
            v = sim.qvel[7 + j * 28 : 13 + j * 28]
            f[:3] = (target[j, :3] - p[:3]) * g[j, 0] - g[j, 1] * v[:3]
            mj.mju_subQuat(f[3:], target[j, 3:7], p[3:])
            f[3:] = f[3:] * g[j, 2] - g[j, 3] * v[3:]
        mj.mj_step(model, sim)
    return result, (sim.qpos.copy(), sim.qvel.copy())
