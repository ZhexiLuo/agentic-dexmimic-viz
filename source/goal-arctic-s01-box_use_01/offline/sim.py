from reference_data import *
from plan import smooth, commands
from main import control


def run(
    q,
    act,
    start=0,
    end=240,
    lag=5,
    gain=1.0,
    damping=1.0,
    mass=1.0,
    friction=1.0,
    policy=control,
    initial=None,
):
    sim = mj.MjData(m)
    sim.qpos[8:] = q[start].ravel()
    sim.qpos[:3], sim.qpos[3:7], sim.qpos[7] = (
        x[start],
        u[start],
        d.arrays["joint_hinge_rad"].ravel()[start],
    )
    if initial is not None:
        sim.qpos[:], sim.qvel[:] = initial
    hist = []
    result = np.zeros((end, 66))
    forces = []
    for k in range(start * 10, end * 10):
        if k % 10 == 0:
            result[k // 10] = sim.qpos
        hist.append(sim.qpos.copy())
        if k % 3 == 0 or k == start * 10:
            l = hist[max(-lag - 1, -len(hist))]
            frame = dict(
                tick=k, robot_q=l[8:], bodies={"object_bottom": l[:7]}, object_q=l[7:8]
            )
            target = policy(frame, q, act)
            sim.ctrl[:] = target[:, 7:].ravel()
        for j in range(2):
            p = sim.qpos[8 + j * 29 : 15 + j * 29]
            f = sim.qfrc_applied[7 + j * 28 : 13 + j * 28]
            v = sim.qvel[7 + j * 28 : 13 + j * 28]
            f[:3] = (target[j, :3] - p[:3]) * 300 * gain - 62.42 * damping * v[:3]
            mj.mju_subQuat(f[3:], target[j, 3:7], p[3:])
            f[3:] = f[3:] * 20 * gain - 4.07 * damping * v[3:]
        mj.mj_step(m, sim)
        if k % 10 == 0:
            forces.append(sim.qfrc_applied[[7, 8, 9, 35, 36, 37]].copy())
    global latest
    latest = (sim.qpos.copy(), sim.qvel.copy())
    return result, np.array(forces)
