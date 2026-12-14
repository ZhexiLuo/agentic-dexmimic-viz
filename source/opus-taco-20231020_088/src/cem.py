"""Cross-entropy search over grasp parameters of one hand in the local MuJoCo replica (offline tuning only)."""
import sys, json, copy, time, numpy as np, h2r_io
from pipeline import build_plan
from plan import LocalSim
from local_eval import rollout
from feedback import make_local_hook

TASK = sys.argv[1]; IK = sys.argv[2]; BASE = json.load(open(sys.argv[3])); SIDE = sys.argv[4]; OBJ = sys.argv[5]
END = int(sys.argv[6]); OUT = sys.argv[7]; ITERS = int(sys.argv[8]) if len(sys.argv) > 8 else 10
POP = int(sys.argv[9]) if len(sys.argv) > 9 else 20
task = h2r_io.load_task(TASK); ik = dict(np.load(IK))
sim = LocalSim(task.path / "scene.xml", task.robot.semantics, task.initial_object_state)
JOINTS = ["thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_IP", "index_MCP_FE", "index_PIP", "middle_MCP_FE",
          "middle_PIP", "ring_MCP_FE", "ring_PIP", "pinky_MCP_FE", "pinky_PIP"]
STD = np.r_[[0.012] * 3, [0.12] * 3, [0.15] * len(JOINTS)]


def make_cfg(x):
    cfg = copy.deepcopy(BASE)
    h = cfg["hands"][SIDE]
    h["wrist_shift"] = x[:3].tolist(); h["wrist_rot"] = x[3:6].tolist()
    h["joint_offsets"] = {j: float(v) for j, v in zip(JOINTS, x[6:])}
    return cfg


FRIC0 = sim.m.geom_friction.copy(); MASS0 = sim.m.body_mass.copy(); INER0 = sim.m.body_inertia.copy()
OBJ_BODIES = [sim.m.body(f"object_{p}").id for p in task.demo.part_order]
VARIANTS = [(1.0, 1.0), (0.8, 1.1)] if __import__("os").environ.get("ROBUST") else [(1.0, 1.0)]


def score(x):
    res = []
    for fr, ms in VARIANTS:
        sim.m.geom_friction[:] = FRIC0 * np.array([fr, 1, 1])
        sim.m.body_mass[:] = MASS0; sim.m.body_inertia[:] = INER0
        sim.m.body_mass[OBJ_BODIES] *= ms; sim.m.body_inertia[OBJ_BODIES] *= ms
        res.append(score1(x))
    sim.m.geom_friction[:] = FRIC0; sim.m.body_mass[:] = MASS0; sim.m.body_inertia[:] = INER0
    return max(res, key=lambda r: r[0])


def score1(x):
    cfg = make_cfg(x)
    out = rollout(sim, task, build_plan(task, cfg, ik), control_steps=cfg.get("control_steps", 3), end_frame=END,
                  hooks=make_local_hook(task, cfg, sim))
    surf, ang = out["surf"][OBJ].max(), out["ang"][OBJ].max()
    kp, tip = out["kp"][SIDE].max(), out["tip"][SIDE].max()
    j = max(surf / 0.05, ang / 30) + 3 * max(0, kp / 0.034 - 1) + 3 * max(0, tip / 0.025 - 1)
    for o in out["surf"]:
        if o != OBJ:
            j += 2 * max(0, out["surf"][o].max() / 0.04 - 1) + 2 * max(0, out["ang"][o].max() / 25 - 1)
    for sd in out["kp"]:
        if sd != SIDE:
            j += 3 * max(0, out["kp"][sd].max() / 0.034 - 1) + 3 * max(0, out["tip"][sd].max() / 0.025 - 1)
    return j, (surf, ang, kp, tip)


mu = np.zeros(len(STD)); h0 = BASE["hands"][SIDE]
if "wrist_shift" in h0: mu[:3] = h0["wrist_shift"]
if "wrist_rot" in h0: mu[3:6] = h0["wrist_rot"]
for i, j in enumerate(JOINTS): mu[6 + i] = h0.get("joint_offsets", {}).get(j, 0.0)
sd = STD.copy(); rng = np.random.default_rng(0)
best = (score(mu)[0], mu.copy()); print("init", best[0], flush=True)
for it in range(ITERS):
    xs = [mu] + [mu + sd * rng.standard_normal(len(mu)) for _ in range(POP - 1)]
    res = [score(x) for x in xs]
    js = np.array([r[0] for r in res]); order = np.argsort(js)
    elite = np.array([xs[i] for i in order[:max(4, POP // 5)]])
    mu = elite.mean(0); sd = np.maximum(elite.std(0), STD * 0.15)
    if js[order[0]] < best[0]:
        best = (js[order[0]], xs[order[0]].copy())
        json.dump(make_cfg(best[1]), open(OUT, "w"), indent=1)
    s = res[order[0]][1]
    print(f"it {it} best {js[order[0]]:.3f} overall {best[0]:.3f} surf {s[0]*100:.1f} ang {s[1]:.0f} kp {s[2]*100:.1f} tip {s[3]*100:.1f}", flush=True)
json.dump(make_cfg(best[1]), open(OUT, "w"), indent=1)
