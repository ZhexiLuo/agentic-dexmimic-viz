"""Build the full plan arrays: kinematic IK + pinch IK + bimanual squeeze offsets."""
import numpy as np, localsim as L, grasp as G
from scipy.spatial.transform import Rotation

FACES = (-0.009, 0.013)
DEFAULT = dict(depth=0.012, x_limit=0.065, left_start=-1.0, right_start=1.73, ramp=0.3, squeeze=0.01,
               squeeze_start=2.0, below=-0.02, w_wp=0.01, w_wr=0.001, w_pad=10.0, deep=0.0, w_kp=0.1, left_ramp=0.2)


def build(task, sim, kin, prm=None):
    prm = dict(DEFAULT, **(prm or {}))
    ts = np.asarray(task.demo.time_s)
    pos, quat = task.demo.part_pose("target")
    P = {s: kin[f"{s}_P"].copy() for s in L.SIDES}
    Q = {s: kin[f"{s}_Q"].copy() for s in L.SIDES}
    F = {}
    for s, sign in (("left", 1), ("right", -1)):
        start = prm[f"{s}_start"]
        ax = Rotation.from_quat(quat, scalar_first=True).apply([1.0, 0, 0])
        wd = np.ones(len(ts)) if start <= 0 else G.contact_window(ts, start, 1e9, prm["ramp"])
        P[s] = P[s] - sign * prm["deep"] * wd[:, None] * ax   # deeper grasp onto the plate
        if start <= 0:   # starts already pinched (thumb under the plate); squeeze ramps in
            phase = 2.0 + np.clip(ts / prm["left_ramp"], 0, 1)
        else:            # approach: out (0..1), under (1..2), squeeze (2..3), each over prm["ramp"]
            phase = np.clip((ts - start) / prm["ramp"], 0, 3)
        P[s], Q[s], F[s] = G.pinch_ik(sim.kin[s], P[s], Q[s], kin[f"{s}_F"], pos, quat, phase, prm["depth"], FACES,
                          prm["x_limit"], sign, below=prm["below"],
                                       w_wrist=(prm["w_wp"], prm["w_wr"]), w_pad=prm["w_pad"], w_kp=prm["w_kp"])
        # bimanual squeeze: push the wrist toward the object centre along the object's x axis
        ws = G.contact_window(ts, prm["squeeze_start"], 1e9, 0.5)
        ax = Rotation.from_quat(quat, scalar_first=True).apply([1.0, 0, 0])
        P[s] = P[s] - sign * prm["squeeze"] * ws[:, None] * ax
    return P, Q, F
