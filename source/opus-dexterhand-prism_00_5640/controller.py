"""Contact-aware, object-feedback retargeting controller for the in-hand prism rolling task.

Plan (offline, at start-up): reference object poses, human MANO-21 keypoints and the human finger-pad contact
points expressed in the object frame (pad vertices projected onto the prism surface).

Online, per control step and episode (EpisodeController.step):
  1. read the observed object pose and compute its error to the reference at the current frame;
  2. form a *commanded* object pose = reference pose at the next frame, pre-rotated/translated by a fraction of the
     current error (so the fingers push the object back towards the reference);
  3. re-solve the hand IK (retarget.PadIK, warm-started): finger pads in contact go to the human contact points on
     the commanded object, squeezed by a small depth; all other hand geoms stay clear of the object; all 21
     keypoints track the human hand; the wrist orientation is regularised to the human wrist;
  4. send the IK wrist pose and finger joints as targets. The unused right hand is parked away from the scene.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

from retarget import VertexPadIK, human_keypoints, human_wrist_rot, TIP_MANO_VERTS
from prism_geom import sdf

CONTROL_DT = 1.0 / 30.0
SIDE = "left"
OBJ_BODY = "object_prism"
OBJ_JOINT = "object_prism_free"
OBJ_GEOM = "prism_collision_0"
PARK_RIGHT = [0.07, 0.35, 1.25, 1.0, 0.0, 0.0, 0.0]

DEFAULTS = dict(depth=0.006, thr=0.010, w_pad=20.0, w_kp=1.0, lead=0, iters=8,
                g_rot=0.0, g_pos=0.0, max_corr_deg=45.0, depth0=-0.001, ramp_frames=10, w_clear=30.0, w_c=3.0)


IK_PARAMS = dict(w_pad=10.0, iters=15, w_clear=10.0)


class Plan:
    def __init__(self, task, **params):
        self.p = dict(DEFAULTS, **params)
        demo = task.demo
        self.m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        m = self.m
        self.ik = VertexPadIK(m, SIDE, OBJ_JOINT, OBJ_GEOM, sdf)
        self.H = human_keypoints(demo, SIDE)
        self.W = human_wrist_rot(demo, SIDE)
        V = np.asarray(demo.hands[SIDE].vertices_m)[:, TIP_MANO_VERTS]
        p, q = demo.part_pose(demo.part_order[0])
        self.obj_p, self.obj_q = np.asarray(p), np.asarray(q)
        self.obj_R = R.from_quat(self.obj_q[:, [1, 2, 3, 0]])
        self.T = len(self.H)
        # human pad contact points in the object frame, projected onto the surface
        Rm = self.obj_R.as_matrix()
        loc = np.einsum("tkj,tji->tki", V - self.obj_p[:, None], Rm)  # R^T (v - p)
        sv, nl = sdf(loc)
        self.contact_w = np.clip((self.p["thr"] - sv) / 0.004, 0, 1)
        self.surf_local = loc - sv[..., None] * nl  # human pad projected onto the prism surface
        self.normal_local = nl
        # initial pose: full solve at frame 0
        q0 = m.qpos0.copy()
        ik = self.ik
        q0[ik.wq:ik.wq + 3] = self.H[0, 0]
        q0[ik.wq + 3:ik.wq + 7] = R.from_matrix(self.W[0]).as_quat()[[3, 0, 1, 2]]
        q0, _ = ik.solve(q0, self.H[0], self.W[0], iters=100)
        self.q_init = self.solve(q0, 0, self.obj_p[0], self.obj_R[0], iters=80, depth=self.p["depth0"])
        self.bodies = [OBJ_BODY]

    def depth_at(self, j):
        a = min(1.0, j / max(1, self.p["ramp_frames"]))
        return self.p["depth0"] + a * (self.p["depth"] - self.p["depth0"])

    def solve(self, q, j, obj_p, obj_R, iters=None, depth=None):
        depth = self.depth_at(j) if depth is None else depth
        Rm = obj_R.as_matrix()
        pads = obj_p + (self.surf_local[j] - depth * self.normal_local[j]) @ Rm.T
        pose = np.r_[obj_p, obj_R.as_quat()[[3, 0, 1, 2]]]
        q, _ = self.ik.solve_pad(q, self.H[j], self.W[j], pose, self.contact_w[j], pads,
                                 w_pad=self.p["w_pad"], depth=depth, w_kp=self.p["w_kp"],
                                 w_clear=self.p["w_clear"], w_c=self.p["w_c"],
                                 iters=iters or self.p["iters"])
        return q

    def bind(self, hello):
        self.joint_names = hello["joint_names"]
        self.controls = dict(zip(hello["joint_names"], hello["joint_controls"]))
        self.ranges = dict(zip(hello["joint_names"], hello["ctrl_range"]))
        self.limited = dict(zip(hello["joint_names"], hello["ctrl_limited"]))
        avail = hello.get("observation", {}).get("bodies", [])
        if OBJ_BODY not in avail:
            raise RuntimeError(f"{OBJ_BODY} not observable: {avail}")

    def targets_from_q(self, q):
        out = {}
        for name in self.joint_names:
            a = int(self.m.joint(name).qposadr[0])
            if self.controls[name] == "pose":
                out[name] = list(PARK_RIGHT) if not name.startswith(SIDE) else [float(x) for x in q[a:a + 7]]
            else:
                v = float(q[a]) if name.startswith(SIDE) else 0.0
                if self.limited[name]:
                    lo, hi = self.ranges[name]
                    v = min(max(v, lo), hi)
                out[name] = v
        return out


class EpisodeController:
    def __init__(self, plan, episode):
        self.plan = plan
        self.q = plan.q_init.copy()

    def initial_robot(self):
        return self.plan.targets_from_q(self.q)

    def command(self, time_s, obj_pose):
        """obj_pose: observed [x,y,z,qw,qx,qy,qz] or None. Returns full model qpos of the IK solution."""
        P = self.plan
        i = min(int(round(time_s * 30.0)), P.T - 1)
        j = min(i + 1 + P.p["lead"], P.T - 1)
        Rj, pj = P.obj_R[j], P.obj_p[j]
        if obj_pose is not None and (P.p["g_rot"] > 0 or P.p["g_pos"] > 0):
            Ro = R.from_quat(np.asarray(obj_pose)[[4, 5, 6, 3]])
            err = (P.obj_R[i] * Ro.inv()).as_rotvec()  # world rotation taking actual -> reference
            ang = np.linalg.norm(err)
            lim = np.radians(P.p["max_corr_deg"])
            corr = err * P.p["g_rot"]
            if np.linalg.norm(corr) > lim:
                corr *= lim / np.linalg.norm(corr)
            Rj = R.from_rotvec(corr) * Rj
            dp = np.clip(P.obj_p[i] - np.asarray(obj_pose[:3]), -0.02, 0.02)
            pj = pj + P.p["g_pos"] * dp
        self.q = P.solve(self.q, j, pj, Rj)
        return self.q

    def step(self, frame):
        b = frame.get("bodies", {}).get(OBJ_BODY)
        q = self.command(frame["time_s"], None if b is None else b[:7])
        return self.plan.targets_from_q(q)


class ReplayPlan:
    """Deployed plan: the optimised targets from build_plan.py (assets/plan.npz), streamed at 30 Hz."""

    def __init__(self, task, path):
        z = np.load(path)
        self.fingers, self.wrist, self.q_init = z["fingers"], z["wrist"], z["q_init"]
        self.m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        self.T = len(self.fingers)
        m = self.m
        self.fnames = [m.joint(j).name for j in range(m.njnt)
                       if m.joint(j).name.startswith(SIDE + "_") and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.bodies = [OBJ_BODY]

    def bind(self, hello):
        Plan.bind(self, hello)

    def targets(self, f, w):
        out = {}
        fmap = dict(zip(self.fnames, f))
        for name in self.joint_names:
            if self.controls[name] == "pose":
                out[name] = [float(x) for x in w] if name.startswith(SIDE) else list(PARK_RIGHT)
            else:
                v = float(fmap.get(name, 0.0))
                if self.limited[name]:
                    lo, hi = self.ranges[name]
                    v = min(max(v, lo), hi)
                out[name] = v
        return out


class ReplayController:
    def __init__(self, plan, episode):
        self.plan = plan

    def initial_robot(self):
        P = self.plan
        m, q = P.m, P.q_init
        f = [q[m.joint(n).qposadr[0]] for n in P.fnames]
        wq = m.joint(SIDE + "_wrist_joint").qposadr[0]
        return P.targets(f, q[wq:wq + 7])

    def step(self, frame):
        P = self.plan
        j = min(int(round(frame["time_s"] * 30.0)) + 1, P.T - 1)
        return P.targets(P.fingers[j], P.wrist[j])
