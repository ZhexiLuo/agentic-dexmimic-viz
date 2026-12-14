"""A copy of the task scene with sphere probes used by the penetration-aware IK.

Two probes per finger: one at the fingertip pad (the bench's correspondence point, used for the grasp band) and
one at the middle phalanx origin (used only as a one-sided clearance so finger shafts do not plough through the
object while the hand closes).
"""

import os
import re
import numpy as np
import mujoco

from retarget_ik import FINGERS, PAD_POINTS

PROBE_RADIUS = 0.003
SHAFT_BODY = {"thumb": "thumb_PP", "index": "index_MP", "middle": "middle_MP", "ring": "ring_MP",
              "pinky": "pinky_MP"}


def probe_xml(scene_xml):
    """Scene XML with the probes added and every relative asset path made absolute."""
    scene_xml = os.path.abspath(str(scene_xml))
    root = os.path.dirname(scene_xml)
    text = open(scene_xml).read()

    def absolute(match):
        ref = match.group(2)
        if ref.startswith(("/", "http")):
            return match.group(0)
        return f'file="{os.path.normpath(os.path.join(root, ref))}"'
    text = re.sub(r'(file=")([^"]*)"', lambda mo: absolute(mo), text)
    probes = "".join(
        f'    <geom name="_probe_{kind}_{s}_{f}" type="sphere" size="{PROBE_RADIUS}" pos="0 0 -1" '
        f'contype="0" conaffinity="0" margin="0" rgba="0 0 0 0"/>\n'
        for kind in ("pad", "shaft") for s in ("left", "right") for f in FINGERS)
    marker = "<worldbody>"
    i = text.index(marker) + len(marker)
    return text[:i] + "\n" + probes + text[i:]


class ProbeWorld:
    """Signed-distance probes of the fingertips and finger shafts against the task's object collision meshes."""

    def __init__(self, scene_xml):
        self.model = mujoco.MjModel.from_xml_string(probe_xml(scene_xml))
        self.data = mujoco.MjData(self.model)
        self.probe = {(kind, f): self.model.geom(f"_probe_{kind}_left_{f}").id
                      for kind in ("pad", "shaft") for f in FINGERS}
        self.object_geoms, self.object_qadr = {}, {}
        for b in range(self.model.nbody):
            name = self.model.body(b).name
            if name.startswith("object_"):
                part = name[len("object_"):]
                self.object_geoms[part] = [g for g in range(self.model.ngeom)
                                           if self.model.geom_bodyid[g] == b
                                           and self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
                self.object_qadr[part] = int(self.model.joint("object_" + part + "_free").qposadr[0])

    def points(self, hand, x):
        """World positions of the pad and shaft probe points of one hand at configuration x."""
        d = self.data
        d.qpos[hand.qadr:hand.qadr + 7] = x[:7]
        d.qpos[hand.fq] = x[7:]
        mujoco.mj_kinematics(self.model, d)
        pads = np.array([d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array(PAD_POINTS[f])
                         for f, b in zip(FINGERS, hand.tip_bodies)])
        shafts = np.array([d.xpos[hand.m.body(f"{hand.side}_{SHAFT_BODY[f]}").id] for f in FINGERS])
        return pads, shafts

    def clearance(self, points, part_poses, parts, distmax=0.02, kind="pad"):
        """Signed distance of each point to the object parts, and the outward unit normal at the nearest point."""
        m, d = self.model, self.data
        for part, pose in part_poses.items():
            a = self.object_qadr[part]
            d.qpos[a:a + 7] = pose
        dist = np.full(len(points), distmax)
        normals = np.zeros((len(points), 3))
        for i, p in enumerate(points):
            m.geom_pos[self.probe[(kind, FINGERS[i])]] = p
        mujoco.mj_kinematics(m, d)
        fromto = np.zeros(6, dtype=np.float64)
        for part in parts:
            for g in self.object_geoms[part]:
                for i in range(len(points)):
                    v = mujoco.mj_geomDistance(m, d, self.probe[(kind, FINGERS[i])], g, distmax, fromto)
                    if v < dist[i]:
                        dist[i] = v
                        n = fromto[3:] - fromto[:3]
                        norm = np.linalg.norm(n)
                        normals[i] = n / norm if norm > 1e-9 else np.zeros(3)
        return dist, normals
