"""Local MuJoCo replica of the bench rollout (nominal physics, no DR) for fast offline iteration.

The free-wrist pose servo is reproduced as in UniSim (spring-damper on world position and on body-frame
orientation, against absolute velocity), applied as a wrench at the carriage origin.
"""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation


class LocalSim:
    def __init__(self, model_path, semantics, initial_object_state, sides=("left", "right")):
        self.m = mujoco.MjModel.from_xml_path(str(model_path))
        self.d = mujoco.MjData(self.m)
        self.sem = semantics
        self.servos = {}
        for name, s in semantics["pose_servos"].items():
            j = self.m.joint(name)
            self.servos[name] = dict(qadr=int(j.qposadr[0]), vadr=int(j.dofadr[0]),
                                     body=self.m.body(s["body"]).id, **{k: s[k] for k in s if k.startswith("k")})
        self.act = {self.m.actuator(i).name[:-5]: i for i in range(self.m.nu)}  # strip _ctrl
        self.scalar = {}
        for i in range(self.m.njnt):
            n = self.m.joint(i).name
            if n in self.act:
                self.scalar[n] = int(self.m.joint(i).qposadr[0])
        self.obj = {}
        for name, pose in initial_object_state["object_roots"].items():
            j = self.m.joint(f"object_{name}_free")
            self.obj[name] = (int(j.qposadr[0]), self.m.body(f"object_{name}").id)
            self.d.qpos[self.obj[name][0]:self.obj[name][0] + 7] = pose
        self.targets = None

    def reset_robot(self, targets):
        for n, v in targets.items():
            if n in self.servos:
                a = self.servos[n]["qadr"]; self.d.qpos[a:a + 7] = v
            else:
                self.d.qpos[self.scalar[n]] = v
        self.set_targets(targets)
        mujoco.mj_forward(self.m, self.d)

    def set_targets(self, targets):
        self.targets = targets
        for n, v in targets.items():
            if n in self.act:
                self.d.ctrl[self.act[n]] = v

    def _servo(self):
        self.d.xfrc_applied[:] = 0
        for n, s in self.servos.items():
            tgt = np.asarray(self.targets[n], float)
            q = self.d.qpos[s["qadr"]:s["qadr"] + 7]
            v = self.d.qvel[s["vadr"]:s["vadr"] + 6]
            f = s["kp_translation"] * (tgt[:3] - q[:3]) - s["kd_translation"] * v[:3]
            R = Rotation.from_quat(q[3:] / np.linalg.norm(q[3:]), scalar_first=True)
            rel = (R.inv() * Rotation.from_quat(tgt[3:] / np.linalg.norm(tgt[3:]), scalar_first=True)).as_rotvec()
            tau_b = s["kp_rotation"] * rel - s["kd_rotation"] * v[3:]
            tau_w = R.apply(tau_b)
            b = s["body"]
            # wrench at body origin -> xfrc_applied is at the body COM
            com_off = self.d.xipos[b] - self.d.xpos[b]
            self.d.xfrc_applied[b, :3] = f
            self.d.xfrc_applied[b, 3:] = tau_w + np.cross(-com_off, f)

    def step(self, n=1):
        for _ in range(n):
            self._servo()
            mujoco.mj_step(self.m, self.d)

    def object_pose(self, name):
        a = self.obj[name][0]
        return self.d.qpos[a:a + 7].copy()
