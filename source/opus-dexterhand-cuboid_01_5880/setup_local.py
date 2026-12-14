"""Shared setup for local planning: task, plan, controller, LocalSim, Evaluator at the evaluation initial state."""
import json
from pathlib import Path

import numpy as np

import h2r_io
from controller import DEFAULTS, make_controller
from evalsim import Evaluator
from localsim import LocalSim


def setup(task_dir, plan, cfg_over=None):
    task = h2r_io.load_task(task_dir)
    cfg = dict(DEFAULTS)
    cfg.update(cfg_over or {})
    ctl = make_controller(task, plan, cfg)
    side = task.hand_sides[0]
    part = task.demo.part_order[0]
    sim = LocalSim(task.scene_xml, task.robot.semantics, side, task.demo.objects[part].root_body)
    ev = Evaluator(task, sim, ctl, cfg)
    table = task.demo.environment.get("table", {}).get("pos_m") if isinstance(task.demo.environment, dict) else None
    table = table or [0.082837, -0.107445, 0.74]
    other = ev.other
    ev.park = [table[0] + cfg["park_offset"][0], table[1] + (1 if other == "right" else -1) * cfg["park_offset"][1],
               table[2] + cfg["park_offset"][2] + 0.2, 1.0, 0.0, 0.0, 0.0]
    p0, q0, f0 = ctl.wrist_command(0.0)
    p0, q0 = ctl.pos[0], ctl.rot[0].as_quat(scalar_first=True)
    init = ev.targets(p0, q0, f0, ev.park)
    obj0 = task.initial_object_state["object_roots"][part]
    sim.reset(init, np.asarray(obj0, float))
    return task, cfg, ctl, sim, ev
