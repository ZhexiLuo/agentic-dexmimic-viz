"""Build the joint-target plan for the task: keypoint IK -> grasp shaping -> wrist-servo feedforward -> plan.npz."""

import argparse
import json
import numpy as np
import mujoco

from .retarget_ik import HandModel, solve_sequence, keypoint_errors
from .grasp import squeeze_profile, squeeze_offsets
from .feedforward import wrist_inertia, feedforward_wrist

SIDES = ("left", "right")


def load_inputs(task_path, spec_path):
    import h2r_io
    task = h2r_io.load_task(task_path)
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml) if hasattr(task, "scene_xml") else f"{task_path}/scene.xml")
    ref = np.load(f"{spec_path}/grid_reference.npz")
    return task, model, ref


def write_plan(model, semantics, q, out, lead_s, time_s, q_init=None, ref=None, feedback=None, squeeze=None):
    names = [n for n in semantics["joint_names"] if not n.endswith("wrist_joint")]
    pose_names = [n for n in semantics["joint_names"] if n.endswith("wrist_joint")]
    scal = np.stack([q[:, model.joint(n).qposadr[0]] for n in names], 1)
    poses = np.stack([q[:, model.joint(n).qposadr[0]:model.joint(n).qposadr[0] + 7] for n in pose_names], 1)
    np.savez(out, time_s=time_s, joint_names=np.array(names), pose_names=np.array(pose_names), scalar=scal,
             poses=poses, lead_s=lead_s,
             init_poses=(q_init if q_init is not None else q[0])[[[model.joint(n).qposadr[0] + k for k in range(7)] for n in pose_names]],
             **({} if ref is None or not feedback else dict(
                 feedback=json.dumps(feedback), ref_time_s=ref["time_s"],
                 ref_left_keypoints_m=ref["hand_left_keypoints_m"], ref_right_keypoints_m=ref["hand_right_keypoints_m"])),
             **({} if squeeze is None else dict(squeeze_dir=squeeze[0], squeeze_weight=squeeze[1])))


def feedback_params(args):
    if args.fb_ki <= 0:
        return None
    return dict(ki=args.fb_ki, tip_weight=args.fb_tipw, limit=args.fb_limit, leak=args.fb_leak,
                mute_during_squeeze=args.fb_squeeze_free == 2)


def squeeze_info(q, model, obj, args):
    prof = squeeze_profile(len(q), tuple(args.on), tuple(args.off))
    dirs = np.zeros((len(q), 2, 3))
    for k, side in enumerate(SIDES):
        ad = model.joint(f"{side}_wrist_joint").qposadr[0]
        dirs[:, k] = squeeze_offsets(obj, q[:, ad:ad + 3], 1.0, np.ones(len(q)), 0.0)
    return dirs, prof if args.fb_squeeze_free else prof * 0.0


def shape(q, model, task, obj, args, correction=None):
    q = q.copy()
    sem = task.robot.semantics
    prof = squeeze_profile(len(q), tuple(args.on), tuple(args.off))
    for side in SIDES:
        jn = f"{side}_wrist_joint"
        ad = model.joint(jn).qposadr[0]
        q[:, ad:ad + 3] += squeeze_offsets(obj, q[:, ad:ad + 3], args.depth, prof, args.lift)
        # outside the carry, hover slightly above the reference so resting fingers do not load the board/table
        frames = np.arange(len(q))
        after = np.clip((frames - args.off[1]) / 6.0, 0.0, 1.0)
        before = np.clip((args.on[0] - frames) / 4.0, 0.0, 1.0)
        q[:, ad + 2] += args.hover * after + args.hover_pre * before
        if correction is not None:
            q[:, ad:ad + 3] += correction[:, SIDES.index(side)]
        flex = args.flex if args.flex_right is None or side == "left" else args.flex_right
        fprof = prof if args.flex_off is None else squeeze_profile(len(q), tuple(args.on), tuple(args.flex_off))
        if flex != 0.0:
            for j in sem["hands"][side]["fingers"]["joints"]:
                if j.endswith(("_PIP", "_DIP", "MCP_FE")) and "thumb" not in j:
                    scale = args.flex_mcp if j.endswith("MCP_FE") else 1.0
                    a = model.joint(j).qposadr[0]
                    lo, hi = model.jnt_range[model.joint(j).id]
                    q[:, a] = np.clip(q[:, a] + scale * flex * fprof, lo, hi)
        if args.ff > 0:
            M = wrist_inertia(model, q[0], jn)
            q[:, ad:ad + 7] = feedforward_wrist(q[:, ad:ad + 7], 1 / 30.0, sem["pose_servos"][jn], M,
                                                sigma=args.sigma, gain_v=args.ff, gain_a=args.ff)
    return q


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--spec", required=True, help="metric spec dir (grid_reference.npz = sealed human reference)")
    p.add_argument("--out", required=True)
    p.add_argument("--ik-cache", default=None, help="reuse/save the IK solution (npy)")
    p.add_argument("--depth", type=float, default=0.02, help="wrist squeeze offset towards the board centre (m)")
    p.add_argument("--lift", type=float, default=0.0, help="extra upward wrist offset while squeezing (m)")
    p.add_argument("--flex", type=float, default=0.0, help="extra finger flexion while squeezing (rad)")
    p.add_argument("--hover", type=float, default=0.0, help="upward wrist offset after the carry (m)")
    p.add_argument("--hover-pre", type=float, default=0.0, help="upward wrist offset before the carry (m)")
    p.add_argument("--flex-off", type=float, nargs=2, default=None, help="flexion ramp-down frames (default: --off)")
    p.add_argument("--flex-right", type=float, default=None, help="right-hand flexion (default: --flex)")
    p.add_argument("--flex-mcp", type=float, default=1.0, help="flexion scale on the MCP joints")
    p.add_argument("--on", type=float, nargs=2, default=[4, 10], help="squeeze ramp-up frames")
    p.add_argument("--off", type=float, nargs=2, default=[40, 48], help="squeeze ramp-down frames")
    p.add_argument("--ff", type=float, default=1.0, help="servo feedforward gain")
    p.add_argument("--sigma", type=float, default=1.0, help="feedforward smoothing (frames)")
    p.add_argument("--lead", type=float, default=0.0167, help="target time lead in the controller (s)")
    p.add_argument("--fb-ki", type=float, default=0.0, help="runtime hand-feedback integral gain (0 = off)")
    p.add_argument("--fb-tipw", type=float, default=0.5, help="fingertip weight in the runtime hand error")
    p.add_argument("--fb-limit", type=float, default=0.04, help="bound of the runtime wrist correction (m)")
    p.add_argument("--fb-leak", type=float, default=0.5, help="leak rate of the runtime correction (1/s)")
    p.add_argument("--fb-squeeze-free", type=int, default=1, help="0: correct everywhere, 1: not along the squeeze axis, 2: no correction while squeezing")
    p.add_argument("--ilc", type=int, default=0, help="iterative-learning iterations on the local physics replica")
    p.add_argument("--ilc-obj", type=float, default=0.6, help="ILC gain on the object position error")
    p.add_argument("--ilc-hand", type=float, default=0.3, help="ILC gain on the mean hand keypoint offset")
    p.add_argument("--ilc-tipw", type=float, default=0.0, help="weight of the fingertip offset in the hand ILC term")
    p.add_argument("--ilc-ens", type=int, default=0, help="perturbed replica members (own RNG, published DR ranges)")
    p.add_argument("--ilc-seed", type=int, default=2024, help="RNG seed of the ILC perturbation ensemble")
    p.add_argument("--ilc-max", type=float, default=0.05, help="bound of the wrist correction (m)")
    p.add_argument("--correction", default=None, help="load (and with --ilc, save) the wrist correction (npy)")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    task, model, ref = load_inputs(args.task, args.spec)
    sem = task.robot.semantics
    targets = {s: ref[f"hand_{s}_keypoints_m"] for s in SIDES}
    hands = [HandModel(model, s, sem["hands"][s]["fingers"]["joints"]) for s in SIDES]
    if args.ik_cache and __import__("os").path.exists(args.ik_cache):
        q = np.load(args.ik_cache)
    else:
        q = solve_sequence(model, hands, targets)
        if args.ik_cache:
            np.save(args.ik_cache, q)
    err = keypoint_errors(model, hands, q, targets)
    for s, e in err.items():
        print(f"IK {s}: keypoint max {e[:, 0].max()*100:.2f} cm, fingertip max {e[:, 1].max()*100:.2f} cm")
    q_init = q[0].copy()  # the robot starts at rest at the retargeted frame-0 pose (no feedforward shift)
    obj = ref["poses"][:, 0]
    import os
    corr = np.load(args.correction) if args.correction and os.path.exists(args.correction) else np.zeros((len(q), 2, 3))
    if args.ilc > 0:
        corr = iterative_learning(q, q_init, model, task, ref, args, corr)
        if args.correction:
            np.save(args.correction, corr)
    write_plan(model, sem, shape(q, model, task, obj, args, corr), args.out, args.lead, ref["time_s"], q_init,
               ref, feedback_params(args), squeeze_info(q, model, obj, args))
    print("plan written:", args.out)


def iterative_learning(q, q_init, model, task, ref, args, corr):
    """Refine the wrist-position correction on the local physics replica so the board and hands follow the
    reference: corr_h <- corr_h - g_o * w(t) * object_error(t) - g_h * mean_keypoint_offset_h(t)."""
    import tempfile
    from pathlib import Path
    from scipy.ndimage import gaussian_filter1d
    from .sim_replica import Replica
    spec = Path(args.spec)
    pts = np.load(spec / "surface_points.npz")["points"][0]
    rep = Replica(args.task, task, ref, pts)
    obj = ref["poses"][:, 0]
    w = squeeze_profile(len(q), tuple(args.on), tuple(args.off))
    best = (-np.inf, corr.copy())
    tmp = Path(tempfile.mkdtemp()) / "plan.npz"
    rng = np.random.default_rng(args.ilc_seed)
    members = [None] + [rep.sample_perturbation(rng) for _ in range(args.ilc_ens)]
    for it in range(args.ilc):
        write_plan(model, task.robot.semantics, shape(q, model, task, obj, args, corr), tmp, args.lead, ref["time_s"],
                   q_init, ref, feedback_params(args), squeeze_info(q, model, obj, args))
        results = []
        for pt in members:
            qs, oadr = rep.rollout(tmp, perturb=pt)
            results.append(rep.score(qs, oadr))
        n_ok = sum(r["ok"] for r in results)
        score = n_ok + float(np.mean([max(r["margin"], -2.0) for r in results]))
        r0 = results[0]
        print(f"ILC {it}: ok {n_ok}/{len(results)} score {score:.3f} | nominal pass {r0['npass']}/{len(q)} "
              f"margin {r0['margin']:.3f} surf {r0['se'].max():.3f} ori {r0['oe'].max():.1f} "
              f"kp {r0['kp'].max(0).round(3)} tip {r0['tp'].max(0).round(3)}", flush=True)
        if score > best[0]:
            best = (score, corr.copy())
        held = [r for r in results if r["se"].max() < 0.08] or results
        objerr = np.mean([r["objerr"] for r in held], axis=0)
        for k in range(2):
            herr = np.mean([(1 - args.ilc_tipw) * r["handerr"][:, k] + args.ilc_tipw * r["tiperr"][:, k] for r in held], axis=0)
            upd = -args.ilc_obj * w[:, None] * objerr - args.ilc_hand * herr
            corr[:, k] += gaussian_filter1d(upd, 1.5, axis=0, mode="nearest")
        corr = np.clip(corr, -args.ilc_max, args.ilc_max)
    print(f"ILC best margin {best[0]:.3f}")
    return best[1]
