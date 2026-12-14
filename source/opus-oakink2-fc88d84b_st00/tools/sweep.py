"""Robustness sweep of a plan over local perturbations; prints worst-case margins per condition."""
import sys, numpy as np
from test_local import run
CONDS = [dict(), dict(friction=0.75), dict(friction=1.25), dict(seed=1), dict(seed=2, friction=0.8, finger_gain=0.95),
         dict(mass=1.1, friction=0.8), dict(servo_scale=0.95, seed=3), dict(finger_gain=1.05, friction=1.2, seed=4)]
plan, lead, fb = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
ci = int(sys.argv[4])
c = CONDS[ci]
out, hands, rec = run(plan, 2.0, lead, None, 0, fb=fb, quiet=True, **c)
ok = np.ones(824, bool); worst = []
for o, (se, oe) in out.items():
    ok &= (se <= 0.05) & (oe <= 30); worst.append(f"{o[-6:-3]} {se.max():.3f}/{oe.max():.0f}")
for s, (kp, tip) in hands.items():
    ok &= (kp <= 0.04) & (tip <= 0.03); worst.append(f"{s[0]} {kp.max():.3f}/{tip.max():.3f}")
print(f"{plan} lead={lead} fb={fb} cond{ci} {'PASS' if ok.all() else 'fail@%d' % np.flatnonzero(~ok)[0]} " + " ".join(worst), flush=True)
