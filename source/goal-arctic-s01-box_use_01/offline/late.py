import ensemble as en
from ensemble import *

for f in sorted(Path().glob("profile_*.npz")):
    z = np.load(f)
    en.ac = apply(en.ac, z["knots"], z["coeff"])
for window in [(506, 542, 10, 1.0), (542, 585, 10, 1.0), (585, 618, 12, 1.0)]:
    improve(*window)
