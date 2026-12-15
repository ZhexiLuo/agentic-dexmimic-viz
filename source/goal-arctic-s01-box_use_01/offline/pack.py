from pathlib import Path
import numpy as np

files = sorted(Path(".").glob("profile_*.npz"))
data = np.zeros((889, 8))
for f in files:
    z = np.load(f)
    data += np.stack(
        [
            np.interp(np.arange(889), z["knots"], c, left=0, right=0)
            for c in z["coeff"].T
        ],
        axis=1,
    )
print(files)
np.save("profile.npy", data)
