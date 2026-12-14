import numpy as np
V = np.array([[-0.025, -0.0144338], [0.0, 0.0288675], [0.025, -0.0144338]])  # (x,z) triangle
HALF_LEN = 0.08
def halfspaces():
    N, B = [], []
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        e = V[b] - V[a]; n = np.array([e[1], -e[0]]); n /= np.linalg.norm(n)
        if n @ (V[a] - V.mean(0)) < 0: n = -n
        N.append([n[0], 0, n[1]]); B.append(n @ V[a])
    N += [[0, 1, 0], [0, -1, 0]]; B += [HALF_LEN, HALF_LEN]
    return np.array(N), np.array(B)
N, B = halfspaces()
def sdf(x):
    """approx signed distance of local points x (...,3); returns d, normal."""
    s = x @ N.T - B
    k = s.argmax(-1)
    return s.max(-1), N[k]
