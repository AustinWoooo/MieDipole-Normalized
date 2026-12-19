import numpy as np
from .envj import envj


def MSTA1(z, mp):
    a0 = abs(z)
    n0 = int(np.fix(1.1 * a0)) + 1
    f0 = envj(n0, a0) - mp
    n1 = n0 + 5
    f1 = envj(n1, a0) - mp
    for _ in range(20):
        nn = int(np.fix(n1 - (n1 - n0) / (1.0 - f0 / f1)))
        f = envj(nn, a0) - mp
        if abs(nn - n1) < 1:
            return nn
        n0, f0, n1, f1 = n1, f1, nn, f
    raise RuntimeError("MSTA1 did not converge")
