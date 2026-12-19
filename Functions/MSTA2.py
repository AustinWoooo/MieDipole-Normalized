import numpy as np
from .envj import envj


def MSTA2(z, n, mp):
    a0 = abs(z)
    hmp = 0.5 * mp
    ejn = envj(n, a0)
    obj, n0 = (mp, int(np.fix(1.1 * a0))) if ejn <= hmp else (hmp + ejn, n)
    f0 = envj(n0, a0) - obj
    n1 = n0 + 5
    f1 = envj(n1, a0) - obj
    for _ in range(20):
        nn = int(np.fix(n1 - (n1 - n0) / (1.0 - f0 / f1)))
        f = envj(nn, a0) - obj
        if abs(nn - n1) < 1:
            return nn + 10
        n0, f0, n1, f1 = n1, f1, nn, f
    raise RuntimeError("MSTA2 did not converge")
