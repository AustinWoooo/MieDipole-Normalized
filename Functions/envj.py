import numpy as np


def envj(n, z):
    n = max(1.0, abs(n))
    return float(0.5 * np.log10(6.28 * n) - n * np.log10(1.36 * z / n))
