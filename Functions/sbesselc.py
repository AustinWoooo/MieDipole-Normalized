import numpy as np

from .MSTA1 import MSTA1
from .MSTA2 import MSTA2


def sbesselc(z, n):
    if n < 0:
        raise ValueError("n must be non-negative")
    n = int(n)
    z = np.complex128(z)
    a0 = abs(z)
    nm = n
    csj = np.zeros(n + 1, dtype=np.complex128)
    csy = np.full(n + 1, 1.0e200, dtype=np.complex128)
    if a0 < 1.0e-60:
        csj[:] = 0.0
        csy[:] = -1.0e300
        csy[0] = 1.0
        return csj.reshape(1, -1), csy.reshape(1, -1)
    csj[0] = np.sin(z) / z
    if n >= 1:
        csj[1] = (csj[0] - np.cos(z)) / z
    if n >= 2:
        csa = csj[0]
        csb = csj[1]
        m = MSTA1(a0, 200)
        if m < n:
            nm = m
        else:
            m = MSTA2(a0, n, 15)
        cf0 = np.complex128(0.0)
        cf1 = np.complex128(1.0e-100)
        for k in range(m, -1, -1):
            cf = (2.0 * k + 3.0) * cf1 / z - cf0
            if k <= nm:
                csj[k] = cf
            cf0 = cf1
            cf1 = cf
        if abs(csa) > abs(csb):
            cs = csa / cf
        else:
            cs = csb / cf0

        for k in range(0, min(nm, n) + 1):
            csj[k] = cs * csj[k]
    csy[0] = -np.cos(z) / z
    if n >= 1:
        csy[1] = (csy[0] - np.sin(z)) / z
    for k in range(2, min(nm, n) + 1):
        if abs(csj[k - 1]) >= abs(csj[k - 2]):
            csy[k] = (
                csj[k] * csy[k - 1] - 1.0 / z**2
            ) / csj[k - 1]
        else:
            csy[k] = (
                csj[k] * csy[k - 2]
                - (2.0 * k - 1.0) / z**3
            ) / csj[k - 2]
    return csj.reshape(1, -1), csy.reshape(1, -1)