import numpy as np


def Dlog(z, n):
    """Logarithmic derivatives from the project's MATLAB recurrence."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    z = np.complex128(z)
    if z == 0:
        raise ZeroDivisionError("Dlog is singular at z=0")
    nex = n + int(np.floor(abs(1.0478 * z + 18.692)))
    D1 = np.zeros(nex, dtype=np.complex128)
    D3 = np.zeros(n, dtype=np.complex128)

    for order in range(nex, 1, -1):
        D1[order - 2] = order / z - 1 / (order / z + D1[order - 1])

    D1[0] = (z**2 * np.tan(z) + z - np.tan(z)) / (-z**2 + z * np.tan(z))
    D3[0] = (1j * z**2 - z - 1j) / (z**2 + 1j * z)
    for order in range(2, n + 1):
        D3[order - 1] = -order / z + 1 / (order / z - D3[order - 2])

    return D1[:n].reshape(1, -1), D3.reshape(1, -1)
