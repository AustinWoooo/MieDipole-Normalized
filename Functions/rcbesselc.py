import numpy as np

from .MSTA1 import MSTA1
from .MSTA2 import MSTA2


def rcbesselc(z, n):

    if n < 0:
        raise ValueError("n must be non-negative")

    n = int(n)
    z = np.complex128(z)


    rcj = np.zeros(n + 1, dtype=np.complex128)
    rcy = np.zeros(n + 1, dtype=np.complex128)
    drcj = np.zeros(n + 1, dtype=np.complex128)
    drcy = np.zeros(n + 1, dtype=np.complex128)

    NM = n

    if abs(z) < 1.0e-60:

        print("ricatti-bessel function precision down")

        drcj[0] = 1.0

        rcy[:] = -1.0e300
        drcy[:] = 1.0e300

        rcy[0] = -1.0
        drcy[0] = 0.0

    else:

        rcj[0] = np.sin(z)
        rcy[0] = -np.cos(z)

        rcj0 = rcj[0]

    
        if n >= 1:

            rcj[1] = rcj[0] / z - np.cos(z)
            rcy[1] = rcy[0] / z - np.sin(z)

            rcj1 = rcj[1]


            RF0 = rcy[0]
            RF1 = rcy[1]

            for m in range(2, n + 1):

                RF2 = (2.0 * m - 1.0) * RF1 / z - RF0

                if abs(RF2) > 1.0e300:
                    continue

                rcy[m] = RF2

                RF0 = RF1
                RF1 = RF2

        NMy = n


        drcy[0] = np.sin(z)

        if n >= 1:
            drcy[1] = -rcy[1] / z + rcy[0]

        for m in range(2, NMy + 1):
            drcy[m] = -m * rcy[m] / z + rcy[m - 1]

        # Backward recurrence psi_{m-1} = (2m+1)/z psi_m - psi_{m+1}; scale fixed below.
        if n >= 2:
            M = MSTA1(z, 200)
            if M < n:
                NM = M
            else:
                M = MSTA2(z, n, 15)

            F0 = np.complex128(0.0)
            F1 = np.complex128(1.0e-100)

            for K in range(M + 1, 0, -1):  # MATLAB: for K = M+1:-1:1
                F = (2.0 * (K - 1) + 3.0) * F1 / z - F0

                if K <= NM + 1:
                    rcj[K - 1] = F

                F0 = F1
                F1 = F

            if abs(rcj0) > abs(rcj1):
                CS = rcj0 / F
            else:
                CS = rcj1 / F0

            for m in range(NM + 1):
                rcj[m] = CS * rcj[m]

        drcj[0] = np.cos(z)

        if n >= 1:
            drcj[1] = -rcj[1] / z + rcj0

        for m in range(2, NM + 1):
            drcj[m] = -m * rcj[m] / z + rcj[m - 1]

    return (
        rcj.reshape(1, -1),
        rcy.reshape(1, -1),
        drcj.reshape(1, -1),
        drcy.reshape(1, -1),
    )