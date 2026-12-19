import numpy as np


def EdipField(nr, k0, rdip, vdip):
    """Direct dipole field 4*pi*k^2 G0 . vdip, k = nr*k0, in the dipole-centred basis (Eqs. 104-114).

    MATLAB's EdipField.m is correct only for nr == 1.
    """
    r, theta, phi = np.asarray(rdip, dtype=float).reshape(3)
    vdip = np.asarray(vdip, dtype=np.complex128).reshape(3)
    if r == 0:
        raise ZeroDivisionError("EdipField is singular for coincident points")
    k = nr * k0
    Rad1 = np.exp(1j * k * r) / r * (r**-2 - 1j * k / r)
    Rad2 = np.exp(1j * k * r) / r * (k**2 + 1j * k / r - r**-2)
    NX = np.array([2 * Rad1 * np.sin(theta) * np.cos(phi),
                   Rad2 * np.cos(theta) * np.cos(phi),
                   -Rad2 * np.sin(phi)], dtype=np.complex128)
    NY = np.array([2 * Rad1 * np.sin(theta) * np.sin(phi),
                   Rad2 * np.cos(theta) * np.sin(phi),
                   Rad2 * np.cos(phi)], dtype=np.complex128)
    NZ = np.array([2 * Rad1 * np.cos(theta),
                   -Rad2 * np.sin(theta), 0.0], dtype=np.complex128)
    return (NX * vdip[0] + NY * vdip[1] + NZ * vdip[2]).reshape(3, 1)
