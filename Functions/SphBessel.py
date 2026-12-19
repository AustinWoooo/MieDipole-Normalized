import numpy as np

from .rcbesselc import rcbesselc
from .sbesselc import sbesselc
from .NormBessel import NormBessel, NormRiccatiDerivative
from .NormFactor import NormFactor


def SphBessel(kr, nmax, array, radial_type, normalized=False):
    """Spherical Bessel/Hankel and Riccati-Bessel functions (SphBessel.m).

    normalized=True returns jbar, psihat (bessel) or hbar, xihat (hankel1) with the
    prefactor Rj or Rh in "Norm", so that j_n/z = Rj jbar_n and psi'_n/z = Rj psihat_n.
    """
    if not isinstance(nmax, (int, np.integer)) or nmax < 0:
        raise ValueError("nmax must be a non-negative integer")
    if array not in (0, 1):
        raise ValueError("array must be 0 or 1")
    z = np.complex128(kr)
    orders = np.arange(1, nmax + 1) if array == 1 else np.array([nmax])
    if normalized:
        return _normalized(z, nmax, orders, radial_type)
    if radial_type == "bessel" and z == 0:
        j = np.zeros(orders.size, dtype=np.complex128)
        psi = np.zeros_like(j)
        dpsi = np.zeros_like(j)
        raddpsi = np.zeros_like(j)
        j[orders == 0] = 1.0
        dpsi[orders == 0] = 1.0
        raddpsi[orders == 1] = 2.0 / 3.0
        return {"j1": j.reshape(1, -1), "psi": psi.reshape(1, -1),
                "dpsi": dpsi.reshape(1, -1), "raddpsi": raddpsi.reshape(1, -1)}
    if radial_type == "hankel1" and z == 0:
        raise ZeroDivisionError("spherical Hankel functions are singular at kr=0")
    csj, csy = sbesselc(z, nmax)
    rcj, rcy, drcj, drcy = rcbesselc(z, nmax)
    csj = csj.reshape(-1)
    csy = csy.reshape(-1)
    rcj = rcj.reshape(-1)
    rcy = rcy.reshape(-1)
    drcj = drcj.reshape(-1)
    drcy = drcy.reshape(-1)

    index = slice(1, nmax + 1) if array == 1 else np.array([nmax])
    j = csj[index]
    psi = rcj[index]
    dpsi = drcj[index]
    if radial_type == "bessel":
        return {"j1": j.reshape(1, -1), "psi": psi.reshape(1, -1),
                "dpsi": dpsi.reshape(1, -1),
                "raddpsi": (dpsi / z).reshape(1, -1)}
    if radial_type == "hankel1":
        y = csy[index]
        h = j + 1j * y
        xi = psi + 1j * rcy[index]
        dxi = dpsi + 1j * drcy[index]
        return {"h1": h.reshape(1, -1), "xi": xi.reshape(1, -1),
                "dxi": dxi.reshape(1, -1),
                "raddxi": (dxi / z).reshape(1, -1)}
    raise ValueError("radial_type must be 'bessel' or 'hankel1'")


def _normalized(z, nmax, orders, radial_type):
    """Normalized radial functions for the requested orders."""
    if radial_type == "bessel":
        f = NormBessel(z, nmax, "j")
        d = NormRiccatiDerivative(z, f, "j")
        return {"jbar": f[orders].reshape(1, -1), "psihat": d[orders].reshape(1, -1),
                "z": z, "Norm": NormFactor("Rj", z)}
    if radial_type == "hankel1":
        f = NormBessel(z, nmax, "h")
        d = NormRiccatiDerivative(z, f, "h")
        return {"hbar": f[orders].reshape(1, -1), "xihat": d[orders].reshape(1, -1),
                "z": z, "Norm": NormFactor("Rh", z)}
    raise ValueError("radial_type must be 'bessel' or 'hankel1'")
