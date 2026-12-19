import numpy as np

from .Dlog import Dlog
from .MieSingle import MieSingle
from .SphBessel import SphBessel
from .NormFactor import NormFactor, NormProduct
from .NormBessel import NormBessel, NormBesselRatio


def MieCoreShell(nr, ks, nmax, normalized=False):
    """Core-shell coefficients alpha, beta (MieCoreShell.m, Eqs. 84-87).

    normalized=True: alpha = C_ext alphabar, C_ext = Pj(x)/Ph(x), x = n0 ks[0], as for a sphere.
    """

    # Checking Input
    nr = np.asarray(nr, dtype=np.complex128).reshape(-1)
    ks = np.asarray(ks, dtype=np.complex128).reshape(-1)

    if not isinstance(nmax, (int, np.integer)) or nmax < 1:
        raise ValueError("nmax must be a positive integer")
    if nr.size != 3:
        raise ValueError("nr must contain exactly three refractive indices")
    if ks.size != 2:
        raise ValueError("ks must contain exactly two size parameters")
    if not np.all(np.isfinite(nr)) or not np.all(np.isfinite(ks)):
        raise ValueError("nr and ks must contain only finite values")

    # Defining Variables
    n0 = nr[0]
    n1 = nr[1]
    n2 = nr[2]

    if np.any(nr == 0):
        raise ValueError("refractive indices must be nonzero")
    if np.any(ks == 0):
        raise ValueError("size parameters must be nonzero")

    # Degenerate cases reduce to a sphere (avoids removable 0/0 below).
    if ks[0] == ks[1]:
        single = MieSingle([n0, n2], ks[0], nmax, normalized)
        return _pick(single)
    if n1 == n2:
        single = MieSingle([n0, n1], ks[0], nmax, normalized)
        return _pick(single)
    if n0 == n1:
        single = MieSingle([n0, n2], ks[1], nmax, normalized)
        return _pick(single)

    if normalized:
        return _normalized_coefficients(n0, n1, n2, ks, nmax)

    n0kr1 = n0 * ks[0]
    n1kr1 = n1 * ks[0]

    n1kr2 = n1 * ks[1]
    n2kr2 = n2 * ks[1]

    # Calling Radial Functions

    # Out
    n0kr1Rad = SphBessel(n0kr1, nmax, 1, "bessel")
    n0kr1psi = n0kr1Rad["psi"]

    n0kr1Rad = SphBessel(n0kr1, nmax, 1, "hankel1")
    n0kr1xi = n0kr1Rad["xi"]

    # Shell
    n1kr1Rad = SphBessel(n1kr1, nmax, 1, "hankel1")
    n1kr1xi = n1kr1Rad["xi"]

    n1kr2Rad = SphBessel(n1kr2, nmax, 1, "hankel1")
    n1kr2xi = n1kr2Rad["xi"]

    n1kr1Rad = SphBessel(n1kr1, nmax, 1, "bessel")
    n1kr1psi = n1kr1Rad["psi"]

    n1kr2Rad = SphBessel(n1kr2, nmax, 1, "bessel")
    n1kr2psi = n1kr2Rad["psi"]

    # Calling Dlog
    n1kr2D1, n1kr2D3 = Dlog(n1kr2, nmax)
    n1kr1D1, n1kr1D3 = Dlog(n1kr1, nmax)
    n2kr2D1, _ = Dlog(n2kr2, nmax)
    n0kr1D1, n0kr1D3 = Dlog(n0kr1, nmax)

    # Factors
    f1 = n1kr2xi / n1kr2psi
    f2 = n1kr1xi / n1kr1psi
    f3 = n0kr1psi / n0kr1xi

    A = (
        (n2 * n1kr2D3 - n1 * n2kr2D1)
        / (n1 * n2kr2D1 - n2 * n1kr2D1)
        * f1
    )

    B = (
        (n2 * n2kr2D1 - n1 * n1kr2D3)
        / (n1 * n1kr2D1 - n2 * n2kr2D1)
        * f1
    )

    A1 = (
        (n1 * n0kr1D1 - n0 * n1kr1D3)
        / (n0 * n1kr1D1 - n1 * n0kr1D1)
        * f2
    )

    A2 = (
        (n0 * n1kr1D3 - n1 * n0kr1D3)
        / (n1 * n0kr1D3 - n0 * n1kr1D1)
        * f2
    )

    B1 = (
        (n1 * n1kr1D3 - n0 * n0kr1D1)
        / (n0 * n0kr1D1 - n1 * n1kr1D1)
        * f2
    )

    B2 = (
        (n0 * n0kr1D3 - n1 * n1kr1D3)
        / (n1 * n1kr1D1 - n0 * n0kr1D3)
        * f2
    )

    # Coefficients
    alpha = (
        (A1 - A)
        / (A2 - A)
        * f3
        * (n0 * n1kr1D1 - n1 * n0kr1D1)
        / (n1 * n0kr1D3 - n0 * n1kr1D1)
    )

    beta = (
        (B1 - B)
        / (B2 - B)
        * f3
        * (n0 * n0kr1D1 - n1 * n1kr1D1)
        / (n1 * n1kr1D1 - n0 * n0kr1D3)
    )

    return {
        "alpha": alpha,
        "beta": beta,
    }


def _pick(single):
    out = {"alpha": single["alpha"], "beta": single["beta"]}
    if "Norm" in single:
        out["Norm"] = {"alpha": single["Norm"]["alpha"], "beta": single["Norm"]["beta"]}
    return out


def _normalized_coefficients(n0, n1, n2, ks, nmax):
    """Normalized core-shell coefficients; after Majic & Le Ru (2020).

    x = n0 k a1, u = n1 k a1, v = n1 k a2, w = n2 k a2. The overflowing factors f1, f2
    enter only through r = f2/f1, which can only underflow.
    """
    x = n0 * ks[0]
    u = n1 * ks[0]
    v = n1 * ks[1]
    w = n2 * ks[1]
    order = np.arange(1, nmax + 1).reshape(1, -1)

    rx = SphBessel(x, nmax, 1, "bessel", normalized=True)
    hx = SphBessel(x, nmax, 1, "hankel1", normalized=True)
    ju = SphBessel(u, nmax, 1, "bessel", normalized=True)["jbar"]
    hu = SphBessel(u, nmax, 1, "hankel1", normalized=True)["hbar"]
    jv = SphBessel(v, nmax, 1, "bessel", normalized=True)["jbar"]
    hv = SphBessel(v, nmax, 1, "hankel1", normalized=True)["hbar"]

    vD1, vD3 = Dlog(v, nmax)
    uD1, uD3 = Dlog(u, nmax)
    wD1, _ = Dlog(w, nmax)
    xD1, xD3 = Dlog(x, nmax)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        r = np.power(v / u, 2 * order + 1) * hu * jv / (hv * ju)

        atil = (n2 * vD3 - n1 * wD1) / (n1 * wD1 - n2 * vD1)
        btil = (n2 * wD1 - n1 * vD3) / (n1 * vD1 - n2 * wD1)
        atil1 = (n1 * xD1 - n0 * uD3) / (n0 * uD1 - n1 * xD1)
        atil2 = (n0 * uD3 - n1 * xD3) / (n1 * xD3 - n0 * uD1)
        btil1 = (n1 * uD3 - n0 * xD1) / (n0 * xD1 - n1 * uD1)
        btil2 = (n0 * xD3 - n1 * uD3) / (n1 * uD1 - n0 * xD3)

        jx, psx = rx["jbar"], rx["psihat"]
        hbx, xix = hx["hbar"], hx["xihat"]
        alpha = ((atil1 * r - atil) / (atil2 * r - atil)
                 * (n0 * uD1 * jx - n1 * psx / x) / (n1 * xix / x - n0 * uD1 * hbx))
        jx1 = NormBessel(x, nmax, "j")[2:nmax + 2].reshape(1, -1)  # jbar_{n+1}(x)
        ru = NormBesselRatio(u, nmax)[1:].reshape(1, -1)           # r_n(u)
        mm = n1 / n0
        beta = ((btil1 * r - btil) / (btil2 * r - btil)
                * (n0 * x * (mm * mm * jx * ru - jx1) / (2 * order + 3))
                / ((n0 / x) * (hbx * ((order + 1) - u * u * ru / (2 * order + 3)) - xix)))

    ext = NormProduct(NormFactor("Pj", x), NormFactor("Ph", x, -1))
    return {"alpha": alpha, "beta": beta, "Norm": {"alpha": ext, "beta": ext}}
