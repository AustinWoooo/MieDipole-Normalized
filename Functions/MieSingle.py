import numpy as np

from .Dlog import Dlog
from .SphBessel import SphBessel
from .NormFactor import NormFactor, NormProduct
from .NormBessel import NormBessel, NormBesselRatio


def MieSingle(nr, ks, nmax, normalized=False):
    """Sphere coefficients alpha, beta (exterior), gamma, delta (interior) (MieSingle.m, Eq. 77).

    normalized=True returns alphabar etc. with alpha = C_ext alphabar, gamma = C_int gammabar,
    C_ext = Pj(x)/Ph(x), C_int = Pj(x)/Pj(mx) (paper Eqs. 18-19); the monomials are in "Norm".
    """

    # Checking Input
    nr = np.asarray(nr, dtype=np.complex128).reshape(-1)
    ks = np.asarray(ks, dtype=np.complex128).reshape(-1)

    if not isinstance(nmax, (int, np.integer)) or nmax < 1:
        raise ValueError("nmax must be a positive integer")
    if nr.size != 2:
        raise ValueError("nr must contain exactly two refractive indices")
    if ks.size != 1:
        raise ValueError("ks must contain exactly one size parameter")
    if not np.all(np.isfinite(nr)) or not np.all(np.isfinite(ks)):
        raise ValueError("nr and ks must contain only finite values")

    # Defining Variables
    n0 = nr[0]
    n1 = nr[1]

    ks = ks[0]

    if n0 == 0 or n1 == 0:
        raise ValueError("refractive indices must be nonzero")
    if ks == 0:
        raise ValueError("ks must be nonzero because Hankel functions are singular")
    if n0 == n1:
        zeros = np.zeros((1, nmax), dtype=np.complex128)
        ones = np.ones((1, nmax), dtype=np.complex128)
        out = {"alpha": zeros.copy(), "beta": zeros.copy(),
               "gamma": ones.copy(), "delta": ones.copy()}
        if normalized:
            out["Norm"] = _norms(n0 * ks, n1 * ks)
        return out

    if normalized:
        return _normalized_coefficients(n0, n1, ks, nmax)

    # Products of radial functions underflow for small size parameters; use log-derivatives.
    if max(abs(n0 * ks), abs(n1 * ks)) < 1e-2 and nmax > 30:
        return _small_argument_coefficients(n0, n1, ks, nmax)

    n0kr1 = n0 * ks
    n1kr1 = n1 * ks

    # Generating Radial Functions
    n0Rad = SphBessel(n0kr1, nmax, 1, "bessel")
    n0psi = n0Rad["psi"]
    n0dpsi = n0Rad["dpsi"]

    n0Rad = SphBessel(n0kr1, nmax, 1, "hankel1")
    n0xi = n0Rad["xi"]
    n0dxi = n0Rad["dxi"]

    n1Rad = SphBessel(n1kr1, nmax, 1, "bessel")
    n1psi = n1Rad["psi"]
    n1dpsi = n1Rad["dpsi"]

    # Coefficients
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        alpha = -(n1 * n0dpsi * n1psi - n0 * n0psi * n1dpsi) / (
            n1 * n0dxi * n1psi - n0 * n0xi * n1dpsi)
        beta = -(n0 * n0dpsi * n1psi - n1 * n0psi * n1dpsi) / (
            n0 * n0dxi * n1psi - n1 * n0xi * n1dpsi)
        common = n1 * (n0dpsi * n0xi - n0psi * n0dxi)
        gamma = common / (n1 * n1dpsi * n0xi - n0 * n1psi * n0dxi)
        delta = common / (n0 * n1dpsi * n0xi - n1 * n1psi * n0dxi)

    result = {
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "delta": delta,
    }
    if any(not np.all(np.isfinite(value)) for value in result.values()):
        return _small_argument_coefficients(n0, n1, ks, nmax)
    return result


def _log_values(z, nmax):
    D1, D3 = Dlog(z, nmax)
    regular = SphBessel(z, nmax, 1, "bessel")
    outgoing = SphBessel(z, nmax, 1, "hankel1")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        ratio = regular["psi"] / outgoing["xi"]
    ratio[~np.isfinite(ratio)] = 0.0
    return D1, D3, ratio


def _psi_ratio(z0, z1, nmax):
    orders = np.arange(1, nmax + 1)
    psi0 = SphBessel(z0, nmax, 1, "bessel")["psi"].reshape(-1)
    psi1 = SphBessel(z1, nmax, 1, "bessel")["psi"].reshape(-1)
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        ratio = psi0 / psi1
    bad = (~np.isfinite(ratio)) | (psi0 == 0) | (psi1 == 0)
    ratio[bad] = np.exp((orders[bad] + 1) * np.log(z0 / z1))
    return ratio.reshape(1, -1)


def _small_argument_coefficients(n0, n1, ks, nmax):
    z0, z1 = n0 * ks, n1 * ks
    D10, D30, psi0_xi0 = _log_values(z0, nmax)
    D11, _, _ = _log_values(z1, nmax)
    psi0_psi1 = _psi_ratio(z0, z1, nmax)
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        alpha = -psi0_xi0 * (n1 * D10 - n0 * D11) / (n1 * D30 - n0 * D11)
        beta = -psi0_xi0 * (n0 * D10 - n1 * D11) / (n0 * D30 - n1 * D11)
        common = n1 * psi0_psi1 * (D10 - D30)
        gamma = common / (n1 * D11 - n0 * D30)
        delta = common / (n0 * D11 - n1 * D30)
    return {"alpha": alpha, "beta": beta, "gamma": gamma, "delta": delta}


def _norms(x, mx):
    ext = NormProduct(NormFactor("Pj", x), NormFactor("Ph", x, -1))
    inner = NormProduct(NormFactor("Pj", x), NormFactor("Pj", mx, -1))
    return {"alpha": ext, "beta": ext, "gamma": inner, "delta": inner}


def _normalized_coefficients(n0, n1, ks, nmax):
    """Normalized sphere coefficients; after Majic & Le Ru (2020).

    betabar's leading-order cancellation is removed analytically with r_n(mx) = jbar_{n+1}/jbar_n.
    """
    x, mx = n0 * ks, n1 * ks
    rx = SphBessel(x, nmax, 1, "bessel", normalized=True)
    hx = SphBessel(x, nmax, 1, "hankel1", normalized=True)
    rm = SphBessel(mx, nmax, 1, "bessel", normalized=True)
    jx, psx = rx["jbar"], rx["psihat"]
    hbx, xix = hx["hbar"], hx["xihat"]
    jm, psm = rm["jbar"], rm["psihat"]
    D1m, _ = Dlog(mx, nmax)
    order = np.arange(1, nmax + 1).reshape(1, -1)
    jx1 = NormBessel(x, nmax, "j")[2:nmax + 2].reshape(1, -1)  # jbar_{n+1}(x)
    rm = NormBesselRatio(mx, nmax)[1:].reshape(1, -1)          # r_n(mx)
    m = n1 / n0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        alpha = -(n1 * psx - n0 * x * jx * D1m) / (n1 * xix - n0 * x * hbx * D1m)
        beta = -(n0 * x * x * (m * m * jx * rm - jx1) / (2 * order + 3)) / (
            n0 * (xix - hbx * ((order + 1) - mx * mx * rm / (2 * order + 3))))
        common = n1 * x * (psx * hbx - jx * xix)
        gamma = common / (n1 * x * hbx * psm - n0 * mx * jm * xix)
        delta = common / (n0 * x * hbx * psm - n1 * mx * jm * xix)
    return {"alpha": alpha, "beta": beta, "gamma": gamma, "delta": delta,
            "Norm": _norms(x, mx)}
