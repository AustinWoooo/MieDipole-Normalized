import numpy as np

from .SphBessel import SphBessel
from .Dlog import Dlog
from .NormFactor import NormFactor, NormProduct
from .NormBessel import NormBessel


def MieSimCav(nr, ks, nmax, normalized=False):
    """Cavity coefficients (MieSimCav.m): n1 = cavity (holds the donor), n0 = host.

    alpha, beta transmit to the outside (TwoGR0); gamma, delta reflect back in (TwoGR1, SingleGR1).
    normalized=True: alpha = (z0/z1)^n alphabar, gamma = Ph(z1)/Pj(z1) gammabar, z_i = n_i ks.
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
        ones = np.ones((1, nmax), dtype=np.complex128)
        zeros = np.zeros((1, nmax), dtype=np.complex128)
        out = {"alpha": ones.copy(), "beta": ones.copy(),
               "gamma": zeros.copy(), "delta": zeros.copy()}
        if normalized:
            out["Norm"] = _norms(n0 * ks, n1 * ks)
        return out

    if normalized:
        return _normalized_coefficients(n0, n1, ks, nmax)

    n0kr1 = n0 * ks
    n1kr1 = n1 * ks

    # Generating Radial Functions
    n0Rad = SphBessel(n0kr1, nmax, 1, "hankel1")
    n0xi = n0Rad["xi"]

    n1Rad = SphBessel(n1kr1, nmax, 1, "bessel")
    n1psi = n1Rad["psi"]

    n1Rad = SphBessel(n1kr1, nmax, 1, "hankel1")
    n1xi = n1Rad["xi"]

    # Calling Dlog
    n1kr1D1, n1kr1D3 = Dlog(n1kr1, nmax)
    _, n0kr1D3 = Dlog(n0kr1, nmax)

    # Coefficients
    alpha = (
        (n0 * n1kr1D3 - n0 * n1kr1D1)
        / (n1 * n0kr1D3 - n0 * n1kr1D1)
        * n1xi
        / n0xi
    )

    beta = (
        (n0 * n1kr1D3 - n0 * n1kr1D1)
        / (n0 * n0kr1D3 - n1 * n1kr1D1)
        * n1xi
        / n0xi
    )

    gamma = -(
        (n1 * n1kr1D3 - n0 * n0kr1D3)
        / (n1 * n1kr1D1 - n0 * n0kr1D3)
        * n1xi
        / n1psi
    )

    delta = -(
        (n0 * n1kr1D3 - n1 * n0kr1D3)
        / (n0 * n1kr1D1 - n1 * n0kr1D3)
        * n1xi
        / n1psi
    )

    return {
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "delta": delta,
    }


def _norms(z0, z1):
    trans = {"f": 0, "g": 0, "h": 0, "t": [(complex(z0), 1, 0), (complex(z1), -1, 0)]}
    refl = NormProduct(NormFactor("Ph", z1), NormFactor("Pj", z1, -1))
    return {"alpha": trans, "beta": trans, "gamma": refl, "delta": refl}


def _normalized_coefficients(n0, n1, ks, nmax):
    """Normalized cavity coefficients; after Majic & Le Ru (2020)."""
    z0, z1 = n0 * ks, n1 * ks
    h0 = SphBessel(z0, nmax, 1, "hankel1", normalized=True)["hbar"]
    r1 = SphBessel(z1, nmax, 1, "bessel", normalized=True)
    o1 = SphBessel(z1, nmax, 1, "hankel1", normalized=True)
    j1, ps1 = r1["jbar"], r1["psihat"]
    h1, xi1 = o1["hbar"], o1["xihat"]
    D11, D31 = Dlog(z1, nmax)
    _, D30 = Dlog(z0, nmax)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        ratio = h1 / h0
        alpha = n0 * (D31 * j1 - ps1 / z1) / (n1 * D30 * j1 - n0 * ps1 / z1) * ratio
        beta = n0 * (D31 * j1 - ps1 / z1) / (n0 * D30 * j1 - n1 * ps1 / z1) * ratio
        order = np.arange(1, nmax + 1).reshape(1, -1)
        hf1 = NormBessel(z1, nmax, "h")
        hf0 = NormBessel(z0, nmax, "h")
        h1m = hf1[0:nmax].reshape(1, -1)                      # hbar_{n-1}(z1)
        q0 = (hf0[0:nmax] / hf0[1:nmax + 1]).reshape(1, -1)  # hbar_{n-1}/hbar_n at z0
        # gamma numerator with its leading -n terms cancelled by hand
        gnum = ks * (n1 * n1 * h1m - n0 * n0 * h1 * q0) / (2 * order - 1)
        gamma = -gnum / (n1 * ps1 / z1 - n0 * D30 * j1)
        delta = -(n0 * xi1 / z1 - n1 * D30 * h1) / (n0 * ps1 / z1 - n1 * D30 * j1)
    return {"alpha": alpha, "beta": beta, "gamma": gamma, "delta": delta,
            "Norm": _norms(z0, z1)}
