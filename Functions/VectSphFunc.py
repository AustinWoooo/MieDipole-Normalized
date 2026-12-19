import numpy as np


def VectSphFunc(kr, nmax, Rad, NAng, emphi):
    """Normalized vector spherical functions M_nm, N_nm (VectSphFunc.m, Eqs. 115-116).

    With normalized radial input (keys "jbar"/"hbar") returns Mbar = M/R_n, Nbar = N/R_n
    and carries R_n in "Norm".
    """
    normalized = "jbar" in Rad or "hbar" in Rad
    if normalized:
        fbar = Rad["hbar"] if "hbar" in Rad else Rad["jbar"]
        fhat = Rad["xihat"] if "hbar" in Rad else Rad["psihat"]
        fbar = np.asarray(fbar).reshape(nmax)
        raddz = np.asarray(fhat).reshape(nmax)
        z1 = kr * fbar
        Radz = fbar
    else:
        if "h1" in Rad:
            z1, raddz = Rad["h1"], Rad["raddxi"]
        else:
            z1, raddz = Rad["j1"], Rad["raddpsi"]
        z1 = np.asarray(z1).reshape(nmax)
        raddz = np.asarray(raddz).reshape(nmax)
    emphi = np.asarray(emphi, dtype=np.complex128)
    if emphi.size == 1:
        emphi = np.full((nmax, 2 * nmax + 1), emphi.item(), dtype=np.complex128)
    if not normalized:
        if kr == 0:
            Radz = np.zeros(nmax, dtype=np.complex128)
            Radz[0] = 1.0 / 3.0
        else:
            Radz = z1 / kr
    M = np.zeros((nmax, 2 * nmax + 1, 3), dtype=np.complex128)
    N = np.zeros_like(M)
    for n in range(1, nmax + 1):
        row = n - 1
        M[row, :, 1] = 1j * z1[row] * NAng["NPi"][row] * emphi[row]
        M[row, :, 2] = -z1[row] * NAng["NTau"][row] * emphi[row]
        N[row, :, 0] = Radz[row] * n * (n + 1) * NAng["NP"][row] * emphi[row]
        N[row, :, 1] = raddz[row] * NAng["NTau"][row] * emphi[row]
        N[row, :, 2] = 1j * raddz[row] * NAng["NPi"][row] * emphi[row]
    if not np.all(np.isfinite(M)) or not np.all(np.isfinite(N)):
        raise FloatingPointError("non-finite vector spherical function")
    if normalized:
        return {"M": M, "N": N, "Norm": Rad["Norm"]}
    return {"M": M, "N": N}
