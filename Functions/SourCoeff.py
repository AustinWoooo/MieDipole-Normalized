import numpy as np
from .TenCont import TenCont
from .VectSphFunc import VectSphFunc


def SourCoeff(Settings, coefficient_type):
    """Dipole source coefficients, visibly following SourCoeff.m."""
    nmax = int(Settings["nmax"])
    nr = np.asarray(Settings["nr"]).reshape(-1)
    ni = nr[1] if Settings["BC"] == "simplecavity" else nr[0]
    DPos = np.asarray(Settings["DPos"]["Sph"]).reshape(3)
    DOri = np.asarray(Settings["DOri"]["Sph"]).reshape(3)
    kr = ni * Settings["k0"] * DPos[0]
    m = np.zeros((nmax, 2 * nmax + 1), dtype=int)
    mask = np.zeros_like(m, dtype=bool)
    for n in range(1, nmax + 1):
        m[n - 1, :2 * n + 1] = np.arange(n, -n - 1, -1)
        mask[n - 1, :2 * n + 1] = True
    emphi = np.zeros(m.shape, dtype=np.complex128)
    emphi[mask] = np.sqrt(1 / (2 * np.pi)) * np.exp(1j * m[mask] * DPos[2])
    VSF = VectSphFunc(kr, nmax, Settings["DRad"], Settings["DNAng"], emphi)
    sign = np.where(m % 2 == 0, 1.0, -1.0)
    if coefficient_type == "Green's function only":
        prefactor = 1j * ni * Settings["k0"] * sign
    elif coefficient_type == "dipole":
        # 4*pi*k0^2 * i*k (Eq. 72); MATLAB used (n*k0)^3, correct only for n = 1.
        prefactor = 4 * np.pi * 1j * Settings["k0"]**2 * (ni * Settings["k0"]) * sign
    else:
        raise ValueError("unknown source coefficient type")
    Nproj = TenCont(VSF["N"], DOri, [3, 1])
    Mproj = TenCont(VSF["M"], DOri, [3, 1])
    # Normalized donor radial functions give pbar = p / R_n; "Norm" carries R_n.
    norm = VSF.get("Norm")
    # VSF and prefactor let TwoGR0 project onto other orientations (Gtensor) without
    # recomputing the donor's vector spherical harmonics.
    if Settings["BC"] == "simplecavity":
        return {"r": prefactor * Nproj, "s": prefactor * Mproj, "Norm": norm,
                "VSF": VSF, "prefactor": prefactor}
    return {"p": prefactor * Nproj, "q": prefactor * Mproj, "Norm": norm,
            "VSF": VSF, "prefactor": prefactor}
