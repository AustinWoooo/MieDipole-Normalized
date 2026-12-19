import numpy as np
from .SphBessel import SphBessel
from .NormTauPiP import NormTauPiP
from .SourCoeff import SourCoeff
from .VectSphFunc import VectSphFunc
from .MieSingle import MieSingle
from .MieCoreShell import MieCoreShell
from .NormFactor import NormWeight


def _emphi(nmax, phi):
    values = np.zeros((nmax, 2 * nmax + 1), dtype=np.complex128)
    for n in range(1, nmax + 1):
        m = np.arange(-n, n + 1)
        values[n - 1, :2 * n + 1] = np.sqrt(1 / (2 * np.pi)) * np.exp(1j * m * phi)
    return values


def _lnorm(Layer, key):
    norm = Layer.get("Norm")
    return None if norm is None else norm[key]


def SingleGR0(Settings):
    """Self Green function, Im G and Purcell factor for a donor in exterior region 0 (PurcellR0)."""
    nmax = int(Settings["nmax"])
    norm = bool(Settings.get("Normalized", True))
    nr = np.asarray(Settings["nr"]).reshape(-1)
    DPos = np.asarray(Settings["DPos"]["Sph"]).reshape(3)
    DOri = np.asarray(Settings["DOri"]["Sph"]).reshape(3, 1)
    rhoD = nr[0] * Settings["k0"] * DPos[0]
    DRad = Settings["DRad"] if "DRad" in Settings else SphBessel(rhoD, nmax, 1, "hankel1", norm)
    DNAng = Settings["DNAng"] if "DNAng" in Settings else NormTauPiP(nmax, DPos[1], "reversed")
    DNAngN = Settings["DNAngN"] if "DNAngN" in Settings else NormTauPiP(nmax, DPos[1], "normal")
    Work = dict(Settings)
    Work["DRad"], Work["DNAng"] = DRad, DNAng
    Source = Settings["Source"] if "Source" in Settings else SourCoeff(Work, "Green's function only")
    if "Layer0" in Settings:
        Layer0 = Settings["Layer0"]
    elif Settings["BC"] == "sphere":
        Layer0 = MieSingle(nr, Settings["k0s"], nmax, norm)
    elif Settings["BC"] == "coreshell":
        Layer0 = MieCoreShell(nr, Settings["k0s"], nmax, norm)
    else:
        raise ValueError("SingleGR0 supports sphere and coreshell")
    DVSF = VectSphFunc(rhoD, nmax, DRad, DNAngN, _emphi(nmax, DPos[2]))
    Wa = NormWeight(nmax, Source.get("Norm"), _lnorm(Layer0, "alpha"), DVSF.get("Norm")).reshape(-1, 1)
    Wb = NormWeight(nmax, Source.get("Norm"), _lnorm(Layer0, "beta"), DVSF.get("Norm")).reshape(-1, 1)
    a = Source["p"] * Layer0["alpha"].T * Wa
    b = Source["q"] * Layer0["beta"].T * Wb
    Layer0M = np.sum(DVSF["M"] * b[:, :, None], axis=(0, 1)).reshape(3, 1)
    Layer0N = np.sum(DVSF["N"] * a[:, :, None], axis=(0, 1)).reshape(3, 1)
    EScat = Layer0M + Layer0N
    # Normalised to the homogeneous donor medium: Im G_hom = k/(6 pi), k = n0*k0.
    kD = np.real(nr[0] * Settings["k0"])
    ImG = np.asarray([[kD / (6 * np.pi) + np.imag((EScat.T @ DOri)[0, 0])]])
    Purcell = 6 * np.pi / kD * ImG
    return {"EScat": EScat, "ImG": ImG, "Purcell": Purcell}
