import numpy as np
from .SphBessel import SphBessel
from .NormTauPiP import NormTauPiP
from .SourCoeff import SourCoeff
from .VectSphFunc import VectSphFunc
from .MieSimCav import MieSimCav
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


def SingleGR1(Settings):
    """Self Green function, Im G and Purcell factor for a donor inside a simple cavity."""
    if Settings["BC"] != "simplecavity":
        raise NotImplementedError("validated SingleGR1 path is the simple-cavity self Green function")
    nmax = int(Settings["nmax"])
    norm = bool(Settings.get("Normalized", True))
    nr = np.asarray(Settings["nr"]).reshape(-1)
    DPos = np.asarray(Settings["DPos"]["Sph"]).reshape(3)
    DOri = np.asarray(Settings["DOri"]["Sph"]).reshape(3, 1)
    rhoD = nr[1] * Settings["k0"] * DPos[0]
    DRad = Settings["DRad"] if "DRad" in Settings else SphBessel(rhoD, nmax, 1, "bessel", norm)
    DNAng = Settings["DNAng"] if "DNAng" in Settings else NormTauPiP(nmax, DPos[1], "reversed")
    DNAngN = Settings["DNAngN"] if "DNAngN" in Settings else NormTauPiP(nmax, DPos[1], "normal")
    Work = dict(Settings)
    Work["DRad"], Work["DNAng"] = DRad, DNAng
    Source = Settings["Source"] if "Source" in Settings else SourCoeff(Work, "Green's function only")
    Layer1 = Settings["Layer1"] if "Layer1" in Settings else MieSimCav(nr, Settings["k0s"], nmax, norm)
    DVSF = VectSphFunc(rhoD, nmax, DRad, DNAngN, _emphi(nmax, DPos[2]))
    Wd = NormWeight(nmax, Source.get("Norm"), _lnorm(Layer1, "delta"), DVSF.get("Norm")).reshape(-1, 1)
    Wc = NormWeight(nmax, Source.get("Norm"), _lnorm(Layer1, "gamma"), DVSF.get("Norm")).reshape(-1, 1)
    d = Source["r"] * Layer1["delta"].T * Wd
    c = Source["s"] * Layer1["gamma"].T * Wc
    Layer1M = np.sum(DVSF["M"] * c[:, :, None], axis=(0, 1)).reshape(3, 1)
    Layer1N = np.sum(DVSF["N"] * d[:, :, None], axis=(0, 1)).reshape(3, 1)
    EScat = Layer1M + Layer1N
    # Normalised to the homogeneous medium inside the cavity (k = n1*k0).
    kD = np.real(nr[1] * Settings["k0"])
    ImG = np.asarray([[kD / (6 * np.pi) + np.imag((EScat.T @ DOri)[0, 0])]])
    Purcell = 6 * np.pi / kD * ImG
    return {"EScat": EScat, "ImG": ImG, "Purcell": Purcell}
