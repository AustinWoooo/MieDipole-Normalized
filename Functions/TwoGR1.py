import numpy as np
from .C2S import C2S
from .VecTrans import VecTrans
from .EdipField import EdipField
from .SphBessel import SphBessel
from .NormTauPiP import NormTauPiP
from .SourCoeff import SourCoeff
from .VectSphFunc import VectSphFunc
from .MieSingle import MieSingle
from .MieSimCav import MieSimCav
from .NormFactor import NormWeight


def _emphi(nmax, phi):
    out = np.zeros((nmax, 2 * nmax + 1), dtype=np.complex128)
    for n in range(1, nmax + 1):
        m = np.arange(-n, n + 1)
        out[n - 1, :2 * n + 1] = np.sqrt(1 / (2 * np.pi)) * np.exp(1j * m * phi)
    return out


def _lnorm(Layer, key):
    norm = Layer.get("Norm")
    return None if norm is None else norm[key]


def TwoGR1(Settings):
    """Two-point Green function with the acceptor in interior region 1 (EFieldR1).

    Same scheme as TwoGR0, with W_n = R_n(k rD) C_n Rj_n(k1 rA).
    """
    nmax = int(Settings["nmax"])
    norm = bool(Settings.get("Normalized", True))
    nr = np.asarray(Settings["nr"]).reshape(-1)
    DPos = np.asarray(Settings["DPos"]["Sph"]).reshape(3)
    APos = np.asarray(Settings["APos"]["Sph"]).reshape(3)
    cavity = Settings["BC"] == "simplecavity"
    rhoD = nr[1 if cavity else 0] * Settings["k0"] * DPos[0]
    rhoA = nr[1] * Settings["k0"] * APos[0]
    DRad = Settings["DRad"] if "DRad" in Settings else SphBessel(rhoD, nmax, 1, "bessel" if cavity else "hankel1", norm)
    ARad = SphBessel(rhoA, nmax, 1, "bessel", norm)
    DNAng = Settings["DNAng"] if "DNAng" in Settings else NormTauPiP(nmax, DPos[1], "reversed")
    ANAng = Settings["ANAng"] if "ANAng" in Settings else NormTauPiP(nmax, APos[1], "normal")
    Work = dict(Settings)
    Work["DRad"], Work["DNAng"] = DRad, DNAng
    Source = Settings["Source"] if "Source" in Settings else SourCoeff(Work, "Green's function only")
    error1 = None
    AVSF = VectSphFunc(rhoA, nmax, ARad, ANAng, _emphi(nmax, APos[2]))
    if Settings["BC"] == "coreshell":
        c = np.zeros((nmax, 2 * nmax + 1), dtype=np.complex128)
        d = np.zeros_like(c)
        error1 = "EFieldR1 for coreshell structures is not supported yet."
    else:
        Layer1 = Settings.get("Layer1")
        if Layer1 is None:
            Layer1 = (MieSimCav(nr, Settings["k0s"], nmax, norm) if cavity
                      else MieSingle(nr, Settings["k0s"], nmax, norm))
        Wd = NormWeight(nmax, Source.get("Norm"), _lnorm(Layer1, "delta"), AVSF.get("Norm")).reshape(-1, 1)
        Wc = NormWeight(nmax, Source.get("Norm"), _lnorm(Layer1, "gamma"), AVSF.get("Norm")).reshape(-1, 1)
        if cavity:
            d = Source["r"] * Layer1["delta"].T * Wd
            c = Source["s"] * Layer1["gamma"].T * Wc
        else:
            d = Source["p"] * Layer1["delta"].T * Wd
            c = Source["q"] * Layer1["gamma"].T * Wc
    if cavity:
        Sph2 = C2S(np.asarray(Settings["APos"]["Cart"]) - np.asarray(Settings["DPos"]["Cart"]))
        EdipS2 = EdipField(nr[1], Settings["k0"], Sph2, Settings["DOri"]["Cart"])
        # Rotate through Cartesian; MATLAB's S2S is only valid for coplanar geometries.
        EdipCart = VecTrans(EdipS2, Sph2[1:3, 0], "S2C")
        EdipS1 = VecTrans(EdipCart, APos[1:3], "C2S")
    else:
        EdipS1 = np.zeros((3, 1), dtype=np.complex128)
    Layer1M = np.sum(AVSF["M"] * c[:, :, None], axis=(0, 1)).reshape(3, 1)
    Layer1N = np.sum(AVSF["N"] * d[:, :, None], axis=(0, 1)).reshape(3, 1)
    # Direct term only when the donor is also in region 1 (cavity).
    kD = nr[1] * Settings["k0"]
    G = Layer1M + Layer1N + EdipS1 / (4 * np.pi * kD**2)
    # E = k0^2/eps0 G.p (Eq. 8); MATLAB used (n1*k0)^2 here.
    scale = 4 * np.pi * Settings["k0"]**2
    Etot = scale * G
    Edip = scale * EdipS1 / (4 * np.pi * kD**2)
    EtotSI = Settings.get("Dpstrength", 1.0) * Settings["k0"]**2 / 8.854187817e-12 * G
    with np.errstate(divide="ignore", invalid="ignore"):
        NEtot = Etot / Edip
    NEtot[~np.isfinite(NEtot)] = 0.0
    return {"G": G, "Etot": Etot, "EtotSI": EtotSI,
            "Int": np.linalg.norm(Etot)**2, "Edip": Edip,
            "NEtot": NEtot, "error1": error1}
