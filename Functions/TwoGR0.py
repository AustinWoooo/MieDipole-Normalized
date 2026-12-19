import numpy as np
from .C2S import C2S
from .VecTrans import VecTrans
from .EdipField import EdipField
from .SphBessel import SphBessel
from .NormTauPiP import NormTauPiP
from .SourCoeff import SourCoeff
from .VectSphFunc import VectSphFunc
from .MieSingle import MieSingle
from .MieCoreShell import MieCoreShell
from .MieSimCav import MieSimCav
from .NormFactor import NormWeight


def _emphi(nmax, phi):
    out = np.zeros((nmax, 2 * nmax + 1), dtype=np.complex128)
    for n in range(1, nmax + 1):
        m = np.arange(-n, n + 1)
        out[n - 1, :2 * n + 1] = np.sqrt(1 / (2 * np.pi)) * np.exp(1j * m * phi)
    return out


def _layer(Settings, nr, nmax, normalized=False):
    if Settings["BC"] == "sphere":
        return MieSingle(nr, Settings["k0s"], nmax, normalized)
    if Settings["BC"] == "coreshell":
        return MieCoreShell(nr, Settings["k0s"], nmax, normalized)
    return MieSimCav(nr, Settings["k0s"], nmax, normalized)


def _lnorm(Layer, key):
    norm = Layer.get("Norm")
    return None if norm is None else norm[key]


def TwoGR0(Settings):
    """Two-point Green function with the acceptor in exterior region 0 (EFieldR0, Eq. 81).

    Normalized (default): G = sum_n W_n sum_m [betabar qbar Mbar + alphabar pbar Nbar] + direct
    term, with W_n = R_n(k rD) C_n R_n(k rA) (NormWeight). Settings["Normalized"] = False runs
    the standard formulation.

    Returns "G" = G . DOri as a (3, 1) vector in the acceptor's (r, theta, phi) basis, and
    "Gtensor", the full (3, 3) dyadic Green tensor in Cartesian components at both ends, so
    E_cart = 4 pi k0^2 Gtensor @ p_cart. Its columns reuse the donor's vector spherical
    harmonics from SourCoeff (a cached Settings["Source"] without them is recomputed once).
    """
    nmax = int(Settings["nmax"])
    norm = bool(Settings.get("Normalized", True))
    nr = np.asarray(Settings["nr"]).reshape(-1)
    DPos = np.asarray(Settings["DPos"]["Sph"]).reshape(3)
    APos = np.asarray(Settings["APos"]["Sph"]).reshape(3)
    source_index = 1 if Settings["BC"] == "simplecavity" else 0
    rhoD = nr[source_index] * Settings["k0"] * DPos[0]
    rhoA = nr[0] * Settings["k0"] * APos[0]
    donor_kind = "bessel" if Settings["BC"] == "simplecavity" else "hankel1"
    DRad = Settings["DRad"] if "DRad" in Settings else SphBessel(rhoD, nmax, 1, donor_kind, norm)
    ARad = SphBessel(rhoA, nmax, 1, "hankel1", norm)
    DNAng = Settings["DNAng"] if "DNAng" in Settings else NormTauPiP(nmax, DPos[1], "reversed")
    ANAng = Settings["ANAng"] if "ANAng" in Settings else NormTauPiP(nmax, APos[1], "normal")
    Work = dict(Settings)
    Work["DRad"], Work["DNAng"] = DRad, DNAng
    Source = Settings["Source"] if "Source" in Settings else SourCoeff(Work, "Green's function only")
    Layer0 = Settings["Layer0"] if "Layer0" in Settings else _layer(Settings, nr, nmax, norm)
    AVSF = VectSphFunc(rhoA, nmax, ARad, ANAng, _emphi(nmax, APos[2]))
    Wa = NormWeight(nmax, Source.get("Norm"), _lnorm(Layer0, "alpha"), AVSF.get("Norm")).reshape(-1, 1)
    Wb = NormWeight(nmax, Source.get("Norm"), _lnorm(Layer0, "beta"), AVSF.get("Norm")).reshape(-1, 1)
    kD = nr[0] * Settings["k0"]
    EdipS1 = _direct(Settings, nr, APos, Settings["DOri"]["Cart"])
    G = _green(Settings, Source, Layer0, Wa, Wb, AVSF, EdipS1, kD)
    # Full dyadic tensor, Cartesian at both ends: column j is G for a unit donor along x, y, z,
    # with rows rotated from the acceptor's (r, theta, phi) basis. Gtensor @ DOri["Cart"]
    # equals G rotated to Cartesian. The weights W_n do not depend on the orientation.
    Base = Source if "VSF" in Source else SourCoeff(Work, "Green's function only")
    Gtensor = _tensor(Settings, Base, Layer0, Wa, Wb, AVSF, nr, DPos, APos, kD)
    # E = k0^2/eps0 G.p (Eq. 8): vacuum k0, not n*k0. Gaussian units, p = 1.
    scale = 4 * np.pi * Settings["k0"]**2
    Etot = scale * G
    Edip = scale * EdipS1 / (4 * np.pi * kD**2)
    EtotSI = Settings.get("Dpstrength", 1.0) * Settings["k0"]**2 / 8.854187817e-12 * G
    with np.errstate(divide="ignore", invalid="ignore"):
        NEtot = Etot / Edip
    NEtot[~np.isfinite(NEtot)] = 0.0
    return {"G": G, "Gtensor": Gtensor, "Etot": Etot, "EtotSI": EtotSI,
            "Int": np.linalg.norm(Etot)**2, "Edip": Edip, "NEtot": NEtot}


def _direct(Settings, nr, APos, DOriCart):
    """Direct dipole field EdipField in the acceptor's (r, theta, phi) basis (zero for a cavity)."""
    if Settings["BC"] == "simplecavity":
        return np.zeros((3, 1), dtype=np.complex128)
    Sph2 = C2S(np.asarray(Settings["APos"]["Cart"]) - np.asarray(Settings["DPos"]["Cart"]))
    EdipS2 = EdipField(nr[0], Settings["k0"], Sph2, DOriCart)
    # Rotate through Cartesian; MATLAB's S2S is only valid for coplanar geometries.
    EdipCart = VecTrans(EdipS2, Sph2[1:3, 0], "S2C")
    return VecTrans(EdipCart, APos[1:3], "C2S")


def _tensor(Settings, Base, Layer0, Wa, Wb, AVSF, nr, DPos, APos, kD):
    """Full (3, 3) Green tensor, Cartesian at both ends.

    G . DOri is linear in DOri: SourCoeff's p = prefactor N_D . DOri (q with M_D), so the
    scattered part is T_ic = sum_nm [N_A,i alpha W_a prefactor N_D,c + M_A,i beta W_b
    prefactor M_D,c] in the (acceptor r theta phi) x (donor r theta phi) bases, rotated to
    Cartesian at both ends. The direct term is EdipField for a unit donor along x, y, z.
    """
    I3 = np.eye(3)
    S2C_A = VecTrans(I3, APos[1:3], "S2C")   # acceptor (r, theta, phi) -> Cartesian
    C2S_D = VecTrans(I3, DPos[1:3], "C2S")   # Cartesian -> donor (r, theta, phi)
    ca = Base["prefactor"] * Layer0["alpha"].T * Wa
    cb = Base["prefactor"] * Layer0["beta"].T * Wb
    T = (np.tensordot(AVSF["N"] * ca[:, :, None], Base["VSF"]["N"], axes=([0, 1], [0, 1]))
         + np.tensordot(AVSF["M"] * cb[:, :, None], Base["VSF"]["M"], axes=([0, 1], [0, 1])))
    G = S2C_A @ T @ C2S_D
    if Settings["BC"] != "simplecavity":
        Sph2 = C2S(np.asarray(Settings["APos"]["Cart"]) - np.asarray(Settings["DPos"]["Cart"]))
        for j in range(3):
            Edip = EdipField(nr[0], Settings["k0"], Sph2, I3[:, j])
            G[:, j] += VecTrans(Edip, Sph2[1:3, 0], "S2C").reshape(3) / (4 * np.pi * kD**2)
    return G


def _green(Settings, Source, Layer0, Wa, Wb, AVSF, EdipS1, kD):
    """G . DOri in the acceptor's (r, theta, phi) basis: scattered series + direct term."""
    if Settings["BC"] == "simplecavity":
        a = Source["r"] * Layer0["alpha"].T * Wa
        b = Source["s"] * Layer0["beta"].T * Wb
    else:
        a = Source["p"] * Layer0["alpha"].T * Wa
        b = Source["q"] * Layer0["beta"].T * Wb
    Layer0M = np.sum(AVSF["M"] * b[:, :, None], axis=(0, 1)).reshape(3, 1)
    Layer0N = np.sum(AVSF["N"] * a[:, :, None], axis=(0, 1)).reshape(3, 1)
    # Direct term: homogeneous Green tensor of the donor's medium (zero for a cavity).
    return Layer0M + Layer0N + EdipS1 / (4 * np.pi * kD**2)
