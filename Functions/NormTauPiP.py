import numpy as np
from .WignerColumns import WignerColumns


def NormTauPiP(nmax, theta, order):
    """Normalized angular functions NPi, NTau, NP (NormTauPiP.m, Eq. 119).

    The Wigner-d columns come from WignerColumns (O(nmax^2)) instead of Wigner_d.m.
    """
    if order not in ("normal", "reversed"):
        raise ValueError("order must be 'normal' or 'reversed'")
    NTau = np.zeros((nmax, 2 * nmax + 1))
    NPi = np.zeros_like(NTau)
    NP = np.zeros_like(NTau)
    cols = WignerColumns(nmax, theta)
    for n in range(1, nmax + 1):
        # rows m = -n..n, as Wigner_d.m(n, theta)[:, n + m']
        dnp1 = cols[1][n, nmax - n:nmax + n + 1]
        dn01 = cols[0][n, nmax - n:nmax + n + 1]
        dnn1 = cols[-1][n, nmax - n:nmax + n + 1]
        if order == "reversed":
            dnp1, dn01, dnn1 = dnp1[::-1], dn01[::-1], dnn1[::-1]
        stop = 2 * n + 1
        NormTauPi = np.sqrt((2 * n + 1) / 8)
        NormP = np.sqrt((2 * n + 1) / (2 * n * (n + 1)))
        NPi[n - 1, :stop] = -NormTauPi * (dnp1 + dnn1)
        NTau[n - 1, :stop] = -NormTauPi * (dnp1 - dnn1)
        NP[n - 1, :stop] = NormP * dn01
    for values in (NPi, NTau, NP):
        values[np.abs(values) < 1e-15] = 0.0
    return {"NPi": NPi, "NTau": NTau, "NP": NP}
