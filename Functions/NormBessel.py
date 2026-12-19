"""Normalized spherical Bessel functions (Majic & Le Ru 2020, Sec. 2).

    jbar_n = (2n+1)!!/z^n j_n,   hbar_n = i z^(n+1)/(2n-1)!! h_n          [Eqs. 1, 3]
    psihat_n = (n+1) jbar_n - z^2/(2n+3) jbar_{n+1},  xihat_n = (n+1) hbar_n - (2n+1) hbar_{n+1}

jbar by downward recurrence (Eq. 5), hbar upward (Eq. 7). Paper misprints in Eqs. 8-9
and App. A are corrected here.
"""
import numpy as np


def _start_order(z, N):
    """Start order of the downward recurrence (30 orders of damping above max(N+1, 2|z|))."""
    return int(max(N + 1, np.ceil(2.0 * abs(z)))) + 30


def NormBessel(z, N, kind):
    """Return f[0..N+1] with f = jbar (kind 'j') or hbar (kind 'h') at argument z."""
    z = np.complex128(z)
    N = int(N)
    if N < 0:
        raise ValueError("N must be non-negative")
    if kind == "j":
        if z == 0:
            return np.ones(N + 2, dtype=np.complex128)
        M = _start_order(z, N)
        f = np.zeros(M + 2, dtype=np.complex128)
        f[M + 1] = 1.0  # arbitrary start; jbar_n -> 1 for n >> |z|
        f[M] = 1.0
        z2 = z * z
        for n in range(M, 0, -1):
            f[n - 1] = f[n] - z2 / ((2.0 * n + 1.0) * (2.0 * n + 3.0)) * f[n + 1]
        # Scale with jbar_0 or jbar_1, whichever is larger (jbar_0 = 0 at z = m*pi).
        j0 = np.sin(z) / z
        j1 = (np.sin(z) / z - np.cos(z)) / z
        if abs(z) < 1.0 or abs(j0) >= abs(j1):
            scale = j0 / f[0]
        else:
            scale = 3.0 * j1 / z / f[1]
        f = scale * f[:N + 2]
        f[0] = j0
        return f
    if kind == "h":
        if z == 0:
            raise ZeroDivisionError("spherical Hankel functions are singular at kr=0")
        f = np.zeros(N + 2, dtype=np.complex128)
        f[0] = np.exp(1j * z)
        if N + 2 > 1:
            f[1] = np.exp(1j * z) * (1.0 - 1j * z)
        z2 = z * z
        for n in range(1, N + 1):
            f[n + 1] = f[n] - z2 / (4.0 * n * n - 1.0) * f[n - 1]
        return f
    raise ValueError("kind must be 'j' or 'h'")


def NormRiccatiDerivative(z, fbar, kind):
    """psihat_n (kind 'j') or xihat_n (kind 'h') for n = 0..len(fbar)-2."""
    z = np.complex128(z)
    n = np.arange(fbar.size - 1)
    if kind == "j":
        return (n + 1.0) * fbar[:-1] - z * z / (2.0 * n + 3.0) * fbar[1:]
    if kind == "h":
        return (n + 1.0) * fbar[:-1] - (2.0 * n + 1.0) * fbar[1:]
    raise ValueError("kind must be 'j' or 'h'")


def NormBesselRatio(z, N):
    """r_n = jbar_{n+1}/jbar_n for n = 0..N, by r_{n-1} = 1/(1 - z^2 r_n/((2n+1)(2n+3))).

    Cannot overflow for large Im(z) (metals), like Dlog's log-derivative.
    """
    z = np.complex128(z)
    N = int(N)
    if z == 0:
        return np.ones(N + 1, dtype=np.complex128)
    M = _start_order(z, N)
    r = np.ones(M + 1, dtype=np.complex128)
    z2 = z * z
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for n in range(M, 0, -1):
            r[n - 1] = 1.0 / (1.0 - z2 * r[n] / ((2.0 * n + 1.0) * (2.0 * n + 3.0)))
    return r[:N + 1]
