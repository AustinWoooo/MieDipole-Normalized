"""Columns m' = -1, 0, +1 of the Wigner small-d matrix d^n_{m,m'}(theta).

Upward recurrence in n (Mishchenko, Travis & Lacis 2002, Eqs. B.22-B.24), O(nmax^2) in
total, instead of diagonalising J_y as Wigner_d.m of the MATLAB code does (O(nmax^4)).
Same index convention as Wigner_d.m.
"""
import math

import numpy as np


def WignerColumns(nmax, theta):
    """Return D[k] for k in (-1, 0, 1): arrays (nmax+1, 2*nmax+1) with
    D[k][n, m + nmax] = d^n_{m,k}(theta) (zero where |m| > n)."""
    nmax = int(nmax)
    x = float(np.cos(theta))
    m = np.arange(-nmax, nmax + 1)
    # 1 -+ cos(theta) as 2 sin^2, 2 cos^2 to keep full precision near the poles.
    u = 2.0 * np.sin(0.5 * theta) ** 2   # 1 - cos(theta)
    v = 2.0 * np.cos(0.5 * theta) ** 2   # 1 + cos(theta)

    def coef(s, mm, k):
        ss = s * (s + 1.0)
        if x >= 0:
            return (ss - mm * k) - ss * u
        return (-ss - mm * k) + ss * v

    out = {}
    for k in (-1, 0, 1):
        D = np.zeros((nmax + 1, 2 * nmax + 1))
        s0 = np.maximum(np.abs(m), abs(k))
        a = np.abs(m - k)
        b = np.abs(m + k)
        # log of the starting value (B.24), with 0*log(0) = 0; kept as log to avoid underflow.
        with np.errstate(divide="ignore"):
            l1 = np.log(2.0 * np.sin(0.5 * theta) ** 2)
            l2 = np.log(2.0 * np.cos(0.5 * theta) ** 2)
        with np.errstate(invalid="ignore"):
            t1 = np.where(a == 0, 0.0, 0.5 * a * l1)
            t2 = np.where(b == 0, 0.0, 0.5 * b * l2)
        lg = np.array([0.5 * (math.lgamma(2 * s + 1) - math.lgamma(p + 1) - math.lgamma(q + 1))
                       for s, p, q in zip(s0, a, b)])
        logstart = -s0 * math.log(2.0) + lg + t1 + t2
        sign = np.where(k >= m, 1.0, np.where((m - k) % 2 == 0, 1.0, -1.0))
        cur = np.zeros(m.size)
        prev = np.zeros(m.size)
        L = np.zeros(m.size)
        for s in range(0, nmax + 1):
            start = s0 == s
            cur[start] = sign[start]
            prev[start] = 0.0
            L[start] = logstart[start]
            act = s0 <= s
            with np.errstate(under="ignore"):
                D[s, act] = cur[act] * np.exp(L[act])
            if s == nmax:
                break
            if s == 0:
                # d^1_00 = cos(theta)
                nxt = np.zeros(m.size)
                nxt[act] = x * cur[act]
            else:
                mm = m[act].astype(float)
                num = ((2 * s + 1) * coef(s, mm, k) * cur[act]
                       - (s + 1) * np.sqrt(np.maximum(s * s - mm * mm, 0.0))
                       * math.sqrt(max(s * s - k * k, 0)) * prev[act])
                den = (s * np.sqrt((s + 1) ** 2 - mm * mm)
                       * math.sqrt((s + 1) ** 2 - k * k))
                nxt = np.zeros(m.size)
                nxt[act] = num / den
            prev, cur = cur, nxt
            # move growth from the mantissa into the log scale
            big = (np.abs(cur) > 1e100) & (L < 0)
            if np.any(big):
                cur[big] *= 1e-100
                prev[big] *= 1e-100
                L[big] += 100 * math.log(10.0)
        out[k] = D
    return out
