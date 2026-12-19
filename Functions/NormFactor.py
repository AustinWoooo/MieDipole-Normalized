"""Prefactors ("monomials") of the normalized formulation.

A monomial is F_n = [(2n+1)!!]^f (2n+1)^g i^h prod_k z_k^(a_k n + b_k), stored as
{"f": f, "g": g, "h": h, "t": [(z_k, a_k, b_k), ...]}. The basic ones are

    Pj_n(z) = z^n/(2n+1)!!,  Ph_n(z) = (2n-1)!!/(i z^(n+1)),  Rj = Pj/z,  Rh = Ph/z

In a Green-function term (donor radial x Mie coefficient x acceptor radial) the
double factorials cancel, leaving a plain power of q evaluated by NormEval.
See Majic & Le Ru, Appl. Opt. 59, 1293 (2020).
"""
import math

import numpy as np


def NormFactor(kind, z, power=1):
    """One of the basic monomials Pj, Ph, Rj, Rh at argument z (raised to +-1)."""
    z = complex(z)
    table = {
        "Pj": (-1, 0, 0, 1, 0),
        "Ph": (1, -1, -1, -1, -1),
        "Rj": (-1, 0, 0, 1, -1),
        "Rh": (1, -1, -1, -1, -2),
    }
    if kind not in table:
        raise ValueError("kind must be Pj, Ph, Rj or Rh")
    if power not in (1, -1):
        raise ValueError("power must be +1 or -1")
    f, g, h, a, b = (power * v for v in table[kind])
    return {"f": f, "g": g, "h": h, "t": [(z, a, b)]}


def NormProduct(*monomials):
    """Product of monomials (exponents add, argument lists concatenate)."""
    out = {"f": 0, "g": 0, "h": 0, "t": []}
    for mono in monomials:
        out["f"] += mono["f"]
        out["g"] += mono["g"]
        out["h"] += mono["h"]
        out["t"] = out["t"] + list(mono["t"])
    return out


def NormInverse(mono):
    return {"f": -mono["f"], "g": -mono["g"], "h": -mono["h"],
            "t": [(z, -a, -b) for z, a, b in mono["t"]]}


def NormEval(mono, nmax, allow_factorials=False):
    """Evaluate a monomial for n = 1..nmax as C * B^(n-1) (equal arguments merged first).

    Requires f = 0; allow_factorials=True is for diagnostics only and overflows at high n.
    """
    if mono["f"] != 0 and allow_factorials:
        n = np.arange(1, nmax + 1)
        logdf = np.array([math.lgamma(2 * k + 2) - k * math.log(2.0) - math.lgamma(k + 1)
                          for k in n])
        rest = dict(mono, f=0)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return NormEval(rest, nmax) * np.exp(mono["f"] * logdf)
    if mono["f"] != 0:
        raise ValueError("double factorials do not cancel (f = %d); "
                         "this product is not a valid Green-function weight" % mono["f"])
    n = np.arange(1, nmax + 1)
    merged = {}
    for z, a, b in mono["t"]:
        A, B = merged.get(z, (0, 0))
        merged[z] = (A + a, B + b)
    value = (2.0 * n + 1.0) ** mono["g"] * (1j ** (mono["h"] % 4))
    value = np.asarray(value, dtype=np.complex128)
    const, base = 1.0 + 0j, 1.0 + 0j
    for z, (A, B) in merged.items():
        if A == 0 and B == 0:
            continue
        if z == 0:
            expo = A * n + B
            if np.any(expo < 0):
                raise ZeroDivisionError("normalized prefactor is singular at z = 0")
            value = value * (expo == 0)
            continue
        const *= z ** (A + B)
        base *= z ** A
    with np.errstate(under="ignore"):
        powers = np.cumprod(np.concatenate(([1.0 + 0j], np.full(nmax - 1, base))))
    return value * const * powers


def NormWeight(nmax, *monos):
    """Weight W_n (n = 1..nmax) of a Green-function term from its "Norm" monomials.

    All None (standard formulation) gives W_n = 1; mixing None and monomials is an error.
    """
    present = [m is not None for m in monos]
    if not any(present):
        return np.ones(nmax, dtype=np.complex128)
    if not all(present):
        raise ValueError("cannot mix normalized and standard radial functions or "
                         "Mie coefficients in one Green-function term")
    return NormEval(NormProduct(*monos), nmax)
