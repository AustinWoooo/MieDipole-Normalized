import numpy as np


def ProjectField(field, orientation):
    values = np.asarray(field)
    if values.shape == (3, 1):
        values = values.reshape(3)
    if values.shape[-1] != 3:
        raise ValueError("field must use its final axis for three components")

    dipole = np.asarray(orientation)
    if dipole.shape == (3, 1) or dipole.shape == (1, 3):
        dipole = dipole.reshape(3)
    if dipole.shape == (3,):
        projected = values @ np.conjugate(dipole)
        return projected.reshape(-1, 1) if values.ndim == 2 else projected
    if dipole.shape == values.shape:
        return np.sum(values * np.conjugate(dipole), axis=-1, keepdims=True)
    raise ValueError("orientation must be one 3-vector or match the field shape")


def CouplingFactor(Etot, AOri):
    return np.abs(ProjectField(Etot, AOri))**2


def CouplingFactorDipole(Edip, AOri):
    return np.abs(ProjectField(Edip, AOri))**2


def LegacyEnhancementFactor(NEtot, AOri):
    NEtot = np.asarray(NEtot).copy()
    NEtot[np.isnan(NEtot)] = 0.0
    return np.abs(ProjectField(NEtot, AOri))**2


def ReferenceProjectionIsZero(field, orientation, multiplier=64.0):
    values = np.asarray(field)
    if values.ndim == 1:
        field_norm = np.linalg.norm(values)
    else:
        field_norm = np.linalg.norm(values, axis=-1, keepdims=True)
    dipole = np.asarray(orientation)
    if dipole.shape in ((3,), (3, 1), (1, 3)):
        dipole_norm = np.linalg.norm(dipole)
    elif dipole.shape == values.shape:
        dipole_norm = np.linalg.norm(dipole, axis=-1, keepdims=True)
    else:
        raise ValueError("orientation must be one 3-vector or match the field shape")
    scale = field_norm * dipole_norm
    return np.abs(ProjectField(values, dipole)) <= multiplier * np.finfo(float).eps * scale


def EnhancementFactor(CF, CF_vac, zero_reference=None):
    """Scientific enhancement ``CF / CF_vac``.
    """
    numerator, denominator = np.broadcast_arrays(
        np.asarray(CF, dtype=float), np.asarray(CF_vac, dtype=float)
    )
    invalid = ~np.isfinite(denominator) | (denominator <= 0.0)
    if zero_reference is not None:
        invalid |= np.broadcast_to(np.asarray(zero_reference, dtype=bool), invalid.shape)
    result = np.full(numerator.shape, np.nan, dtype=float)
    np.divide(numerator, denominator, out=result, where=~invalid)
    return result


def MappingIntensity(EtotSI, shape):
    values = np.linalg.norm(np.asarray(EtotSI), axis=1)**2
    return values.reshape(tuple(np.asarray(shape, dtype=int)), order="F")
