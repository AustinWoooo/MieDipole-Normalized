import numpy as np
from scipy.interpolate import PchipInterpolator


def Interpolation(wavelength, wavelengthi, epsii):
    wavelength = np.asarray(wavelength)
    wavelengthi = np.asarray(wavelengthi).reshape(-1)
    epsii = np.asarray(epsii, dtype=np.complex128).reshape(-1)
    if wavelengthi.size == 1:
        return np.ones_like(wavelength, dtype=np.complex128) * epsii[0]
    real = PchipInterpolator(wavelengthi, epsii.real, extrapolate=True)(wavelength)
    imag = PchipInterpolator(wavelengthi, epsii.imag, extrapolate=True)(wavelength)
    return np.asarray(real + 1j * imag, dtype=np.complex128)
