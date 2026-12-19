import numpy as np


def VecTrans(vini, solidangle, transform_type):
    """Transform vector components between Cartesian and spherical bases."""
    vini = np.asarray(vini)
    if vini.ndim == 1:
        vini = vini.reshape(3, 1)
    if vini.ndim != 2 or vini.shape[0] != 3:
        raise ValueError("vini must have shape (3,) or (3,N)")
    theta, phi = np.asarray(solidangle).reshape(-1)
    sint, cost = np.sin(theta), np.cos(theta)
    sinp, cosp = np.sin(phi), np.cos(phi)
    if theta == 0:
        sint, cost = 0.0, 1.0
    elif theta == np.pi:
        sint, cost = 0.0, -1.0
    elif theta == np.pi / 2 or theta == 3 * np.pi / 2:
        sint, cost = 1.0, 0.0
    if phi == 0:
        sinp, cosp = 0.0, 1.0
    elif phi == np.pi / 2:
        sinp, cosp = 1.0, 0.0
    dtype = np.result_type(vini, np.float64)
    T = np.array([
        [sint * cosp, cost * cosp, -sinp],
        [sint * sinp, cost * sinp, cosp],
        [cost, -sint, 0.0],
    ], dtype=dtype)
    if transform_type == "C2S":
        T = T.T
    elif transform_type != "S2C":
        raise ValueError("transform_type must be 'C2S' or 'S2C'")
    return T @ vini
