import numpy as np


def C2S(rcart):
    """Cartesian positions [x;y;z] to spherical [r;theta;phi]."""
    rcart = np.asarray(rcart)
    if rcart.ndim == 1:
        rcart = rcart.reshape(3, 1)
    if rcart.ndim != 2 or rcart.shape[0] != 3:
        raise ValueError("rcart must have shape (3,) or (3,N)")
    rcart = rcart.astype(np.result_type(rcart, np.float64), copy=False)
    x, y, z = rcart
    r = np.sqrt(x**2 + y**2 + z**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = np.clip(z / r, -1.0, 1.0)
        theta = np.arccos(cosine)
    theta = np.where(r == 0, 0.0, theta)
    phi = np.arctan2(y, x)
    return np.vstack((r, theta, phi))
