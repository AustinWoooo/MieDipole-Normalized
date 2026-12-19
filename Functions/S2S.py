import numpy as np


def S2S(S2, S1t, S1p):
    """Secondary-to-primary spherical components, following S2S.m."""
    S2 = np.asarray(S2)
    if S2.ndim == 1:
        S2 = S2.reshape(3, 1)
    dtype = np.result_type(S2, S1t, S1p, np.float64)
    T = np.array([
        [np.cos(S1t), -np.sin(S1t), 0.0],
        [np.sin(S1t), np.cos(S1t), 0.0],
        [0.0, 0.0, np.cos(S1p)],
    ], dtype=dtype)
    return T @ S2
