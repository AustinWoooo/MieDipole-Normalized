import numpy as np


def TenCont(A, B, dim):
    """MATLAB-column-major tensor contraction used by SourCoeff.m."""
    A = np.asarray(A)
    B = np.asarray(B)
    target = int(np.asarray(dim).reshape(-1)[0]) - 1
    B = B.reshape(-1)
    if target < 0 or target >= A.ndim or A.shape[target] != B.size:
        raise ValueError("illegal tensor contraction")
    shape = tuple(size for i, size in enumerate(A.shape) if i != target)
    dtype = np.result_type(A, B)
    if not (np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.complexfloating)):
        dtype = np.float64
    matrix = A.astype(dtype, copy=False).reshape((int(np.prod(shape)), B.size), order="F")
    return (matrix @ B.astype(dtype, copy=False)).reshape(shape, order="F")
