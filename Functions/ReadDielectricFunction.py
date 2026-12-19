from pathlib import Path
import numpy as np


def ReadDielectricFunction(filename):
    if isinstance(filename, str):
        filename = filename.replace("\\", "/")
    filename = Path(filename)
    if not filename.exists() and filename.with_suffix(".csv").exists():
        filename = filename.with_suffix(".csv")
    data = np.loadtxt(filename, delimiter=",")
    data = np.atleast_2d(data)
    return data[:, 0] * 1e-9, data[:, 1] + 1j * data[:, 2]
