import json
from pathlib import Path
import numpy as np
from .ReadDielectricFunction import ReadDielectricFunction
from .Interpolation import Interpolation

_REPO_DIR = Path(__file__).resolve().parent.parent


def _find_path(value, json_path):
    if isinstance(value, str):
        value = value.replace("\\", "/")
    path = Path(value)
    if path.is_absolute():
        return path
    # Relative paths: next to the JSON file, then the repository folder (where Main.py is),
    # then the current directory.
    candidates = [json_path.parent / path, _REPO_DIR / path, Path.cwd() / path]
    for candidate in candidates:
        if candidate.exists() or candidate.with_suffix(".csv").exists():
            return candidate
    return candidates[0]


def _epsilon(value, json_path):
    if isinstance(value, str):
        return ReadDielectricFunction(_find_path(value, json_path))
    return np.array([0.0]), np.array([value], dtype=np.complex128)


def _plot_range(values):
    out = np.asarray([np.nan if x is None else x for x in values], dtype=float)
    if out.shape != (4,):
        raise ValueError("plot range must contain exactly four values")
    for i in range(4):
        if np.isnan(out[i]):
            out[i] = -np.inf if i in (0, 2) else np.inf
    return out.reshape(4, 1)


def ReadSettings(filename):
    """Read the JSON input and perform the mode branches from ReadSettings.m."""
    filename = Path(filename)
    with filename.open(encoding="utf-8") as handle:
        data = json.load(handle)
    Settings = data["Settings"]
    tmp_set = data["tmp_set"]
    fplot = data.get("fplot", {})
    for key in ("range", "subrange"):
        if key in fplot:
            fplot[key] = _plot_range(fplot[key])
    lambda0, epsi0 = _epsilon(tmp_set["epsi0"], filename)
    lambda1, epsi1 = _epsilon(tmp_set["epsi1"], filename)
    if Settings["BC"] == "coreshell":
        lambda2, epsi2 = _epsilon(tmp_set["epsi2"], filename)
    mode, BC = Settings["ModeName"], Settings["BC"]
    if mode == "wavelength":
        candidates = [lambda0, lambda1] + ([lambda2] if BC == "coreshell" else [])
        if ("lambda_s" in tmp_set and "lambda_e" in tmp_set and
                float(tmp_set["lambda_s"]) == float(tmp_set["lambda_e"])):
            wavelength = np.asarray([float(tmp_set["lambda_s"])])
        else:
            wavelength = max(candidates, key=lambda x: np.asarray(x).size).reshape(-1)
        epsilon_data = [(lambda0, epsi0), (lambda1, epsi1)]
        if BC == "coreshell":
            epsilon_data.append((lambda2, epsi2))
        nr = np.zeros((wavelength.size, len(epsilon_data)), dtype=np.complex128)
        for column, (source_lambda, source_epsilon) in enumerate(epsilon_data):
            nr[:, column] = np.sqrt(Interpolation(wavelength, source_lambda, source_epsilon))
    elif mode == "angle":
        count = int(abs(tmp_set["Theta_f"] - tmp_set["Theta_i"]) / tmp_set["ThetaResol"] + 1)
        Theta = np.pi * np.linspace(tmp_set["Theta_i"], tmp_set["Theta_f"], count) / 180
        Phi = tmp_set["Phi"] * np.pi / 180 * np.ones(count)
        R = tmp_set["Ar"] * np.ones(count)
        # Phi is in degrees (intentional deviation from ReadSettings.m).
        Settings.setdefault("APos", {})
        Settings["APos"]["Cart"] = np.vstack((
            tmp_set["Ar"] * np.sin(Theta) * np.cos(Phi),
            tmp_set["Ar"] * np.sin(Theta) * np.sin(Phi),
            tmp_set["Ar"] * np.cos(Theta)))
        Settings["APos"]["Sph"] = np.vstack((R, Theta, Phi))
        wavelength = float(tmp_set["lambda_i"])
        epsilon_data = [(lambda0, epsi0), (lambda1, epsi1)]
        if BC == "coreshell":
            epsilon_data.append((lambda2, epsi2))
        nr = np.asarray([np.sqrt(Interpolation(wavelength, a, b)) for a, b in epsilon_data], dtype=np.complex128)
    elif mode == "mapping":
        # meshgrid rows follow y and columns follow x, including rectangular grids.
        Settings["shape"] = np.asarray([tmp_set["y_points"], tmp_set["x_points"]], dtype=int)
        xgrid = np.linspace(tmp_set["x_start"], tmp_set["x_end"], tmp_set["x_points"])
        ygrid = np.linspace(tmp_set["y_start"], tmp_set["y_end"], tmp_set["y_points"])
        plane = tmp_set["plane"]
        Settings["plane"] = plane
        if plane == "xz":
            Ax, Az = np.meshgrid(xgrid, ygrid)
            Ay = tmp_set["third_coord"] * np.ones_like(Ax)
            Settings["plotx"], Settings["ploty"] = Ax, Az
        elif plane == "xy":
            Ax, Ay = np.meshgrid(xgrid, ygrid)
            Az = tmp_set["third_coord"] * np.ones_like(Ax)
            Settings["plotx"], Settings["ploty"] = Ax, Ay
        elif plane == "yz":
            Ay, Az = np.meshgrid(xgrid, ygrid)
            Ax = tmp_set["third_coord"] * np.ones_like(Ay)
            Settings["plotx"], Settings["ploty"] = Ay, Az
        else:
            raise ValueError("mapping plane must be xy, xz, or yz")
        Settings.setdefault("APos", {})
        # Column-major point order, as in MATLAB, so values reshape onto the map.
        Settings["APos"]["Cart"] = np.vstack((
            Ax.reshape(-1, order="F"),
            Ay.reshape(-1, order="F"),
            Az.reshape(-1, order="F"),
        ))
        wavelength = float(tmp_set["lambda_i"])
        epsilon_data = [(lambda0, epsi0), (lambda1, epsi1)]
        if BC == "coreshell":
            epsilon_data.append((lambda2, epsi2))
        nr = np.asarray([np.sqrt(Interpolation(wavelength, a, b)) for a, b in epsilon_data], dtype=np.complex128)
    else:
        raise ValueError(f"unsupported ModeName {mode!r}")
    Settings["lambda"] = np.asarray(wavelength).reshape(-1, 1) if mode == "wavelength" else wavelength
    Settings["k0"] = 2 * np.pi / Settings["lambda"]
    Settings["nr"] = nr
    Settings["rbc"] = np.asarray(Settings["rbc"], dtype=float).reshape(-1, 1)
    Settings["k0s"] = np.asarray(Settings["k0"]) * Settings["rbc"].T
    return {"Settings": Settings, "fplot": fplot, "error_msg": False}
