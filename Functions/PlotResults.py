"""Plot a result saved by Main.py (no physics is recalculated)."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

LABELS = {
    "EF": "Enhancement factor (dimensionless)",
    "CF": r"Coupling factor (m$^{-6}$)",
    "CFdip": r"Regional direct coupling (m$^{-6}$)",
    "CF_vac": r"Vacuum coupling (m$^{-6}$)",
    "Purcell": "Purcell factor (dimensionless)",
    "ImG": r"Projected Im G (m$^{-1}$)",
    "J": "J (code normalization)",
    "EFImap": "Squared scaled field, ||EtotSI||²",
    "EFIdipmap": r"Squared direct field kernel (m$^{-6}$)",
}


def PlotResults(npz_file, quantity=None, output_png=None, log=False, plane=None, show=False):
    """Plot one saved quantity of PREFIX.npz and save it as a PNG (returns the PNG path).

    quantity  None = EF, Purcell, ImG or EFImap, whichever is saved
    log       logarithmic y axis / colour scale
    plane     maps only: "xy", "xz" or "yz"; None = read from PREFIX_metadata.json
    show      also open the figure in a window
    """
    npz_file = Path(npz_file).expanduser()
    if not npz_file.is_file():
        raise FileNotFoundError(f"result file not found: {npz_file}")
    metadata = npz_file.with_name(npz_file.stem + "_metadata.json")
    if metadata.exists():
        info = json.loads(metadata.read_text())
        for warning in info.get("warnings", []):
            print("Calculation warning:", warning)
        plane = plane or info.get("plane")

    with np.load(npz_file, allow_pickle=False) as data:
        is_map = "plotx" in data
        default = "EFImap" if is_map else next(
            (key for key in ("EF", "Purcell", "ImG") if key in data), None)
        quantity = quantity or default
        if quantity not in LABELS or quantity not in data:
            raise ValueError(f"choose a saved scalar quantity from {list(data.files)}")
        values = np.real_if_close(data[quantity])
        if np.iscomplexobj(values):
            raise ValueError("selected observable has non-negligible imaginary components")
        finite = np.isfinite(values)
        if not finite.any() or not np.any(values[finite] != 0):
            raise ValueError("selected data are all nonfinite or all zero")
        if log and not np.any(values[finite] > 0):
            raise ValueError("log scale needs at least one positive finite value")
        if log and np.any(values[finite] <= 0) and not is_map:
            raise ValueError("log scale requires strictly positive finite values")
        if log and is_map and np.any(values[finite] <= 0):
            print(f"Log map masks {np.count_nonzero(values[finite] <= 0)} nonpositive cells")
        print(f"{quantity}: shape={values.shape}, min={values[finite].min():.9g}, "
              f"max={values[finite].max():.9g}, nonfinite={np.count_nonzero(~finite)}")

        fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
        if is_map:
            if plane not in ("xy", "xz", "yz"):
                raise ValueError("set plane to the input's tmp_set.plane ('xy', 'xz' or 'yz')")
            x, y = data["plotx"] * 1e9, data["ploty"] * 1e9
            if values.shape != x.shape or x.shape != y.shape:
                raise ValueError("map and coordinate shapes differ")
            colors = np.ma.masked_invalid(values)
            if log:
                colors = np.ma.masked_less_equal(colors, 0)
            artist = ax.pcolormesh(x, y, colors, shading="auto",
                                   norm=LogNorm() if log else None, cmap="viridis")
            fig.colorbar(artist, ax=ax, label=LABELS[quantity])
            ax.set(xlabel=f"{plane[0]} (nm)", ylabel=f"{plane[1]} (nm)")
            ax.set_aspect("equal")
        else:
            if "lambda" in data:
                x, xlabel = data["lambda"].ravel() * 1e9, "Wavelength (nm)"
            elif "theta" in data:
                x, xlabel = np.rad2deg(data["theta"].ravel()), "Acceptor polar angle (degrees)"
            else:
                raise ValueError("no saved wavelength or angle axis")
            y = values.ravel()
            if x.shape != y.shape:
                raise ValueError("axis and observable lengths differ")
            ax.plot(x, y, color="black", linewidth=1.5, marker="o" if x.size == 1 else None)
            ax.set(xlabel=xlabel, ylabel=LABELS[quantity])
            if log:
                ax.set_yscale("log")
            ax.grid(alpha=0.2)

        output = (Path(output_png).expanduser() if output_png is not None
                  else npz_file.with_name(f"{npz_file.stem}_{quantity}.png"))
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200)
        print(f"Saved: {output}")
        if show and plt.get_backend().lower() != "agg":
            plt.show()
        plt.close(fig)
        return output
