"""MieDipole (normalized Python version).  Edit the settings below, then run:

    python Main.py

Like Main.m of the MATLAB code: choose an input file from InputFiles/, the program
calculates, saves the results and plots them.  Relative paths are taken relative to the
folder of this file, so it can be run from any directory.
"""

# File to be Calculated
FilePath = "./InputFiles/"                      # Folder Path of Input Files
FileName = "Demo_WavelengthMode_CF_sphere"      # File Name (without .json)

# Output
OutputPath = "./Results/"   # results go to OutputPath/FileName.npz (+ _metadata.json, .png); None = do not save
ShowFigure = True           # open the figure in a window (the PNG is saved either way)
LogScale = None             # None = automatic (log for mapping mode), True or False

# ---------------------------------------------------------------------------------------

from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))   # find Functions/ next to this file

from Functions import run, save_result, PlotResults  # noqa: E402


def _resolve(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else HERE / path


def main(file_path=FilePath, file_name=FileName, output_path=OutputPath,
         show_figure=ShowFigure, log_scale=LogScale):
    input_file = _resolve(file_path) / f"{file_name}.json"
    if not input_file.is_file():
        print(f"Error: input file not found: {input_file}", file=sys.stderr)
        return 2

    print(f"Input: {input_file}", flush=True)
    start = time.perf_counter()
    result = run(input_file)

    settings = result["Settings"]
    mode = settings["ModeName"]
    points = result["outputs"][{"wavelength": "lambda", "angle": "theta", "mapping": "EFI"}[mode]].size
    print(f"Mode: {mode}, Quantity: {settings['Quantity']}, BC: {settings['BC']}, "
          f"nmax: {int(settings['nmax'])}, points: {points}")
    print(f"Elapsed: {time.perf_counter() - start:.1f} s")
    for warning in result["warnings"]:
        print(f"Warning: {warning}")

    if output_path is None:
        return 0
    out_dir = _resolve(output_path)
    save_result(result, out_dir, file_name)
    print(f"Saved: {out_dir / (file_name + '.npz')}")
    print(f"Saved: {out_dir / (file_name + '_metadata.json')}")

    log = (mode == "mapping") if log_scale is None else log_scale
    PlotResults(out_dir / f"{file_name}.npz", log=log, show=show_figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
