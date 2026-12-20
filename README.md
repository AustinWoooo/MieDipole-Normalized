# MieDipole-Normalized

Python version of [**MieDipole**](https://github.com/CoFFeeSooDa/MieDipole), the MATLAB
code for generalized Mie theory with an electric dipole source. It calculates the field of
an electric dipole (the donor) near a sphere, a core-shell sphere or a spherical cavity,
and from that field the coupling factor (CF), enhancement factor (EF), Purcell factor,
Im G and J.

## Relation to the MATLAB code

This is a translation of the MATLAB code at
**<https://github.com/CoFFeeSooDa/MieDipole>** (`Main.m` and `Functions/`, by Ming-Wei Lee).

* The input files use the same JSON format; the demo inputs in `InputFiles/` are those of
  the MATLAB code.
* The layout is the same: `Main.py` ↔ `Main.m`, `Functions/` ↔ `Functions/`, and file and
  function names match one-to-one (`Functions/TwoGR0.py` ↔ `Functions/TwoGR0.m`), so the two
  can be read side by side.
* One change: the Mie series is evaluated with the **normalized** Bessel functions, Mie
  coefficients and vector spherical wave functions of
  M. Majic and E. C. Le Ru, *Appl. Opt.* **59**, 1293 (2020)
  ([doi:10.1364/AO.379694](https://doi.org/10.1364/AO.379694)).
  The original formulation multiplies numbers as large as 10³⁰⁰ by numbers as small as
  10⁻³⁰⁰, so at high multipole order n the Mie coefficients underflow to 0 (around
  `nmax` = 85–120 in practice) and a dipole close to the surface (gap ≈ 1–2 nm) cannot be
  converged. Here each quantity is stored as a number of size about 1 times a prefactor
  kept as a formula; the prefactors are combined only inside the sum, where they cancel.
  `nmax` can then be raised to the thousands (tested to 2000).
* At the same `nmax`, results agree with the MATLAB code to about 10⁻¹⁴ wherever the
  MATLAB code has no underflow.

| | MATLAB MieDipole | this code |
|---|---|---|
| largest useful `nmax` | about 85–120 | thousands |
| dipole 1–2 nm from the surface | does not converge | converges |
| input files | JSON | the same JSON |

Setting `"Normalized": false` in `Settings` switches back to the original formulation (for
comparisons).

## Installation

Python 3.10 or newer with NumPy, SciPy and Matplotlib:

```bash
git clone https://github.com/AustinWoooo/MieDipole-Normalized.git
cd MieDipole-Normalized
pip install -r requirements.txt
```

Tested with Python 3.10 (NumPy 1.21, SciPy 1.8, Matplotlib 3.5) and Python 3.12 (NumPy 2.5,
SciPy 1.18, Matplotlib 3.11).

## Usage

As with `Main.m`, choose the input file at the top of `Main.py`:

```python
# File to be Calculated
FilePath = "./InputFiles/"                      # Folder Path of Input Files
FileName = "Demo_WavelengthMode_CF_sphere"      # File Name (without .json)

# Output
OutputPath = "./Results/"   # None = do not save
ShowFigure = True           # open the figure in a window (the PNG is saved either way)
LogScale = None             # None = automatic (log for mapping mode), True or False
```

then run

```bash
python Main.py
```

```text
Input: .../MieDipole-Normalized/InputFiles/Demo_WavelengthMode_CF_sphere.json
Mode: wavelength, Quantity: CF, BC: sphere, nmax: 79, points: 401
Elapsed: 4.0 s
Saved: .../Results/Demo_WavelengthMode_CF_sphere.npz
Saved: .../Results/Demo_WavelengthMode_CF_sphere_metadata.json
EF: shape=(401, 1), min=0.00359466828, max=10847.9771, nonfinite=0
Saved: .../Results/Demo_WavelengthMode_CF_sphere_EF.png
```

Relative paths are taken relative to the folder of `Main.py`, so it can be run from any
directory. Results go to `Results/FileName.npz` (all output arrays, see [Outputs](#outputs)),
`FileName_metadata.json` (mode, quantity, boundary condition, `nmax`, warnings) and a PNG
of the main quantity (EF, Purcell, Im G or the field-intensity map).

### From Python or a notebook

Run from the repository folder (the relative paths below are taken from the current
directory; elsewhere, give full paths):

```python
import sys; sys.path.insert(0, "/path/to/MieDipole-Normalized")
from Functions import run, run_settings, save_result, PlotResults, ReadSettings

result = run("InputFiles/Demo_WavelengthMode_CF_sphere.json")
result["outputs"]["EF"]          # also result["Settings"], result["warnings"]

save_result(result, "Results", "my_run")
PlotResults("Results/my_run.npz", quantity="CF", log=True)
```

To change settings in Python without editing the JSON file, read it with `ReadSettings`
(which also loads the ε(λ) data and sets up the wavelengths), change `Settings`, and pass it
to `run_settings`:

```python
Settings = ReadSettings("InputFiles/Demo_WavelengthMode_CF_sphere.json")["Settings"]
Settings["nmax"] = 150
result = run_settings(Settings)
```

## Input files

`InputFiles/` contains:

| file | what it computes |
|---|---|
| `Demo_WavelengthMode_CF_{sphere,coreshell,simplecavity}.json` | CF / EF spectrum between two dipoles |
| `Demo_WavelengthMode_Purcell_{sphere,coreshell}.json` | Purcell factor spectrum |
| `Demo_AngleMode_CF_{sphere,coreshell}.json` | CF with the acceptor moved along an arc |
| `Demo_MappingMode_CF_{sphere,coreshell}.json` | 2-D map of the field intensity |
| `JPCL_11_6796(2020)/` | inputs for Figs. 3 and 5 of Lee & Hsu, *J. Phys. Chem. Lett.* **11**, 6796 (2020) |
| `PCRET2017_SystemX.json`, `Research_FineScan_CF_sphere_326_330.json` | research inputs |
| `DielectricFunctions/` | ε(λ) tables: Ag, Au (Johnson & Christy, Olmon, JPCL) |

The JSON format is described in detail in the
[MATLAB README](https://github.com/CoFFeeSooDa/MieDipole#how-to-set-an-input-file). In short,
a file has three objects:

```json
{
  "Settings": {
    "ModeName": "wavelength",          // "wavelength", "angle" or "mapping"
    "Quantity": "CF",                  // "CF", "Purcell", "ImG" or "J"
    "DPos": {"Cart": [0, 0, 80e-9]},   // donor position (m)
    "APos": {"Cart": [0, 0, -80e-9]},  // acceptor position (m); same as DPos for Purcell
    "DOri": {"Cart": [0, 0, 1]},       // donor orientation (unit vector)
    "AOri": {"Cart": [0, 0, 1]},       // acceptor orientation
    "nmax": 70,                        // highest multipole order
    "BC": "sphere",                    // "sphere", "coreshell" or "simplecavity"
    "rbc": 60e-9,                      // boundary radii (m), outer first: [shell, core]
    "Dpstrength": 1
  },
  "tmp_set": {
    "lambda_s": 300e-9, "lambda_e": 700e-9,       // wavelength mode
    "epsi0": 1,                                   // outside
    "epsi1": "./InputFiles/DielectricFunctions/Ag_JPCL.csv",  // sphere / shell / cavity
    "epsi2": 4                                    // core (coreshell only)
    // angle mode:   ThetaResol, Theta_i, Theta_f (degrees), Ar (m), Phi (degrees)
    // mapping mode: x_points, x_start, x_end, y_points, y_start, y_end, plane, third_coord
  },
  "fplot": { ... }                                // MATLAB plot settings (not used here)
}
```

(JSON does not allow comments; they are only for explanation here.)

Things worth knowing:

* `epsi0`, `epsi1`, `epsi2` are numbers or paths to ε(λ) CSV files (columns λ [nm], Re ε,
  Im ε). Paths are looked up next to the JSON file, then in the repository folder.
* Wavelength mode uses the wavelength grid of the material CSV, not `lambda_s`/`lambda_e`,
  unless those two are equal (a single wavelength).
* Mapping mode is slow: `x_points` × `y_points` separate calculations (101 × 101 in the
  demos). Try 30 × 30 first. Use **even** point counts so that no grid point lands on the
  dipole itself, where the field is singular.
* Mapping intensities `EFI = |EtotSI|²` are in SI units for a dipole of `Dpstrength` C·m.
  With `Dpstrength = 1` they come out around 10⁶⁰; only relative values matter.

## Choosing `nmax`

The terms of the series shrink roughly like qⁿ with q = a²/(r_D r_A), where r_D and r_A
are the distances of donor and acceptor from the sphere centre; the closer q is to 1, the
more orders are needed. For a dipole at gap d from a sphere of radius a, about
**5.6·a/d** orders give a relative error of 10⁻³ (more when ε of the sphere is near −1).
Examples (donor at a + d, acceptor 5 nm further out):

| a, d | q | error at nmax = 70 | error at nmax = 200 |
|---|---|---|---|
| 50 nm, 20 nm | 0.48 | 3×10⁻¹⁶ | 3×10⁻¹⁶ |
| 50 nm, 2 nm | 0.84 | 8×10⁻⁴ | 1×10⁻¹² |
| 100 nm, 2 nm | 0.92 | 8×10⁻² | 6×10⁻⁶ |

A simple check: run with `nmax` and with about 1.5·`nmax` and compare. The cost grows like
nmax² per point (about 0.8 s per Green-function call at nmax = 1000), and so does memory
(about 1 GB per call at nmax = 1000, 2.3 GB at 1500).

## What is supported

Regions: 0 = host outside, 1 = sphere / shell / cavity, 2 = core (core-shell only).

| geometry | donor outside, acceptor outside | donor outside, acceptor inside | donor inside |
|---|---|---|---|
| `sphere` | ✅ CF, EF, Purcell | ✅ | use `simplecavity` |
| `simplecavity` (donor in the cavity) | — | — | ✅ acceptor inside or outside; Purcell |
| `coreshell` | ✅ CF, EF, Purcell | ❌ returns **zeros** with a warning | ❌ rejected with an error |

For core-shell particles, spectra and Purcell factors with both dipoles outside are
correct, but a field map shows 0 inside the particle (the interior coefficients are not
implemented).

## Outputs

Wavelength and angle modes (two points):

* `Etot`: total field at the acceptor (spherical components); `Edip`: direct term.
* `CF = |μ_A†·Etot|²`, `CFdip = |μ_A†·Edip|²`.
* `CF_vac`: CF in vacuum (independent free-space Green function); `EF = CF / CF_vac`.
* `EF_legacy`: the MATLAB code's componentwise ratio, for comparison.
* `NormEtot = Etot / Edip` componentwise.

Self terms (donor = acceptor): `EScat`, `ImG`, `Purcell`. Quantities `ImG` and `J` give
`ImG` (projected on the acceptor orientation) and `J`. Mapping mode: `EtotSI`,
`EFI = |EtotSI|²`, `EFIdip`, the 2-D maps `EFImap`, `EFIdipmap`, and the coordinates
`plotx`, `ploty`. Units are SI (lengths in metres; CF in m⁻⁶ for unit dipoles).

## Code layout

| file | role |
|---|---|
| `Main.py` | settings and the driver (↔ `Main.m`) |
| `Functions/Calculation.py` | `run`, `run_settings`, `save_result`: the loop over wavelengths / angles / map points of `Main.m` |
| `Functions/PlotResults.py` | plot a saved `.npz` |
| `Functions/ReadSettings.py`, `ReadDielectricFunction.py`, `Interpolation.py` | read the JSON and ε(λ) files; PCHIP interpolation |
| `Functions/SingleGR0.py`, `SingleGR1.py` | self Green function → Purcell factor, Im G |
| `Functions/TwoGR0.py`, `TwoGR1.py` | two-point Green function → Etot (acceptor outside / inside) |
| `Functions/MieSingle.py`, `MieCoreShell.py`, `MieSimCav.py` | Mie coefficients (sphere, core-shell, cavity) |
| `Functions/NormBessel.py`, `NormFactor.py`, `WignerColumns.py` | normalized formulation (new in this version) |
| `Functions/SphBessel.py`, `VectSphFunc.py`, `SourCoeff.py`, `NormTauPiP.py`, `Dlog.py` | radial / angular functions, vector spherical functions, source coefficients |
| `Functions/sbesselc.py`, `rcbesselc.py`, `MSTA1.py`, `MSTA2.py`, `envj.py` | Bessel functions of the original formulation |
| `Functions/Observables.py`, `VacuumGreen.py`, `EdipField.py` | CF, EF, free-space reference, direct dipole field |
| `Functions/C2S.py`, `S2S.py`, `VecTrans.py`, `TenCont.py` | coordinate transforms and helpers |

Comments cite the equation numbers of the MATLAB code's tutorial
([`Tutorial/`](https://github.com/CoFFeeSooDa/MieDipole/tree/main/Tutorial)) and of
Majic & Le Ru (2020).

## Known limitations

* Core-shell: no field inside the particle and no donor inside it. `SingleGR1` supports
  only `simplecavity`.
* Mapping mode loops over points one by one, as in MATLAB, so large maps are slow.
* The normalized Bessel recurrences are designed for |n·k0·r| up to about 700, i.e.
  spheres up to ~70 µm in the visible.
* Intentional differences from the MATLAB code: `Phi` is in degrees in angle mode, and the
  self-Green-function azimuth phase is correct for any φ.

## Citation

If you use this code, please cite the original MieDipole paper:

> Ming-Wei Lee and Liang-Yan Hsu, "Controllable Frequency Dependence of Resonance Energy
> Transfer Coupled with Localized Surface Plasmon Polaritons",
> *J. Phys. Chem. Lett.* **11**, 6796–6804 (2020).
> [doi:10.1021/acs.jpclett.0c01989](https://doi.org/10.1021/acs.jpclett.0c01989)

and, for the normalized formulation:

> Matt Majic and Eric C. Le Ru, "Numerically stable formulation of Mie theory for an
> emitter close to a sphere", *Appl. Opt.* **59**, 1293 (2020).
> [doi:10.1364/AO.379694](https://doi.org/10.1364/AO.379694)

The normalized spherical Bessel functions used there go back to:

> D. M. O'Brien, "Spherical Bessel functions of large order",
> *J. Comput. Phys.* **36**, 128–132 (1980).
> [doi:10.1016/0021-9991(80)90177-1](https://doi.org/10.1016/0021-9991(80)90177-1)
