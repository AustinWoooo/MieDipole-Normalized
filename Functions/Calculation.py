"""The calculation of Main.m: loop over wavelengths, acceptor angles or map points.

run(json_file)              read the JSON input and calculate
run_settings(Settings)      calculate from a Settings dict built in Python
save_result(result, ...)    write PREFIX.npz and PREFIX_metadata.json
"""
import copy
import json
from pathlib import Path

import numpy as np
from .ReadSettings import ReadSettings
from .C2S import C2S
from .VecTrans import VecTrans
from .SingleGR0 import SingleGR0
from .SingleGR1 import SingleGR1
from .TwoGR0 import TwoGR0
from .TwoGR1 import TwoGR1
from .Observables import (
    CouplingFactor,
    CouplingFactorDipole,
    EnhancementFactor,
    LegacyEnhancementFactor,
    ReferenceProjectionIsZero,
)
from .NormTauPiP import NormTauPiP
from .VacuumGreen import VacuumElectricField


def _column(value, dtype=float):
    value = np.asarray(value, dtype=dtype)
    if value.ndim == 1:
        value = value.reshape(3, 1)
    if value.ndim != 2 or value.shape[0] != 3:
        raise ValueError("position and orientation arrays must have shape (3,) or (3,N)")
    return value


def _prepare(Settings):
    Settings = copy.deepcopy(Settings)
    for name in ("DPos", "APos", "DOri", "AOri"):
        if name in Settings:
            Settings[name] = dict(Settings[name])
            if "Cart" in Settings[name]:
                Settings[name]["Cart"] = _column(Settings[name]["Cart"], np.complex128 if "Ori" in name else float)
    Settings["rbc"] = np.asarray(Settings["rbc"], dtype=float).reshape(-1, 1)
    Settings["DPos"]["Sph"] = C2S(Settings["DPos"]["Cart"])
    Settings["DOri"]["Sph"] = VecTrans(Settings["DOri"]["Cart"], Settings["DPos"]["Sph"][1:3, 0], "C2S")
    return Settings


def _check_donor(Settings):
    radius = np.linalg.norm(Settings["DPos"]["Cart"])
    boundary = Settings["rbc"][0, 0]
    if Settings["BC"] == "simplecavity" and radius >= boundary:
        raise ValueError("the donor dipole must be inside the cavity")
    if Settings["BC"] in ("sphere", "coreshell") and radius <= boundary:
        raise ValueError("the donor dipole must be outside the sphere or shell")


def run(filename):
    loaded = ReadSettings(filename)
    return run_settings(loaded["Settings"], loaded["fplot"])


def run_settings(Settings, fplot=None):
    """Readable top-to-bottom translation of the calculation in Main.m."""
    Settings = _prepare(Settings)
    _check_donor(Settings)
    mode = Settings["ModeName"]
    warnings_out = []
    if mode == "wavelength":
        Settings["APos"]["Sph"] = C2S(Settings["APos"]["Cart"])
        Settings["AOri"]["Sph"] = VecTrans(Settings["AOri"]["Cart"], Settings["APos"]["Sph"][1:3, 0], "C2S")
        Settings["APos"]["Sph2"] = C2S(Settings["APos"]["Cart"] - Settings["DPos"]["Cart"])
        Settings["DNAng"] = NormTauPiP(int(Settings["nmax"]), Settings["DPos"]["Sph"][1, 0], "reversed")
        Settings["DNAngN"] = NormTauPiP(int(Settings["nmax"]), Settings["DPos"]["Sph"][1, 0], "normal")
        Settings["ANAng"] = NormTauPiP(int(Settings["nmax"]), Settings["APos"]["Sph"][1, 0], "normal")
        k0_all = np.asarray(Settings["k0"]).reshape(-1)
        nr_all = np.asarray(Settings["nr"], dtype=np.complex128)
        k0s_all = np.asarray(Settings["k0s"], dtype=np.complex128)
        nn = nr_all.shape[0]
        EScat = np.zeros((nn, 3), dtype=np.complex128)
        ImG = np.zeros((nn, 1), dtype=float)
        Purcell = np.zeros((nn, 1), dtype=float)
        Etot = np.zeros((nn, 3), dtype=np.complex128)
        Edip = np.zeros((nn, 3), dtype=np.complex128)
        Evac = np.zeros((nn, 3), dtype=np.complex128)
        NEtot = np.zeros((nn, 3), dtype=np.complex128)
        ImG_vec = np.zeros((nn, 3), dtype=float)
        same_point = np.array_equal(Settings["APos"]["Cart"], Settings["DPos"]["Cart"])
        quantity = Settings["Quantity"]
        if quantity == "Purcell" and not same_point:
            raise ValueError("Purcell calculations require coincident donor and acceptor positions")
        if quantity == "CF" and same_point:
            raise ValueError("CF calculations require distinct donor and acceptor positions")
        for ii in range(nn):
            Point = copy.deepcopy(Settings)
            Point["k0"], Point["nr"], Point["k0s"] = k0_all[ii], nr_all[ii], k0s_all[ii]
            if same_point:
                Output = SingleGR1(Point) if Point["BC"] == "simplecavity" else SingleGR0(Point)
                EScat[ii] = Output["EScat"].reshape(3)
                ImG[ii] = Output["ImG"].reshape(1)
                Purcell[ii] = Output["Purcell"].reshape(1)
            else:
                Output = TwoGR0(Point) if Point["APos"]["Sph"][0, 0] >= Point["rbc"][0, 0] else TwoGR1(Point)
                if Output.get("error1"):
                    warnings_out.append(Output["error1"])
                ImG_vec[ii] = np.imag(Output["G"].reshape(3))
                Etot[ii], Edip[ii], NEtot[ii] = Output["Etot"].reshape(3), Output["Edip"].reshape(3), Output["NEtot"].reshape(3)
                if quantity == "CF":
                    Evac[ii] = VacuumElectricField(
                        Point["k0"], Point["DPos"]["Cart"], Point["APos"]["Cart"],
                        Point["DOri"]["Cart"],
                    ).reshape(3)
        outputs = {"lambda": np.asarray(Settings["lambda"]).reshape(-1, 1)}
        if quantity == "CF":
            CF = CouplingFactor(Etot, Settings["AOri"]["Sph"])
            CFdip = CouplingFactorDipole(Edip, Settings["AOri"]["Sph"])
            CF_vac = CouplingFactor(Evac, Settings["AOri"]["Cart"])
            zero_reference = ReferenceProjectionIsZero(Evac, Settings["AOri"]["Cart"])
            EF = EnhancementFactor(CF, CF_vac, zero_reference)
            EF_legacy = LegacyEnhancementFactor(NEtot, Settings["AOri"]["Sph"])
            if np.any(zero_reference):
                warnings_out.append(
                    "CF_vac is zero to numerical precision; EF is NaN at those points."
                )
            outputs.update({"CF": CF, "CFdip": CFdip, "CF_vac": CF_vac,
                            "EF": EF, "EF_legacy": EF_legacy,
                            "Etot": Etot, "Edip": Edip, "Evac": Evac,
                            "NormEtot": NEtot})
        elif quantity == "Purcell":
            outputs.update({"Purcell": Purcell, "ImG": ImG, "EScat": EScat})
        elif quantity in ("ImG", "J"):
            if not same_point:
                ImG = ImG_vec @ Settings["AOri"]["Sph"]
            outputs["ImG"] = ImG
            if quantity == "J":
                lam = outputs["lambda"].reshape(-1)
                const = (2 * np.pi * 1239.84193 / (lam * 1e9) * 2.4179893e14)**2 / (2.9979e8)**2
                outputs["J"] = const.reshape(-1, 1) * (3.33564e-30)**2 / (np.pi * 1.05457182e-34 * 8.854187817e-12) * ImG
        else:
            raise ValueError(f"unsupported wavelength quantity {quantity!r}")
    elif mode == "angle":
        APosCart = np.asarray(Settings["APos"]["Cart"])
        APosSph = np.asarray(Settings["APos"]["Sph"])
        nn = APosSph.shape[1]
        Etot = np.zeros((nn, 3), dtype=np.complex128)
        Edip = np.zeros_like(Etot)
        Evac = np.zeros_like(Etot)
        radial_cart = np.zeros((nn, 3), dtype=float)
        for ii in range(nn):
            Point = copy.deepcopy(Settings)
            Point["APos"]["Cart"] = APosCart[:, ii].reshape(3, 1)
            Point["APos"]["Sph"] = APosSph[:, ii].reshape(3, 1)
            Point["APos"].pop("Sph2", None)
            Output = TwoGR0(Point) if Point["APos"]["Sph"][0, 0] >= Point["rbc"][0, 0] else TwoGR1(Point)
            Etot[ii], Edip[ii] = Output["Etot"].reshape(3), Output["Edip"].reshape(3)
            Evac[ii] = VacuumElectricField(
                Point["k0"], Point["DPos"]["Cart"], Point["APos"]["Cart"],
                Point["DOri"]["Cart"],
            ).reshape(3)
            radial_cart[ii] = VecTrans(
                np.array([[1.0], [0.0], [0.0]]),
                Point["APos"]["Sph"][1:3, 0], "S2C",
            ).reshape(3).real
        radial = np.array([[1.0], [0.0], [0.0]])
        CF = CouplingFactor(Etot, radial)
        CFdip = CouplingFactorDipole(Edip, radial)
        CF_vac = CouplingFactor(Evac, radial_cart)
        zero_reference = ReferenceProjectionIsZero(Evac, radial_cart)
        with np.errstate(divide="ignore", invalid="ignore"):
            NormEtot = Etot / Edip
        NormEtot[~np.isfinite(NormEtot)] = 0.0
        if np.any(zero_reference):
            warnings_out.append(
                "CF_vac is zero to numerical precision; EF is NaN at those points."
            )
        outputs = {"theta": APosSph[1].reshape(-1, 1),
                   "x": (APosSph[0, 0] * APosSph[1] / Settings["lambda"]).reshape(-1, 1),
                   "CF": CF, "CFdip": CFdip, "CF_vac": CF_vac,
                   "EF": EnhancementFactor(CF, CF_vac, zero_reference),
                   "EF_legacy": LegacyEnhancementFactor(NormEtot, radial),
                   "Evac": Evac}
    elif mode == "mapping":
        APosCart = np.asarray(Settings["APos"]["Cart"])
        APosSph = C2S(APosCart)
        nn = APosCart.shape[1]
        Etot, EtotSI, Edip = (np.zeros((nn, 3), dtype=np.complex128) for _ in range(3))
        for ii in range(nn):
            Point = copy.deepcopy(Settings)
            Point["APos"]["Cart"] = APosCart[:, ii].reshape(3, 1)
            Point["APos"]["Sph"] = APosSph[:, ii].reshape(3, 1)
            Output = TwoGR0(Point) if Point["APos"]["Sph"][0, 0] >= Point["rbc"][0, 0] else TwoGR1(Point)
            Etot[ii], EtotSI[ii], Edip[ii] = Output["Etot"].reshape(3), Output["EtotSI"].reshape(3), Output["Edip"].reshape(3)
            if Output.get("error1"):
                warnings_out.append(Output["error1"])
        EFI = np.linalg.norm(EtotSI, axis=1)**2
        EFIdip = np.linalg.norm(Edip, axis=1)**2
        shape = tuple(np.asarray(Settings["shape"], dtype=int))
        outputs = {"Etot": Etot, "EtotSI": EtotSI, "Edip": Edip,
                   "EFI": EFI.reshape(-1, 1), "EFIdip": EFIdip.reshape(-1, 1),
                   "EFImap": EFI.reshape(shape, order="F"),
                   "EFIdipmap": EFIdip.reshape(shape, order="F"),
                   "plotx": Settings["plotx"], "ploty": Settings["ploty"]}
    else:
        raise ValueError(f"unsupported mode {mode!r}")
    return {"Settings": Settings, "fplot": fplot or {}, "outputs": outputs,
            "warnings": tuple(dict.fromkeys(warnings_out))}


def save_result(result, output_dir, stem="miedipole_result"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / f"{stem}.npz", **result["outputs"])
    metadata = {"mode": result["Settings"]["ModeName"],
                "quantity": result["Settings"]["Quantity"],
                "boundary_condition": result["Settings"]["BC"],
                "nmax": int(result["Settings"]["nmax"]),
                "ef_definition": "CF / CF_vac",
                "cf_vac_normalization": "|mu_A^dagger (4*pi*k0^2*G0) mu_D|^2",
                "ef_legacy_definition": "MATLAB componentwise Etot/Edip projection",
                "warnings": list(result["warnings"])}
    if "plane" in result["Settings"]:
        metadata["plane"] = result["Settings"]["plane"]
    (output_dir / f"{stem}_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
