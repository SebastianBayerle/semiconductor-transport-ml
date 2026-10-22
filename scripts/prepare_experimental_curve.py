#!/usr/bin/env python3
import torch 
import argparse
import warnings
from pathlib import Path
import sys
import h5py
import numpy as np
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.data.preprocessing import signed_log10

def load_temperature_axis(h5_path):
    with h5py.File(h5_path, "r") as f:
        for key in [".tempaxis", "tempaxis", ".quantities/tempAxis", "quantities/tempAxis"]:
            if key in f:
                return f[key][...].astype(np.float64)

        found = []

        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                lname = name.lower()
                if "temp" in lname or lname.endswith("/t") or lname == "t":
                    found.append(name)

        f.visititems(visitor)

        if not found:
            raise KeyError("Could not find temperature axis in HDF5 file.")

        print("Using temperature-like dataset:", found[0])
        return f[found[0]][...].astype(np.float64)


def restrict_sim_grid_to_exp_range(T_sim, T_exp):
    T_exp = np.asarray(T_exp, dtype=np.float64)

    temp_min = float(np.nanmin(T_exp))
    temp_max = float(np.nanmax(T_exp))

    mask = (T_sim >= temp_min) & (T_sim <= temp_max)
    T_cut = T_sim[mask]

    if len(T_cut) < 3:
        raise ValueError(
            f"Too few simulated T points inside experimental range. "
            f"T_exp=[{temp_min:.3f}, {temp_max:.3f}] K, "
            f"T_sim=[{T_sim.min():.3f}, {T_sim.max():.3f}] K"
        )

    return T_cut, mask, temp_min, temp_max


def interpolate_to_grid(T_exp, y_exp, T_target):
    T_exp = np.asarray(T_exp, dtype=np.float64)
    y_exp = np.asarray(y_exp, dtype=np.float64)
    T_target = np.asarray(T_target, dtype=np.float64)

    order = np.argsort(T_exp)
    T_exp = T_exp[order]
    y_exp = y_exp[order]

    if T_target.min() < T_exp.min() or T_target.max() > T_exp.max():
        raise ValueError(
            f"Refusing to extrapolate: "
            f"T_target=[{T_target.min():.3f}, {T_target.max():.3f}], "
            f"T_exp=[{T_exp.min():.3f}, {T_exp.max():.3f}]"
        )

    return np.interp(T_target, T_exp, y_exp)

def load_two_column_dat(path, value_name):
    df = pd.read_csv(
        path,
        comment="#",
        sep=r"\s+",
        names=["T_K", value_name],
        engine="python",
    )

    df["T_K"] = pd.to_numeric(df["T_K"], errors="coerce")
    df[value_name] = pd.to_numeric(df[value_name], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df.sort_values("T_K").reset_index(drop=True)

    if len(df) < 2:
        raise ValueError(f"Too few valid data points in {path}")

    return df


def convert_rho_to_ohm_m(rho, unit):
    """
    Convert experimental resistivity to Ohm m.

    Supported units:
        ohm_m
        ohm_cm
        mOhm_cm
        microOhm_cm
    """
    rho = np.asarray(rho, dtype=np.float64)

    unit = unit.lower()

    factors = {
        "ohm_m": 1.0,
        "ohm_cm": 1e-2,
        "mohm_cm": 1e-5,       # 1 mOhm cm = 1e-3 Ohm cm = 1e-5 Ohm m
        "microohm_cm": 1e-8,   # 1 microOhm cm = 1e-6 Ohm cm = 1e-8 Ohm m
        "uohm_cm": 1e-8,
    }

    if unit not in factors:
        raise ValueError(
            f"Unknown rho unit: {unit}. "
            f"Supported: {list(factors.keys())}"
        )

    return rho * factors[unit]


def convert_sigma_to_L11_si(sigma, unit):
    """
    Convert experimental conductivity to SI conductivity = 1 / (Ohm m).

    Supported units:
        S_per_m
        S_per_cm
        cm_per_ohm   # same as S/cm
    """
    sigma = np.asarray(sigma, dtype=np.float64)

    unit = unit.lower()

    factors = {
        "s_per_m": 1.0,
        "s_per_cm": 100.0,     # 1 S/cm = 100 S/m
        "cm_per_ohm": 100.0,   # common old notation for S/cm
    }

    if unit not in factors:
        raise ValueError(
            f"Unknown sigma unit: {unit}. "
            f"Supported: {list(factors.keys())}"
        )

    return sigma * factors[unit]


def scale_rho_xx_to_reference_cell(rho_ohm_m, a, b, c, a0=1.0):
    """
    Supervisor's mapping:

        rho_xx_ref = rho_xx_exp * (a/a0) * (a0^2/(b*c))

    All lengths must be in the same unit, here Angstrom.

    For cubic a=b=c and a0=1 Angstrom:
        rho_ref = rho_exp / a
    """
    scale = (a / a0) * (a0**2 / (b * c))
    return rho_ohm_m * scale, scale


def scale_L11_to_reference_cell_from_rho_scaling(L11_si, rho_scale):
    """
    If rho_ref = rho_exp * rho_scale,
    then L11_ref = 1/rho_ref = L11_exp / rho_scale.
    """
    return L11_si / rho_scale


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare an experimental transport curve for ML/LinReTraCe comparison. "
            "Does not load the simulated HDF5 file; only outputs experimental Tmin/Tmax."
        )
    )

    parser.add_argument(
        "--dat",
        type=Path,
        required=True,
        help="Path to two-column experimental .dat file.",
    )
    parser.add_argument(
        "--h5",
        type=Path,
        required=True,
        help="Path to gather_mega_imp.hdf5 or similar simulation HDF5 file, used only for .tempaxis.",
    )

    parser.add_argument(
        "--observable",
        type=str,
        required=True,
        choices=["rho", "sigma", "L11"],
        help=(
            "What the second column contains. "
            "'rho' = resistivity, 'sigma' or 'L11' = conductivity."
        ),
    )

    parser.add_argument(
        "--unit",
        type=str,
        required=True,
        help=(
            "Unit of the second column. "
            "For rho: ohm_m, ohm_cm, mOhm_cm, microOhm_cm, uOhm_cm. "
            "For sigma/L11: S_per_m, S_per_cm, cm_per_ohm."
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("prepared_experimental_curve.npz"),
        help="Output .npz file.",
    )

    parser.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="Optional output .csv file.",
    )

    parser.add_argument(
        "--a",
        type=float,
        default=1.0,
        help="Lattice constant a in Angstrom. Default: 1 Å.",
    )
    parser.add_argument(
        "--b",
        type=float,
        default=1.0,
        help="Lattice constant b in Angstrom. Default: 1 Å.",
    )
    parser.add_argument(
        "--c",
        type=float,
        default=1.0,
        help="Lattice constant c in Angstrom. Default: 1 Å.",
    )
    parser.add_argument(
        "--a0",
        type=float,
        default=1.0,
        help="Reference lattice constant in Angstrom. Default: 1 Å.",
    )

    parser.add_argument(
        "--apply-log",
        action="store_true",
        help="Apply signed_log10 to L11_ref.",
    )
    parser.add_argument(
        "--log-scale",
        type=float,
        default=1.0,
        help="Scale used in signed_log10.",
    )

    args = parser.parse_args()

    if args.a == 1.0 and args.b == 1.0 and args.c == 1.0:
        warnings.warn(
            "Using default lattice constants a=b=c=1 Å. "
            "This means no real material lattice scaling is applied. "
            "For FeS2 pyrite, for example, you probably want roughly "
            "--a 5.42 --b 5.42 --c 5.42.",
            stacklevel=2,
        )

    # 1) Load experimental two-column file
    raw_col = f"{args.observable}_raw"
    df_exp = load_two_column_dat(args.dat, value_name=raw_col)
    
    # Load simulated temperature axis and cut it to experimental range
    T_sim = load_temperature_axis(args.h5)
    
    T_cut, temp_mask, temp_min, temp_max = restrict_sim_grid_to_exp_range(
        T_sim=T_sim,
        T_exp=df_exp["T_K"].values,
    )
        # Convert second column into L11 in simulation/reference units
    if args.observable == "rho":
        df_exp["rho_ohm_m"] = convert_rho_to_ohm_m(
            df_exp[raw_col].values,
            args.unit,
        )
    
        rho_ref, rho_scale = scale_rho_xx_to_reference_cell(
            df_exp["rho_ohm_m"].values,
            a=args.a,
            b=args.b,
            c=args.c,
            a0=args.a0,
        )
    
        df_exp["rho_ref_ohm_m"] = rho_ref
    
        # LinReTraCe scalar convention: L11 = sigma = 1 / rho
        df_exp["L11_si"] = 1.0 / df_exp["rho_ohm_m"]
        df_exp["L11_ref"] = 1.0 / df_exp["rho_ref_ohm_m"]
    
    elif args.observable in ["sigma", "L11"]:
        df_exp["L11_si"] = convert_sigma_to_L11_si(
            df_exp[raw_col].values,
            args.unit,
        )
    
        _, rho_scale = scale_rho_xx_to_reference_cell(
            np.ones_like(df_exp["L11_si"].values),
            a=args.a,
            b=args.b,
            c=args.c,
            a0=args.a0,
        )
    
        df_exp["L11_ref"] = df_exp["L11_si"] / rho_scale
        df_exp["rho_ohm_m"] = 1.0 / df_exp["L11_si"]
        df_exp["rho_ref_ohm_m"] = 1.0 / df_exp["L11_ref"]
    
    else:
        raise ValueError(f"Unsupported observable: {args.observable}")
    
    # Interpolate processed experimental values onto reduced simulated grid
    L11_ref_on_T_cut = interpolate_to_grid(
        T_exp=df_exp["T_K"].values,
        y_exp=df_exp["L11_ref"].values,
        T_target=T_cut,
    )
    
    rho_ref_on_T_cut = interpolate_to_grid(
        T_exp=df_exp["T_K"].values,
        y_exp=df_exp["rho_ref_ohm_m"].values,
        T_target=T_cut,
    )
    
    # Apply same ML log transform as training, but now on interpolated grid
    if args.apply_log:
        x = torch.tensor(L11_ref_on_T_cut, dtype=torch.float32)
        L11_input_on_T_cut = signed_log10(x).detach().cpu().numpy()
    else:
        L11_input_on_T_cut = L11_ref_on_T_cut

    # 4) Experimental temperature window for training config
    temp_min = float(df_exp["T_K"].min())
    temp_max = float(df_exp["T_K"].max())

    # 5) Save
    args.out.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        args.out,
        # original experimental grid
        T_exp=df_exp["T_K"].values,
        raw_values=df_exp[raw_col].values,
        L11_si=df_exp["L11_si"].values,
        L11_ref=df_exp["L11_ref"].values,
        rho_ohm_m=df_exp["rho_ohm_m"].values,
        rho_ref_ohm_m=df_exp["rho_ref_ohm_m"].values,
    
        # simulated grid info
        T_sim=T_sim,
        T_cut=T_cut,
        temp_mask=temp_mask,
    
        # interpolated onto simulated cut grid
        L11_ref_on_T_cut=L11_ref_on_T_cut,
        rho_ref_on_T_cut=rho_ref_on_T_cut,
        L11_input_on_T_cut=L11_input_on_T_cut,
    
        # metadata
        rho_scale=rho_scale,
        lattice_abc_angstrom=np.array([args.a, args.b, args.c], dtype=np.float64),
        a0_angstrom=args.a0,
        observable=args.observable,
        unit=args.unit,
        temp_min=temp_min,
        temp_max=temp_max,
        applied_log=args.apply_log,
    )

    print(f"Saved: {args.out}")
    print()
    print("Experimental temperature range:")
    print(f"  temp_min: {temp_min:.6g}")
    print(f"  temp_max: {temp_max:.6g}")
    print()
    print("Simulated grid after cutting to experimental range:")
    print(f"  T_cut min: {T_cut.min():.6g}")
    print(f"  T_cut max: {T_cut.max():.6g}")
    print(f"  n_points:  {len(T_cut)} / {len(T_sim)}")
    print()
    print("Copy into training config:")
    print(f"  temp_min: {temp_min:.6g}")
    print(f"  temp_max: {temp_max:.6g}")
    print()
    print(f"L11_input_on_T_cut shape: {L11_input_on_T_cut.shape}")

    if args.csv_out is not None:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)

        out_df = pd.DataFrame(
    
            {
    
                "T_K": T_cut,
    
                "rho_ref_ohm_m": rho_ref_on_T_cut,
    
                "L11_ref": L11_ref_on_T_cut,
    
                "L11_input": L11_input_on_T_cut,
    
            }
    
        )
    
        out_df.to_csv(args.csv_out, index=False)
    
        print(f"Saved CSV: {args.csv_out}")


if __name__ == "__main__":
    main()