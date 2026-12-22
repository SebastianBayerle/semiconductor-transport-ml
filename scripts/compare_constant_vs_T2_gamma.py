#!/usr/bin/env python3
"""Constant vs. Fermi-liquid scattering rate for the materials of PRB 105, 085139 (Table II).

Question: is a T-independent Gamma (as in the training data) able to mimic
Gamma(T) = Gamma0 + gamma * T^2, or must the dataset be extended?

Steps
  1. LinReTraCe for each material with Table II parameters, once with constant Gamma0 and
     once with Gamma0 + gamma T^2 (t1 = 0.25 eV as in the paper's Figs. 1/3, Z = 1).
     Results are cached in <out>/simulations.npz (use --rerun to recompute).
  2. Amplitude of rho = 1/L11 over the measured temperature window: experiment vs. both
     simulations (log10 rho_max / rho_min, independent of the lattice-constant scaling).
  3. Optional (--dataset-cache): nearest constant-Gamma training curve to each T^2 curve,
     absolute and shape-only (free global scale), plus the resulting R_H = L11B / L11^2 error.
  4. Plot of rho(T) and R_H(T).

Notes
  * FeSb2 (Table II) needs Z = 0.5, which the training model does not vary -> not included.
  * Donor level: Table II gives E_D below the conduction band; with the Percentage keyword
    this is eposs = 1 - E_D / gap, eweight = rho_D [per unit cell], accdon = +1.
  * Experimental files are the engauge .tsv files from the supervisor's digitized.zip.

Example:
  python scripts/compare_constant_vs_T2_gamma.py \
      --digitized /path/to/digitized \
      --dataset-cache /gpfs/data/fs72205/sbayerle/ML/cache/gather_ultra_imp_raw_cache_0e8bb3d5.pt
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.evaluation.lrtc_forward import Params, compute_curves  # noqa: E402

T1_EV = 0.25  # hopping of the valence band in the paper's model (Figs. 1, 3)

# Table II (Z = 1 materials). gap [eV], Gamma0 [eV], gamma [eV/K^2], E_D [eV], rho_D [1/unit cell]
# exp: (tsv file, column label in the '#' header, factor to Ohm m)
MATERIALS = {
    "FeAs2": dict(gap=0.200, alpha=1.12, gamma0=1.5e-5, gamma_T2=3e-7, E_D=0.015, rho_D=1.5e-4,
                  exp=("Wenhu-fesb2-feas2-rho-rh-1.tsv", "feas2 rho [Ohm cm]", 1e-2)),
    "RuSb2": dict(gap=0.290, alpha=1.12, gamma0=7e-5, gamma_T2=2e-7, E_D=0.018, rho_D=3.5e-4,
                  exp=("Sun-fesb2-feas2-rusb2-rho.tsv", "rusb2 rho [Ohm cm]", 1e-2)),
    "FeGa3": dict(gap=0.500, alpha=1.04, gamma0=3e-4, gamma_T2=2e-7, E_D=0.040, rho_D=1.5e-3,
                  exp=("Hadano_fega3_rho.tsv", "a-axis rho [Ohm cm]", 1e-2)),  # [100] as in the paper
}
VARIANTS = ("const", "T2")


def read_engauge_tsv(path):
    """Engauge export: blocks introduced by '# T [K]<TAB>label' lines. Returns {label: (T, y)}."""
    blocks, label = {}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith("#"):
            label = line.split("\t", 1)[1].strip() if "\t" in line else line[1:].strip()
            blocks[label] = []
        elif line.strip() and label is not None:
            parts = line.split()
            if len(parts) >= 2:
                blocks[label].append((float(parts[0]), float(parts[1])))
    out = {}
    for name, rows in blocks.items():
        arr = np.array(sorted(rows))
        if len(arr):
            out[name] = (arr[:, 0], arr[:, 1])
    return out


def params_for(spec, variant):
    return Params(
        t=T1_EV, alpha=spec["alpha"], delta=spec["gap"], gamma=spec["gamma0"],
        eposs=1.0 - spec["E_D"] / spec["gap"], eweight=spec["rho_D"], accdon=+1,
        gamma_T2=spec["gamma_T2"] if variant == "T2" else 0.0,
    )


def simulate(out_dir, kmesh, n_mpi, openmp):
    result = {}
    for name, spec in MATERIALS.items():
        for variant in VARIANTS:
            key = f"{name}_{variant}"
            print(f"LinReTraCe: {key}", flush=True)
            curves = compute_curves(params_for(spec, variant), out_dir / "lrtc" / key, key,
                                    n_mpi=n_mpi, kmesh=kmesh, openmp=openmp, keep_files=False)
            result[f"{key}_T"] = curves["T"]
            for q in ("L11", "L12", "L11B"):
                result[f"{key}_{q}"] = curves["kubo"][q]
    return result


def amplitude_table(sim, digitized):
    rows = {}
    for name, spec in MATERIALS.items():
        fname, label, to_ohm_m = spec["exp"]
        T_exp, rho_exp = read_engauge_tsv(Path(digitized) / fname)[label]
        rho_exp = rho_exp * to_ohm_m
        row = {"exp_T_range_K": [float(T_exp.min()), float(T_exp.max())],
               "exp_log10_rho_max_over_min": float(np.log10(rho_exp.max() / rho_exp.min()))}
        for variant in VARIANTS:
            T, L11 = sim[f"{name}_{variant}_T"], sim[f"{name}_{variant}_L11"]
            sel = (T >= T_exp.min()) & (T <= T_exp.max())
            rho = 1.0 / L11[sel]
            row[f"{variant}_log10_rho_max_over_min"] = float(np.log10(rho.max() / rho.min()))
        rows[name] = row
    return rows


def nearest_in_dataset(sim, cache_path, n_best=3):
    import torch  # only needed here

    cache = torch.load(cache_path, map_location="cpu", weights_only=False, mmap=True)
    T = np.asarray(cache["tempaxis"], dtype=float)
    L11 = cache["curves"][:, 0, :].numpy()
    L11B = cache["curves"][:, 2, :].numpy()
    P = cache["parameters"].numpy()
    names = ["t", "alpha", "delta", "gamma", "eposs", "eweight", "accdon"]
    log_L11 = np.log10(np.clip(L11, 1e-30, None))
    out = {}
    for name, spec in MATERIALS.items():
        fname, label, _ = spec["exp"]
        T_sim = sim[f"{name}_T2_T"]
        if not np.allclose(T_sim, T, rtol=1e-4):
            raise ValueError("Temperature axis of simulation and dataset differ.")
        target_L11, target_L11B = sim[f"{name}_T2_L11"], sim[f"{name}_T2_L11B"]
        sel = T <= 500.0  # roughly the measured windows
        diff = log_L11[:, sel] - np.log10(target_L11[sel])
        log_RH_target = np.log10(np.abs(target_L11B[sel] / target_L11[sel] ** 2))
        out[name] = {}
        for mode, d in (("absolute", diff), ("free_scale", diff - diff.mean(axis=1, keepdims=True))):
            rms = np.sqrt((d ** 2).mean(axis=1))
            best = []
            for j in np.argsort(rms)[:n_best]:
                RH = np.abs(L11B[j, sel] / L11[j, sel] ** 2)
                best.append({"rms_log10_L11": float(rms[j]),
                             "rms_log10_RH": float(np.sqrt(np.mean((np.log10(RH) - log_RH_target) ** 2))),
                             "params": {n: float(v) for n, v in zip(names, P[j])}})
            out[name][mode] = best
        out[name]["truth_table_II"] = {"t": T1_EV, "alpha": spec["alpha"], "delta": spec["gap"],
                                       "gamma0": spec["gamma0"], "gamma_T2": spec["gamma_T2"],
                                       "eposs": 1 - spec["E_D"] / spec["gap"], "eweight": spec["rho_D"]}
    return out


def plot(sim, digitized, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, len(MATERIALS), figsize=(5 * len(MATERIALS), 8.5))
    for col, (name, spec) in enumerate(MATERIALS.items()):
        fname, label, to_ohm_m = spec["exp"]
        T_exp, rho_exp = read_engauge_tsv(Path(digitized) / fname)[label]
        a = ax[0, col]
        # Absolute values depend on the 1 Angstrom reference cell (rho ~ a_lattice): shift the
        # experiment onto the T^2 simulation at the high-T end of the window for shape comparison.
        T2 = sim[f"{name}_T2_T"], 1.0 / sim[f"{name}_T2_L11"]
        shift = np.interp(T_exp.max(), *T2) / rho_exp[-1]
        a.loglog(T_exp, rho_exp * shift, "ko", ms=3, label=f"exp. (x{shift * to_ohm_m:.2g} to Ohm m, matched at T_max)")
        for variant, style in (("const", "--"), ("T2", "-")):
            T = sim[f"{name}_{variant}_T"]
            a.loglog(T, 1.0 / sim[f"{name}_{variant}_L11"], style,
                     label="constant Gamma0" if variant == "const" else "Gamma0 + gamma T^2")
        a.set(title=f"{name}: rho(T)", xlabel="T [K]", ylabel="rho [Ohm m, 1 A cell]")
        a.legend(fontsize=7)
        a = ax[1, col]
        for variant, style in (("const", "--"), ("T2", "-")):
            T = sim[f"{name}_{variant}_T"]
            RH = sim[f"{name}_{variant}_L11B"] / sim[f"{name}_{variant}_L11"] ** 2
            a.loglog(T, np.abs(RH), style, label=f"|R_H|, {variant}")
        a.set(title=f"{name}: |R_H(T)| (simulated)", xlabel="T [K]", ylabel="|R_H| [m^3/C, 1 A cell]")
        a.legend(fontsize=7)
    fig.suptitle("Constant vs. Fermi-liquid scattering rate, Table II parameters of PRB 105, 085139")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--digitized", type=Path, required=True, help="Unpacked digitized/ folder (tsv files).")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "analysis/gamma_T_dependence")
    parser.add_argument("--dataset-cache", type=Path, help="Raw TransportDataset cache (.pt) for the nearest-curve search.")
    parser.add_argument("--rerun", action="store_true", help="Recompute LinReTraCe even if simulations.npz exists.")
    parser.add_argument("--kmesh", type=int, default=60)
    parser.add_argument("--np", type=int, default=16, help="MPI ranks.")
    parser.add_argument("--openmp", type=int, default=16)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sim_path = out_dir / "simulations.npz"
    expected = {f"{m}_{v}_T" for m in MATERIALS for v in VARIANTS}
    if sim_path.exists() and not args.rerun and expected <= set(np.load(sim_path).files):
        sim = dict(np.load(sim_path))
        print(f"Using cached simulations: {sim_path}")
    else:
        sim = simulate(out_dir, args.kmesh, args.np, args.openmp)
        np.savez(sim_path, **sim)

    summary = {"model": {"t1_eV": T1_EV, "Z": 1, "kmesh": args.kmesh, "materials": {
        m: {k: v for k, v in s.items() if k != "exp"} for m, s in MATERIALS.items()}},
        "rho_amplitude_in_measured_window": amplitude_table(sim, args.digitized)}
    if args.dataset_cache:
        summary["dataset"] = str(args.dataset_cache)
        summary["nearest_constant_gamma_curve_to_T2_truth"] = nearest_in_dataset(sim, args.dataset_cache)
    (out_dir / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    plot(sim, args.digitized, out_dir / "constant_vs_T2_gamma.png")
    print(yaml.safe_dump(summary["rho_amplitude_in_measured_window"], sort_keys=False))
    print(f"Results: {out_dir}")


if __name__ == "__main__":
    main()
