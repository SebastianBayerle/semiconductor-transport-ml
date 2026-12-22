#!/usr/bin/env python3
"""How does a measured L11(T) differ from the training curves?

Panels: (a) L11(T) vs nearest training curves and the training-data band,
(b) Arrhenius plot, (c) local activation energy E_a(T) = -k_B dln(L11)/d(1/T),
(d) shape-only nearest neighbours (best global scale factor allowed).

Example:
  python scripts/plot_experimental_vs_training.py \
      --run-dir runs/20261024_120426_conditional_transformer_l11_to_params_512x6 \
      --prepared experimental_data/FeS2_rho_Harada_prepared.npz
"""

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset_raw import TransportDataset  # noqa: E402

KB_MEV = 8.617333262e-2  # meV/K
NAMES = ["t", "alpha", "delta", "gamma", "eposs", "eweight", "accdon"]


def activation_energy(T, L11):
    """E_a(T) = -k_B dln(L11)/d(1/T) in meV, per curve along the last axis."""
    return -KB_MEV * np.gradient(np.log(L11), 1.0 / T, axis=-1)


def label(p, extra=""):
    return (f"{'don' if p[6] > 0 else 'acc'} t={p[0]:.2g} a={p[1]:.3g} D={p[2]:.2g} "
            f"g={p[3]:.0e} ep={p[4]:.2g} ew={p[5]:.0e}{extra}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--seebeck", type=Path, help="Optional measured S file (T[K], S[uV/K]) for panels e/f.")
    parser.add_argument("--n", type=int, default=6, help="Neighbours to show per criterion.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    config = yaml.safe_load((args.run_dir / "config.yaml").read_text())
    scaler_x = joblib.load(args.run_dir / "scalers.pkl")["scaler_X"]
    train_idx = joblib.load(args.run_dir / "split_indices.pkl")["train_idx"]
    exp = np.load(args.prepared, allow_pickle=True)
    idx = np.flatnonzero(exp["temp_mask"])
    T_all, T = exp["T_sim"], exp["T_cut"]
    meas = exp["L11_ref_on_T_cut"]

    raw = TransportDataset(config["data"]["dataset_path"], config["data"]["cache_dir"], mmap_cache=True)
    curves = raw.get_curves()[train_idx].numpy().astype(np.float64)
    L11 = curves[:, 0, :]                                                 # (N, 100) reference units
    S_train = -curves[:, 1, :] / (T_all * L11) * 1e6                      # LinReTraCe S = -L12/(T L11), uV/K
    P = raw.get_parameters()[train_idx].numpy()
    L11_cut = L11[:, idx]

    # Criterion 1: what the model sees (signed_log10 + per-temperature standardization).
    slog = lambda x: np.sign(x) * np.log10(1 + np.abs(x))
    z_meas = (slog(meas) - scaler_x.mean_[idx]) / scaler_x.scale_[idx]
    z_train = (slog(L11_cut) - scaler_x.mean_[idx]) / scaler_x.scale_[idx]
    d_model = np.sqrt(((z_train - z_meas) ** 2).mean(1))
    nn_model = np.argsort(d_model)[: args.n]

    # Criterion 2: shape only -- log10 curves after the best global vertical shift.
    diff = np.log10(L11_cut) - np.log10(meas)
    shift = diff.mean(1)
    d_shape = np.sqrt(((diff - shift[:, None]) ** 2).mean(1))
    nn_shape = np.argsort(d_shape)[: args.n]

    Ea_meas = activation_energy(T, meas)
    Ea_train = activation_energy(T, L11_cut)

    # Text summary.
    print(f"Measured: L11_ref {meas[0]:.3g} -> {meas[-1]:.3g} over {T[0]:.0f}-{T[-1]:.0f} K "
          f"(x{meas[-1] / meas[0]:.0f}); E_a from {Ea_meas[1]:.0f} meV ({T[1]:.0f} K) to {Ea_meas[-2]:.0f} meV ({T[-2]:.0f} K)")
    for name, order, d in (("model metric (z-RMS)", nn_model, d_model), ("shape only (log10 RMS after shift)", nn_shape, d_shape)):
        print(f"\nNearest training curves, {name}:")
        for j in order:
            print(f"  d={d[j]:.3f}  scale needed x{10 ** -shift[j]:.2g}  E_a {Ea_train[j, 1]:.0f}->{Ea_train[j, -2]:.0f} meV  {label(P[j])}")
    probs = [5, 25, 50, 75, 95]
    print("\nTraining-set E_a percentiles (meV) at selected T:")
    for t_sel in (100, 150, 200, 300, 450, 600):
        k = np.argmin(abs(T - t_sel))
        print(f"  T={T[k]:5.0f} K: measured {Ea_meas[k]:6.0f} | training " +
              " ".join(f"p{p}={v:.0f}" for p, v in zip(probs, np.percentile(Ea_train[:, k], probs))) +
              f" | measured is at percentile {np.mean(Ea_train[:, k] < Ea_meas[k]) * 100:.1f}")
    # Joint check: how many training curves have E_a(T) within +-30% of the measurement at all T?
    close = np.abs(Ea_train - Ea_meas) <= 0.3 * np.abs(Ea_meas) + 5
    print(f"\nTraining curves whose E_a(T) stays within ±30% (+5 meV) of the measurement at ALL "
          f"{len(T)} temperatures: {close.all(1).sum()} of {len(P)}; best: {close.mean(1).max() * 100:.0f}% of temperatures")

    # Figure.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(21, 10))
    band = lambda a, x, y, lo, hi, **kw: a.fill_between(x, np.percentile(y, lo, 0), np.percentile(y, hi, 0), **kw)
    colors = plt.cm.viridis(np.linspace(0, 0.85, args.n))

    a = ax[0, 0]
    band(a, T_all, L11, 1, 99, color="0.85", label="training data, 1–99 %")
    band(a, T_all, L11, 25, 75, color="0.7", label="training data, 25–75 %")
    for c, j in zip(colors, nn_model):
        a.plot(T_all, L11[j], color=c, lw=1.2, label=f"d={d_model[j]:.2f} {label(P[j])}")
    a.plot(exp["T_exp"], exp["L11_ref"], "ro", ms=4, label="FeS$_2$ measured (ref. cell)")
    a.set(yscale="log", xscale="log", xlabel="T [K]", ylabel="L11 [1/(Ohm m)], 1 Å ref. cell",
          title="(a) Nearest training curves by the model's own metric", ylim=(1e-3, 1e9))
    a.legend(fontsize=6.5, loc="lower right")

    a = ax[0, 1]
    for c, j in zip(colors, nn_model):
        a.plot(1000 / T, np.log10(L11_cut[j]), color=c, lw=1.2)
    a.plot(1000 / T, np.log10(meas), "ro-", ms=3, label="FeS$_2$ (interpolated input)")
    a.set(xlabel="1000 / T [1/K]", ylabel="log10 L11",
          title="(b) Arrhenius plot: straight line = single activation energy")
    a.legend(fontsize=8)

    a = ax[1, 0]
    band(a, T, Ea_train, 5, 95, color="0.85", label="training data, 5–95 %")
    band(a, T, Ea_train, 25, 75, color="0.7", label="training data, 25–75 %")
    for c, j in zip(colors, nn_model):
        a.plot(T, Ea_train[j], color=c, lw=1.2)
    a.plot(T, Ea_meas, "ro-", ms=3, label="FeS$_2$")
    a.set(xlabel="T [K]", ylabel="E$_a$ = −k$_B$ dln L11 / d(1/T)  [meV]",
          title="(c) Local activation energy (scale-independent shape)", ylim=(-50, 900))
    a.legend(fontsize=8)

    a = ax[1, 1]
    colors2 = plt.cm.plasma(np.linspace(0, 0.8, args.n))
    for c, j in zip(colors2, nn_shape):
        a.plot(T, np.log10(L11_cut[j]) - shift[j], color=c, lw=1.2,
               label=f"d={d_shape[j]:.2f}, ×{10 ** -shift[j]:.2g}  {label(P[j])}")
    a.plot(T, np.log10(meas), "ro-", ms=3, label="FeS$_2$")
    a.set(xlabel="T [K]", ylabel="log10 L11 (training curves shifted)",
          title="(d) Best shape matches if the absolute scale were free")
    a.legend(fontsize=6.5, loc="lower right")

    if args.seebeck is not None:
        data = np.loadtxt(args.seebeck, comments="#")
        data = data[np.argsort(data[:, 0])]
        TS, Sm = data[:, 0], data[:, 1]
        S_on = np.array([np.interp(np.log(TS), np.log(T_all), s) for s in S_train])
        s_rmse = np.sqrt(((S_on - Sm) ** 2).mean(1))
        best_s = np.argsort(s_rmse)[: args.n]
        print(f"\nSeebeck RMSE (uV/K): model-metric neighbours {np.round(s_rmse[nn_model]).astype(int).tolist()}, "
              f"shape neighbours {np.round(s_rmse[nn_shape]).astype(int).tolist()}, best in training set {s_rmse[best_s[0]]:.0f}")
        a = ax[0, 2]
        for j in nn_model:
            a.plot(T_all, S_train[j], color="tab:green", lw=1, alpha=0.8)
        for j in nn_shape:
            a.plot(T_all, S_train[j], color="tab:purple", lw=1, alpha=0.8)
        a.plot([], [], color="tab:green", label="neighbours (a) – right magnitude")
        a.plot([], [], color="tab:purple", label="neighbours (d) – right shape")
        a.plot(TS, Sm, "ro", ms=4, label="FeS$_2$ measured")
        a.axhline(0, color="k", lw=0.5)
        a.set(xlabel="T [K]", ylabel="S [µV/K]", xlim=(0, 1000), ylim=(-1200, 1200),
              title="(e) Seebeck of the L11-matched curves (S not used for matching)")
        a.legend(fontsize=8)
        a = ax[1, 2]
        colors3 = plt.cm.cool(np.linspace(0, 0.9, args.n))
        for c, j in zip(colors3, best_s):
            a.plot(T, np.log10(L11_cut[j]) - shift[j], color=c, lw=1.2,
                   label=f"S RMSE {s_rmse[j]:.0f} µV/K, L11 shape d={d_shape[j]:.2f}  {label(P[j])}")
        a.plot(T, np.log10(meas), "ro-", ms=3, label="FeS$_2$")
        ins = a.inset_axes([0.55, 0.06, 0.42, 0.32])
        for c, j in zip(colors3, best_s):
            ins.plot(T_all, S_train[j], color=c, lw=1)
        ins.plot(TS, Sm, "r.", ms=3)
        ins.set_xlim(50, 700); ins.tick_params(labelsize=6); ins.set_title("their S", fontsize=7)
        a.set(xlabel="T [K]", ylabel="log10 L11 (shifted)",
              title="(f) Best Seebeck matches in the training set: their L11 shape")
        a.legend(fontsize=6, loc="upper left")
    else:
        ax[0, 2].axis("off")
        ax[1, 2].axis("off")
    fig.suptitle(f"{args.prepared.stem} vs. {len(P)} training curves ({T[0]:.0f}–{T[-1]:.0f} K window)", fontsize=12)
    fig.tight_layout()
    out = args.out or REPO_ROOT / "analysis/experimental" / f"{args.prepared.stem}__vs_training.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
