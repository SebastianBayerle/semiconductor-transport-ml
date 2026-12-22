#!/usr/bin/env python3
"""Plot the direct LinReTraCe fits (scripts/fit_experimental_lrtc.py) against the data.

  python scripts/plot_fit_results.py   # uses analysis/experimental/fits/*
"""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.evaluation.lrtc_forward import TRAINING_RANGES, seebeck  # noqa: E402

NAMES = ["t", "alpha", "delta", "gamma", "eposs", "eweight"]
STYLE = {"acceptor_fixedscale": ("tab:red", "-"), "acceptor_freescale": ("tab:red", "--"),
         "donor_fixedscale": ("tab:blue", "-"), "donor_freescale": ("tab:blue", "--")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", type=Path, default=REPO_ROOT / "analysis/experimental/fits")
    parser.add_argument("--prepared", type=Path, default=REPO_ROOT / "experimental_data/FeS2_rho_Harada_prepared.npz")
    parser.add_argument("--seebeck", type=Path, default=REPO_ROOT / "experimental_data/FeS2_S_Harada.dat")
    args = parser.parse_args()

    exp = np.load(args.prepared, allow_pickle=True)
    S = np.loadtxt(args.seebeck, comments="#")
    S = S[np.argsort(S[:, 0])]
    fits = {}
    for d in sorted(args.fits.iterdir()):
        if (d / "summary.yaml").exists() and (d / "best_curves_k100.npz").exists():
            fits[d.name] = (yaml.safe_load((d / "summary.yaml").read_text()), np.load(d / "best_curves_k100.npz"),
                            list(csv.DictReader(open(d / "evaluations.csv"))))
    if not fits:
        raise SystemExit("No finished fits found.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    a, b, c, e = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    a.semilogy(exp["T_exp"], exp["L11_ref"], "ko", ms=4, label="FeS$_2$ measured (ref. cell)")
    b.plot(S[:, 0], S[:, 1], "ko", ms=4, label="FeS$_2$ measured")
    print(f"{'fit':22} {'loss':>6} {'rmsL':>6} {'rmsS':>6} {'scale':>8}  params (out of training range marked *)")
    for name, (summary, curves, evals) in fits.items():
        color, ls = STYLE.get(name, ("k", "-"))
        res = summary["best_k100"]
        scale = res["scale_factor"] if summary["free_scale"] else 1.0
        T = curves["T"]
        lab = (f"{name}: rms log10 L11 {res['rms_log10_L11']:.2f}, rms S {res['rms_S_uV']:.0f} µV/K"
               + (f", L11 ×{scale:.2g}" if summary["free_scale"] else ""))
        a.semilogy(T, curves["L11"] * scale, color=color, ls=ls, label=lab)
        b.plot(T, seebeck(curves["L11"], curves["L12"], T) * 1e6, color=color, ls=ls, label=name)
        loss = np.array([float(r["loss"]) for r in evals])
        c.plot(np.minimum.accumulate(loss), color=color, ls=ls, label=name)
        p = summary["best_search"]["params"]
        for i, n in enumerate(NAMES):
            lo, hi = TRAINING_RANGES[n]
            f = (lambda v: (np.log10(v) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))) if n in ("gamma", "eweight") \
                else (lambda v: (v - lo) / (hi - lo))
            off = {"acceptor_fixedscale": -0.27, "acceptor_freescale": -0.09, "donor_fixedscale": 0.09, "donor_freescale": 0.27}.get(name, 0)
            e.plot(i + off, f(p[n]), "D" if ls == "-" else "s", color=color, mfc=color if ls == "-" else "white",
                   ms=8, label=name if i == 0 else None)
        flags = " ".join(f"{n}={p[n]:.3g}{'*' if not TRAINING_RANGES[n][0] <= p[n] <= TRAINING_RANGES[n][1] else ''}" for n in NAMES)
        print(f"{name:22} {res['loss']:6.2f} {res['rms_log10_L11']:6.3f} {res['rms_S_uV']:6.0f} {scale:8.3g}  {flags}"
              f"   [{summary['evaluations']} evals, network start: loss {summary['network_start_eval']['loss']:.1f}]")
    a.axvspan(exp["T_cut"][0], exp["T_cut"][-1], color="gold", alpha=0.12)
    a.set(xlabel="T [K]", ylabel="L11 [1/(Ohm m)], 1 Å ref. cell", xlim=(0, 1000), title="(a) Conductivity: measured vs. best fits")
    a.legend(fontsize=7)
    b.axhline(0, color="k", lw=0.5)
    b.set(xlabel="T [K]", ylabel="S [µV/K]", xlim=(0, 1000), title="(b) Seebeck: measured vs. best fits")
    b.legend(fontsize=7)
    c.set(yscale="log", xlabel="evaluation", ylabel="best loss so far", title="(c) Convergence (loss = rmsL/0.1 + rmsS/50 µV/K)")
    c.legend(fontsize=7)
    e.axhspan(0, 1, color="green", alpha=0.08, label="training grid")
    e.set_xticks(range(len(NAMES)), NAMES)
    e.set(ylabel="position relative to training range (0..1, log for gamma/eweight)", title="(d) Fitted parameters")
    e.legend(fontsize=7)
    fig.suptitle("Direct LinReTraCe fit of FeS$_2$ L11(T) and S(T) (2 bands + 1 impurity level, parameters free)")
    fig.tight_layout()
    out = args.fits / "fit_results.png"
    fig.savefig(out, dpi=110)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
