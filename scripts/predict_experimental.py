#!/usr/bin/env python3
"""Experimental L11(T) -> conditional Transformer -> parameters -> LinReTraCe -> curves.

Pipeline:
  1. Prepared experimental curve (scripts/prepare_experimental_curve.py --apply-log):
     signed_log10 of the reference-cell L11, on the simulation temperatures inside
     the measured range.
  2. Same normalization as training (run's scaler_X, per temperature column) and
     the same point-set format: (normalized value, standardized log10 T).
  3. Conditional model: P(donor) and parameters under both dopant hypotheses.
  4. LinReTraCe recomputes all curves for both hypotheses (src/evaluation/lrtc_forward.py).
  5. Comparison with the measured L11 (self-consistency) and the measured Seebeck
     coefficient S = -L12/(T L11) (independent check; cell-volume independent).

Diagnostics: out-of-distribution z-scores, nearest training curves, and the spread
of predictions over sliding sub-windows.

Example:
  python scripts/predict_experimental.py \
      --run-dir runs/20261024_120426_conditional_transformer_l11_to_params_512x6 \
      --prepared experimental_data/FeS2_rho_Harada_prepared.npz \
      --seebeck experimental_data/FeS2_S_Harada.dat --seebeck-unit uV_per_K
"""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import joblib
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.train import make_lightning_module, make_model  # noqa: E402
from src.data.dataset_raw import TransportDataset  # noqa: E402
from src.data.preprocessing import signed_log10  # noqa: E402
from src.data.sampling import _normalize_temperature  # noqa: E402
from src.evaluation.lrtc_forward import Params, compute_curves, seebeck  # noqa: E402

PARAM_NAMES = ["t", "alpha", "delta", "gamma", "eposs", "eweight"]
SEEBECK_UNITS = {"V_per_K": 1.0, "mV_per_K": 1e-3, "uV_per_K": 1e-6}


def load_model(run_dir):
    run_dir = Path(run_dir)
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    if config["model"]["type"] != "conditional_set_transformer":
        raise ValueError("This script expects a conditional_set_transformer run.")
    metrics = yaml.safe_load((run_dir / "final_metrics.yaml").read_text())
    checkpoint = Path(metrics["best_checkpoint"])
    model = make_model(config, SimpleNamespace(input_dim=None, output_dim=len(PARAM_NAMES)))
    module = make_lightning_module(config, model)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    module.load_state_dict(state)
    module.eval()
    scalers = joblib.load(run_dir / "scalers.pkl")
    return config, module, scalers, checkpoint


def to_physical(standardized, scaler_y, log_params):
    values = scaler_y.inverse_transform(np.atleast_2d(standardized))
    for name in log_params:
        values[:, PARAM_NAMES.index(name)] = 10.0 ** values[:, PARAM_NAMES.index(name)]
    return values


@torch.no_grad()
def predict(module, points, scalers, log_params):
    out = module(torch.as_tensor(points, dtype=torch.float32))
    p_donor = torch.sigmoid(out["class_logits"]).numpy()
    donor = to_physical(out["positive_params"].numpy(), scalers["scaler_Y"], log_params)
    acceptor = to_physical(out["negative_params"].numpy(), scalers["scaler_Y"], log_params)
    return p_donor, donor, acceptor


def as_params(row, accdon):
    p = dict(zip(PARAM_NAMES, map(float, row)))
    # LinReTraCe needs 0 < eposs < 1 and positive scales; clip minimally if needed.
    p["eposs"] = float(np.clip(p["eposs"], 1e-3, 1 - 1e-3))
    for name in ("t", "alpha", "delta"):
        p[name] = max(p[name], 1e-4)
    return Params(**p, accdon=accdon)


def load_seebeck(path, unit):
    data = np.loadtxt(path, comments="#")
    order = np.argsort(data[:, 0])
    return data[order, 0], data[order, 1] * SEEBECK_UNITS[unit]


def interp_logT(T_new, T, y):
    return np.interp(np.log(T_new), np.log(T), y)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path, help="npz from prepare_experimental_curve.py --apply-log")
    parser.add_argument("--seebeck", type=Path, help="Optional two-column T[K] S file for the independent check.")
    parser.add_argument("--seebeck-unit", default="uV_per_K", choices=sorted(SEEBECK_UNITS))
    parser.add_argument("--out-dir", type=Path, help="Default: analysis/experimental/<prepared>_<run>")
    parser.add_argument("--subwindow", type=int, default=25, help="Length of sliding sub-windows (robustness).")
    parser.add_argument("--n-neighbours", type=int, default=5)
    parser.add_argument("--np", type=int, default=64, help="MPI ranks for LinReTraCe.")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    out_dir = args.out_dir or REPO_ROOT / "analysis/experimental" / f"{args.prepared.stem}__{run_dir.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    config, module, scalers, checkpoint = load_model(run_dir)
    log_params = config["data"]["target"].get("log_params", [])
    print(f"Model: {checkpoint}")

    # ---- 1/2) experimental input in the training representation --------------------
    exp = np.load(args.prepared, allow_pickle=True)
    if not bool(exp["applied_log"]):
        raise ValueError("Prepare the curve with --apply-log (signed_log10 like training).")
    T_sim, mask = exp["T_sim"], exp["temp_mask"].astype(bool)
    idx = np.flatnonzero(mask)
    T_cut, L11_ref = exp["T_cut"], exp["L11_ref_on_T_cut"]
    scaler_x = scalers["scaler_X"]
    z = (exp["L11_input_on_T_cut"] - scaler_x.mean_[idx]) / scaler_x.scale_[idx]
    t_norm = _normalize_temperature(T_sim).numpy()[idx]
    points = np.stack([z, t_norm], axis=-1)[None]  # (1, n, 2) = [value, temperature]
    print(f"Input: {len(idx)} temperatures {T_cut[0]:.1f}-{T_cut[-1]:.1f} K; "
          f"z-scores in [{z.min():.2f}, {z.max():.2f}]")

    # ---- 3) prediction on the full measured window + sliding sub-windows ---------------
    p_donor, donor, acceptor = predict(module, points, scalers, log_params)
    w = min(args.subwindow, len(idx))
    windows = np.stack([points[0, s:s + w] for s in range(len(idx) - w + 1)])
    sub_p, sub_don, sub_acc = predict(module, windows, scalers, log_params)
    print(f"P(donor) = {p_donor[0]:.3f}  (sub-windows: {sub_p.min():.3f}-{sub_p.max():.3f})")

    # ---- out-of-distribution: nearest training curves on the same temperatures --------
    data_cfg = config["data"]
    raw = TransportDataset(data_cfg["dataset_path"], data_cfg["cache_dir"], use_cache=True, mmap_cache=True)
    train_idx = joblib.load(run_dir / "split_indices.pkl")["train_idx"]
    val_idx = joblib.load(run_dir / "split_indices.pkl")["val_idx"]
    curves = raw.get_curves()
    l11_log = signed_log10(curves[:, raw.curve_names.index("L11"), :][:, idx]).numpy()
    train_z = (l11_log[train_idx] - scaler_x.mean_[idx]) / scaler_x.scale_[idx]
    dist = np.sqrt(((train_z - z) ** 2).mean(axis=1))
    order = np.argsort(dist)[: args.n_neighbours]
    rng = np.random.default_rng(0)
    probe = rng.choice(val_idx, size=500, replace=False)
    probe_z = (l11_log[probe] - scaler_x.mean_[idx]) / scaler_x.scale_[idx]
    probe_nn = np.array([np.sqrt(((train_z - q) ** 2).mean(axis=1)).min() for q in probe_z])
    nn_percentile = float((probe_nn < dist[order[0]]).mean() * 100)
    params_all = raw.get_parameters().numpy()
    neighbours = []
    for rank, j in enumerate(order):
        g = train_idx[j]
        neighbours.append({"rank": rank + 1, "rms_distance_z": float(dist[j]),
                           **{n: float(v) for n, v in zip(raw.param_names, params_all[g])}})
    print(f"Nearest training curve: RMS distance {dist[order[0]]:.3f} (z units) -> larger than "
          f"{nn_percentile:.0f}% of validation curves' nearest-neighbour distances")

    # ---- 4) LinReTraCe for both dopant hypotheses --------------------------------------
    forward = {}
    for label, row, acc in (("donor", donor[0], +1), ("acceptor", acceptor[0], -1)):
        p = as_params(row, acc)
        print(f"LinReTraCe [{label}]: {p}")
        forward[label] = (p, compute_curves(p, out_dir / "lrtc", label, n_mpi=args.np))
    T_axis = forward["donor"][1]["T"]
    nn_g = train_idx[order[0]]
    nn_curves = {q: curves[nn_g, raw.curve_names.index(q)].numpy().astype(float) for q in ("L11", "L12")}

    # ---- 5) comparison ------------------------------------------------------------------
    slog = lambda x: np.sign(x) * np.log10(1 + np.abs(x))
    results = {}
    S_meas = None
    if args.seebeck:
        T_S, S_meas = load_seebeck(args.seebeck, args.seebeck_unit)
        inside = (T_S >= T_axis[0]) & (T_S <= T_axis[-1])
        T_S, S_meas = T_S[inside], S_meas[inside]
    candidates = {k: (v[1]["kubo"]["L11"], v[1]["kubo"]["L12"]) for k, v in forward.items()}
    candidates["nearest_training_curve"] = (nn_curves["L11"], nn_curves["L12"])
    for label, (L11, L12) in candidates.items():
        L11_on_cut = L11[idx]
        entry = {"L11_rmse_signedlog10": float(np.sqrt(np.mean((slog(L11_on_cut) - slog(L11_ref)) ** 2))),
                 "L11_max_ratio": float(np.max(np.maximum(L11_on_cut / L11_ref, L11_ref / L11_on_cut)))}
        if S_meas is not None:
            S_pred = interp_logT(T_S, T_axis, seebeck(L11, L12, T_axis))
            entry["S_rmse_uV_per_K"] = float(np.sqrt(np.mean((S_pred - S_meas) ** 2)) * 1e6)
            entry["S_sign_agreement"] = float(np.mean(np.sign(S_pred) == np.sign(S_meas)))
        results[label] = entry

    summary = {
        "model_checkpoint": str(checkpoint),
        "experimental_input": str(args.prepared),
        "temperatures_used_K": [float(T_cut[0]), float(T_cut[-1]), int(len(idx))],
        "P_donor": float(p_donor[0]),
        "P_donor_subwindows_min_max": [float(sub_p.min()), float(sub_p.max())],
        "predictions": {
            label: {
                "params": {n: float(v) for n, v in zip(PARAM_NAMES, vals[0])},
                "outside_training_range": {k: [v[0], list(v[1])] for k, v in forward[label][0].outside_training_range().items()},
                "subwindow_median": {n: float(v) for n, v in zip(PARAM_NAMES, np.median(sub, axis=0))},
                "subwindow_min": {n: float(v) for n, v in zip(PARAM_NAMES, sub.min(axis=0))},
                "subwindow_max": {n: float(v) for n, v in zip(PARAM_NAMES, sub.max(axis=0))},
            }
            for label, vals, sub in (("donor", donor, sub_don), ("acceptor", acceptor, sub_acc))
        },
        "input_zscore_range": [float(z.min()), float(z.max())],
        "nearest_training_curves": neighbours,
        "nearest_distance_percentile_vs_validation": nn_percentile,
        "comparison": results,
    }
    (out_dir / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    np.savez(out_dir / "curves.npz", T=T_axis, T_cut=T_cut, L11_ref_measured=L11_ref,
             **{f"{k}_L11": v[0] for k, v in candidates.items()},
             **{f"{k}_L12": v[1] for k, v in candidates.items()})

    # ---- plots --------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"donor": ("tab:blue", "-"), "acceptor": ("tab:red", "-"), "nearest_training_curve": ("gray", ":")}
    names = {"donor": f"model, donor branch", "acceptor": f"model, acceptor branch",
             "nearest_training_curve": "nearest training curve"}
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
    a = ax[0, 0]
    a.semilogy(exp["T_exp"], exp["L11_ref"], "ko", ms=4, label="measured (ref. cell)")
    for k, (L11, _) in candidates.items():
        a.semilogy(T_axis, L11, color=style[k][0], ls=style[k][1], label=names[k])
    a.axvspan(T_cut[0], T_cut[-1], color="gold", alpha=0.12, label="model input range")
    a.set(xlabel="T [K]", ylabel="L11 = 1/rho  [1/(Ohm m), 1 Å ref. cell]", title="Conductivity: input vs. recomputed",
          xlim=(0, 1000))
    a.legend(fontsize=8)
    a = ax[0, 1]
    if S_meas is not None:
        a.plot(T_S, S_meas * 1e6, "ko", ms=4, label="measured")
    for k, (L11, L12) in candidates.items():
        a.plot(T_axis, seebeck(L11, L12, T_axis) * 1e6, color=style[k][0], ls=style[k][1], label=names[k])
    a.axhline(0, color="k", lw=0.5)
    a.set(xlabel="T [K]", ylabel="S [µV/K]", title="Seebeck: independent check (not a model input)", xlim=(0, 1000))
    a.legend(fontsize=8)
    a = ax[1, 0]
    from src.evaluation.lrtc_forward import TRAINING_RANGES
    for k, sub, full, off in (("donor", sub_don, donor[0], -0.12), ("acceptor", sub_acc, acceptor[0], 0.12)):
        for i, n in enumerate(PARAM_NAMES):
            lo, hi = TRAINING_RANGES[n]
            scale = (lambda v: (np.log10(v) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))) if n in ("gamma", "eweight") \
                else (lambda v: (v - lo) / (hi - lo))
            a.plot(np.full(len(sub), i + off), scale(sub[:, i]), ".", color=style[k][0], alpha=0.4)
            a.plot(i + off, scale(full[i]), "D", color=style[k][0], mec="k", ms=7, label=k if i == 0 else None)
    a.axhspan(0, 1, color="green", alpha=0.07)
    a.set_xticks(range(len(PARAM_NAMES)), PARAM_NAMES)
    a.set(ylabel="position in training range (0..1; log for gamma, eweight)",
          title=f"Predicted parameters (diamond: full window, dots: {w}-pt sub-windows)")
    a.legend(fontsize=8)
    a = ax[1, 1]
    a.plot(T_cut, z, "ko-", ms=3, label="measured curve")
    nn_z = train_z[order[0]]
    a.plot(T_cut, nn_z, color="gray", ls=":", label=f"nearest training curve (RMS {dist[order[0]]:.2f})")
    a.axhspan(-2, 2, color="green", alpha=0.07, label="±2 σ of training data")
    a.set(xlabel="T [K]", ylabel="normalized model input (z-score)", title="Is the measurement inside the training distribution?")
    a.legend(fontsize=8)
    fig.suptitle(f"{args.prepared.stem}: P(donor) = {p_donor[0]:.2f}  |  model {run_dir.name}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "experimental_prediction.png", dpi=110)
    print(f"\nResults: {out_dir}")
    print(yaml.safe_dump({"P_donor": summary["P_donor"], "comparison": results,
                          "params": {k: v["params"] for k, v in summary["predictions"].items()}}, sort_keys=False))


if __name__ == "__main__":
    main()
