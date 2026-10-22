      #!/usr/bin/env python3

import sys
from pathlib import Path
import argparse
import yaml

import numpy as np
import torch
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.datamodule import TransportDataModule
from src.models.mlp import MLPRegressor
from src.lightning_modules.regression_module import RegressionModule


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_regressor_from_config(config, datamodule, checkpoint_path):
    model_cfg = config["model"]

    model = MLPRegressor(
        in_dim=datamodule.input_dim,
        out_dim=datamodule.output_dim,
        hidden_dims=model_cfg.get("hidden_dims", [128, 256, 128]),
        activation=model_cfg.get("activation", "relu"),
        dropout=model_cfg.get("dropout", 0.0),
    )

    lit_model = RegressionModule.load_from_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        lr=config["training"].get("lr", 1e-3),
        weight_decay=config["training"].get("weight_decay", 0.0),
    )

    return lit_model

def resolve_checkpoint_path(checkpoint_path):
    """
    Accept either:
      - a direct .ckpt file
      - a checkpoint directory

    If a directory is given:
      1. prefer last.ckpt if it exists
      2. otherwise use the newest *.ckpt file
    """
    checkpoint_path = Path(checkpoint_path)

    if checkpoint_path.is_file():
        return checkpoint_path

    if checkpoint_path.is_dir():
        last_ckpt = checkpoint_path / "last.ckpt"

        if last_ckpt.exists():
            return last_ckpt

        ckpts = sorted(
            checkpoint_path.glob("*.ckpt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        if len(ckpts) == 0:
            raise FileNotFoundError(
                f"No .ckpt files found in checkpoint directory: {checkpoint_path}"
            )

        return ckpts[0]

    raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")

def collect_predictions(lit_model, dataloader, device):
    lit_model.eval()

    y_true_all = []
    y_pred_all = []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)

            pred = lit_model(x)

            y_true_all.append(y.detach().cpu())
            y_pred_all.append(pred.detach().cpu())

    Y_true = torch.cat(y_true_all, dim=0).numpy()
    Y_pred = torch.cat(y_pred_all, dim=0).numpy()

    return Y_true, Y_pred


def maybe_inverse_transform_y(Y_true, Y_pred, datamodule):
    """
    Undo StandardScaler for targets if normalize_y=True.
    This does not undo log transforms. For L12 curve-to-curve this is usually fine.
    """
    if datamodule.scaler_Y is None:
        return Y_true, Y_pred

    Y_true_inv = datamodule.scaler_Y.inverse_transform(Y_true)
    Y_pred_inv = datamodule.scaler_Y.inverse_transform(Y_pred)

    return Y_true_inv, Y_pred_inv


def plot_samples(Y_true, Y_pred, n_samples, outpath, seed=42):
    rng = np.random.default_rng(seed)

    n_total = len(Y_true)
    sample_idx = rng.choice(n_total, size=min(n_samples, n_total), replace=False)

    x_axis = np.arange(Y_true.shape[1])

    n_cols = 2
    n_rows = int(np.ceil(len(sample_idx) / n_cols))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(10, 3.2 * n_rows),
        squeeze=False,
    )

    for ax, idx in zip(axes.ravel(), sample_idx):
        ax.plot(x_axis, Y_true[idx], label="target L12")
        ax.plot(x_axis, Y_pred[idx], label="predicted L12", linestyle="--")

        mse = np.mean((Y_true[idx] - Y_pred[idx]) ** 2)
        mae = np.mean(np.abs(Y_true[idx] - Y_pred[idx]))

        ax.set_title(f"test sample {idx} | MAE={mae:.3e}, MSE={mse:.3e}")
        ax.set_xlabel("curve index")
        ax.set_ylabel("L12")
        ax.grid(True)
        ax.legend()

    for ax in axes.ravel()[len(sample_idx):]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config.yaml used for training.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained regression checkpoint.",
    )
    parser.add_argument(
        "--outpath",
        type=str,
        default=None,
        help="Where to save the plot.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=8,
        help="Number of test curves to plot.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for selecting plotted samples.",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    if config["model"]["type"] != "mlp_regressor":
        raise ValueError(
            f"This script expects model.type='mlp_regressor', "
            f"got {config['model']['type']}"
        )

    torch.set_float32_matmul_precision("medium")

    datamodule = TransportDataModule(config["data"])
    datamodule.setup()

    checkpoint_path = resolve_checkpoint_path(args.checkpoint)

    print("Using checkpoint:")
    print(checkpoint_path)
    
    lit_model = build_regressor_from_config(
        config=config,
        datamodule=datamodule,
        checkpoint_path=checkpoint_path,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lit_model = lit_model.to(device)

    Y_true, Y_pred = collect_predictions(
        lit_model=lit_model,
        dataloader=datamodule.test_dataloader(),
        device=device,
    )

    Y_true, Y_pred = maybe_inverse_transform_y(Y_true, Y_pred, datamodule)

    if args.outpath is None:
        outdir = checkpoint_path.parents[1] / "diagnostics"
        outdir.mkdir(parents=True, exist_ok=True)
        outpath = outdir / "l12_curve_predictions.png"
    else:
        outpath = Path(args.outpath)
        outpath.parent.mkdir(parents=True, exist_ok=True)

    plot_samples(
        Y_true=Y_true,
        Y_pred=Y_pred,
        n_samples=args.n_samples,
        outpath=outpath,
        seed=args.seed,
    )

    print("Saved plot to:")
    print(outpath)


if __name__ == "__main__":
    main()
