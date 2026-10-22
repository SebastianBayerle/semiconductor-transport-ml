import numpy as np
import torch
import torch.nn as nn
import pandas as pd

import sys
from pathlib import Path
import json
import os
import torch
import time
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn import preprocessing
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np 
import torch.nn as nn 
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

from pathlib import Path

def get_best_checkpoint(run_dir):
    ckpt_dir = Path(run_dir) / "checkpoints"

    ckpts = sorted(ckpt_dir.glob("*.ckpt"))

    best_ckpts = [p for p in ckpts if p.name != "last.ckpt"]

    if len(best_ckpts) == 0:
        raise FileNotFoundError(f"No best checkpoint found in {ckpt_dir}")

    if len(best_ckpts) > 1:
        print("Warning: multiple non-last checkpoints found. Using newest one:")
        for p in best_ckpts:
            print(" ", p.name)

    return sorted(best_ckpts, key=lambda p: p.stat().st_mtime, reverse=True)[0]

PROJECT_ROOT = Path("/gpfs/data/fs72205/sbayerle/ML/LuttingerWard_from_ML/sophisticated_code")
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.append(str(PROJECT_ROOT))
sys.path.append(str(SRC_ROOT))

PROJECT_ROOT = Path.cwd() 
sys.path.append(str(PROJECT_ROOT))
print(PROJECT_ROOT)
from configs.config import load_config
from src.data.datamodule import TransportDataModule
from src.models.mlp import MLPRegressor, MLPMeanVariance
from src.models.setmlp import DeepSetsRegressor
from src.lightning_modules.regression_module import RegressionModule
from src.data.preprocessing import sample_curve_with_temperature 



config = load_config("configs/train/mlp_regression_l11_pos.yaml")
datamodule = TransportDataModule(config["data"])
datamodule.setup()

config = load_config("runs/20260725_113216_setmlp_reg_l11_to_params_temp_sampled/config.yaml")
if config["model"]["type"] == "deepsets_regressor":
    model_cfg = config["model"]
    model = DeepSetsRegressor(
            point_dim=2,
            output_dim=datamodule.output_dim,
            point_hidden_dims=model_cfg.get(
                "point_hidden_dims",
                [128, 128, 128],
            ),
            reg_hidden_dims=model_cfg.get(
                "reg_hidden_dims",
                [256, 128],
            ),
            activation=model_cfg.get("activation", "relu"),
            dropout=model_cfg.get("dropout", 0.0),
            pooling=model_cfg.get("pooling", "mean_max"),
        )
    run_dir = PROJECT_ROOT/"runs/20260725_113216_setmlp_reg_l11_to_params_temp_sampled"
    ckpt_path = get_best_checkpoint(run_dir)
    lit_model = RegressionModule.load_from_checkpoint(
        ckpt_path,
        model=model,
        lr=config["training"].get("lr", 1e-3),
        weight_decay=config["training"].get("weight_decay", 0.0),
    
    )

lit_model.eval()


def sample_curve_with_temperature_range(
    X,
    tempaxis,
    n_points,
    temp_min=82.0,
    temp_max=630.0,
    seed=42,
    flatten_output=False,
):
    """
    Randomly sample n_points only from a restricted temperature range.

    Crucially, temperature normalization still uses the complete original
    temperature axis, ensuring consistency with training.
    """
    if X.ndim != 2:
        raise ValueError(
            f"Expected X with shape (N, T), got {tuple(X.shape)}."
        )

    N, T = X.shape

    temp_raw = torch.as_tensor(
        tempaxis,
        dtype=X.dtype,
        device=X.device,
    )

    if temp_raw.ndim != 1 or len(temp_raw) != T:
        raise ValueError(
            f"tempaxis must have shape ({T},), "
            f"but got {tuple(temp_raw.shape)}."
        )

    # Normalize using all 100 temperatures.
    temp_normalized = torch.log10(temp_raw)
    temp_normalized = (
        temp_normalized - temp_normalized.mean()
    ) / temp_normalized.std()

    valid_mask = (
        (temp_raw > temp_min)
        & (temp_raw < temp_max)
    )

    valid_indices = torch.nonzero(
        valid_mask,
        as_tuple=False,
    ).squeeze(1)

    n_valid = valid_indices.numel()

    if n_valid == 0:
        raise ValueError(
            f"No temperature points satisfy "
            f"{temp_min} < T < {temp_max}."
        )

    if n_points > n_valid:
        raise ValueError(
            f"Requested {n_points} points, but only {n_valid} points "
            f"satisfy {temp_min} < T < {temp_max}."
        )

    generator = torch.Generator(device=X.device)
    generator.manual_seed(seed)

    random_values = torch.rand(
        N,
        n_valid,
        generator=generator,
        device=X.device,
    )

    # Indices relative to valid_indices.
    local_indices = random_values.argsort(dim=1)[:, :n_points]

    # Map back to positions on the complete 100-point temperature axis.
    indices = valid_indices[local_indices]
    indices = indices.sort(dim=1).values

    sampled_curve = torch.gather(
        X,
        dim=1,
        index=indices,
    )

    sampled_temp = torch.gather(
        temp_normalized.unsqueeze(0).expand(N, -1),
        dim=1,
        index=indices,
    )

    curve_tensor = torch.stack(
        [sampled_curve, sampled_temp],
        dim=-1,
    )

    if flatten_output:
        return curve_tensor.reshape(N, -1)

    return curve_tensor





# ============================================================
# Evaluation setup
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

lit_model = lit_model.to(device).eval()

# This datamodule must contain the complete 100-point L11 curves.
X_val_full = datamodule.val_set.tensors[0].to(device)
y_val = datamodule.val_set.tensors[1].to(device)

tempaxis = datamodule.get_tempaxis()

tempaxis_tensor = torch.as_tensor(
    tempaxis,
    dtype=X_val_full.dtype,
    device=device,
)

temp_mask = (
    (tempaxis_tensor > 82.0)
    & (tempaxis_tensor < 630.0)
)

n_points_in_range = int(temp_mask.sum().item())

print(f"Full temperature points: {len(tempaxis_tensor)}")
print(f"Points with 82 < T < 630: {n_points_in_range}")

if n_points_in_range != 38:
    print(
        "Warning: expected 38 points in the restricted range, "
        f"but found {n_points_in_range}."
    )


# ============================================================
# Construct the four validation inputs
# ============================================================

# 1. 25 uniformly sampled points from all 100 temperatures.
X_25_uniform_full = sample_curve_with_temperature(
    X_val_full,
    tempaxis,
    n_points=25,
    seed=42,
    flatten_output=False,
)

# 2. 25 sampled points from the 38 temperatures in 82–630 K.
X_25_restricted = sample_curve_with_temperature_range(
    X_val_full,
    tempaxis,
    n_points=25,
    temp_min=82.0,
    temp_max=630.0,
    seed=42,
    flatten_output=False,
)

# 3. 38 uniformly sampled points from all 100 temperatures.
X_38_uniform_full = sample_curve_with_temperature(
    X_val_full,
    tempaxis,
    n_points=38,
    seed=42,
    flatten_output=False,
)

# 4. All 38 points in the range 82–630 K.
X_38_complete_restricted = sample_curve_with_temperature_range(
    X_val_full,
    tempaxis,
    n_points=38,
    temp_min=82.0,
    temp_max=630.0,
    flatten_output=False,
)


# ============================================================
# Input sanity checks
# ============================================================

inputs = {
    "25 uniform full range": X_25_uniform_full,
    "25 restricted range": X_25_restricted,
    "38 uniform full range": X_38_uniform_full,
    "38 complete restricted range": X_38_complete_restricted,
}

print("\nInput shapes and normalized-temperature ranges")
print("-" * 80)

for name, tensor in inputs.items():
    print(
        f"{name:32s} "
        f"shape={str(tuple(tensor.shape)):18s} "
        f"T_norm=[{tensor[..., 1].min().item(): .4f}, "
        f"{tensor[..., 1].max().item(): .4f}]"
    )


# ============================================================
# Model evaluation
# ============================================================

criterion = nn.MSELoss()

predictions = {}
overall_losses = {}
per_parameter_losses = {}

with torch.inference_mode():
    for name, model_input in inputs.items():
        prediction = lit_model(model_input)

        predictions[name] = prediction

        overall_losses[name] = criterion(
            prediction,
            y_val,
        ).item()

        per_parameter_losses[name] = (
            (prediction - y_val) ** 2
        ).mean(dim=0).cpu().numpy()


# ============================================================
# Print overall results
# ============================================================

print("\n" + "=" * 80)
print("OVERALL VALIDATION MSE")
print("=" * 80)

baseline_loss = overall_losses["25 uniform full range"]

for name, value in overall_losses.items():
    relative_loss = value / baseline_loss

    print(
        f"{name:32s} "
        f"MSE={value:.6f}    "
        f"relative={relative_loss:.2f}x"
    )


# ============================================================
# Per-parameter results
# ============================================================

param_names = [
    "t",
    "alpha",
    "delta",
    "gamma",
    "eposs",
    "eweight",
]

results_rows = []

for condition_name in inputs:
    row = {
        "sampling_condition": condition_name,
        "overall_mse": overall_losses[condition_name],
        "relative_to_25_uniform": (
            overall_losses[condition_name] / baseline_loss
        ),
    }

    for parameter_index, parameter_name in enumerate(param_names):
        row[f"mse_{parameter_name}"] = (
            per_parameter_losses[condition_name][parameter_index]
        )

    results_rows.append(row)

results_df = pd.DataFrame(results_rows)

print("\n" + "=" * 80)
print("PER-PARAMETER VALIDATION MSE")
print("=" * 80)

print(
    results_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}",
    )
)


# ============================================================
# Save results for later use in the thesis
# ============================================================

output_path = Path(
    "deepsets_temperature_sampling_comparison.csv"
)

results_df.to_csv(
    output_path,
    index=False,
)

print(f"\nSaved results to: {output_path.resolve()}")