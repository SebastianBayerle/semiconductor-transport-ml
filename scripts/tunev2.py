import sys
from pathlib import Path
import argparse
import copy
from datetime import datetime
import math

import torch
import yaml
import optuna
import pytorch_lightning as pl

from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.plugins.environments import LightningEnvironment


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


from src.data.datamodule import TransportDataModule
from src.lightning_modules.regression_module import RegressionModule
from src.models.setmlp import DeepSetsRegressor
from configs.config import load_config


torch.set_float32_matmul_precision("medium")


class BestMetricTracker(pl.Callback):
    """
    Tracks the best value of a Lightning metric over the full training run.
    """

    def __init__(
        self,
        monitor: str = "val_loss",
        mode: str = "min",
    ):
        super().__init__()

        if mode not in {"min", "max"}:
            raise ValueError(
                f"Unknown mode={mode!r}. Choose 'min' or 'max'."
            )

        self.monitor = monitor
        self.mode = mode
        self.best = math.inf if mode == "min" else -math.inf

    def on_validation_epoch_end(
        self,
        trainer,
        pl_module,
    ):
        value = trainer.callback_metrics.get(self.monitor)

        if value is None:
            return

        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()

        value = float(value)

        if self.mode == "min":
            self.best = min(self.best, value)
        else:
            self.best = max(self.best, value)


def parse_hidden_dims(value: str) -> list[int]:
    """
    Convert an Optuna-compatible string such as "256,256,128"
    into [256, 256, 128].
    """
    try:
        hidden_dims = [
            int(dim.strip())
            for dim in value.split(",")
            if dim.strip()
        ]
    except ValueError as exc:
        raise ValueError(
            f"Invalid hidden-dimension specification: {value!r}"
        ) from exc

    if not hidden_dims:
        raise ValueError(
            "At least one hidden dimension must be provided."
        )

    if any(dim <= 0 for dim in hidden_dims):
        raise ValueError(
            f"Hidden dimensions must be positive, got {hidden_dims}."
        )

    return hidden_dims


def suggest_config(
    trial: optuna.Trial,
    base_config: dict,
) -> dict:
    """
    Create one trial configuration from the base configuration.
    """
    config = copy.deepcopy(base_config)

    config.setdefault("model", {})
    config.setdefault("training", {})
    config.setdefault("data", {})

    # --------------------------------------------------
    # Model identity
    # --------------------------------------------------
    config["model"]["type"] = "deepsets_regressor"

    # --------------------------------------------------
    # Optimization hyperparameters
    # --------------------------------------------------
    config["training"]["lr"] = trial.suggest_float(
        "lr",
        1e-5,
        3e-3,
        log=True,
    )

    config["training"]["weight_decay"] = trial.suggest_float(
        "weight_decay",
        1e-8,
        1e-2,
        log=True,
    )

    config["data"]["batch_size"] = trial.suggest_categorical(
        "batch_size",
        [ 512],
    )

    # --------------------------------------------------
    # Point encoder φ
    # --------------------------------------------------
    point_hidden_dims = trial.suggest_categorical(
    "point_hidden_dims",
    [
        "64,64",
        "128,128",
        "256,256",
        "512,512",
        "1024,1024",

        "128,128,128",
        "256,256,256",
        "512,512,512",

        "64,128",
        "128,256",
        "256,512",

        "64,128,256",
        "128,256,512",

        "128,256,512,512,1024",

    ],
)

    config["model"]["point_hidden_dims"] = parse_hidden_dims(
        point_hidden_dims
    )

    # --------------------------------------------------
    # Regression head ρ
    # --------------------------------------------------
    reg_hidden_dims_name = trial.suggest_categorical(
        "reg_hidden_dims",
        [
            "128",
            "256",
            "256,256",
            "256,128",
            "512,256",
            "512,256,128",
            "1024,512,256",
            "1024,512,256,128",
        ],
    )

    config["model"]["reg_hidden_dims"] = parse_hidden_dims(
        reg_hidden_dims_name
    )

    # --------------------------------------------------
    # Remaining model hyperparameters
    # --------------------------------------------------
    config["model"]["activation"] = trial.suggest_categorical(
        "activation",
        ["relu", "gelu", "tanh"],
    )

    config["model"]["dropout"] = trial.suggest_float(
        "dropout",
        0.0,
        0.2,
    )

    config["model"]["pooling"] = trial.suggest_categorical(
        "pooling",
        [ "mean_max"],
    )

    # --------------------------------------------------
    # Tuning-specific training settings
    # --------------------------------------------------
    config["training"]["max_epochs"] = base_config[
        "training"
    ].get(
        "tune_epochs",
        base_config["training"].get("max_epochs", 100),
    )

    config["training"]["monitor"] = "val_loss"
    config["training"]["monitor_mode"] = "min"

    # No checkpoints are needed during tuning.
    config["training"]["save_top_k"] = 0

    return config


def build_model(
    config: dict,
    datamodule: TransportDataModule,
) -> DeepSetsRegressor:
    """
    Construct the Deep Sets model from one trial configuration.
    """
    model_cfg = config["model"]

    return DeepSetsRegressor(
        point_dim=2,
        output_dim=datamodule.output_dim,
        point_hidden_dims=model_cfg["point_hidden_dims"],
        reg_hidden_dims=model_cfg["reg_hidden_dims"],
        activation=model_cfg["activation"],
        dropout=model_cfg["dropout"],
        pooling=model_cfg["pooling"],
    )


def objective(
    trial: optuna.Trial,
    base_config: dict,
    output_root: Path,
) -> float:
    """
    Train and evaluate one Optuna trial.
    """
    config = suggest_config(
        trial=trial,
        base_config=base_config,
    )

    seed = config.get("seed", 42)
    pl.seed_everything(seed, workers=True)

    trial_dir = output_root / f"trial_{trial.number:04d}"
    trial_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the complete effective configuration.
    with open(
        trial_dir / "config.yaml",
        "w",
    ) as file:
        yaml.safe_dump(
            config,
            file,
            sort_keys=False,
        )

    # --------------------------------------------------
    # Data
    # --------------------------------------------------
    datamodule = TransportDataModule(
        config["data"]
    )
    datamodule.setup()

    # Optional sanity check for the set representation.
    train_x = datamodule.train_set.tensors[0]

    if train_x.ndim != 3:
        raise ValueError(
            "DeepSetsRegressor requires input with shape "
            "(N, n_points, point_dim), but the datamodule "
            f"produced {tuple(train_x.shape)}. Make sure "
            "'sample_temperature_points.flatten_output' is false."
        )

    if train_x.shape[-1] != 2:
        raise ValueError(
            "DeepSetsRegressor expects each point to contain "
            "[curve_value, temperature], so the last dimension "
            f"must be 2. Received {tuple(train_x.shape)}."
        )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------
    model = build_model(
        config=config,
        datamodule=datamodule,
    )

    lit_model = RegressionModule(
        model=model,
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )

    # --------------------------------------------------
    # Logging and callbacks
    # --------------------------------------------------
    logger = TensorBoardLogger(
        save_dir=str(trial_dir),
        name="tensorboard",
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=config["training"].get(
            "tune_patience",
            25,
        ),
    )

    best_tracker = BestMetricTracker(
        monitor="val_loss",
        mode="min",
    )

    # --------------------------------------------------
    # Trainer
    # --------------------------------------------------
    trainer = pl.Trainer(
        max_epochs=config["training"]["max_epochs"],
        accelerator=config["training"].get(
            "accelerator",
            "auto",
        ),
        devices=config["training"].get(
            "devices",
            "auto",
        ),
        deterministic=config["training"].get(
            "deterministic",
            True,
        ),
        callbacks=[
            best_tracker,
            early_stopping,
        ],
        logger=logger,
        log_every_n_steps=config["training"].get(
            "log_every_n_steps",
            20,
        ),
        plugins=[LightningEnvironment()],
        enable_checkpointing=False,
        enable_progress_bar=False,
    )

    trainer.fit(
        lit_model,
        datamodule=datamodule,
    )

    if not math.isfinite(best_tracker.best):
        raise RuntimeError(
            "No finite validation loss was recorded during training."
        )

    trial.set_user_attr(
        "trial_dir",
        str(trial_dir),
    )

    trial.set_user_attr(
        "model_type",
        "deepsets_regressor",
    )

    trial.set_user_attr(
        "point_hidden_dims",
        config["model"]["point_hidden_dims"],
    )

    trial.set_user_attr(
        "reg_hidden_dims",
        config["model"]["reg_hidden_dims"],
    )

    return best_tracker.best


def main():
    parser = argparse.ArgumentParser(
        description="Tune DeepSetsRegressor with Optuna."
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the base Deep Sets YAML configuration.",
    )

    parser.add_argument(
        "--n-trials",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--study-name",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    base_config = load_config(args.config)

    study_name = (
        args.study_name
        or "deepsets_tuning"
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_root = (
        Path("tuning_runs")
        / f"{timestamp}_{study_name}"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the unchanged starting configuration as well.
    with open(
        output_root / "base_config.yaml",
        "w",
    ) as file:
        yaml.safe_dump(
            base_config,
            file,
            sort_keys=False,
        )

    storage_path = (
        output_root.resolve() / "study.db"
    )

    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        storage=f"sqlite:///{storage_path}",
        load_if_exists=True,
    )

    study.optimize(
        lambda trial: objective(
            trial=trial,
            base_config=base_config,
            output_root=output_root,
        ),
        n_trials=args.n_trials,
    )

    best_trial = study.best_trial

    print("\nBest trial:")
    print("number:", best_trial.number)
    print("value:", best_trial.value)
    print("params:", best_trial.params)
    print("attrs:", best_trial.user_attrs)

    best_config = suggest_config(
        trial=optuna.trial.FixedTrial(
            best_trial.params
        ),
        base_config=base_config,
    )

    with open(
        output_root / "best_trial.yaml",
        "w",
    ) as file:
        yaml.safe_dump(
            {
                "number": best_trial.number,
                "value": best_trial.value,
                "params": best_trial.params,
                "user_attrs": best_trial.user_attrs,
            },
            file,
            sort_keys=False,
        )

    with open(
        output_root / "best_config.yaml",
        "w",
    ) as file:
        yaml.safe_dump(
            best_config,
            file,
            sort_keys=False,
        )

    print("\nSaved tuning results to:")
    print(output_root)

    print("\nBest reusable configuration:")
    print(output_root / "best_config.yaml")


if __name__ == "__main__":
    main()