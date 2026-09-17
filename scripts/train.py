#!/usr/bin/env python3

import argparse
import shutil
from pathlib import Path
import sys
REPO_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(REPO_ROOT))
from datetime import datetime

import yaml
import joblib
import pytorch_lightning as pl

from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.plugins.environments import LightningEnvironment

from src.data.datamodule import TransportDataModule
from src.models.mlp import MLPRegressor, MLPMeanVariance
from src.models.transformer import SetTransformerRegressor, ConditionalSetTransformer
from src.models.setmlp import DeepSetsRegressor
from src.lightning_modules.regression_module import RegressionModule
from src.lightning_modules.conditional_module import ConditionalRegressionModule
from src.lightning_modules.mve_module import MVEModule
from configs.config import load_config

import torch
torch.set_float32_matmul_precision("medium")



def make_model(config, datamodule):
    model_cfg = config["model"]
    model_type = model_cfg["type"]
    target_type = config["data"]["target"]["type"]
    is_conditional = model_type == "conditional_set_transformer"
    if is_conditional != (target_type == "conditional_parameters"):
        raise ValueError(
            "conditional_set_transformer and target.type=conditional_parameters "
            "must be used together."
        )

    sample_cfg = config["data"].get("sample_temperature_points") or {}
    if sample_cfg.get("strategy") == "contiguous_window":
        representation = sample_cfg.get("representation", "set")
        allowed_models = {
            "set": (
                "deepsets_regressor",
                "set_transformer_regressor",
                "conditional_set_transformer",
            ),
            "masked_mlp": ("mlp_regressor",),
        }
        if representation not in allowed_models:
            raise ValueError(f"Unknown window representation: {representation!r}")
        allowed = allowed_models[representation]
        if model_type not in allowed:
            raise ValueError(
                f"Contiguous-window representation={representation!r} requires "
                f"{' or '.join(allowed)} in this training entry point."
            )

    if model_type == "mlp_regressor":
        return MLPRegressor(
            in_dim=datamodule.input_dim,
            out_dim=datamodule.output_dim,
            hidden_dims=model_cfg.get("hidden_dims", [128, 256, 128]),
            activation=model_cfg.get("activation", "relu"),
            dropout=model_cfg.get("dropout", 0.0),
        )

    if model_type == "mlp_mve":
        return MLPMeanVariance(
            in_dim=datamodule.input_dim,
            out_dim=datamodule.output_dim,
            hidden_dims=model_cfg.get("hidden_dims", [128, 256, 128]),
            activation=model_cfg.get("activation", "relu"),
            dropout=model_cfg.get("dropout", 0.0),
            log_var_min=model_cfg.get("log_var_min", -10.0),
            log_var_max=model_cfg.get("log_var_max", 10.0),
        )

    if model_type == "set_transformer_regressor":
        return SetTransformerRegressor(
            output_dim=datamodule.output_dim,
            point_dim=model_cfg.get("point_dim", 2),
            hidden_dim=model_cfg.get("hidden_dim", 128),
            num_heads=model_cfg.get("num_heads", 4),
            num_layers=model_cfg.get("num_layers", 2),
            feedforward_dim=model_cfg.get("feedforward_dim"),
            dropout=model_cfg.get("dropout", 0.1),
            pooling=model_cfg.get("pooling", "mean_max"),
            activation=model_cfg.get("activation", "gelu"),
            norm_first=model_cfg.get("norm_first", True),
        )

    if model_type == "conditional_set_transformer":
        return ConditionalSetTransformer(
            output_dim=datamodule.output_dim,
            point_dim=model_cfg.get("point_dim", 2),
            hidden_dim=model_cfg.get("hidden_dim", 128),
            num_heads=model_cfg.get("num_heads", 4),
            num_layers=model_cfg.get("num_layers", 2),
            feedforward_dim=model_cfg.get("feedforward_dim"),
            dropout=model_cfg.get("dropout", 0.1),
            pooling=model_cfg.get("pooling", "mean_max"),
            activation=model_cfg.get("activation", "gelu"),
            norm_first=model_cfg.get("norm_first", True),
            head_hidden_dim=model_cfg.get("head_hidden_dim"),
        )

    if model_type == "deepsets_regressor":
        return DeepSetsRegressor(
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

    raise ValueError(f"Unknown model type: {model_type}")


def make_lightning_module(config, model):
    model_type = config["model"]["type"]
    train_cfg = config["training"]

    if model_type in {
        "mlp_regressor",
        "deepsets_regressor",
        "set_transformer_regressor",
    }:
        return RegressionModule(
            model=model,
            lr=train_cfg.get("lr", 1e-3),
            weight_decay=train_cfg.get("weight_decay", 0.0),
            exclude_bias_and_norm_from_weight_decay=(model_type == "set_transformer_regressor"),
        )

    if model_type == "conditional_set_transformer":
        return ConditionalRegressionModule(
            model=model,
            lr=train_cfg.get("lr", 1e-3),
            weight_decay=train_cfg.get("weight_decay", 0.0),
            classification_loss_weight=train_cfg.get("classification_loss_weight", 1.0),
            regression_loss_weight=train_cfg.get("regression_loss_weight", 1.0),
            exclude_bias_and_norm_from_weight_decay=True,
        )

    if model_type == "mlp_mve":
        return MVEModule(
            model=model,
            lr=train_cfg.get("lr", 1e-3),
            mean_weight_decay=train_cfg.get("mean_weight_decay", 0.0),
            var_weight_decay = train_cfg.get("var_weight_decay",0.0),
            mean_epochs=train_cfg.get("mean_epochs", 250),
            variance_epochs=train_cfg.get("variance_epochs", 250),
            joint_training=train_cfg.get("joint_training", False),
        )

    raise ValueError(f"Unknown model type: {model_type}")


def make_run_dir(config_path, config):
    run_root = Path(config.get("run_root", "runs"))
    experiment_name = config.get("experiment_name", Path(config_path).stem)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    run_dir = run_root / f"{timestamp}_{experiment_name}"
    run_dir.mkdir(parents=True, exist_ok=False)

    return run_dir


def save_artifacts(run_dir, config_path, config, datamodule):
    # Save config copy
    shutil.copy(config_path, run_dir / "config.yaml")

    # Save split indices
    joblib.dump(
        {
            "train_idx": datamodule.train_idx,
            "val_idx": datamodule.val_idx,
            "test_idx": datamodule.test_idx,
        },
        run_dir / "split_indices.pkl",
    )

    # Save scalers
    joblib.dump(
        {
            "scaler_X": datamodule.scaler_X,
            "scaler_Y": datamodule.scaler_Y,
        },
        run_dir / "scalers.pkl",
    )

    # Save basic metadata
    metadata = {
        "input_dim": datamodule.input_dim,
        "output_dim": datamodule.output_dim,
        "n_train": datamodule.n_train,
        "n_val": datamodule.n_val,
        "n_test": datamodule.n_test,
        "input_spec": getattr(datamodule, "input_spec", None),
        "target_spec": getattr(datamodule, "target_spec", None),
        "filters": getattr(datamodule, "filters", None),
        "sample_temperature_points": config["data"].get("sample_temperature_points"),
    }

    with open(run_dir / "metadata.yaml", "w") as f:
        yaml.safe_dump(metadata, f, sort_keys=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        metavar="CHECKPOINT",
        help=(
            "Resume a trusted full Lightning checkpoint (e.g. checkpoints/last.ckpt), "
            "including optimizer and epoch/step state. max_epochs is the total target, "
            "not additional epochs. Outputs go to a new run directory."
        ),
    )
    args = parser.parse_args()
    resume_path = args.resume.expanduser().resolve() if args.resume is not None else None
    if resume_path is not None and not resume_path.is_file():
        parser.error(f"Resume checkpoint does not exist: {resume_path}")

    config_path = Path(args.config)
    config = load_config(config_path)

    seed = config.get("seed", 42)
    pl.seed_everything(seed, workers=True)

    run_dir = make_run_dir(config_path, config)
    datamodule = TransportDataModule(config["data"])
    datamodule.setup()

    print("Data ready")
    print("input_dim:", datamodule.input_dim)
    print("output_dim:", datamodule.output_dim)
    print("train:", datamodule.n_train)
    print("val:", datamodule.n_val)
    print("test:", datamodule.n_test)
    model = make_model(config, datamodule)
    lit_model = make_lightning_module(config, model)
    logger = TensorBoardLogger(
        save_dir=str(run_dir),
        name="tensorboard",
    )

    monitor = config["training"].get("monitor", "val_loss")
    monitor_mode = config["training"].get("monitor_mode", "min")
    checkpoint_filename = f"epoch={{epoch:03d}}-{monitor}={{{monitor}:.6f}}"
    checkpoint_callback = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        filename=checkpoint_filename,
        monitor=monitor,
        mode=monitor_mode,
        save_top_k=config["training"].get("save_top_k", 1),
        save_last=True,
        auto_insert_metric_name=False,
    )
    callbacks = [checkpoint_callback]

    if config["training"].get("early_stopping", False):
        callbacks.append(
            EarlyStopping(
                monitor=config["training"].get("monitor", "val_loss"),
                mode=config["training"].get("monitor_mode", "min"),
                patience=config["training"].get("patience", 50),
            )
        )

    # --------------------------------------------------
    # Trainer
    # --------------------------------------------------
    trainer = pl.Trainer(
        max_epochs=config["training"].get("max_epochs", 500),
        accelerator=config["training"].get("accelerator", "auto"),
        devices=config["training"].get("devices", "auto"),
        deterministic=config["training"].get("deterministic", True),
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=config["training"].get("log_every_n_steps", 20),
        plugins=[LightningEnvironment()],
    )

    # --------------------------------------------------
    # Save preprocessing/scaler/split info before training
    # --------------------------------------------------
    save_artifacts(run_dir, config_path, config, datamodule)

    # --------------------------------------------------
    # Train
    # --------------------------------------------------
    if resume_path is not None:
        print(f"Resuming training state from: {resume_path}")
        print("max_epochs is the total target; online sampling RNG is not restored exactly.")
        with (run_dir / "resume.yaml").open("w") as file:
            yaml.safe_dump({"checkpoint": str(resume_path)}, file)
    trainer.fit(
        lit_model,
        datamodule=datamodule,
        ckpt_path=str(resume_path) if resume_path is not None else None,
    )

    # --------------------------------------------------
    # Validate/test best checkpoint
    # --------------------------------------------------
    val_metrics = trainer.validate(
        lit_model,
        datamodule=datamodule,
        ckpt_path="best",
    )

    test_metrics = trainer.test(
        lit_model,
        datamodule=datamodule,
        ckpt_path="best",
    )

    with open(run_dir / "final_metrics.yaml", "w") as f:
        yaml.safe_dump(
            {
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "best_checkpoint": checkpoint_callback.best_model_path,
            },
            f,
            sort_keys=False,
        )

    print("\nTraining finished.")
    print("Run directory:", run_dir)
    print("Best checkpoint:", checkpoint_callback.best_model_path)


if __name__ == "__main__":
    main()
