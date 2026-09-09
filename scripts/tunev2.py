#!/usr/bin/env python3
"""Tune Deep Sets using a base training YAML and a separate tuning YAML.

Example:
    python scripts/tunev2.py --tuning-config configs/tune_deepsets_normal_windows.yaml
"""

import argparse
import copy
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import optuna
import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.plugins.environments import LightningEnvironment

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from configs.config import load_config
from src.data.datamodule import TransportDataModule
from src.lightning_modules.regression_module import RegressionModule
from src.models.setmlp import DeepSetsRegressor


torch.set_float32_matmul_precision("medium")

# Keep the prediction task, splits, and validation inputs identical across trials.
SEARCHABLE_FIELDS = {
    "training.lr", "training.weight_decay", "data.batch_size",
    "model.point_hidden_dims", "model.reg_hidden_dims", "model.activation",
    "model.dropout", "model.pooling",
}
TRAINING_OPTIONS = {
    "max_epochs", "max_steps", "early_stopping", "patience", "min_delta",
    "accelerator", "devices", "deterministic", "log_every_n_steps",
    "gradient_clip_val",
}
STUDY_OPTIONS = {"name", "n_trials", "seed", "sampler", "output_root", "timeout_seconds"}


class BestMetricTracker(pl.Callback):
    """Track completed validation passes, excluding Lightning's sanity check."""

    def __init__(self, monitor="val_loss", mode="min"):
        super().__init__()
        if mode not in {"min", "max"}:
            raise ValueError("Metric mode must be 'min' or 'max'.")
        self.monitor = monitor
        self.mode = mode
        self.best = math.inf if mode == "min" else -math.inf
        self.best_epoch = None
        self.best_step = None
        self.last_validated_step = None

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        value = trainer.callback_metrics.get(self.monitor)
        if value is None:
            return
        self.last_validated_step = int(trainer.global_step)
        value = float(value.detach().cpu().item()) if torch.is_tensor(value) else float(value)
        improved = value < self.best if self.mode == "min" else value > self.best
        if math.isfinite(value) and improved:
            self.best = value
            self.best_epoch = int(trainer.current_epoch)
            self.best_step = int(trainer.global_step)


def parse_hidden_dims(value):
    """Accept native YAML lists or legacy comma-separated architecture strings."""
    if isinstance(value, str):
        try:
            value = [int(dim.strip()) for dim in value.split(",")]
        except ValueError as exc:
            raise ValueError(f"Invalid hidden dimensions: {value!r}") from exc
    if not isinstance(value, list) or not value or any(
        isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in value
    ):
        raise ValueError(f"Hidden dimensions must be a nonempty list of positive integers: {value!r}")
    return value


def make_distribution(path, spec):
    """Validate a YAML search specification and build an Optuna distribution."""
    if not isinstance(spec, dict):
        raise ValueError(f"Search specification for {path} must be a mapping.")
    kind = spec.get("type")
    allowed = {
        "float": {"type", "low", "high", "log", "step"},
        "int": {"type", "low", "high", "log", "step"},
        "categorical": {"type", "choices"},
        "fixed": {"type", "value"},
    }
    if kind not in allowed or set(spec) - allowed[kind]:
        raise ValueError(f"Invalid search type or fields for {path}: {spec}")
    if path.endswith("hidden_dims") and kind not in {"fixed", "categorical"}:
        raise ValueError(f"{path} requires categorical architecture choices or a fixed value.")
    if kind == "fixed":
        if "value" not in spec:
            raise ValueError(f"{path}: fixed specifications require value.")
        if path.endswith("hidden_dims"):
            parse_hidden_dims(spec["value"])
        return None
    if kind == "categorical":
        choices = spec.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"{path}: choices must be a nonempty list.")
        if path.endswith("hidden_dims"):
            # Optuna storage supports scalar categories, not nested lists.
            choices = [json.dumps(parse_hidden_dims(value)) for value in choices]
        elif any(
            not (value is None or isinstance(value, (str, int, float, bool)))
            or (isinstance(value, float) and not math.isfinite(value))
            for value in choices
        ):
            raise ValueError(f"{path}: categorical choices must be finite scalar values.")
        return optuna.distributions.CategoricalDistribution(choices)
    if "low" not in spec or "high" not in spec:
        raise ValueError(f"{path}: numeric search specifications require low and high.")
    if "log" in spec and not isinstance(spec["log"], bool):
        raise ValueError(f"{path}: log must be a YAML boolean.")
    if any(isinstance(spec[key], bool) for key in ("low", "high", "step") if key in spec):
        raise ValueError(f"{path}: numeric bounds/steps must not be booleans.")
    if kind == "int" and any(
        not isinstance(spec[key], int) for key in ("low", "high", "step") if key in spec
    ):
        raise ValueError(f"{path}: integer bounds and steps must be integers.")
    if any(
        not math.isfinite(float(spec[key]))
        for key in ("low", "high", "step") if key in spec
    ):
        raise ValueError(f"{path}: numeric bounds and steps must be finite.")
    if kind == "float":
        return optuna.distributions.FloatDistribution(
            low=float(spec["low"]), high=float(spec["high"]),
            log=spec.get("log", False),
            step=float(spec["step"]) if "step" in spec else None,
        )
    return optuna.distributions.IntDistribution(
        low=spec["low"], high=spec["high"],
        log=spec.get("log", False), step=spec.get("step", 1),
    )


def suggest_value(trial, path, spec):
    distribution = make_distribution(path, spec)
    if distribution is None:
        value = copy.deepcopy(spec["value"])
    elif isinstance(distribution, optuna.distributions.CategoricalDistribution):
        value = trial.suggest_categorical(path, distribution.choices)
        if path.endswith("hidden_dims"):
            value = json.loads(value)
    elif isinstance(distribution, optuna.distributions.FloatDistribution):
        value = trial.suggest_float(
            path, distribution.low, distribution.high,
            log=distribution.log, step=distribution.step,
        )
    else:
        value = trial.suggest_int(
            path, distribution.low, distribution.high,
            log=distribution.log, step=distribution.step,
        )
    return parse_hidden_dims(value) if path.endswith("hidden_dims") else value


def suggest_config(trial, base_config, tuning_config, *, for_tuning=True):
    """Only listed fields change; everything else is inherited from the base YAML.

    for_tuning=False exports the winning hyperparameters with the BASE training
    budget/checkpoint settings, not the shorter/no-checkpoint tuning settings.
    """
    config = copy.deepcopy(base_config)
    config["data"].setdefault("seed", config.get("seed", 42))
    if for_tuning:
        config["training"].update(tuning_config.get("training", {}))
    for path, spec in tuning_config["search_space"].items():
        if path not in SEARCHABLE_FIELDS:
            raise ValueError(f"Unsupported search field: {path}. Allowed: {sorted(SEARCHABLE_FIELDS)}")
        section, key = path.split(".")
        config[section][key] = suggest_value(trial, path, spec)
    config["training"]["monitor"] = "val_loss"
    config["training"]["monitor_mode"] = "min"
    if for_tuning:
        config["training"]["save_top_k"] = 0
    return config


def validate_tuning_config(base_config, tuning_config):
    if base_config.get("model", {}).get("type") != "deepsets_regressor":
        raise ValueError("The base configuration must use model.type: deepsets_regressor.")
    for section in ("data", "model", "training"):
        if not isinstance(base_config.get(section), dict):
            raise ValueError(f"Base configuration requires a {section} mapping.")
    unknown = set(tuning_config) - {"base_config", "study", "training", "search_space"}
    if unknown:
        raise ValueError(f"Unknown tuning configuration fields: {sorted(unknown)}")
    space = tuning_config.get("search_space")
    if not isinstance(space, dict) or not space:
        raise ValueError("Tuning configuration requires a nonempty search_space mapping.")
    for path, spec in space.items():
        if path not in SEARCHABLE_FIELDS:
            raise ValueError(f"Unsupported search field: {path}. Allowed: {sorted(SEARCHABLE_FIELDS)}")
        make_distribution(path, spec)
    study = tuning_config.get("study", {})
    training = tuning_config.get("training", {})
    for label, values, allowed in (
        ("study", study, STUDY_OPTIONS), ("training", training, TRAINING_OPTIONS),
    ):
        if not isinstance(values, dict) or set(values) - allowed:
            raise ValueError(f"Invalid {label} settings; allowed fields: {sorted(allowed)}")
    if isinstance(study.get("n_trials"), bool) or not isinstance(study.get("n_trials"), int) or study["n_trials"] < 1:
        raise ValueError("study.n_trials must be a positive integer.")
    if study.get("sampler", "tpe") not in {"tpe", "random"}:
        raise ValueError("study.sampler must be tpe or random.")
    timeout = study.get("timeout_seconds")
    if timeout is not None and (not math.isfinite(float(timeout)) or float(timeout) <= 0):
        raise ValueError("study.timeout_seconds must be positive and finite, or null.")
    effective_training = {**base_config["training"], **training}
    for key in ("max_epochs", "max_steps"):
        value = effective_training.get(key, -1)
        if isinstance(value, bool) or not isinstance(value, int) or (value != -1 and value < 1):
            raise ValueError(f"training.{key} must be a positive integer or -1.")
    if all(effective_training.get(key, -1) == -1 for key in ("max_epochs", "max_steps")):
        raise ValueError("Set at least one finite training budget: max_epochs or max_steps.")
    if "early_stopping" in effective_training and not isinstance(effective_training["early_stopping"], bool):
        raise ValueError("training.early_stopping must be a YAML boolean.")


def validate_set_input(datamodule):
    """Check what the MODEL sees, not just the stored full-curve tensor."""
    if not len(datamodule.train_set) or not len(datamodule.val_set):
        raise ValueError("Tuning requires nonempty training and validation splits.")
    train_x = datamodule.train_set.tensors[0]
    if datamodule.train_collator is not None:
        # Probe a copy so validation does not advance the actual training RNG.
        collator = copy.deepcopy(datamodule.train_collator)
        train_x, _ = collator([datamodule.train_set[i] for i in range(min(2, len(datamodule.train_set)))])
    for split, x in (("training", train_x), ("validation", datamodule.val_set.tensors[0])):
        if x.ndim != 3 or x.shape[-1] != 2:
            raise ValueError(
                f"Deep Sets requires {split} batches shaped (N, n_points, 2), "
                f"got {tuple(x.shape)}. Enable temperature sampling with flatten_output: false."
            )


def build_model(config, datamodule):
    model_cfg = config["model"]
    return DeepSetsRegressor(
        point_dim=2, output_dim=datamodule.output_dim,
        point_hidden_dims=model_cfg["point_hidden_dims"],
        reg_hidden_dims=model_cfg["reg_hidden_dims"],
        activation=model_cfg.get("activation", "relu"),
        dropout=model_cfg.get("dropout", 0.0),
        pooling=model_cfg.get("pooling", "mean_max"),
    )


def save_yaml(path, value):
    with Path(path).open("w") as file:
        yaml.safe_dump(value, file, sort_keys=False)


def objective(trial, base_config, tuning_config, output_root):
    config = suggest_config(trial, base_config, tuning_config)
    train_cfg = config["training"]
    pl.seed_everything(config.get("seed", 42), workers=True)
    trial_dir = output_root / f"trial_{trial.number:04d}"
    trial_dir.mkdir(parents=True, exist_ok=False)
    save_yaml(trial_dir / "config.yaml", config)
    trial.set_user_attr("trial_dir", str(trial_dir))

    datamodule = TransportDataModule(config["data"])
    datamodule.setup()
    validate_set_input(datamodule)
    model = build_model(config, datamodule)
    trial.set_user_attr("n_parameters", sum(p.numel() for p in model.parameters()))
    lit_model = RegressionModule(
        model=model, lr=train_cfg["lr"], weight_decay=train_cfg.get("weight_decay", 0.0),
    )
    best_tracker = BestMetricTracker()
    callbacks = [best_tracker]
    if train_cfg.get("early_stopping", False):
        callbacks.append(EarlyStopping(
            monitor="val_loss", mode="min", patience=train_cfg.get("patience", 25),
            min_delta=train_cfg.get("min_delta", 0.0),
        ))
    trainer = pl.Trainer(
        max_epochs=train_cfg.get("max_epochs", -1),
        max_steps=train_cfg.get("max_steps", -1),
        accelerator=train_cfg.get("accelerator", "auto"),
        devices=train_cfg.get("devices", "auto"),
        deterministic=train_cfg.get("deterministic", True),
        gradient_clip_val=train_cfg.get("gradient_clip_val", 0.0),
        callbacks=callbacks,
        logger=TensorBoardLogger(save_dir=str(trial_dir), name="tensorboard"),
        log_every_n_steps=train_cfg.get("log_every_n_steps", 20),
        plugins=[LightningEnvironment()],
        enable_checkpointing=False, enable_progress_bar=False,
        enable_model_summary=False, num_sanity_val_steps=0,
    )
    trainer.fit(lit_model, datamodule=datamodule)
    # A max_steps cutoff can land mid-epoch, before Lightning's scheduled
    # validation. Evaluate those final weights without rebuilding/reseeding data.
    if best_tracker.last_validated_step != trainer.global_step:
        trainer.validate(lit_model, dataloaders=datamodule.val_dataloader(), verbose=False)
    if not math.isfinite(best_tracker.best):
        raise RuntimeError("No finite validation loss was recorded during training.")
    for key, value in {
        "model_type": "deepsets_regressor",
        "point_hidden_dims": config["model"]["point_hidden_dims"],
        "reg_hidden_dims": config["model"]["reg_hidden_dims"],
        "optimizer_steps": int(trainer.global_step),
        "best_epoch": best_tracker.best_epoch,
        "best_step": best_tracker.best_step,
    }.items():
        trial.set_user_attr(key, value)
    save_yaml(trial_dir / "metrics.yaml", {"best_val_loss": best_tracker.best, **trial.user_attrs})
    return best_tracker.best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning-config", required=True, help="YAML containing base_config, study, training and search_space.")
    parser.add_argument("--config", help="Optional base training YAML override (relative to the current directory).")
    parser.add_argument("--n-trials", type=int, help="Override study.n_trials.")
    parser.add_argument("--study-name", help="Override study.name.")
    args = parser.parse_args(argv)

    tuning_path = Path(args.tuning_config).resolve()
    tuning = load_config(tuning_path)
    if not isinstance(tuning, dict):
        raise ValueError("Tuning YAML must contain a mapping.")
    if args.config:
        base_path = Path(args.config).resolve()
    else:
        if not tuning.get("base_config"):
            raise ValueError("Specify base_config in the tuning YAML or pass --config.")
        base_path = (tuning_path.parent / tuning["base_config"]).resolve()
    base = load_config(base_path)
    tuning.setdefault("study", {})
    if args.n_trials is not None:
        tuning["study"]["n_trials"] = args.n_trials
    if args.study_name is not None:
        tuning["study"]["name"] = args.study_name
    validate_tuning_config(base, tuning)

    settings = tuning["study"]
    study_name = settings.get("name", tuning_path.stem)
    # YAML paths are relative to the tuning YAML, not the shell working directory.
    run_root = (tuning_path.parent / settings.get("output_root", "../tuning_runs")).resolve()
    output_root = run_root / f"{datetime.now():%Y%m%d_%H%M%S}_{study_name}"
    output_root.mkdir(parents=True, exist_ok=False)
    save_yaml(output_root / "base_config.yaml", base)
    saved_tuning = copy.deepcopy(tuning)
    saved_tuning["base_config"] = "base_config.yaml"
    saved_tuning["study"]["output_root"] = str(run_root)
    save_yaml(output_root / "tuning_config.yaml", saved_tuning)

    sampler_cls = optuna.samplers.TPESampler if settings.get("sampler", "tpe") == "tpe" else optuna.samplers.RandomSampler
    study = optuna.create_study(
        study_name=study_name, direction="minimize",
        storage=f"sqlite:///{output_root / 'study.db'}",
        sampler=sampler_cls(seed=settings.get("seed", base.get("seed", 42))),
    )
    study.optimize(
        lambda trial: objective(trial, base, tuning, output_root),
        n_trials=settings["n_trials"],
        timeout=float(settings["timeout_seconds"]) if settings.get("timeout_seconds") is not None else None,
        gc_after_trial=True,
        catch=(torch.cuda.OutOfMemoryError,),
    )
    study.trials_dataframe().to_csv(output_root / "trials.csv", index=False)
    if not any(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials):
        print(f"No completed trials. Inspect {output_root / 'trials.csv'}.")
        return output_root
    best = study.best_trial
    save_yaml(output_root / "best_trial.yaml", {
        "number": best.number, "value": best.value,
        "params": best.params, "user_attrs": best.user_attrs,
    })
    best_config = suggest_config(
        optuna.trial.FixedTrial(best.params), base, tuning, for_tuning=False,
    )
    save_yaml(output_root / "best_config.yaml", best_config)
    print(f"\nBest trial: {best.number}; validation MSE: {best.value:.6f}")
    print(f"Results: {output_root}")
    print(f"Retraining configuration (base training budget): {output_root / 'best_config.yaml'}")
    return output_root


if __name__ == "__main__":
    main()
