#!/usr/bin/env python3
"""Tune MLP, Deep Sets, set Transformer, or conditional Transformer models.

Examples:
    python scripts/tune.py --tuning-config configs/tune/tune_conditional_transformer_combined.yaml
    python scripts/tune.py --tuning-config configs/tune/tune_transformer_normal_windows.yaml
    python scripts/tune.py --tuning-config configs/tune/tune_mlp_masked_windows.yaml
    python scripts/tune.py --tuning-config configs/tune/tune_deepsets_normal_windows.yaml
"""

import argparse
import copy
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

import joblib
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
from scripts.train import make_model as make_training_model, make_lightning_module
from src.models.mlp import MLPRegressor
from src.models.setmlp import DeepSetsRegressor


torch.set_float32_matmul_precision("medium")

# Keep the prediction task, splits, and validation inputs identical across trials.
COMMON_SEARCH_FIELDS = {
    "training.lr", "training.weight_decay", "data.batch_size",
    "model.activation", "model.dropout",
}
TRANSFORMER_SEARCH_FIELDS = {
    "model.hidden_dim", "model.num_layers", "model.feedforward_dim",
    "model.num_heads", "model.pooling", "model.norm_first",
}
MODEL_SEARCH_FIELDS = {
    "deepsets_regressor": {
        "model.point_hidden_dims", "model.reg_hidden_dims", "model.pooling",
    },
    "mlp_regressor": {"model.hidden_dims"},
    "set_transformer_regressor": TRANSFORMER_SEARCH_FIELDS,
    "conditional_set_transformer": TRANSFORMER_SEARCH_FIELDS | {
        "model.head_hidden_dim",
        "training.classification_loss_weight", "training.regression_loss_weight",
    },
}
TRANSFORMER_MODEL_TYPES = {"set_transformer_regressor", "conditional_set_transformer"}
SET_MODEL_TYPES = {"deepsets_regressor"} | TRANSFORMER_MODEL_TYPES
TRANSFORMER_DEFAULTS = {
    "point_dim": 2, "hidden_dim": 128, "num_heads": 4, "num_layers": 2,
    "feedforward_dim": None, "dropout": 0.1, "pooling": "mean_max",
    "activation": "gelu", "norm_first": True,
}
TRANSFORMER_INTEGER_FIELDS = {
    "model.hidden_dim", "model.num_layers", "model.feedforward_dim", "model.num_heads",
    "model.head_hidden_dim",
}
DERIVED_FIELDS = {"model.feedforward_dim", "model.num_heads"}
LOSS_WEIGHT_FIELDS = {
    "training.classification_loss_weight", "training.regression_loss_weight",
}
TRAINING_OPTIONS = {
    "max_epochs", "max_steps", "early_stopping", "patience", "min_delta",
    "accelerator", "devices", "deterministic", "log_every_n_steps",
    "gradient_clip_val", "monitor", "monitor_mode",
    "classification_loss_weight", "regression_loss_weight",
}
STUDY_OPTIONS = {
    "name", "n_trials", "seed", "sampler", "output_root", "timeout_seconds",
    "reuse_duplicates",
}
CHECKPOINT_DEFAULTS = {"enabled": False, "save_last": False, "save_weights_only": False}
PRESET_PARAM = "__preset__"


def searchable_fields(base_config):
    model_type = base_config.get("model", {}).get("type")
    if model_type not in MODEL_SEARCH_FIELDS:
        raise ValueError(f"model.type must be one of {sorted(MODEL_SEARCH_FIELDS)}.")
    return COMMON_SEARCH_FIELDS | MODEL_SEARCH_FIELDS[model_type]


def preset_entries(tuning_config, base_config):
    """Validate named, explicitly paired trial values."""
    entries = tuning_config.get("presets")
    if entries is None:
        return []
    if not isinstance(entries, list) or not entries:
        raise ValueError("presets must be a nonempty list when provided.")
    allowed = searchable_fields(base_config)
    search_fields = set(tuning_config.get("search_space", {}))
    result = []
    names = set()
    signatures = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != {"name", "values"}:
            raise ValueError("Each preset requires exactly name and values mappings.")
        name, values = entry["name"], entry["values"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Preset names must be nonempty and unique strings.")
        if not isinstance(values, dict) or not values:
            raise ValueError(f"Preset {name!r} requires a nonempty values mapping.")
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Preset {name!r} has unsupported fields: {sorted(unknown)}")
        overlap = set(values) & search_fields
        if overlap:
            raise ValueError(
                f"Preset {name!r} fields also appear in search_space: {sorted(overlap)}"
            )
        for path, value in values.items():
            make_distribution(path, {"type": "fixed", "value": value})
            if path in {"training.lr", "training.weight_decay"} and (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0
            ):
                raise ValueError(f"Preset {name!r} requires a finite non-negative {path}.")
        signature = json.dumps(values, sort_keys=True, allow_nan=False)
        if signature in signatures:
            raise ValueError("Preset value combinations must be unique.")
        names.add(name)
        signatures.add(signature)
        result.append((name, values))
    return result


def checkpoint_settings(tuning_config):
    settings = tuning_config.get("checkpointing", {})
    if not isinstance(settings, dict) or set(settings) - CHECKPOINT_DEFAULTS.keys():
        raise ValueError(f"checkpointing supports only {sorted(CHECKPOINT_DEFAULTS)}.")
    if any(not isinstance(value, bool) for value in settings.values()):
        raise ValueError("checkpointing settings must be YAML booleans.")
    result = {**CHECKPOINT_DEFAULTS, **settings}
    if result["save_last"] and not result["enabled"]:
        raise ValueError("checkpointing.save_last requires checkpointing.enabled: true.")
    return result


def monitor_settings(config):
    """Return and validate the single metric used for selection/checkpointing."""
    model_type = config["model"]["type"]
    monitor = config["training"].get("monitor", "val_loss")
    mode = config["training"].get("monitor_mode", "min")
    allowed = {
        "conditional_set_transformer": {
            "val_loss": "min", "val_reg_loss": "min",
            "val_class_loss": "min", "val_class_accuracy": "max",
        },
    }.get(model_type, {"val_loss": "min"})
    if monitor not in allowed:
        raise ValueError(
            f"training.monitor={monitor!r} is invalid for {model_type}; "
            f"choose one of {sorted(allowed)}."
        )
    if mode != allowed[monitor]:
        raise ValueError(f"training.monitor_mode for {monitor} must be {allowed[monitor]!r}.")
    return monitor, mode


def validate_conditional_loss_weights(config):
    if config["model"]["type"] != "conditional_set_transformer":
        return
    values = [
        config["training"].get("classification_loss_weight", 1.0),
        config["training"].get("regression_loss_weight", 1.0),
    ]
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value) or value < 0
        for value in values
    ) or values == [0, 0]:
        raise ValueError("Conditional loss weights must be finite, non-negative, and not both zero.")


class BestMetricTracker(pl.Callback):
    """Track validation and optionally save the exact best weights.

    Saving here also handles a final standalone validation after max_steps ends
    mid-epoch, where Lightning's built-in ModelCheckpoint normally skips saving.
    """

    def __init__(
        self, monitor="val_loss", mode="min", *, checkpoint_dir=None,
        save_weights_only=False,
    ):
        super().__init__()
        if mode not in {"min", "max"}:
            raise ValueError("Metric mode must be 'min' or 'max'.")
        self.monitor = monitor
        self.mode = mode
        self.best = math.inf if mode == "min" else -math.inf
        self.best_epoch = None
        self.best_step = None
        self.last_validated_step = None
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.save_weights_only = save_weights_only
        self.best_checkpoint = None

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
            if self.checkpoint_dir is not None:
                self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                self.best_checkpoint = str((self.checkpoint_dir / "best.ckpt").resolve())
                trainer.save_checkpoint(self.best_checkpoint, weights_only=self.save_weights_only)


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


def require_positive_integer(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer, got {value!r}.")
    return value


def apply_transformer_derivations(model, search_space):
    """Resolve coupled dimensions without introducing extra Optuna parameters."""
    width = require_positive_integer(
        model.get("hidden_dim", TRANSFORMER_DEFAULTS["hidden_dim"]), "model.hidden_dim",
    )
    for path, spec in search_space.items():
        if spec.get("type") != "derived":
            continue
        make_distribution(path, spec)
        numerator = width * spec.get("multiplier", 1)
        value, remainder = divmod(numerator, spec.get("divisor", 1))
        if remainder or value < 1:
            raise ValueError(
                f"{path}: hidden_dim={width} does not produce a positive integer "
                "with the configured multiplier/divisor."
            )
        model[path.split(".")[1]] = value


def resolve_transformer_model(model):
    """Make defaults explicit in saved configs and validate before constructing data."""
    for key, value in TRANSFORMER_DEFAULTS.items():
        model.setdefault(key, value)
    require_positive_integer(model["hidden_dim"], "model.hidden_dim")
    if model["feedforward_dim"] is None:
        model["feedforward_dim"] = 4 * model["hidden_dim"]
    for path in TRANSFORMER_INTEGER_FIELDS - {"model.head_hidden_dim"}:
        require_positive_integer(model[path.split(".")[1]], path)
    if model.get("type") == "conditional_set_transformer":
        model.setdefault("head_hidden_dim", model["hidden_dim"])
        require_positive_integer(model["head_hidden_dim"], "model.head_hidden_dim")
    require_positive_integer(model["point_dim"], "model.point_dim")
    if model["point_dim"] != 2:
        raise ValueError("Transformer tuning requires point_dim: 2 for L11/temperature pairs.")
    if model["hidden_dim"] % model["num_heads"]:
        raise ValueError("model.hidden_dim must be divisible by model.num_heads.")
    if model["pooling"] not in {"mean", "max", "mean_max"}:
        raise ValueError("model.pooling must be mean, max or mean_max.")
    if model["activation"] not in {"relu", "gelu"}:
        raise ValueError("model.activation must be relu or gelu.")
    if not isinstance(model["norm_first"], bool):
        raise ValueError("model.norm_first must be a YAML boolean.")
    dropout = model["dropout"]
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout <= 1:
        raise ValueError("model.dropout must be a finite number between 0 and 1.")


def validate_transformer_search(base_model, space):
    """Check all width/head combinations and derivations without allocating models."""
    def values(path, *, all_integers=False):
        spec = space.get(path)
        key = path.split(".")[1]
        if spec is None:
            return [base_model.get(key, TRANSFORMER_DEFAULTS[key])]
        distribution = make_distribution(path, spec)
        if spec["type"] == "derived":
            return [None]  # Filled from the selected width before validation.
        if distribution is None:
            return [spec["value"]]
        if isinstance(distribution, optuna.distributions.CategoricalDistribution):
            return distribution.choices
        if all_integers:
            return range(distribution.low, distribution.high + 1, distribution.step)
        return [distribution.low, distribution.high]

    reference = copy.deepcopy(base_model)
    for path, spec in space.items():
        if path.startswith("model.") and spec["type"] != "derived":
            reference[path.split(".")[1]] = values(path)[0]
    for width in values("model.hidden_dim", all_integers=True):
        for heads in values("model.num_heads", all_integers=True):
            candidate = {**reference, "hidden_dim": width, "num_heads": heads}
            apply_transformer_derivations(candidate, space)
            resolve_transformer_model(candidate)
    # Other fields have no cross-field constraints: check categories or numeric
    # endpoints individually, rather than building their full Cartesian product.
    for path, spec in space.items():
        if not path.startswith("model.") or path in {"model.hidden_dim", "model.num_heads"} or spec["type"] == "derived":
            continue
        for value in values(path):
            variant = {**candidate, path.split(".")[1]: value}
            resolve_transformer_model(variant)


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
        "derived": {"type", "source", "multiplier", "divisor"},
    }
    if kind not in allowed or set(spec) - allowed[kind]:
        raise ValueError(f"Invalid search type or fields for {path}: {spec}")
    if kind == "derived":
        if path not in DERIVED_FIELDS or spec.get("source") != "model.hidden_dim":
            raise ValueError(
                "Derived specifications support only model.feedforward_dim/model.num_heads "
                "with source: model.hidden_dim."
            )
        for key in ("multiplier", "divisor"):
            require_positive_integer(spec.get(key, 1), f"{path}.{key}")
        return None
    if path in LOSS_WEIGHT_FIELDS:
        if kind not in {"fixed", "categorical", "float", "int"}:
            raise ValueError(f"{path} requires a non-negative numeric value.")
        keys = ("value",) if kind == "fixed" else (("choices",) if kind == "categorical" else ("low", "high"))
        values = spec.get(keys[0], []) if kind == "categorical" else [spec.get(key) for key in keys]
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0
            for value in values
        ):
            raise ValueError(f"{path} values must be finite non-negative numbers.")
    if path in TRANSFORMER_INTEGER_FIELDS:
        if kind not in {"fixed", "categorical", "int"}:
            raise ValueError(f"{path} requires positive integer values, not {kind}.")
        if kind == "fixed" and "value" in spec:
            require_positive_integer(spec["value"], path)
        elif kind == "categorical" and isinstance(spec.get("choices"), list):
            for value in spec["choices"]:
                require_positive_integer(value, path)
        elif kind == "int" and "low" in spec:
            require_positive_integer(spec["low"], path)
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
        if any(value in choices[:index] for index, value in enumerate(choices)):
            raise ValueError(f"{path}: categorical choices must be unique.")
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
    if spec["type"] == "derived":
        raise ValueError("Derived values need a resolved source; use suggest_config instead.")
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
    allowed_fields = searchable_fields(base_config)
    config = copy.deepcopy(base_config)
    config["data"].setdefault("seed", config.get("seed", 42))
    if for_tuning:
        config["training"].update(tuning_config.get("training", {}))
    presets = preset_entries(tuning_config, base_config)
    if presets:
        by_name = dict(presets)
        name = trial.suggest_categorical(PRESET_PARAM, list(by_name))
        for path, value in by_name[name].items():
            section, key = path.split(".")
            config[section][key] = copy.deepcopy(value)
    for path, spec in tuning_config["search_space"].items():
        if path not in allowed_fields:
            raise ValueError(f"Unsupported search field: {path}. Allowed: {sorted(allowed_fields)}")
        if spec.get("type") == "derived":
            make_distribution(path, spec)  # Validate even for direct callers.
            continue
        section, key = path.split(".")
        config[section][key] = suggest_value(trial, path, spec)
    if config["model"]["type"] in TRANSFORMER_MODEL_TYPES:
        # Resolve after all suggestions, independent of YAML field order.
        apply_transformer_derivations(config["model"], tuning_config["search_space"])
        resolve_transformer_model(config["model"])
    config["training"].setdefault("monitor", "val_loss")
    config["training"].setdefault("monitor_mode", "min")
    monitor_settings(config)
    validate_conditional_loss_weights(config)
    if for_tuning:
        config["training"]["save_top_k"] = int(checkpoint_settings(tuning_config)["enabled"])
    return config


def validate_tuning_config(base_config, tuning_config):
    if not isinstance(base_config, dict) or not isinstance(tuning_config, dict):
        raise ValueError("Base and tuning configurations must be mappings.")
    for section in ("data", "model", "training"):
        if not isinstance(base_config.get(section), dict):
            raise ValueError(f"Base configuration requires a {section} mapping.")
    allowed_fields = searchable_fields(base_config)
    model_type = base_config["model"]["type"]
    target_type = base_config["data"].get("target", {}).get("type")
    if target_type == "classification":
        raise ValueError("This tuner supports regression targets, not classification.")
    if (model_type == "conditional_set_transformer") != (target_type == "conditional_parameters"):
        raise ValueError(
            "conditional_set_transformer and target.type=conditional_parameters must be used together."
        )
    sampling = base_config["data"].get("sample_temperature_points") or {}
    if sampling.get("strategy") == "contiguous_window":
        required = "set" if base_config["model"]["type"] in SET_MODEL_TYPES else "masked_mlp"
        if sampling.get("representation", "set") != required:
            raise ValueError(f"This model requires contiguous-window representation: {required}.")
    unknown = set(tuning_config) - {
        "base_config", "study", "training", "search_space", "checkpointing", "presets",
    }
    if unknown:
        raise ValueError(f"Unknown tuning configuration fields: {sorted(unknown)}")
    space = tuning_config.get("search_space")
    if not isinstance(space, dict) or not space:
        raise ValueError("Tuning configuration requires a nonempty search_space mapping.")
    for path, spec in space.items():
        if path not in allowed_fields:
            raise ValueError(f"Unsupported search field: {path}. Allowed: {sorted(allowed_fields)}")
        make_distribution(path, spec)
    presets = preset_entries(tuning_config, base_config)
    if presets and any(make_distribution(path, spec) is not None for path, spec in space.items()):
        raise ValueError("Preset studies allow only fixed or derived search_space fields.")
    if model_type in TRANSFORMER_MODEL_TYPES:
        validate_transformer_search(base_config["model"], space)
    study = tuning_config.get("study", {})
    training = tuning_config.get("training", {})
    for label, values, allowed in (
        ("study", study, STUDY_OPTIONS), ("training", training, TRAINING_OPTIONS),
    ):
        if not isinstance(values, dict) or set(values) - allowed:
            raise ValueError(f"Invalid {label} settings; allowed fields: {sorted(allowed)}")
    if isinstance(study.get("n_trials"), bool) or not isinstance(study.get("n_trials"), int) or study["n_trials"] < 1:
        raise ValueError("study.n_trials must be a positive integer.")
    if study.get("sampler", "tpe") not in {"tpe", "random", "grid"}:
        raise ValueError("study.sampler must be tpe, random, or grid.")
    if presets and study.get("sampler") != "grid":
        raise ValueError("presets require study.sampler: grid.")
    if not isinstance(study.get("reuse_duplicates", True), bool):
        raise ValueError("study.reuse_duplicates must be a YAML boolean.")
    if study.get("sampler") == "grid":
        grid_search_space(tuning_config, base_config)
    checkpoint_settings(tuning_config)
    timeout = study.get("timeout_seconds")
    if timeout is not None and (not math.isfinite(float(timeout)) or float(timeout) <= 0):
        raise ValueError("study.timeout_seconds must be positive and finite, or null.")
    effective_training = {**base_config["training"], **training}
    effective_config = copy.deepcopy(base_config)
    effective_config["training"] = effective_training
    monitor, _ = monitor_settings(effective_config)
    validate_conditional_loss_weights(effective_config)
    if model_type == "conditional_set_transformer":
        preset_fields = {path for _, values in presets for path in values}
        if monitor == "val_loss" and LOSS_WEIGHT_FIELDS & (space.keys() | preset_fields):
            raise ValueError(
                "Do not vary conditional loss weights while monitoring val_loss: "
                "changing a weight changes the objective's numeric scale. Use fixed "
                "weights per study or monitor an unweighted component metric."
            )
        def can_be_zero(path, default):
            spec = space.get(path)
            if spec is None:
                return effective_training.get(path.split(".")[1], default) == 0
            if spec["type"] == "fixed":
                return spec["value"] == 0
            if spec["type"] == "categorical":
                return 0 in spec["choices"]
            return spec["low"] == 0
        if can_be_zero("training.classification_loss_weight", 1.0) and can_be_zero(
            "training.regression_loss_weight", 1.0,
        ):
            raise ValueError("The conditional loss-weight search must not allow both weights to be zero.")
    for key in ("max_epochs", "max_steps"):
        value = effective_training.get(key, -1)
        if isinstance(value, bool) or not isinstance(value, int) or (value != -1 and value < 1):
            raise ValueError(f"training.{key} must be a positive integer or -1.")
    if all(effective_training.get(key, -1) == -1 for key in ("max_epochs", "max_steps")):
        raise ValueError("Set at least one finite training budget: max_epochs or max_steps.")
    if "early_stopping" in effective_training and not isinstance(effective_training["early_stopping"], bool):
        raise ValueError("training.early_stopping must be a YAML boolean.")
    # Resolve every paired configuration now, before creating output directories.
    for name, _ in presets:
        suggest_config(optuna.trial.FixedTrial({PRESET_PARAM: name}), base_config, tuning_config)


def grid_search_space(tuning_config, base_config=None):
    """Enumerate categorical choices/presets; fixed/derived values add no dimension."""
    space = {}
    if tuning_config.get("presets") is not None:
        if base_config is None:
            raise ValueError("base_config is required to validate preset grids.")
        space[PRESET_PARAM] = [name for name, _ in preset_entries(tuning_config, base_config)]
    for path, spec in tuning_config["search_space"].items():
        distribution = make_distribution(path, spec)
        if distribution is None:
            continue
        if not isinstance(distribution, optuna.distributions.CategoricalDistribution):
            raise ValueError(
                "Grid search requires categorical, fixed or derived specifications. "
                f"List explicit choices for {path}, or use tpe/random for numeric distributions."
            )
        space[path] = list(distribution.choices)
    return space


def create_sampler(base_config, tuning_config):
    """Return the sampler and trial cap; a sequential grid visits each tuple once."""
    settings = tuning_config["study"]
    seed = settings.get("seed", base_config.get("seed", 42))
    if settings.get("sampler") == "grid":
        space = grid_search_space(tuning_config, base_config)
        size = math.prod(len(choices) for choices in space.values())
        budget = min(settings["n_trials"], size)
        print(f"Grid search: {size} unique combinations; running at most {budget} trials.")
        return optuna.samplers.GridSampler(space, seed=seed), budget
    sampler_cls = optuna.samplers.TPESampler if settings.get("sampler", "tpe") == "tpe" else optuna.samplers.RandomSampler
    return sampler_cls(seed=seed), settings["n_trials"]


def validate_input(datamodule, model_type):
    """Check actual collated inputs for each model without advancing training RNG."""
    if model_type not in MODEL_SEARCH_FIELDS:
        raise ValueError(f"Unsupported model type: {model_type}")
    if not len(datamodule.train_set) or not len(datamodule.val_set):
        raise ValueError("Tuning requires nonempty training and validation splits.")
    train_x = datamodule.train_set.tensors[0]
    if datamodule.train_collator is not None:
        # Probe a copy so validation does not advance the actual training RNG.
        collator = copy.deepcopy(datamodule.train_collator)
        train_x, _ = collator([datamodule.train_set[i] for i in range(min(2, len(datamodule.train_set)))])
    for split, x in (("training", train_x), ("validation", datamodule.val_set.tensors[0])):
        if model_type in SET_MODEL_TYPES:
            if x.ndim != 3 or x.shape[-1] != 2:
                label = "Deep Sets" if model_type == "deepsets_regressor" else "Set Transformer"
                raise ValueError(
                    f"{label} requires {split} batches shaped (N, n_points, 2), "
                    f"got {tuple(x.shape)}. Select a set representation."
                )
        elif x.ndim != 2 or x.shape[1] != datamodule.input_dim:
            raise ValueError(
                f"MLP requires {split} batches shaped (N, {datamodule.input_dim}), "
                f"got {tuple(x.shape)}. Use flat inputs or representation: masked_mlp."
            )


def validate_set_input(datamodule):
    """Backward-compatible entry point for callers checking Deep Sets inputs."""
    validate_input(datamodule, "deepsets_regressor")


def build_model(config, datamodule):
    model_cfg = config["model"]
    if model_cfg["type"] == "mlp_regressor":
        return MLPRegressor(
            in_dim=datamodule.input_dim, out_dim=datamodule.output_dim,
            hidden_dims=parse_hidden_dims(model_cfg["hidden_dims"]),
            activation=model_cfg.get("activation", "relu"),
            dropout=model_cfg.get("dropout", 0.0),
        )
    if model_cfg["type"] in TRANSFORMER_MODEL_TYPES:
        config = copy.deepcopy(config)
        resolve_transformer_model(config["model"])
        return make_training_model(config, datamodule)
    if model_cfg["type"] != "deepsets_regressor":
        raise ValueError(f"Unsupported model type: {model_cfg['type']}")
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


def find_duplicate(trial, signature, checkpointing):
    """Reuse only finite completed results from this study with the exact config."""
    for previous in trial.study.get_trials(
        deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,),
    ):
        if previous.user_attrs.get("config_signature") != signature:
            continue
        if previous.value is None or not math.isfinite(previous.value):
            continue
        if checkpointing["enabled"]:
            required = [previous.user_attrs.get("best_checkpoint")]
            if checkpointing["save_last"]:
                required.append(previous.user_attrs.get("last_checkpoint"))
            artifact_dir = previous.user_attrs.get("artifact_dir")
            if artifact_dir is None:
                continue
            required += [str(Path(artifact_dir) / filename) for filename in (
                "config.yaml", "metadata.yaml", "scalers.pkl", "split_indices.pkl",
            )]
            if any(path is None or not Path(path).is_file() for path in required):
                continue  # Retrain if artifacts needed for evaluation were deleted.
        return previous
    return None


def objective(trial, base_config, tuning_config, output_root):
    config = suggest_config(trial, base_config, tuning_config)
    train_cfg = config["training"]
    checkpointing = checkpoint_settings(tuning_config)
    trial_dir = (output_root / f"trial_{trial.number:04d}").resolve()
    trial_dir.mkdir(parents=True, exist_ok=False)
    save_yaml(trial_dir / "config.yaml", config)
    trial.set_user_attr("trial_dir", str(trial_dir))
    signature = hashlib.sha256(json.dumps(
        {"config": config, "checkpointing": checkpointing},
        sort_keys=True, allow_nan=False,
    ).encode()).hexdigest()
    trial.set_user_attr("config_signature", signature)
    if tuning_config.get("study", {}).get("reuse_duplicates", True):
        previous = find_duplicate(trial, signature, checkpointing)
        if previous is not None:
            for key, value in previous.user_attrs.items():
                if key not in {"trial_dir", "config_signature", "optimizer_steps"}:
                    trial.set_user_attr(key, value)
            trial.set_user_attr("reused_from_trial", previous.number)
            trial.set_user_attr("source_optimizer_steps", previous.user_attrs["optimizer_steps"])
            trial.set_user_attr("optimizer_steps", 0)
            monitor, mode = monitor_settings(config)
            save_yaml(trial_dir / "metrics.yaml", {
                "monitor": monitor, "monitor_mode": mode,
                "best_metric": previous.value, f"best_{monitor}": previous.value,
                **trial.user_attrs,
            })
            print(f"Trial {trial.number}: reusing identical completed trial {previous.number}; no training.")
            return previous.value

    pl.seed_everything(config.get("seed", 42), workers=True)
    datamodule = TransportDataModule(config["data"])
    datamodule.setup()
    model_type = config["model"]["type"]
    validate_input(datamodule, model_type)
    model = build_model(config, datamodule)
    monitor, monitor_mode = monitor_settings(config)
    attributes = {
        "model_type": model_type,
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "input_dim": datamodule.input_dim,
        "output_dim": datamodule.output_dim,
        "input_representation": (
            datamodule.train_collator.representation if datamodule.train_collator is not None
            else ("set" if model_type in SET_MODEL_TYPES else "flat")
        ),
        "artifact_dir": str(trial_dir),
        "monitor": monitor,
        "monitor_mode": monitor_mode,
    }
    if model_type == "mlp_regressor":
        attributes["hidden_dims"] = config["model"]["hidden_dims"]
    elif model_type in TRANSFORMER_MODEL_TYPES:
        attributes.update({key: config["model"][key] for key in TRANSFORMER_DEFAULTS})
        if model_type == "conditional_set_transformer":
            attributes["head_hidden_dim"] = config["model"]["head_hidden_dim"]
            attributes["classification_loss_weight"] = config["training"].get(
                "classification_loss_weight", 1.0,
            )
            attributes["regression_loss_weight"] = config["training"].get(
                "regression_loss_weight", 1.0,
            )
        attributes["exclude_bias_and_norm_from_weight_decay"] = True
    else:
        attributes.update({
            "point_dim": 2,
            "point_hidden_dims": config["model"]["point_hidden_dims"],
            "reg_hidden_dims": config["model"]["reg_hidden_dims"],
            "pooling": config["model"].get("pooling", "mean_max"),
        })
    for key, value in attributes.items():
        trial.set_user_attr(key, value)
    joblib.dump({"scaler_X": datamodule.scaler_X, "scaler_Y": datamodule.scaler_Y}, trial_dir / "scalers.pkl")
    joblib.dump({
        key: getattr(datamodule, key) for key in ("train_idx", "val_idx", "test_idx")
    }, trial_dir / "split_indices.pkl")
    save_yaml(trial_dir / "metadata.yaml", {
        **attributes,
        "tempaxis": torch.as_tensor(datamodule.get_tempaxis()).tolist(),
        "input_spec": config["data"]["input"],
        "target_spec": config["data"]["target"],
        "filters": config["data"].get("filters"),
        "sample_temperature_points": config["data"].get("sample_temperature_points"),
    })
    # Shared with train.py so Transformer bias/LayerNorm decay exclusions match.
    lit_model = make_lightning_module(config, model)
    best_tracker = BestMetricTracker(
        monitor=monitor, mode=monitor_mode,
        checkpoint_dir=trial_dir / "checkpoints" if checkpointing["enabled"] else None,
        save_weights_only=checkpointing["save_weights_only"],
    )
    callbacks = [best_tracker]
    if train_cfg.get("early_stopping", False):
        callbacks.append(EarlyStopping(
            monitor=monitor, mode=monitor_mode, patience=train_cfg.get("patience", 25),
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
        raise RuntimeError(f"No finite {monitor} was recorded during training.")
    last_checkpoint = None
    if checkpointing["save_last"]:
        last_checkpoint = str(trial_dir / "checkpoints" / "last.ckpt")
        trainer.save_checkpoint(last_checkpoint, weights_only=checkpointing["save_weights_only"])
    for key, value in {
        "optimizer_steps": int(trainer.global_step),
        "best_epoch": best_tracker.best_epoch,
        "best_step": best_tracker.best_step,
        "best_checkpoint": best_tracker.best_checkpoint,
        "last_checkpoint": last_checkpoint,
    }.items():
        trial.set_user_attr(key, value)
    metric_summary = {
        "monitor": monitor,
        "monitor_mode": monitor_mode,
        "best_metric": best_tracker.best,
        f"best_{monitor}": best_tracker.best,
    }
    save_yaml(trial_dir / "metrics.yaml", {**metric_summary, **trial.user_attrs})
    return best_tracker.best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning-config", required=True, help="YAML containing base_config, study, training, search_space and optional checkpointing.")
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
    # Default: <repo>/tuning_runs, independent of where the tuning YAML lives.
    run_root = (tuning_path.parent / settings.get("output_root", REPO_ROOT / "tuning_runs")).resolve()
    output_root = run_root / f"{datetime.now():%Y%m%d_%H%M%S}_{study_name}"
    output_root.mkdir(parents=True, exist_ok=False)
    save_yaml(output_root / "base_config.yaml", base)
    saved_tuning = copy.deepcopy(tuning)
    saved_tuning["base_config"] = "base_config.yaml"
    saved_tuning["study"]["output_root"] = str(run_root)
    save_yaml(output_root / "tuning_config.yaml", saved_tuning)

    sampler, n_trials = create_sampler(base, tuning)
    effective = copy.deepcopy(base)
    effective["training"].update(tuning.get("training", {}))
    monitor, monitor_mode = monitor_settings(effective)
    study = optuna.create_study(
        study_name=study_name, direction="minimize" if monitor_mode == "min" else "maximize",
        storage=f"sqlite:///{output_root / 'study.db'}",
        sampler=sampler,
    )
    study.set_user_attr("model_type", base["model"]["type"])
    study.set_user_attr("monitor", monitor)
    study.set_user_attr("monitor_mode", monitor_mode)
    study.set_user_attr("requested_trials", settings["n_trials"])
    study.set_user_attr("planned_trials", n_trials)
    study.optimize(
        lambda trial: objective(trial, base, tuning, output_root),
        n_trials=n_trials,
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
    print(f"\nBest trial: {best.number}; {monitor}: {best.value:.6f}")
    print(f"Results: {output_root}")
    print(f"Best checkpoint: {best.user_attrs.get('best_checkpoint') or 'saving disabled'}")
    print(f"Retraining configuration (base training budget): {output_root / 'best_config.yaml'}")
    return output_root


if __name__ == "__main__":
    main()
