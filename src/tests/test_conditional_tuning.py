"""Conditional Transformer tuning objectives, artifacts, and example config."""

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import optuna
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch
import yaml

from scripts.tune import (
    build_model, grid_search_space, main, monitor_settings, suggest_config,
    validate_input, validate_tuning_config,
)
from src.data.datamodule import TransportDataModule
from src.lightning_modules.conditional_module import ConditionalRegressionModule
from src.models.transformer import ConditionalSetTransformer


ROOT = Path(__file__).resolve().parents[2]


def read_yaml(path):
    with Path(path).open() as file:
        return yaml.safe_load(file)


def write_yaml(path, value):
    with Path(path).open("w") as file:
        yaml.safe_dump(value, file, sort_keys=False)


class ConditionalTuningTests(unittest.TestCase):
    def setUp(self):
        self.base = read_yaml(ROOT / "configs/train/conditional_transformer_l11_to_params_windows.yaml")
        self.tuning = read_yaml(ROOT / "configs/tune/tune_conditional_transformer_combined.yaml")

    def test_selected_architecture_lr_presets_resolve_without_cartesian_product(self):
        validate_tuning_config(self.base, self.tuning)
        names = [entry["name"] for entry in self.tuning["presets"]]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(grid_search_space(self.tuning, self.base), {"__preset__": names})
        for entry in self.tuning["presets"]:
            with self.subTest(preset=entry["name"]):
                config = suggest_config(
                    optuna.trial.FixedTrial({"__preset__": entry["name"]}),
                    self.base, self.tuning,
                )
                width = entry["values"]["model.hidden_dim"]
                self.assertEqual(config["model"]["hidden_dim"], width)
                self.assertEqual(config["model"]["num_layers"], entry["values"]["model.num_layers"])
                self.assertEqual(config["model"]["num_heads"], width // 64)
                self.assertEqual(config["model"]["feedforward_dim"], 4 * width)
                self.assertEqual(config["model"]["head_hidden_dim"], 256)
                self.assertEqual(config["training"]["lr"], entry["values"]["training.lr"])
                self.assertEqual(config["training"]["max_epochs"], 100)
                self.assertEqual(config["training"]["max_steps"], -1)
                self.assertEqual(config["training"]["classification_loss_weight"], 1.0)
                self.assertEqual(config["training"]["regression_loss_weight"], 1.0)
                self.assertEqual(monitor_settings(config), ("val_loss", "min"))
        config = suggest_config(
            optuna.trial.FixedTrial({"__preset__": "h256_l6_lr2p852e-4"}),
            self.base, self.tuning,
        )
        model = build_model(config, SimpleNamespace(input_dim=None, output_dim=6))
        self.assertIsInstance(model, ConditionalSetTransformer)
        self.assertEqual(model.classification_head.in_features, 512)

    def test_conditional_objectives_and_pairing_are_validated(self):
        for monitor, mode in (
            ("val_loss", "min"), ("val_reg_loss", "min"),
            ("val_class_loss", "min"), ("val_class_accuracy", "max"),
        ):
            tuning = copy.deepcopy(self.tuning)
            tuning["training"].update(monitor=monitor, monitor_mode=mode)
            with self.subTest(monitor=monitor):
                validate_tuning_config(self.base, tuning)
        for monitor, mode in (("test_loss", "min"), ("val_class_accuracy", "min")):
            tuning = copy.deepcopy(self.tuning)
            tuning["training"].update(monitor=monitor, monitor_mode=mode)
            with self.subTest(monitor=monitor, mode=mode), self.assertRaises(ValueError):
                validate_tuning_config(self.base, tuning)
        bad = copy.deepcopy(self.base)
        bad["data"]["target"]["type"] = "parameters"
        with self.assertRaisesRegex(ValueError, "must be used together"):
            validate_tuning_config(bad, self.tuning)
        tuning = copy.deepcopy(self.tuning)
        tuning.pop("presets")
        tuning["search_space"]["training.classification_loss_weight"] = {
            "type": "categorical", "choices": [0.5, 1.0],
        }
        with self.assertRaisesRegex(ValueError, "numeric scale"):
            validate_tuning_config(self.base, tuning)
        tuning["training"].update(monitor="val_reg_loss", monitor_mode="min")
        tuning["search_space"].update({
            "training.classification_loss_weight": {"type": "categorical", "choices": [0.0, 1.0]},
            "training.regression_loss_weight": {"type": "categorical", "choices": [0.0, 1.0]},
        })
        with self.assertRaisesRegex(ValueError, "both weights"):
            validate_tuning_config(self.base, tuning)

    def test_cli_can_maximize_accuracy_and_tensorboard_keeps_all_metrics(self):
        generator = torch.Generator().manual_seed(12)
        curves = torch.rand(40, 4, 100, generator=generator) * 100
        parameters = torch.rand(40, 7, generator=generator) + 0.1
        parameters[1::2, :6] = parameters[::2, :6]
        parameters[:, 6] = torch.tensor([-1.0, 1.0]).repeat(20)
        raw = SimpleNamespace(
            curve_names=["L11", "L12", "L11B", "L12B"],
            param_names=["t", "alpha", "delta", "gamma", "eposs", "eweight", "accdon"],
            get_curves=lambda: curves, get_parameters=lambda: parameters,
            get_tempaxis=lambda: np.logspace(0, 3, 100),
        )
        base = copy.deepcopy(self.base)
        base["data"].update(batch_size=8, pin_memory=False)
        base["model"].update(hidden_dim=16, num_heads=4, num_layers=1,
                             feedforward_dim=32, head_hidden_dim=12)
        tuning = copy.deepcopy(self.tuning)
        tuning.pop("presets")
        tuning["study"].update(name="conditional_smoke", n_trials=1, output_root="results")
        tuning["training"].update(
            max_epochs=-1, max_steps=2, accelerator="cpu", log_every_n_steps=1,
            monitor="val_class_accuracy", monitor_mode="max",
        )
        tuning["search_space"] = {"training.lr": {"type": "fixed", "value": 0.001}}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            tuning["base_config"] = "base.yaml"
            write_yaml(root / "base.yaml", base)
            write_yaml(root / "tuning.yaml", tuning)
            with patch("src.data.datamodule.TransportDataset", return_value=raw):
                output = main(["--tuning-config", str(root / "tuning.yaml")])
                study = optuna.load_study(
                    study_name="conditional_smoke", storage=f"sqlite:///{output / 'study.db'}",
                )
                trial = study.best_trial
                self.assertEqual(study.direction, optuna.study.StudyDirection.MAXIMIZE)
                self.assertEqual(study.user_attrs["monitor"], "val_class_accuracy")
                self.assertEqual(trial.user_attrs["monitor"], "val_class_accuracy")
                self.assertEqual(trial.user_attrs["model_type"], "conditional_set_transformer")
                self.assertEqual(trial.user_attrs["head_hidden_dim"], 12)
                dm = TransportDataModule(base["data"])
                dm.setup()
                validate_input(dm, "conditional_set_transformer")
                model = build_model(read_yaml(Path(trial.user_attrs["trial_dir"]) / "config.yaml"), dm)
                loaded = ConditionalRegressionModule.load_from_checkpoint(
                    trial.user_attrs["best_checkpoint"], model=model, map_location="cpu",
                )
                metrics = loaded.compute_losses(loaded(dm.val_set.tensors[0]), dm.val_set.tensors[1])
                self.assertAlmostEqual(metrics[3].item(), trial.value, places=6)
            events = EventAccumulator(str(Path(trial.user_attrs["trial_dir"]) / "tensorboard/version_0"))
            events.Reload()
            for tag in ("val_loss", "val_reg_loss", "val_class_loss", "val_class_accuracy"):
                self.assertIn(tag, events.Tags()["scalars"])
            summary = read_yaml(Path(trial.user_attrs["trial_dir"]) / "metrics.yaml")
            self.assertEqual(summary["monitor"], "val_class_accuracy")
            self.assertEqual(summary["best_val_class_accuracy"], trial.value)


if __name__ == "__main__":
    unittest.main()
