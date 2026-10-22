"""Run with: python -m unittest src.tests.test_deepsets_tuning -v"""

import copy
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import optuna
import torch
import yaml

from scripts.tune import (
    BestMetricTracker,
    main,
    make_distribution,
    parse_hidden_dims,
    suggest_config,
    validate_set_input,
    validate_tuning_config,
)
from src.data.datamodule import TransportDataModule


ROOT = Path(__file__).resolve().parents[2]


def read_yaml(path):
    with Path(path).open() as file:
        return yaml.safe_load(file)


def write_yaml(path, value):
    with Path(path).open("w") as file:
        yaml.safe_dump(value, file)


class TuningConfigTests(unittest.TestCase):
    def setUp(self):
        self.base = read_yaml(ROOT / "configs/train/setmlp_reg_l11_to_params_random_windows.yaml")
        self.tuning = read_yaml(ROOT / "configs/tune/tune_deepsets_normal_windows.yaml")

    def fixed_trial(self):
        return optuna.trial.FixedTrial({
            "training.lr": 0.0003,
            "model.point_hidden_dims": json.dumps([384, 384, 384]),
            "model.reg_hidden_dims": json.dumps([1024, 1024]),
        })

    def test_example_config_and_list_architectures(self):
        before_base, before_tuning = copy.deepcopy(self.base), copy.deepcopy(self.tuning)
        validate_tuning_config(self.base, self.tuning)
        result = suggest_config(self.fixed_trial(), self.base, self.tuning)
        self.assertEqual(result["model"]["point_hidden_dims"], [384, 384, 384])
        self.assertEqual(result["model"]["reg_hidden_dims"], [1024, 1024])
        self.assertEqual(result["training"]["lr"], 0.0003)
        self.assertEqual(result["training"]["max_steps"], 116000)
        self.assertEqual(result["training"]["max_epochs"], -1)
        self.assertEqual(result["training"]["save_top_k"], 1)
        self.assertFalse(result["training"]["early_stopping"])
        self.assertEqual(result["data"], self.base["data"])
        self.assertEqual(self.base, before_base)
        self.assertEqual(self.tuning, before_tuning)

    def test_best_config_restores_base_training_budget_and_checkpoints(self):
        result = suggest_config(self.fixed_trial(), self.base, self.tuning, for_tuning=False)
        self.assertEqual(result["training"]["max_epochs"], self.base["training"]["max_epochs"])
        self.assertEqual(result["training"]["save_top_k"], self.base["training"]["save_top_k"])
        self.assertNotIn("max_steps", result["training"])
        self.assertNotIn("patience", result["training"])
        self.assertEqual(result["training"]["lr"], 0.0003)
        self.assertEqual(result["model"]["point_hidden_dims"], [384, 384, 384])

    def test_float_int_fixed_and_inheritance(self):
        self.tuning["study"]["sampler"] = "tpe"
        self.tuning["search_space"] = {
            "training.lr": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True},
            "model.dropout": {"type": "float", "low": 0.0, "high": 0.2, "step": 0.05},
            "data.batch_size": {"type": "int", "low": 8, "high": 32, "step": 8},
            "model.reg_hidden_dims": {"type": "fixed", "value": "16,8"},
        }
        del self.base["data"]["seed"]
        self.base["seed"] = 123
        validate_tuning_config(self.base, self.tuning)
        result = suggest_config(optuna.trial.FixedTrial({
            "training.lr": 1e-4, "model.dropout": 0.1, "data.batch_size": 16,
        }), self.base, self.tuning)
        self.assertEqual(result["training"]["lr"], 1e-4)
        self.assertEqual(result["model"]["dropout"], 0.1)
        self.assertEqual(result["data"]["batch_size"], 16)
        self.assertEqual(result["model"]["reg_hidden_dims"], [16, 8])
        self.assertEqual(result["model"]["point_hidden_dims"], self.base["model"]["point_hidden_dims"])
        self.assertEqual(result["data"]["seed"], 123)

    def test_legacy_architecture_strings(self):
        self.assertEqual(parse_hidden_dims("128, 256, 128"), [128, 256, 128])
        self.assertEqual(
            make_distribution("model.point_hidden_dims", {
                "type": "categorical", "choices": ["128,128", "384,384,384"],
            }).choices,
            (json.dumps([128, 128]), json.dumps([384, 384, 384])),
        )
        for value in ([], [0], [True], "128,", [1.5]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_hidden_dims(value)

    def test_bad_distributions_fail_before_training(self):
        for spec in [
            {"type": "categorical", "choices": []},
            {"type": "categorical", "choices": [[1, 2]]},
            {"type": "float", "low": 1, "high": 0},
            {"type": "float", "low": 0, "high": 1, "log": True},
            {"type": "float", "low": 0.1, "high": 1, "log": True, "step": 0.1},
            {"type": "float", "low": 0.1, "high": float("inf")},
            {"type": "int", "low": 1.5, "high": 3},
            {"type": "int", "low": True, "high": 3},
            {"type": "float", "low": 0, "high": 1, "log": "false"},
            {"type": "float", "low": 0, "high": 1, "typo": 2},
            {"type": "fixed"},
            {"type": "unknown"},
        ]:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                make_distribution("training.lr", spec)

    def test_invalid_study_and_protected_search_fields(self):
        for section, key, value in [
            ("study", "n_trials", 0),
            ("study", "n_trials", True),
            ("study", "sampler", "typo"),
            ("study", "timeout_seconds", -1),
            ("study", "typo", 1),
            ("training", "max_steps", 0),
            ("training", "max_steps", -1),  # max_epochs is already -1
            ("training", "early_stopping", "false"),
            ("training", "tune_patience", 5),
        ]:
            tuning = copy.deepcopy(self.tuning)
            tuning[section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_tuning_config(self.base, tuning)
        for field in ("data.seed", "data.val_fraction", "model.typo"):
            tuning = copy.deepcopy(self.tuning)
            tuning["search_space"][field] = {"type": "fixed", "value": 42}
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_tuning_config(self.base, tuning)

    def test_tracker_ignores_sanity_and_tracks_best_update(self):
        tracker = BestMetricTracker()
        trainer = SimpleNamespace(
            sanity_checking=True, callback_metrics={"val_loss": torch.tensor(0.01)},
            current_epoch=0, global_step=0,
        )
        tracker.on_validation_end(trainer, None)
        self.assertTrue(math.isinf(tracker.best))
        trainer.sanity_checking = False
        trainer.callback_metrics["val_loss"] = torch.tensor(0.4)
        trainer.global_step = 10
        tracker.on_validation_end(trainer, None)
        trainer.callback_metrics["val_loss"] = torch.tensor(0.5)
        trainer.global_step = 20
        tracker.on_validation_end(trainer, None)
        self.assertAlmostEqual(tracker.best, 0.4)
        self.assertEqual(tracker.best_step, 10)


class TuningIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.base = read_yaml(ROOT / "configs/train/setmlp_reg_l11_to_params_random_windows.yaml")
        self.base["data"]["batch_size"] = 8
        self.base["data"]["pin_memory"] = False
        self.base["training"]["max_epochs"] = 7
        self.base["model"]["point_hidden_dims"] = [8, 8]
        self.base["model"]["reg_hidden_dims"] = [8]
        rng = torch.Generator().manual_seed(9)
        curves = torch.rand(40, 4, 100, generator=rng) * 100
        parameters = torch.rand(40, 7, generator=rng) + 0.1
        parameters[:, 6] = 1
        raw = SimpleNamespace(
            curve_names=["L11", "L12", "L11B", "L12B"],
            param_names=["t", "alpha", "delta", "gamma", "eposs", "eweight", "accdon"],
            get_curves=lambda: curves,
            get_parameters=lambda: parameters,
            get_tempaxis=lambda: np.logspace(0, 3, 100),
        )
        mock_loader = patch("src.data.datamodule.TransportDataset", return_value=raw)
        mock_loader.start()
        self.addCleanup(mock_loader.stop)

    def test_shape_check_accepts_online_and_offline_sets_without_advancing_rng(self):
        dm = TransportDataModule(self.base["data"])
        dm.setup()
        self.assertEqual(dm.train_set.tensors[0].ndim, 2)
        validate_set_input(dm)
        self.assertIsNone(dm.train_collator._generator)
        self.base["data"]["sample_temperature_points"] = {
            "n_points": 25, "flatten_output": False, "n_train_repeats": 2,
        }
        dm = TransportDataModule(self.base["data"])
        dm.setup()
        validate_set_input(dm)
        self.base["data"]["sample_temperature_points"]["flatten_output"] = True
        dm = TransportDataModule(self.base["data"])
        dm.setup()
        with self.assertRaisesRegex(ValueError, "Deep Sets requires"):
            validate_set_input(dm)

    def test_cli_study_exports_reusable_configs_and_step_metrics(self):
        tuning = {
            "base_config": "base.yaml",
            "study": {"name": "original", "n_trials": 3, "seed": 42, "output_root": "../results"},
            "training": {
                "max_epochs": -1, "max_steps": 2, "accelerator": "cpu", "devices": 1,
                "early_stopping": False, "log_every_n_steps": 1,
            },
            "search_space": {
                "training.lr": {"type": "float", "low": 0.0001, "high": 0.001, "log": True},
                "model.point_hidden_dims": {"type": "categorical", "choices": [[8, 8], [16, 16]]},
                "model.dropout": {"type": "fixed", "value": 0.0},
            },
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_dir = root / "configs"
            config_dir.mkdir()
            write_yaml(config_dir / "base.yaml", self.base)
            write_yaml(config_dir / "tuning.yaml", tuning)
            old_cwd = Path.cwd()
            try:
                os.chdir(root)
                output = main([
                    "--tuning-config", str(config_dir / "tuning.yaml"),
                    "--n-trials", "2", "--study-name", "smoke",
                ])
            finally:
                os.chdir(old_cwd)
            self.assertEqual(output.parent, root / "results")
            saved_tuning = read_yaml(output / "tuning_config.yaml")
            self.assertEqual(saved_tuning["base_config"], "base_config.yaml")
            self.assertEqual(saved_tuning["study"]["n_trials"], 2)
            self.assertEqual(saved_tuning["study"]["name"], "smoke")
            self.assertTrue((output / "study.db").is_file())
            self.assertTrue((output / "trials.csv").is_file())
            for trial_index in range(2):
                trial_dir = output / f"trial_{trial_index:04d}"
                metrics = read_yaml(trial_dir / "metrics.yaml")
                self.assertTrue(math.isfinite(metrics["best_val_loss"]))
                self.assertEqual(metrics["optimizer_steps"], 2)
                self.assertEqual(metrics["best_step"], 2)
                self.assertGreater(metrics["n_parameters"], 0)
                self.assertFalse(list(trial_dir.rglob("*.ckpt")))
                effective = read_yaml(trial_dir / "config.yaml")
                self.assertEqual(effective["training"]["max_epochs"], -1)
                self.assertEqual(effective["training"]["save_top_k"], 0)
            best = read_yaml(output / "best_config.yaml")
            self.assertEqual(best["training"]["max_epochs"], 7)
            self.assertEqual(best["training"]["save_top_k"], 1)
            self.assertNotIn("max_steps", best["training"])
            self.assertIsInstance(best["model"]["point_hidden_dims"], list)
            self.assertEqual(best["data"], self.base["data"])


if __name__ == "__main__":
    unittest.main()
