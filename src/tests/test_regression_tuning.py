"""MLP/Deep Sets tuning, unique grids, duplicate reuse, and checkpoint integration."""

import copy
from itertools import product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import optuna
import torch
import yaml

from scripts.tune import (
    build_model, checkpoint_settings, create_sampler, grid_search_space, main,
    make_distribution, objective, suggest_config, validate_input, validate_tuning_config,
)
from src.data.datamodule import TransportDataModule
from src.lightning_modules.regression_module import RegressionModule


ROOT = Path(__file__).resolve().parents[2]


def read_yaml(path):
    with Path(path).open() as file:
        return yaml.safe_load(file)


def write_yaml(path, data):
    with Path(path).open("w") as file:
        yaml.safe_dump(data, file)


class RegressionTuningConfigTests(unittest.TestCase):
    def setUp(self):
        self.base = read_yaml(ROOT / "configs/train/mlp_reg_l11_to_params_masked_windows.yaml")
        self.tuning = read_yaml(ROOT / "configs/tune/tune_mlp_masked_windows.yaml")

    def test_masked_mlp_example_and_best_config(self):
        validate_tuning_config(self.base, self.tuning)
        before = copy.deepcopy(self.base)
        trial = optuna.trial.FixedTrial({
            "model.hidden_dims": json.dumps([1024, 1024]),
            "training.lr": 0.0003, "model.activation": "gelu",
            "model.dropout": 0.05, "training.weight_decay": 3e-7,
        })
        effective = suggest_config(trial, self.base, self.tuning)
        self.assertEqual(effective["model"]["type"], "mlp_regressor")
        self.assertEqual(effective["model"]["hidden_dims"], [1024, 1024])
        self.assertEqual(effective["model"]["activation"], "gelu")
        self.assertEqual(effective["training"]["weight_decay"], 3e-7)
        self.assertEqual(effective["training"]["save_top_k"], 1)
        self.assertEqual(effective["data"], self.base["data"])
        self.assertEqual(self.base, before)
        model = build_model(effective, SimpleNamespace(input_dim=200, output_dim=6))
        self.assertEqual(model.in_dim, 200)
        self.assertEqual(model.hidden_dims, [1024, 1024])
        retrain = suggest_config(trial, self.base, self.tuning, for_tuning=False)
        self.assertEqual(retrain["training"]["max_epochs"], self.base["training"]["max_epochs"])
        self.assertNotIn("max_steps", retrain["training"])

    def test_model_specific_search_fields_are_rejected(self):
        for field in ("model.point_hidden_dims", "model.reg_hidden_dims", "model.pooling"):
            tuning = copy.deepcopy(self.tuning)
            tuning["search_space"][field] = {"type": "fixed", "value": [8, 8]}
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Unsupported search field"):
                validate_tuning_config(self.base, tuning)
        base = read_yaml(ROOT / "configs/train/setmlp_reg_l11_to_params_random_windows.yaml")
        with self.assertRaisesRegex(ValueError, "Unsupported search field"):
            validate_tuning_config(base, self.tuning)
        self.base["model"]["type"] = "mlp_mve"
        with self.assertRaisesRegex(ValueError, "model.type"):
            validate_tuning_config(self.base, self.tuning)

    def test_representation_mismatch_fails_before_training(self):
        self.base["data"]["sample_temperature_points"]["representation"] = "set"
        with self.assertRaisesRegex(ValueError, "representation: masked_mlp"):
            validate_tuning_config(self.base, self.tuning)

    def test_deepsets_grid_example_has_18_unique_combinations(self):
        base = read_yaml(ROOT / "configs/train/setmlp_reg_l11_to_params_random_windows.yaml")
        tuning = read_yaml(ROOT / "configs/tune/tune_deepsets_normal_windows.yaml")
        validate_tuning_config(base, tuning)
        space = grid_search_space(tuning)
        self.assertEqual(math.prod(map(len, space.values())), 18)
        sampler, budget = create_sampler(base, tuning)
        self.assertIsInstance(sampler, optuna.samplers.GridSampler)
        self.assertEqual(budget, 18)
        self.assertTrue(checkpoint_settings(tuning)["enabled"])

    def test_grid_caps_trials_and_all_fixed_grid_runs_once(self):
        tuning = {
            "study": {"sampler": "grid", "n_trials": 100},
            "search_space": {"training.lr": {"type": "fixed", "value": 0.001}},
        }
        sampler, budget = create_sampler(self.base, tuning)
        self.assertEqual(budget, 1)
        study = optuna.create_study(sampler=sampler)
        study.optimize(lambda trial: suggest_config(trial, self.base, tuning)["training"]["lr"], n_trials=budget)
        self.assertEqual(len(study.trials), 1)

    def test_grid_rejects_numeric_distributions_and_duplicate_choices(self):
        for kind in ("float", "int"):
            tuning = {"search_space": {"training.lr": {"type": kind, "low": 1, "high": 2}}}
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "Grid search requires"):
                grid_search_space(tuning)
        for field, choices in [
            ("training.lr", [0.001, 0.001]),
            ("model.hidden_dims", [[8, 8], "8,8"]),
        ]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "unique"):
                make_distribution(field, {"type": "categorical", "choices": choices})

    def test_checkpoint_options_and_reuse_flags_are_validated(self):
        for options in [
            {"enabled": "true"}, {"save_last": True}, {"save_top_k": 3}, None,
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                checkpoint_settings({"checkpointing": options})
        self.assertFalse(checkpoint_settings({})["enabled"])
        self.tuning["study"]["reuse_duplicates"] = "false"
        with self.assertRaisesRegex(ValueError, "reuse_duplicates"):
            validate_tuning_config(self.base, self.tuning)


class RegressionTuningIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.base = read_yaml(ROOT / "configs/train/mlp_reg_l11_to_params_masked_windows.yaml")
        self.base["data"]["batch_size"] = 8
        self.base["data"]["pin_memory"] = False
        self.base["model"]["hidden_dims"] = [8, 8]
        generator = torch.Generator().manual_seed(9)
        curves = torch.rand(40, 4, 100, generator=generator) * 100
        parameters = torch.rand(40, 7, generator=generator) + 0.1
        parameters[:, 6] = 1
        raw = SimpleNamespace(
            curve_names=["L11", "L12", "L11B", "L12B"],
            param_names=["t", "alpha", "delta", "gamma", "eposs", "eweight", "accdon"],
            get_curves=lambda: curves, get_parameters=lambda: parameters,
            get_tempaxis=lambda: np.logspace(0, 3, 100),
        )
        loader = patch("src.data.datamodule.TransportDataset", return_value=raw)
        loader.start()
        self.addCleanup(loader.stop)

    def tuning(self):
        return {
            "study": {"n_trials": 1, "sampler": "random", "seed": 42, "reuse_duplicates": True},
            "training": {
                "max_epochs": -1, "max_steps": 2, "accelerator": "cpu", "devices": 1,
                "early_stopping": False, "log_every_n_steps": 1,
            },
            "checkpointing": {"enabled": True, "save_last": True, "save_weights_only": False},
            "search_space": {"training.lr": {"type": "fixed", "value": 0.001}},
        }

    def test_actual_mlp_inputs_masked_flat_and_wrong_shapes(self):
        dm = TransportDataModule(self.base["data"])
        dm.setup()
        validate_input(dm, "mlp_regressor")
        self.assertEqual(dm.input_dim, 200)
        self.assertIsNone(dm.train_collator._generator)
        with self.assertRaisesRegex(ValueError, "Deep Sets requires"):
            validate_input(dm, "deepsets_regressor")
        del self.base["data"]["sample_temperature_points"]
        dm = TransportDataModule(self.base["data"])
        dm.setup()
        validate_input(dm, "mlp_regressor")
        self.assertEqual(dm.input_dim, 100)
        dm.input_dim = 200
        with self.assertRaisesRegex(ValueError, "MLP requires"):
            validate_input(dm, "mlp_regressor")

    def test_both_model_checkpoints_reload_at_mid_epoch_cutoff(self):
        for model_type, weights_only in product(("mlp_regressor", "deepsets_regressor"), (False, True)):
            with self.subTest(model=model_type, weights_only=weights_only), TemporaryDirectory() as tmp:
                base = copy.deepcopy(self.base)
                if model_type == "deepsets_regressor":
                    base["model"] = {
                        "type": model_type, "point_hidden_dims": [8, 8], "reg_hidden_dims": [8],
                        "activation": "relu", "dropout": 0.0, "pooling": "mean_max",
                    }
                    base["data"]["sample_temperature_points"]["representation"] = "set"
                tuning = self.tuning()
                tuning["checkpointing"]["save_weights_only"] = weights_only
                validate_tuning_config(base, tuning)
                study = optuna.create_study()
                study.optimize(lambda trial: objective(trial, base, tuning, Path(tmp)), n_trials=1)
                trial = study.best_trial
                attrs = trial.user_attrs
                self.assertEqual(attrs["model_type"], model_type)
                self.assertEqual(attrs["optimizer_steps"], 2)
                self.assertEqual(attrs["best_step"], 2)
                expected_key = "hidden_dims" if model_type == "mlp_regressor" else "point_hidden_dims"
                forbidden_key = "point_hidden_dims" if model_type == "mlp_regressor" else "hidden_dims"
                self.assertIn(expected_key, attrs)
                self.assertNotIn(forbidden_key, attrs)
                directory = Path(attrs["artifact_dir"])
                meta = read_yaml(directory / "metadata.yaml")
                effective = read_yaml(directory / "config.yaml")
                self.assertEqual(meta["model_type"], model_type)
                self.assertEqual(len(meta["tempaxis"]), 100)
                self.assertTrue((directory / "split_indices.pkl").is_file())
                scalers = joblib.load(directory / "scalers.pkl")
                self.assertEqual(scalers["scaler_X"].n_features_in_, 100)
                for path in (attrs["best_checkpoint"], attrs["last_checkpoint"]):
                    state = torch.load(path, map_location="cpu", weights_only=False)
                    self.assertEqual(state["global_step"], 2)
                    self.assertEqual("optimizer_states" in state, not weights_only)
                dm = TransportDataModule(effective["data"])
                dm.setup()
                loaded = RegressionModule.load_from_checkpoint(
                    attrs["best_checkpoint"], model=build_model(effective, dm), map_location="cpu",
                ).eval()
                with torch.inference_mode():
                    x, y = dm.val_set.tensors
                    mse = (loaded(x) - y).square().mean().item()
                self.assertAlmostEqual(mse, trial.value, places=6)

    def test_best_checkpoint_is_not_overwritten_by_last_epoch(self):
        tuning = self.tuning()
        tuning["training"].update(max_epochs=2, max_steps=-1)
        tuning["search_space"]["training.lr"]["value"] = 0.0
        with TemporaryDirectory() as tmp:
            study = optuna.create_study()
            study.optimize(lambda trial: objective(trial, self.base, tuning, Path(tmp)), n_trials=1)
            attrs = study.best_trial.user_attrs
            best = torch.load(attrs["best_checkpoint"], map_location="cpu", weights_only=False)
            last = torch.load(attrs["last_checkpoint"], map_location="cpu", weights_only=False)
            # With zero LR and no dropout, validation ties; keep the first best.
            self.assertEqual(attrs["best_step"], 4)
            self.assertEqual(best["global_step"], 4)
            self.assertEqual(last["global_step"], 8)

    def test_duplicate_results_reuse_artifacts_without_training(self):
        tuning = self.tuning()
        with TemporaryDirectory() as tmp:
            study = optuna.create_study()
            run = lambda trial: objective(trial, self.base, tuning, Path(tmp))
            study.optimize(run, n_trials=3)
            original = study.trials[0]
            for trial in study.trials[1:]:
                self.assertEqual(trial.value, original.value)
                self.assertEqual(trial.user_attrs["optimizer_steps"], 0)
                self.assertEqual(trial.user_attrs["source_optimizer_steps"], 2)
                self.assertEqual(trial.user_attrs["reused_from_trial"], 0)
                self.assertEqual(trial.user_attrs["best_checkpoint"], original.user_attrs["best_checkpoint"])
                self.assertFalse((Path(trial.user_attrs["trial_dir"]) / "tensorboard").exists())
            # Never reuse a cached score when its requested checkpoint is gone.
            Path(original.user_attrs["best_checkpoint"]).unlink()
            study.optimize(run, n_trials=1)
            replacement = study.trials[-1]
            self.assertNotIn("reused_from_trial", replacement.user_attrs)
            self.assertEqual(replacement.user_attrs["optimizer_steps"], 2)
            self.assertTrue(Path(replacement.user_attrs["best_checkpoint"]).is_file())

    def test_disabling_duplicate_reuse_retrains(self):
        tuning = self.tuning()
        tuning["study"]["reuse_duplicates"] = False
        tuning["checkpointing"] = {"enabled": False}
        with TemporaryDirectory() as tmp:
            study = optuna.create_study()
            study.optimize(lambda trial: objective(trial, self.base, tuning, Path(tmp)), n_trials=2)
            for trial in study.trials:
                self.assertEqual(trial.user_attrs["optimizer_steps"], 2)
                self.assertNotIn("reused_from_trial", trial.user_attrs)
                self.assertIsNone(trial.user_attrs["best_checkpoint"])
            self.assertFalse(list(Path(tmp).rglob("*.ckpt")))

    def test_cli_grid_runs_each_mlp_configuration_once(self):
        tuning = self.tuning()
        tuning["base_config"] = "base.yaml"
        tuning["study"].update(name="mlp_grid_smoke", sampler="grid", n_trials=20, output_root="results")
        tuning["search_space"] = {
            "model.hidden_dims": {"type": "categorical", "choices": [[8], [16]]},
            "training.lr": {"type": "categorical", "choices": [0.0001, 0.001]},
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_yaml(root / "base.yaml", self.base)
            write_yaml(root / "tuning.yaml", tuning)
            output = main(["--tuning-config", str(root / "tuning.yaml")])
            study = optuna.load_study(study_name="mlp_grid_smoke", storage=f"sqlite:///{output / 'study.db'}")
            self.assertEqual(len(study.trials), 4)
            self.assertEqual(len({json.dumps(t.params, sort_keys=True) for t in study.trials}), 4)
            self.assertEqual(study.user_attrs["planned_trials"], 4)
            for trial in study.trials:
                self.assertEqual(trial.state, optuna.trial.TrialState.COMPLETE)
                self.assertEqual(trial.user_attrs["model_type"], "mlp_regressor")
                self.assertEqual(trial.user_attrs["input_dim"], 200)
                self.assertEqual(trial.user_attrs["optimizer_steps"], 2)
                self.assertNotIn("reused_from_trial", trial.user_attrs)
                self.assertTrue(Path(trial.user_attrs["best_checkpoint"]).is_file())
            best = read_yaml(output / "best_trial.yaml")
            self.assertTrue(Path(best["user_attrs"]["best_checkpoint"]).is_file())
            config = read_yaml(output / "best_config.yaml")
            self.assertEqual(config["model"]["type"], "mlp_regressor")
            self.assertIsInstance(config["model"]["hidden_dims"], list)
            self.assertEqual(config["training"]["max_epochs"], self.base["training"]["max_epochs"])
            self.assertNotIn("max_steps", config["training"])


if __name__ == "__main__":
    unittest.main()
