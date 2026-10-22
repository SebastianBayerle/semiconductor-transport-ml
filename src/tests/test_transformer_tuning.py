"""Transformer search dimensions, coupled widths, optimizer policy and artifacts."""

import copy
from itertools import product
import math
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
    build_model, grid_search_space, main, make_distribution, objective,
    suggest_config, validate_input, validate_tuning_config,
)
from src.data.datamodule import TransportDataModule
from src.lightning_modules.regression_module import RegressionModule
from src.models.transformer import SetTransformerRegressor


ROOT = Path(__file__).resolve().parents[2]


def read_yaml(path):
    with Path(path).open() as file:
        return yaml.safe_load(file)


def write_yaml(path, value):
    with Path(path).open("w") as file:
        yaml.safe_dump(value, file)


class TransformerTuningConfigTests(unittest.TestCase):
    def setUp(self):
        self.base = read_yaml(ROOT / "configs/train/transformer_reg_l11_to_params_matched_windows.yaml")
        self.tuning = read_yaml(ROOT / "configs/tune/tune_transformer_normal_windows.yaml")

    def fixed_trial(self, width=256, depth=2):
        return optuna.trial.FixedTrial({
            "model.hidden_dim": width, "model.num_layers": depth,
            "training.lr": 0.0003, "training.weight_decay": 0.001,
        })

    def test_requested_search_and_all_coupled_architectures(self):
        validate_tuning_config(self.base, self.tuning)
        before = copy.deepcopy((self.base, self.tuning))
        lr = make_distribution("training.lr", self.tuning["search_space"]["training.lr"])
        self.assertEqual((lr.low, lr.high, lr.log), (1e-5, 1e-3, True))
        self.assertEqual(
            self.tuning["search_space"]["training.weight_decay"]["choices"],
            [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
        )
        self.assertEqual(self.tuning["search_space"]["model.num_layers"]["choices"], [2, 4, 6, 8])
        for width, depth in product(
            self.tuning["search_space"]["model.hidden_dim"]["choices"], (2, 4, 6, 8),
        ):
            with self.subTest(width=width, depth=depth):
                trial = self.fixed_trial(width, depth)
                config = suggest_config(trial, self.base, self.tuning)
                self.assertEqual(config["model"]["hidden_dim"], width)
                self.assertEqual(config["model"]["num_layers"], depth)
                self.assertEqual(config["model"]["feedforward_dim"], 4 * width)
                self.assertEqual(config["model"]["num_heads"], width // 64)
                self.assertNotIn("model.feedforward_dim", trial.params)
                self.assertNotIn("model.num_heads", trial.params)
                self.assertEqual(config["data"], self.base["data"])
                self.assertEqual(config["training"]["max_steps"], 23200)
                self.assertEqual(config["model"]["dropout"], 0.0)
                exported = suggest_config(trial, self.base, self.tuning, for_tuning=False)
                self.assertEqual(exported["model"], config["model"])
                self.assertEqual(exported["training"]["max_epochs"], 500)
                self.assertNotIn("max_steps", exported["training"])
        self.assertEqual((self.base, self.tuning), before)
        config = suggest_config(self.fixed_trial(), self.base, self.tuning)
        model = build_model(config, SimpleNamespace(output_dim=6))
        self.assertIsInstance(model, SetTransformerRegressor)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2041606)

    def test_efficient_lr_grid_preserves_architecture_and_export_budget(self):
        path = ROOT / "configs/tune/tune_transformer_efficient_256x6_lr.yaml"
        tuning = read_yaml(path)
        base = read_yaml(path.parent / tuning["base_config"])
        validate_tuning_config(base, tuning)
        rates = [1.5e-4, 2.0e-4, 0.00028521953430195036, 4.0e-4, 6.0e-4]
        self.assertEqual(grid_search_space(tuning), {"training.lr": rates})
        self.assertEqual(tuning["study"]["sampler"], "grid")
        self.assertEqual(tuning["study"]["n_trials"], len(rates))
        self.assertIn(base["training"]["lr"], rates)
        reference = None
        for rate in rates:
            with self.subTest(lr=rate):
                trial = optuna.trial.FixedTrial({"training.lr": rate})
                config = suggest_config(trial, base, tuning)
                self.assertEqual(config["model"], base["model"])
                self.assertEqual(config["data"], base["data"])
                self.assertEqual(config["training"]["weight_decay"], 1e-4)
                self.assertEqual(config["training"]["max_epochs"], 500)
                self.assertEqual(config["training"]["max_steps"], -1)
                self.assertFalse(config["training"]["early_stopping"])
                self.assertEqual(config["training"].pop("lr"), rate)
                if reference is None:
                    reference = config
                self.assertEqual(config, reference)
                exported = suggest_config(trial, base, tuning, for_tuning=False)
                expected = copy.deepcopy(base)
                expected["training"]["lr"] = rate
                self.assertEqual(exported, expected)
                self.assertEqual(exported["training"]["max_epochs"], 4500)

    def test_derived_fields_are_independent_of_yaml_order(self):
        expected = suggest_config(self.fixed_trial(), self.base, self.tuning)
        self.tuning["search_space"] = dict(reversed(list(self.tuning["search_space"].items())))
        validate_tuning_config(self.base, self.tuning)
        actual = suggest_config(self.fixed_trial(), self.base, self.tuning)
        self.assertEqual(actual, expected)

    def test_integer_architecture_ranges_work(self):
        self.tuning["search_space"]["model.hidden_dim"] = {
            "type": "int", "low": 128, "high": 512, "step": 128,
        }
        self.tuning["search_space"]["model.num_layers"] = {
            "type": "int", "low": 2, "high": 6, "step": 2,
        }
        validate_tuning_config(self.base, self.tuning)
        config = suggest_config(self.fixed_trial(384, 4), self.base, self.tuning)
        self.assertEqual(config["model"]["num_heads"], 6)
        self.assertEqual(config["model"]["feedforward_dim"], 1536)

    def test_invalid_derived_specs_fail_early(self):
        for spec in (
            {"type": "derived", "source": "training.lr"},
            {"type": "derived", "source": "model.hidden_dim", "divisor": 0},
            {"type": "derived", "source": "model.hidden_dim", "divisor": True},
            {"type": "derived", "source": "model.hidden_dim", "multiplier": 0.5},
            {"type": "derived", "source": "model.hidden_dim", "expression": "width * 4"},
        ):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                make_distribution("model.num_heads", spec)
        with self.assertRaisesRegex(ValueError, "Derived specifications"):
            make_distribution("training.lr", {"type": "derived", "source": "model.hidden_dim"})
        self.tuning["search_space"]["model.hidden_dim"]["choices"] = [128, 130]
        with self.assertRaisesRegex(ValueError, "positive integer"):
            validate_tuning_config(self.base, self.tuning)

    def test_invalid_architecture_choices_fail_before_training(self):
        for path, spec in (
            ("model.hidden_dim", {"type": "categorical", "choices": [True]}),
            ("model.num_layers", {"type": "fixed", "value": 0}),
            ("model.hidden_dim", {"type": "float", "low": 128, "high": 512}),
            ("model.num_heads", {"type": "fixed", "value": 3}),
            ("model.feedforward_dim", {"type": "fixed", "value": "1024"}),
            ("model.norm_first", {"type": "categorical", "choices": [True, "false"]}),
            ("model.dropout", {"type": "categorical", "choices": [0.0, 2.0]}),
        ):
            tuning = copy.deepcopy(self.tuning)
            tuning["search_space"][path] = spec
            with self.subTest(path=path, spec=spec), self.assertRaises(ValueError):
                validate_tuning_config(self.base, tuning)
        self.base["model"]["point_dim"] = 3
        with self.assertRaisesRegex(ValueError, "point_dim"):
            validate_tuning_config(self.base, self.tuning)

    def test_protected_fields_and_wrong_representations_are_rejected(self):
        for model_type in ("mlp_regressor", "deepsets_regressor"):
            base = copy.deepcopy(self.base)
            base["model"]["type"] = model_type
            if model_type == "mlp_regressor":
                base["data"]["sample_temperature_points"]["representation"] = "masked_mlp"
            with self.subTest(model_type=model_type), self.assertRaisesRegex(ValueError, "Unsupported search field"):
                validate_tuning_config(base, self.tuning)
        for path in ("model.hidden_dims", "model.point_hidden_dims", "data.seed"):
            tuning = copy.deepcopy(self.tuning)
            tuning["search_space"][path] = {"type": "fixed", "value": [8]}
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Unsupported search field"):
                validate_tuning_config(self.base, tuning)
        self.base["data"]["sample_temperature_points"]["representation"] = "masked_mlp"
        with self.assertRaisesRegex(ValueError, "representation: set"):
            validate_tuning_config(self.base, self.tuning)

    def test_grid_excludes_derived_dimensions(self):
        with self.assertRaisesRegex(ValueError, "Grid search requires"):
            grid_search_space(self.tuning)
        self.tuning["search_space"]["training.lr"] = {"type": "fixed", "value": 0.0003}
        self.tuning["study"]["sampler"] = "grid"
        validate_tuning_config(self.base, self.tuning)
        grid = grid_search_space(self.tuning)
        expected = math.prod(
            len(self.tuning["search_space"][path]["choices"])
            for path in ("model.hidden_dim", "model.num_layers", "training.weight_decay")
        )
        self.assertEqual(math.prod(map(len, grid.values())), expected)
        self.assertNotIn("model.num_heads", grid)
        self.assertNotIn("model.feedforward_dim", grid)

    def test_missing_model_options_are_saved_as_resolved_defaults(self):
        self.base["model"] = {"type": "set_transformer_regressor"}
        self.tuning["search_space"] = {"training.lr": {"type": "fixed", "value": 0.0003}}
        validate_tuning_config(self.base, self.tuning)
        config = suggest_config(optuna.trial.FixedTrial({}), self.base, self.tuning)
        self.assertEqual(config["model"]["hidden_dim"], 128)
        self.assertEqual(config["model"]["feedforward_dim"], 512)
        self.assertEqual(config["model"]["num_heads"], 4)
        self.assertTrue(config["model"]["norm_first"])


class TransformerTuningIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.base = read_yaml(ROOT / "configs/train/transformer_reg_l11_to_params_matched_windows.yaml")
        self.base["data"].update(batch_size=8, pin_memory=False)
        self.tuning = read_yaml(ROOT / "configs/tune/tune_transformer_normal_windows.yaml")
        self.tuning["training"].update(accelerator="cpu", max_steps=2, log_every_n_steps=1)
        self.tuning["study"].update(sampler="grid", n_trials=20, name="transformer_smoke", output_root="results")
        self.tuning["search_space"].update({
            "model.hidden_dim": {"type": "categorical", "choices": [16, 32]},
            "model.num_layers": {"type": "categorical", "choices": [1, 2]},
            "model.num_heads": {"type": "derived", "source": "model.hidden_dim", "divisor": 8},
            "training.lr": {"type": "fixed", "value": 0.001},
            "training.weight_decay": {"type": "categorical", "choices": [0.0, 0.01]},
            "data.batch_size": {"type": "fixed", "value": 8},
        })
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

    def test_actual_set_input_validation_without_advancing_rng(self):
        dm = TransportDataModule(self.base["data"])
        dm.setup()
        validate_input(dm, "set_transformer_regressor")
        self.assertIsNone(dm.train_collator._generator)
        self.base["data"]["sample_temperature_points"]["representation"] = "masked_mlp"
        dm = TransportDataModule(self.base["data"])
        dm.setup()
        with self.assertRaisesRegex(ValueError, "Set Transformer requires"):
            validate_input(dm, "set_transformer_regressor")

    def test_cli_exports_derived_dimensions_and_correct_optimizer_checkpoints(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tuning["base_config"] = "base.yaml"
            write_yaml(root / "base.yaml", self.base)
            write_yaml(root / "tuning.yaml", self.tuning)
            output = main(["--tuning-config", str(root / "tuning.yaml")])
            study = optuna.load_study(study_name="transformer_smoke", storage=f"sqlite:///{output / 'study.db'}")
            self.assertEqual(len(study.trials), 8)
            for trial in study.trials:
                self.assertEqual(trial.state, optuna.trial.TrialState.COMPLETE)
                attrs = trial.user_attrs
                self.assertEqual(attrs["model_type"], "set_transformer_regressor")
                self.assertEqual(attrs["input_representation"], "set")
                self.assertEqual(attrs["optimizer_steps"], 2)
                self.assertEqual(attrs["best_step"], 2)
                self.assertEqual(attrs["feedforward_dim"], 4 * attrs["hidden_dim"])
                self.assertEqual(attrs["num_heads"], attrs["hidden_dim"] // 8)
                self.assertNotIn("hidden_dims", attrs)
                self.assertNotIn("point_hidden_dims", attrs)
                self.assertNotIn("model.num_heads", trial.params)
                self.assertNotIn("model.feedforward_dim", trial.params)
                self.assertTrue(attrs["exclude_bias_and_norm_from_weight_decay"])
                state = torch.load(attrs["best_checkpoint"], map_location="cpu", weights_only=False)
                self.assertTrue(state["hyper_parameters"]["exclude_bias_and_norm_from_weight_decay"])
                groups = state["optimizer_states"][0]["param_groups"]
                self.assertEqual([g["weight_decay"] for g in groups], [trial.params["training.weight_decay"], 0.0])
                meta = read_yaml(Path(attrs["artifact_dir"]) / "metadata.yaml")
                self.assertEqual(meta["num_heads"], attrs["num_heads"])
            best = study.best_trial
            effective = read_yaml(Path(best.user_attrs["trial_dir"]) / "config.yaml")
            exported = read_yaml(output / "best_config.yaml")
            self.assertEqual(exported["model"], effective["model"])
            self.assertEqual(exported["training"]["max_epochs"], 500)
            self.assertNotIn("max_steps", exported["training"])
            dm = TransportDataModule(effective["data"])
            dm.setup()
            loaded = RegressionModule.load_from_checkpoint(
                best.user_attrs["best_checkpoint"], model=build_model(effective, dm), map_location="cpu",
            ).eval()
            with torch.inference_mode():
                x, y = dm.val_set.tensors
                self.assertAlmostEqual((loaded(x) - y).square().mean().item(), best.value, places=6)

    def test_duplicate_transformer_results_are_reused(self):
        self.tuning["study"]["sampler"] = "random"
        for path, value in (
            ("model.hidden_dim", 16), ("model.num_layers", 1), ("training.weight_decay", 0.01),
        ):
            self.tuning["search_space"][path] = {"type": "fixed", "value": value}
        validate_tuning_config(self.base, self.tuning)
        with TemporaryDirectory() as tmp:
            study = optuna.create_study()
            study.optimize(lambda trial: objective(trial, self.base, self.tuning, Path(tmp)), n_trials=2)
            original, reused = study.trials
            self.assertEqual(original.user_attrs["optimizer_steps"], 2)
            self.assertEqual(reused.user_attrs["optimizer_steps"], 0)
            self.assertEqual(reused.user_attrs["reused_from_trial"], 0)
            self.assertEqual(reused.user_attrs["num_heads"], 2)
            self.assertEqual(reused.user_attrs["best_checkpoint"], original.user_attrs["best_checkpoint"])
            self.assertEqual(reused.value, original.value)


if __name__ == "__main__":
    unittest.main()
