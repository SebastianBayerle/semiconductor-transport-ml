"""Training-entry-point coverage for the existing variable-size set Transformer."""

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from scripts.train import main, make_lightning_module, make_model
from src.lightning_modules.regression_module import RegressionModule
from src.models.transformer import SetTransformerRegressor


ROOT = Path(__file__).resolve().parents[2]


def load_config(filename):
    with (ROOT / "configs" / "train" / filename).open() as file:
        return yaml.safe_load(file)


class TransformerTrainingTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config("transformer_reg_l11_to_params_matched_windows.yaml")
        self.dimensions = SimpleNamespace(input_dim=None, output_dim=6)

    def test_matched_config_preserves_data_and_budget(self):
        sets = load_config("setmlp_reg_l11_to_params_matched_windows.yaml")
        for key in ("data", "training", "seed"):
            self.assertEqual(self.config[key], sets[key])
        model = make_model(self.config, self.dimensions)
        self.assertIsInstance(model, SetTransformerRegressor)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2041606)
        self.assertIs(make_lightning_module(self.config, model).model, model)

    def test_legacy_transformer_config_and_factory_defaults(self):
        legacy = load_config("transformer_regression_l11_pos_temp_sampled.yaml")
        model = make_model(legacy, self.dimensions)
        self.assertIsInstance(model, SetTransformerRegressor)
        self.assertEqual(model.input_embedding[0].out_features, 128)
        self.config["model"] = {"type": "set_transformer_regressor"}
        model = make_model(self.config, self.dimensions)
        self.assertEqual(model.transformer.layers[0].linear1.out_features, 512)
        # Omitted window representation must still mean set inputs.
        del self.config["data"]["sample_temperature_points"]["representation"]
        self.assertIsInstance(make_model(self.config, self.dimensions), SetTransformerRegressor)

    def test_factory_forwards_model_options(self):
        self.config["model"].update(
            hidden_dim=24, num_heads=3, num_layers=3, feedforward_dim=48,
            activation="gelu", norm_first=False, dropout=0.2, pooling="mean",
        )
        model = make_model(self.config, self.dimensions)
        layer = model.transformer.layers[0]
        self.assertEqual(len(model.transformer.layers), 3)
        self.assertEqual(layer.self_attn.num_heads, 3)
        self.assertEqual(layer.linear1.out_features, 48)
        self.assertEqual(layer.dropout.p, 0.2)
        self.assertFalse(layer.norm_first)
        self.assertEqual(model.pooling, "mean")
        self.assertIsInstance(model.input_embedding[1], torch.nn.GELU)

    def test_wrong_representation_and_invalid_heads_are_rejected(self):
        bad = copy.deepcopy(self.config)
        bad["data"]["sample_temperature_points"]["representation"] = "masked_mlp"
        with self.assertRaisesRegex(ValueError, "requires mlp_regressor"):
            make_model(bad, self.dimensions)
        bad["data"]["sample_temperature_points"]["representation"] = "typo"
        with self.assertRaisesRegex(ValueError, "Unknown window representation"):
            make_model(bad, self.dimensions)
        self.config["model"]["num_heads"] = 3
        with self.assertRaisesRegex(ValueError, "must be divisible"):
            make_model(self.config, self.dimensions)

    def test_variable_lengths_permutation_invariance_and_gradients(self):
        self.config["model"].update(hidden_dim=16, feedforward_dim=32)
        model = make_model(self.config, self.dimensions).eval()
        for n_points in (1, 25, 38, 100):
            with self.subTest(n_points=n_points):
                x = torch.randn(2, n_points, 2)
                with torch.inference_mode():
                    result = model(x)
                    permuted = model(x[:, torch.randperm(n_points)])
                self.assertEqual(result.shape, (2, 6))
                self.assertTrue(torch.isfinite(result).all())
                torch.testing.assert_close(result, permuted, atol=1e-6, rtol=1e-5)
        model.train()
        model(torch.randn(2, 25, 2)).square().mean().backward()
        self.assertTrue(all(
            p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
        ))

    def test_transformer_adamw_excludes_biases_and_layernorm(self):
        self.config["model"].update(hidden_dim=16, feedforward_dim=32)
        self.config["training"].update(lr=0.01, weight_decay=0.1)
        model = make_model(self.config, self.dimensions)
        module = make_lightning_module(self.config, model)
        optimizer = module.configure_optimizers()
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertTrue(module.hparams.exclude_bias_and_norm_from_weight_decay)
        self.assertEqual(len(optimizer.param_groups), 2)
        ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters() if p.requires_grad})
        decay_by_id = {
            id(p): group["weight_decay"] for group in optimizer.param_groups for p in group["params"]
        }
        before = {}
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                excluded = name.endswith("bias") or ".norm1." in name or ".norm2." in name
                self.assertEqual(decay_by_id[id(parameter)], 0.0 if excluded else 0.1, name)
                parameter.fill_(1.0)  # Nonzero biases make accidental decay detectable.
                before[name] = parameter.clone()
                parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        for name, parameter in model.named_parameters():
            factor = 1.0 - 0.01 * decay_by_id[id(parameter)]
            torch.testing.assert_close(parameter, before[name] * factor)

    def test_existing_models_keep_uniform_weight_decay(self):
        for filename in (
            "mlp_reg_l11_to_params_masked_windows.yaml",
            "setmlp_reg_l11_to_params_matched_windows.yaml",
        ):
            with self.subTest(filename=filename):
                config = load_config(filename)
                config["training"]["weight_decay"] = 0.1
                config["model"].update(hidden_dims=[16], point_hidden_dims=[16], reg_hidden_dims=[16])
                model = make_model(config, SimpleNamespace(input_dim=200, output_dim=6))
                module = make_lightning_module(config, model)
                optimizer = module.configure_optimizers()
                self.assertFalse(module.exclude_bias_and_norm_from_weight_decay)
                self.assertEqual(len(optimizer.param_groups), 1)
                self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0.1)
                self.assertEqual(
                    {id(p) for p in optimizer.param_groups[0]["params"]},
                    {id(p) for p in model.parameters()},
                )
        # Direct callers, including the existing tuner, retain the old default.
        self.assertFalse(RegressionModule(torch.nn.Linear(2, 6)).exclude_bias_and_norm_from_weight_decay)

    def test_decay_groups_handle_shared_frozen_and_vector_parameters(self):
        model = torch.nn.Module()
        model.linear = torch.nn.Linear(4, 4)
        model.alias = model.linear
        model.norm = torch.nn.LayerNorm(4)
        model.vector = torch.nn.Parameter(torch.ones(4))
        model.frozen = torch.nn.Parameter(torch.ones(4), requires_grad=False)
        module = RegressionModule(model, weight_decay=0.1, exclude_bias_and_norm_from_weight_decay=True)
        optimizer = module.configure_optimizers()
        ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters() if p.requires_grad})
        decay_by_id = {
            id(p): group["weight_decay"] for group in optimizer.param_groups for p in group["params"]
        }
        self.assertEqual(decay_by_id[id(model.norm.weight)], 0.0)
        self.assertEqual(decay_by_id[id(model.vector)], 0.1)
        # Models containing only excluded parameters should also be valid.
        module = RegressionModule(
            torch.nn.LayerNorm(4), weight_decay=0.1, exclude_bias_and_norm_from_weight_decay=True,
        )
        optimizer = module.configure_optimizers()
        self.assertEqual(len(optimizer.param_groups), 1)
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0.0)

    def test_resume_rejects_missing_checkpoint_before_creating_run(self):
        with TemporaryDirectory() as temporary, patch("scripts.train.make_run_dir") as make_run:
            missing = str(Path(temporary) / "missing.ckpt")
            with patch("sys.argv", ["train.py", "--config", "unused.yaml", "--resume", missing]):
                with self.assertRaises(SystemExit) as error:
                    main()
            self.assertEqual(error.exception.code, 2)
            make_run.assert_not_called()

    def test_training_cli_saves_and_evaluates_checkpoints(self):
        generator = torch.Generator().manual_seed(9)
        curves = torch.rand(40, 4, 100, generator=generator) * 100
        parameters = torch.rand(40, 7, generator=generator) + 0.1
        parameters[:, 6] = 1
        raw = SimpleNamespace(
            curve_names=["L11", "L12", "L11B", "L12B"],
            param_names=["t", "alpha", "delta", "gamma", "eposs", "eweight", "accdon"],
            get_curves=lambda: curves,
            get_parameters=lambda: parameters,
            get_tempaxis=lambda: np.logspace(0, 3, 100),
        )
        config = copy.deepcopy(self.config)
        config["model"].update(hidden_dim=16, feedforward_dim=32)
        config["data"].update(batch_size=8, pin_memory=False)
        config["training"].update(max_epochs=2, accelerator="cpu", log_every_n_steps=1, weight_decay=0.01)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config["run_root"] = str(root / "runs")
            path = root / "config.yaml"
            with path.open("w") as file:
                yaml.safe_dump(config, file)
            with patch("src.data.datamodule.TransportDataset", return_value=raw), patch(
                "sys.argv", ["train.py", "--config", str(path)],
            ):
                main()
            runs = list((root / "runs").iterdir())
            self.assertEqual(len(runs), 1)
            with (runs[0] / "final_metrics.yaml").open() as file:
                metrics = yaml.safe_load(file)
            self.assertTrue(np.isfinite(metrics["val_metrics"][0]["val_loss"]))
            self.assertTrue(np.isfinite(metrics["test_metrics"][0]["test_loss"]))
            self.assertTrue(Path(metrics["best_checkpoint"]).is_file())
            last = torch.load(runs[0] / "checkpoints/last.ckpt", map_location="cpu", weights_only=False)
            self.assertEqual(last["global_step"], 8)
            self.assertEqual(
                [group["weight_decay"] for group in last["optimizer_states"][0]["param_groups"]],
                [0.01, 0.0],
            )
            loaded = RegressionModule.load_from_checkpoint(
                metrics["best_checkpoint"], model=make_model(config, self.dimensions), map_location="cpu",
            )
            self.assertTrue(loaded.exclude_bias_and_norm_from_weight_decay)
            self.assertEqual(len(loaded.configure_optimizers().param_groups), 2)
            for artifact in ("config.yaml", "scalers.pkl", "split_indices.pkl", "metadata.yaml"):
                self.assertTrue((runs[0] / artifact).is_file())

            # Resume into a separate run: restore weights/Adam state, then train
            # just epoch 3 (four more batches), not three additional epochs.
            source = runs[0] / "checkpoints/last.ckpt"
            source_bytes = source.read_bytes()
            config["experiment_name"] = "resumed_transformer"
            config["training"]["max_epochs"] = 3
            with path.open("w") as file:
                yaml.safe_dump(config, file)
            restored = []

            def check_restored(module):
                self.assertEqual(module.trainer.global_step, 8)
                for key, value in module.state_dict().items():
                    torch.testing.assert_close(value.cpu(), last["state_dict"][key], rtol=0, atol=0)
                state = module.trainer.optimizers[0].state_dict()
                self.assertEqual(state["param_groups"], last["optimizer_states"][0]["param_groups"])
                for key, values in state["state"].items():
                    for name, value in values.items():
                        torch.testing.assert_close(
                            value.cpu(), last["optimizer_states"][0]["state"][key][name],
                            rtol=0, atol=0,
                        )
                restored.append(True)

            with patch("src.data.datamodule.TransportDataset", return_value=raw), patch(
                "sys.argv", ["train.py", "--config", str(path), "--resume", str(source)],
            ), patch.object(RegressionModule, "on_train_start", check_restored):
                main()
            self.assertEqual(restored, [True])
            resumed = next(p for p in (root / "runs").iterdir() if p != runs[0])
            checkpoint = torch.load(resumed / "checkpoints/last.ckpt", map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["global_step"], 12)
            self.assertEqual(checkpoint["epoch"], 2)
            self.assertTrue(all(
                state["step"].item() == 12 for state in checkpoint["optimizer_states"][0]["state"].values()
            ))
            self.assertEqual(source.read_bytes(), source_bytes)
            with (resumed / "resume.yaml").open() as file:
                self.assertEqual(yaml.safe_load(file)["checkpoint"], str(source.resolve()))
            with (resumed / "final_metrics.yaml").open() as file:
                result = yaml.safe_load(file)
            self.assertTrue(Path(result["best_checkpoint"]).is_file())
            self.assertTrue(np.isfinite(result["test_metrics"][0]["test_loss"]))


if __name__ == "__main__":
    unittest.main()
