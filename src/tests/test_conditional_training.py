"""Tests for joint accdon classification and conditional regression."""

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.plugins.environments import LightningEnvironment
import torch
import yaml

from scripts.train import make_lightning_module, make_model
from src.data.datamodule import TransportDataModule
from src.data.preprocessing import signed_log10
from src.lightning_modules.conditional_module import ConditionalRegressionModule
from src.models.transformer import ConditionalSetTransformer


ROOT = Path(__file__).resolve().parents[2]


class ConditionalTrainingTests(unittest.TestCase):
    def setUp(self):
        with (ROOT / "configs/train/conditional_transformer_l11_to_params_windows.yaml").open() as file:
            self.run_config = yaml.safe_load(file)
        self.run_config["model"].update(hidden_dim=16, num_heads=4, num_layers=1,
                                        feedforward_dim=32, head_hidden_dim=12)
        self.run_config["data"].update(batch_size=8, pin_memory=False)

        generator = torch.Generator().manual_seed(12)
        self.curves = torch.rand(40, 4, 100, generator=generator) * 100
        self.parameters = torch.rand(40, 7, generator=generator) + 0.1
        # Two accdon branches for every continuous parameter point.
        self.parameters[1::2, :6] = self.parameters[::2, :6]
        self.parameters[:, 6] = torch.tensor([-1.0, 1.0]).repeat(20)
        self.raw = SimpleNamespace(
            curve_names=["L11", "L12", "L11B", "L12B"],
            param_names=["t", "alpha", "delta", "gamma", "eposs", "eweight", "accdon"],
            get_curves=lambda: self.curves,
            get_parameters=lambda: self.parameters,
            get_tempaxis=lambda: np.logspace(0, 3, 100),
        )

    def test_joint_target_preserves_label_and_scales_only_parameters(self):
        with patch("src.data.datamodule.TransportDataset", return_value=self.raw):
            dm = TransportDataModule(self.run_config["data"])
            dm.setup()

        self.assertEqual(dm.output_dim, 6)
        self.assertEqual(dm.train_set.tensors[1].shape, (28, 7))
        labels = dm.train_set.tensors[1][:, 0]
        self.assertEqual(set(labels.tolist()), {0.0, 1.0})
        expected_parameters = self.parameters[dm.train_idx, :6].numpy().copy()
        expected_parameters[:, [3, 5]] = np.log10(expected_parameters[:, [3, 5]])
        np.testing.assert_allclose(dm.scaler_Y.mean_, expected_parameters.mean(0), rtol=1e-6)
        np.testing.assert_allclose(dm.train_set.tensors[1][:, 1:].mean(0), 0, atol=1e-6)
        train_groups = {tuple(row.tolist()) for row in self.parameters[dm.train_idx, :6]}
        val_groups = {tuple(row.tolist()) for row in self.parameters[dm.val_idx, :6]}
        test_groups = {tuple(row.tolist()) for row in self.parameters[dm.test_idx, :6]}
        self.assertFalse(train_groups & val_groups)
        self.assertFalse(train_groups & test_groups)
        self.assertFalse(val_groups & test_groups)
        full_x = signed_log10(self.curves[:, 0]).numpy()
        np.testing.assert_allclose(dm.scaler_X.mean_, full_x[dm.train_idx].mean(0), rtol=1e-6)

    def test_model_outputs_both_hypotheses_and_is_permutation_invariant(self):
        model = make_model(self.run_config, SimpleNamespace(input_dim=None, output_dim=6)).eval()
        self.assertIsInstance(model, ConditionalSetTransformer)
        x = torch.randn(3, 17, 2)
        with torch.inference_mode():
            output = model(x)
            permuted = model(x[:, torch.randperm(17)])
        self.assertEqual(output["class_logits"].shape, (3,))
        self.assertEqual(output["positive_params"].shape, (3, 6))
        self.assertEqual(output["negative_params"].shape, (3, 6))
        for key in output:
            torch.testing.assert_close(output[key], permuted[key], atol=1e-6, rtol=1e-5)

    def test_loss_uses_true_class_not_classifier_confidence(self):
        model = make_model(self.run_config, SimpleNamespace(input_dim=None, output_dim=6))
        module = make_lightning_module(self.run_config, model)
        self.assertIsInstance(module, ConditionalRegressionModule)

        # Deliberately wrong, very negative logits for positive examples.
        outputs = {
            "class_logits": torch.full((4,), -10.0, requires_grad=True),
            "positive_params": torch.ones(4, 6, requires_grad=True),
            "negative_params": torch.ones(4, 6, requires_grad=True),
        }
        target = torch.cat([torch.ones(4, 1), torch.zeros(4, 6)], dim=1)
        total, class_loss, regression_loss, accuracy = module.compute_losses(outputs, target)
        self.assertAlmostEqual(regression_loss.item(), 1.0)
        self.assertEqual(accuracy.item(), 0.0)
        total.backward()
        self.assertGreater(outputs["positive_params"].grad.abs().sum().item(), 0)
        self.assertEqual(outputs["negative_params"].grad.abs().sum().item(), 0)
        self.assertGreater(class_loss.item(), 9.0)

    def test_training_smoke(self):
        with patch("src.data.datamodule.TransportDataset", return_value=self.raw):
            dm = TransportDataModule(self.run_config["data"])
            dm.setup()
            model = make_model(self.run_config, dm)
            module = make_lightning_module(self.run_config, model)
            with TemporaryDirectory() as root:
                trainer = pl.Trainer(
                    default_root_dir=root, accelerator="cpu", devices=1, max_epochs=1,
                    limit_train_batches=1, limit_val_batches=1, limit_test_batches=1,
                    num_sanity_val_steps=0, logger=False, enable_checkpointing=False,
                    enable_progress_bar=False, enable_model_summary=False,
                    plugins=[LightningEnvironment()],
                )
                trainer.fit(module, datamodule=dm)
                metrics = trainer.test(module, datamodule=dm, verbose=False)[0]
        for name in ("test_loss", "test_class_loss", "test_reg_loss", "test_class_accuracy"):
            self.assertTrue(np.isfinite(metrics[name]))

    def test_conditional_model_and_target_must_be_paired(self):
        dimensions = SimpleNamespace(input_dim=None, output_dim=6)
        bad = copy.deepcopy(self.run_config)
        bad["data"]["target"]["type"] = "parameters"
        with self.assertRaisesRegex(ValueError, "must be used together"):
            make_model(bad, dimensions)
        bad = copy.deepcopy(self.run_config)
        bad["model"]["type"] = "set_transformer_regressor"
        with self.assertRaisesRegex(ValueError, "must be used together"):
            make_model(bad, dimensions)

    def test_filtering_accdon_is_rejected(self):
        config = copy.deepcopy(self.run_config["data"])
        config["filters"] = {"accdon": 1.0}
        with self.assertRaisesRegex(ValueError, "both classes"):
            TransportDataModule(config).setup()


if __name__ == "__main__":
    unittest.main()
