"""Focused tests: python -m unittest src.tests.test_window_sampling -v"""

import copy
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import yaml

from src.data.datamodule import TransportDataModule
from src.data.preprocessing import sample_curve_with_temperature, signed_log10
from src.data.sampling import (
    RandomWindowCollator,
    sample_curve_with_temperature_window,
)
from src.models.setmlp import DeepSetsRegressor


class WindowSamplingTests(unittest.TestCase):
    def setUp(self):
        self.tempaxis = torch.logspace(0, 3, 100)
        self.curves = torch.arange(100, dtype=torch.float32).repeat(16, 1)
        self.targets = torch.arange(16, dtype=torch.float32).unsqueeze(1)
        self.dataset = TensorDataset(self.curves, self.targets)

    def test_contiguity_alignment_bounds_and_targets(self):
        collator = RandomWindowCollator(self.tempaxis, 15, 70, seed=42)
        lengths = set()
        for _ in range(20):
            points, targets = collator(list(self.dataset))
            length = points.shape[1]
            lengths.add(length)
            self.assertTrue(15 <= length <= 70)
            self.assertEqual(points.shape, (16, length, 2))
            torch.testing.assert_close(targets, self.targets)
            indices = points[..., 0].long()
            self.assertTrue(torch.all(indices[:, 1:] - indices[:, :-1] == 1))
            self.assertTrue(torch.all((indices >= 0) & (indices < 100)))
            self.assertGreater(indices[:, 0].unique().numel(), 1)
            torch.testing.assert_close(
                points[..., 1], collator.normalized_temp[indices]
            )
        self.assertGreater(len(lengths), 1)

    def test_normal_lengths_follow_rounded_truncated_distribution(self):
        collator = RandomWindowCollator(
            self.tempaxis, 1, 100, seed=42,
            length_distribution="normal", length_mean=25, length_std=20,
        )
        generator = collator._get_generator()
        lengths = torch.tensor([
            collator._sample_length(generator) for _ in range(20_000)
        ], dtype=torch.float64)
        self.assertTrue(torch.all((lengths >= 1) & (lengths <= 100)))

        # Independent reference: round actual Gaussian draws, then reject invalid
        # integers. Do not compare with 25/20 directly: truncation changes moments.
        reference = torch.round(
            25 + 20 * torch.randn(500_000, generator=torch.Generator().manual_seed(123))
        )
        reference = reference[(reference >= 1) & (reference <= 100)].double()
        self.assertAlmostEqual(lengths.mean().item(), reference.mean().item(), delta=0.5)
        self.assertAlmostEqual(lengths.std().item(), reference.std().item(), delta=0.5)
        # Clipping would pile roughly 12% of draws onto length 1; truncation does not.
        self.assertLess((lengths == 1).double().mean().item(), 0.03)

        for _ in range(20):
            points, targets = collator(list(self.dataset))
            indices = points[..., 0].long()
            self.assertTrue(1 <= points.shape[1] <= 100)
            self.assertTrue(torch.all(indices[:, 1:] - indices[:, :-1] == 1))
            torch.testing.assert_close(points[..., 1], collator.normalized_temp[indices])
            torch.testing.assert_close(targets, self.targets)

    def test_normal_fixed_length_bounds(self):
        collator = RandomWindowCollator(
            self.tempaxis, 38, 38, length_distribution="normal"
        )
        points, _ = collator(list(self.dataset))
        self.assertEqual(points.shape, (16, 38, 2))

    def test_invalid_normal_parameters(self):
        for kwargs in [
            {"length_distribution": "typo"},
            {"length_mean": float("nan")},
            {"length_mean": float("inf")},
            {"length_mean": "25"},
            {"length_std": 0},
            {"length_std": -20},
            {"length_std": float("inf")},
            {"length_std": True},
            {"length_mean": 1000, "length_std": 0.01},
        ]:
            options = {"length_distribution": "normal", **kwargs}
            with self.subTest(options=options), self.assertRaises(ValueError):
                RandomWindowCollator(self.tempaxis, 1, 100, **options)

    def test_full_axis_and_single_point_windows(self):
        full = sample_curve_with_temperature_window(
            self.curves, self.tempaxis, 100
        )
        torch.testing.assert_close(full[..., 0], self.curves)
        # Temperature scaling must match the existing random-point strategy.
        old = sample_curve_with_temperature(
            self.curves, self.tempaxis, 100, flatten_output=False
        )
        torch.testing.assert_close(full, old)
        single = sample_curve_with_temperature_window(
            self.curves, self.tempaxis, 1
        )
        self.assertEqual(single.shape, (16, 1, 2))

    def test_last_valid_start_is_reachable(self):
        points = sample_curve_with_temperature_window(
            self.curves[:1].repeat(200, 1), self.tempaxis, 99
        )
        self.assertEqual(set(points[:, 0, 0].tolist()), {0.0, 1.0})

    def test_fixed_evaluation_is_independent_of_global_rng(self):
        expected = sample_curve_with_temperature_window(
            self.curves, self.tempaxis, 38, seed=123
        )
        torch.rand(1000)
        actual = sample_curve_with_temperature_window(
            self.curves, self.tempaxis, 38, seed=123
        )
        torch.testing.assert_close(actual, expected)
        different = sample_curve_with_temperature_window(
            self.curves, self.tempaxis, 38, seed=124
        )
        self.assertFalse(torch.equal(actual, different))

    def test_loader_reproducibility_and_fresh_epochs(self):
        for distribution, workers in product(("uniform", "normal"), (0, 2)):
            with self.subTest(distribution=distribution, num_workers=workers):
                def make_loader():
                    return DataLoader(
                        self.dataset,
                        batch_size=4,
                        shuffle=True,
                        num_workers=workers,
                        collate_fn=RandomWindowCollator(
                            self.tempaxis, 1, 100, seed=42,
                            length_distribution=distribution,
                        ),
                        generator=torch.Generator().manual_seed(42),
                    )

                loader = make_loader()
                epoch1 = list(loader)
                epoch2 = list(loader)
                replay = make_loader()
                for expected, actual in zip(epoch1 + epoch2, list(replay) + list(replay)):
                    torch.testing.assert_close(actual[0], expected[0])
                    torch.testing.assert_close(actual[1], expected[1])
                self.assertTrue(any(
                    not torch.equal(first[0], second[0])
                    for first, second in zip(epoch1, epoch2)
                ))

    def test_invalid_inputs(self):
        for lo, hi in [(0, 20), (30, 20), (1, 101), (1.5, 20), (True, 20)]:
            with self.subTest(bounds=(lo, hi)), self.assertRaises(ValueError):
                RandomWindowCollator(self.tempaxis, lo, hi)
        for axis in ([1], [1, 1], [0, 1], [1, float("nan")], [[1, 2]]):
            with self.subTest(axis=axis), self.assertRaises(ValueError):
                RandomWindowCollator(axis, 1, 1)
        with self.assertRaisesRegex(ValueError, "lengths must match"):
            sample_curve_with_temperature_window(self.curves[:, :50], self.tempaxis, 20)
        with self.assertRaisesRegex(ValueError, "shape"):
            sample_curve_with_temperature_window(self.curves[:, None, :], self.tempaxis, 20)

    def test_deepsets_accepts_different_batch_lengths_and_backpropagates(self):
        model = DeepSetsRegressor(
            output_dim=6, point_hidden_dims=[8, 8], reg_hidden_dims=[8], dropout=0
        )
        for length in (15, 38, 100):
            points, _ = RandomWindowCollator(
                self.tempaxis, length, length
            )(list(self.dataset))
            prediction = model(points)
            self.assertEqual(prediction.shape, (16, 6))
            self.assertTrue(torch.isfinite(prediction).all())
            model.zero_grad()
            prediction.square().mean().backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))


class WindowDataModuleTests(unittest.TestCase):
    def setUp(self):
        config_path = (
            Path(__file__).resolve().parents[2]
            / "configs/train/setmlp_reg_l11_to_params_random_windows.yaml"
        )
        with config_path.open() as handle:
            self.run_config = yaml.safe_load(handle)
        self.config = self.run_config["data"]
        self.config["batch_size"] = 8
        self.config["pin_memory"] = False

        rng = torch.Generator().manual_seed(9)
        self.curves = torch.rand(40, 4, 100, generator=rng) * 100
        self.parameters = torch.rand(40, 7, generator=rng) + 0.1
        self.parameters[:, 6] = 1
        self.tempaxis = np.logspace(0, 3, 100)
        self.raw = SimpleNamespace(
            curve_names=["L11", "L12", "L11B", "L12B"],
            param_names=["t", "alpha", "delta", "gamma", "eposs", "eweight", "accdon"],
            get_curves=lambda: self.curves,
            get_parameters=lambda: self.parameters,
            get_tempaxis=lambda: self.tempaxis,
        )
        self.mock_loader = patch(
            "src.data.datamodule.TransportDataset", return_value=self.raw
        )
        self.mock_loader.start()
        self.addCleanup(self.mock_loader.stop)

    def test_repeated_setup_loads_data_once_and_keeps_state(self):
        # Lightning calls setup() for fit/validate/test after train.py's explicit call.
        dm = TransportDataModule(self.config)
        dm.setup()
        state = (dm.train_set, dm.scaler_X, dm.train_collator, dm.train_generator)
        for stage in ("fit", "validate", "test"):
            dm.setup(stage)
        self.assertEqual(self.mock_loader.target.TransportDataset.call_count, 1)
        for before, after in zip(
            state, (dm.train_set, dm.scaler_X, dm.train_collator, dm.train_generator)
        ):
            self.assertIs(before, after)

    def test_online_training_fixed_evaluation_and_train_only_scaling(self):
        dm = TransportDataModule(self.config)
        dm.setup()
        self.assertEqual(dm.train_set.tensors[0].shape, (28, 100))
        self.assertEqual(dm.val_set.tensors[0].shape, (4, 38, 2))
        self.assertEqual(dm.test_set.tensors[0].shape, (8, 38, 2))
        self.assertIsNone(dm.input_dim)
        self.assertEqual(dm.train_collator.length_distribution, "normal")
        self.assertEqual(dm.train_collator.length_mean, 25.0)
        self.assertEqual(dm.train_collator.length_std, 20.0)
        self.assertEqual(dm.output_dim, 6)
        self.assertFalse(set(dm.train_idx) & set(dm.val_idx))
        self.assertFalse(set(dm.train_idx) & set(dm.test_idx))
        self.assertFalse(set(dm.val_idx) & set(dm.test_idx))

        full_X = signed_log10(self.curves[:, 0]).numpy()
        np.testing.assert_allclose(dm.scaler_X.mean_, full_X[dm.train_idx].mean(0), rtol=1e-6)
        normalized = dm.scaler_X.transform(full_X)
        torch.testing.assert_close(
            dm.train_set.tensors[0], torch.as_tensor(normalized[dm.train_idx])
        )
        expected_val = sample_curve_with_temperature_window(
            torch.as_tensor(normalized[dm.val_idx]), self.tempaxis, 38,
            seed=self.config["seed"] + 10_000,
        )
        torch.testing.assert_close(dm.val_set.tensors[0], expected_val)
        val_before = list(dm.val_dataloader())
        test_before = list(dm.test_dataloader())
        list(dm.train_dataloader())
        list(dm.train_dataloader())
        dm.setup("validate")
        for before, after in zip(
            val_before + test_before,
            list(dm.val_dataloader()) + list(dm.test_dataloader()),
        ):
            torch.testing.assert_close(before[0], after[0])
            torch.testing.assert_close(before[1], after[1])

    def test_legacy_random_point_sampling_is_unchanged(self):
        self.config["sample_temperature_points"] = {
            "n_points": 25, "flatten_output": False, "n_train_repeats": 2,
        }
        dm = TransportDataModule(self.config)
        dm.setup()
        self.assertIsNone(dm.train_collator)
        self.assertEqual(dm.train_set.tensors[0].shape, (56, 25, 2))
        full_X = dm.scaler_X.transform(signed_log10(self.curves[:, 0]).numpy())
        expected = torch.cat([
            sample_curve_with_temperature(
                torch.as_tensor(full_X[dm.train_idx]), self.tempaxis,
                25, seed=42 + i, flatten_output=False,
            )
            for i in range(2)
        ])
        torch.testing.assert_close(dm.train_set.tensors[0], expected)

    def test_unsampled_inputs_are_unchanged(self):
        del self.config["sample_temperature_points"]
        dm = TransportDataModule(self.config)
        dm.setup()
        self.assertEqual(dm.input_dim, 100)
        self.assertIsNone(dm.train_collator)
        points, targets = next(iter(dm.train_dataloader()))
        self.assertEqual(points.shape, (8, 100))
        self.assertEqual(targets.shape, (8, 6))

    def test_training_entrypoint_smoke(self):
        import pytorch_lightning as pl
        from pytorch_lightning.plugins.environments import LightningEnvironment
        from scripts.train import make_lightning_module, make_model

        dm = TransportDataModule(self.config)
        dm.setup()
        model = make_model(self.run_config, dm)
        module = make_lightning_module(self.run_config, model)
        with TemporaryDirectory() as root:
            trainer = pl.Trainer(
                default_root_dir=root,
                accelerator="cpu", devices=1, max_epochs=2,
                limit_train_batches=2, limit_val_batches=1, limit_test_batches=1,
                num_sanity_val_steps=0, logger=False, enable_checkpointing=False,
                enable_progress_bar=False, enable_model_summary=False,
                plugins=[LightningEnvironment()],
            )
            trainer.fit(module, datamodule=dm)
            metrics = trainer.test(module, datamodule=dm, verbose=False)
        self.assertTrue(np.isfinite(metrics[0]["test_loss"]))
        self.assertTrue(torch.isfinite(trainer.callback_metrics["test_loss"]))

        incompatible = copy.deepcopy(self.run_config)
        incompatible["model"]["type"] = "mlp_regressor"
        with self.assertRaisesRegex(ValueError, "requires deepsets_regressor"):
            make_model(incompatible, dm)

    def test_unsafe_sampling_configs_fail_early(self):
        changes = [
            ("input", "temp_min", 82),
            ("input", "add_first_derivative", True),
            ("input", "curves", ["L11", "L12"]),
            ("input", "flatten", False),
            ("sample_temperature_points", "flatten_output", True),
            ("sample_temperature_points", "n_train_repeats", 100),
            ("sample_temperature_points", "strategy", "typo"),
            ("sample_temperature_points", "max_points", 101),
            ("sample_temperature_points", "eval_n_points", 101),
            ("sample_temperature_points", "length_distribution", "typo"),
            ("sample_temperature_points", "length_std", 0),
            ("sample_temperature_points", "length_mean", float("nan")),
        ]
        for section, key, value in changes:
            config = copy.deepcopy(self.config)
            config[section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                TransportDataModule(config).setup()


if __name__ == "__main__":
    unittest.main()
