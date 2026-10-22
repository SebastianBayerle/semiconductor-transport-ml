"""Paired-observation tests for contiguous-window Deep Sets and masked MLPs."""

import copy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import yaml

from src.data.datamodule import TransportDataModule
from src.data.sampling import RandomWindowCollator, sample_curve_with_temperature_window


ROOT = Path(__file__).resolve().parents[2]


def load_pair():
    configs = []
    for filename in (
        "setmlp_reg_l11_to_params_matched_windows.yaml",
        "mlp_reg_l11_to_params_masked_windows.yaml",
    ):
        with (ROOT / "configs" / "train" / filename).open() as file:
            configs.append(yaml.safe_load(file))
    return configs


class ObservationAssertions:
    def assert_same_observations(self, points, packed, tempaxis):
        batch_size, length, _ = points.shape
        n_temperatures = len(tempaxis)
        self.assertEqual(packed.shape, (batch_size, 2 * n_temperatures))
        values, flags = packed.split(n_temperatures, dim=1)
        self.assertTrue(torch.all((flags == 0) | (flags == 1)))
        mask = flags.bool()
        self.assertTrue(torch.all(mask.sum(dim=1) == length))
        self.assertTrue(torch.all(values[~mask] == 0))
        indices = mask.nonzero()[:, 1].reshape(batch_size, length)
        self.assertTrue(torch.all(indices[:, 1:] - indices[:, :-1] == 1))
        torch.testing.assert_close(values.gather(1, indices), points[..., 0])
        temp = torch.as_tensor(tempaxis, dtype=points.dtype).log10()
        temp = (temp - temp.mean()) / temp.std()
        torch.testing.assert_close(temp[indices], points[..., 1])


class MaskedWindowSamplingTests(ObservationAssertions, unittest.TestCase):
    def setUp(self):
        self.tempaxis = torch.logspace(0, 3, 100)
        self.curves = torch.randn(19, 100, generator=torch.Generator().manual_seed(7))
        self.targets = torch.arange(19).unsqueeze(1)
        self.dataset = TensorDataset(self.curves, self.targets)

    def test_fixed_evaluation_has_identical_observations(self):
        for length in (1, 38, 100):
            points = sample_curve_with_temperature_window(
                self.curves, self.tempaxis, length, seed=10042
            )
            packed = sample_curve_with_temperature_window(
                self.curves, self.tempaxis, length, seed=10042,
                representation="masked_mlp",
            )
            self.assert_same_observations(points, packed, self.tempaxis)
            torch.rand(100)
            replay = sample_curve_with_temperature_window(
                self.curves, self.tempaxis, length, seed=10042,
                representation="masked_mlp",
            )
            torch.testing.assert_close(packed, replay)

    def test_paired_loaders_match_over_epochs_and_workers(self):
        for distribution, workers in product(("uniform", "normal"), (0, 2)):
            with self.subTest(distribution=distribution, workers=workers):
                def loader(representation):
                    return DataLoader(
                        self.dataset, batch_size=8, shuffle=True, num_workers=workers,
                        generator=torch.Generator().manual_seed(42),
                        collate_fn=RandomWindowCollator(
                            self.tempaxis, 1, 100, seed=42,
                            length_distribution=distribution, representation=representation,
                        ),
                    )

                sets, masked = loader("set"), loader("masked_mlp")
                epochs = []
                for _ in range(2):
                    batches = []
                    for (points, ys), (packed, ym) in zip(sets, masked):
                        torch.testing.assert_close(ys, ym)
                        self.assert_same_observations(points, packed, self.tempaxis)
                        batches.append(packed)
                    epochs.append(batches)
                self.assertTrue(any(
                    not torch.equal(a, b) for a, b in zip(*epochs)
                ))

    def test_mask_distinguishes_observed_zero_and_discards_unobserved_values(self):
        zeros = torch.zeros_like(self.curves)
        packed = sample_curve_with_temperature_window(
            zeros, self.tempaxis, 38, representation="masked_mlp"
        )
        values, flags = packed.split(100, dim=1)
        self.assertTrue(torch.all(values == 0))
        self.assertTrue(torch.all(flags.sum(1) == 38))
        # Unavailable entries cannot leak to the MLP, even if they contain NaNs.
        missing = zeros.clone()
        missing[~flags.bool()] = float("nan")
        actual = sample_curve_with_temperature_window(
            missing, self.tempaxis, 38, representation="masked_mlp"
        )
        torch.testing.assert_close(actual, packed)
        self.assertTrue(torch.isfinite(actual).all())

    def test_original_set_sampling_sequence_is_preserved(self):
        generator = torch.Generator().manual_seed(42)
        starts = torch.randint(100 - 38 + 1, (len(self.curves),), generator=generator)
        indices = starts[:, None] + torch.arange(38)[None, :]
        points = sample_curve_with_temperature_window(self.curves, self.tempaxis, 38)
        torch.testing.assert_close(points[..., 0], self.curves.gather(1, indices))

    def test_invalid_representation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "representation"):
            RandomWindowCollator(self.tempaxis, 1, 100, representation="typo")
        with self.assertRaisesRegex(ValueError, "representation"):
            sample_curve_with_temperature_window(
                self.curves, self.tempaxis, 38, representation="typo"
            )


class MaskedWindowDataModuleTests(ObservationAssertions, unittest.TestCase):
    def setUp(self):
        self.set_config, self.mlp_config = load_pair()
        for config in (self.set_config, self.mlp_config):
            config["data"]["batch_size"] = 8
            config["data"]["pin_memory"] = False
        generator = torch.Generator().manual_seed(9)
        curves = torch.rand(40, 4, 100, generator=generator) * 100
        parameters = torch.rand(40, 7, generator=generator) + 0.1
        parameters[:, 6] = 1
        self.tempaxis = np.logspace(0, 3, 100)
        raw = SimpleNamespace(
            curve_names=["L11", "L12", "L11B", "L12B"],
            param_names=["t", "alpha", "delta", "gamma", "eposs", "eweight", "accdon"],
            get_curves=lambda: curves,
            get_parameters=lambda: parameters,
            get_tempaxis=lambda: self.tempaxis,
        )
        loader = patch("src.data.datamodule.TransportDataset", return_value=raw)
        loader.start()
        self.addCleanup(loader.stop)

    def test_paired_configs_have_identical_data_and_training_settings(self):
        sets, mlp = copy.deepcopy(self.set_config), copy.deepcopy(self.mlp_config)
        sets["data"]["sample_temperature_points"].pop("representation")
        mlp["data"]["sample_temperature_points"].pop("representation")
        self.assertEqual(sets["data"], mlp["data"])
        self.assertEqual(sets["training"], mlp["training"])
        self.assertEqual(sets["seed"], mlp["seed"])

    def test_paired_datamodules_preserve_normalization_windows_and_targets(self):
        sets = TransportDataModule(self.set_config["data"])
        mlp = TransportDataModule(self.mlp_config["data"])
        sets.setup()
        mlp.setup()
        self.assertEqual(mlp.input_dim, 200)
        self.assertEqual(mlp.output_dim, 6)
        self.assertEqual(mlp.train_set.tensors[0].shape, (28, 100))
        self.assertEqual(mlp.val_set.tensors[0].shape, (4, 200))
        self.assertEqual(mlp.test_set.tensors[0].shape, (8, 200))
        for key in ("train_idx", "val_idx", "test_idx"):
            np.testing.assert_array_equal(getattr(sets, key), getattr(mlp, key))
        for name in ("scaler_X", "scaler_Y"):
            for attr in ("mean_", "scale_"):
                np.testing.assert_array_equal(
                    getattr(getattr(sets, name), attr), getattr(getattr(mlp, name), attr)
                )
        for (points, ys), (packed, ym) in zip(sets.train_dataloader(), mlp.train_dataloader()):
            self.assert_same_observations(points, packed, self.tempaxis)
            torch.testing.assert_close(ys, ym)
        for split in ("val_set", "test_set"):
            points, ys = getattr(sets, split).tensors
            packed, ym = getattr(mlp, split).tensors
            self.assert_same_observations(points, packed, self.tempaxis)
            torch.testing.assert_close(ys, ym)
        before = mlp.val_set.tensors[0].clone()
        list(mlp.train_dataloader())
        mlp.setup("validate")
        torch.testing.assert_close(before, mlp.val_set.tensors[0])

    def test_invalid_strategy_or_model_combination(self):
        from scripts.train import make_model

        bad = copy.deepcopy(self.mlp_config["data"])
        bad["sample_temperature_points"]["strategy"] = "random_points"
        with self.assertRaisesRegex(ValueError, "requires contiguous_window"):
            TransportDataModule(bad).setup()
        dm = TransportDataModule(self.mlp_config["data"])
        dm.setup()
        bad = copy.deepcopy(self.mlp_config)
        bad["model"]["type"] = "deepsets_regressor"
        with self.assertRaisesRegex(ValueError, "requires mlp_regressor"):
            make_model(bad, dm)

    def test_masked_mlp_training_smoke(self):
        import pytorch_lightning as pl
        from pytorch_lightning.plugins.environments import LightningEnvironment
        from scripts.train import make_lightning_module, make_model

        self.mlp_config["model"]["hidden_dims"] = [16, 16]
        dm = TransportDataModule(self.mlp_config["data"])
        dm.setup()
        model = make_model(self.mlp_config, dm)
        self.assertEqual(model.in_dim, 200)
        module = make_lightning_module(self.mlp_config, model)
        with TemporaryDirectory() as root:
            trainer = pl.Trainer(
                default_root_dir=root, accelerator="cpu", devices=1, max_epochs=2,
                limit_train_batches=2, limit_val_batches=1, limit_test_batches=1,
                num_sanity_val_steps=0, logger=False, enable_checkpointing=False,
                enable_progress_bar=False, enable_model_summary=False,
                plugins=[LightningEnvironment()],
            )
            trainer.fit(module, datamodule=dm)
            result = trainer.test(module, datamodule=dm, verbose=False)
        self.assertTrue(np.isfinite(result[0]["test_loss"]))
        self.assertEqual(trainer.global_step, 4)


if __name__ == "__main__":
    unittest.main()
