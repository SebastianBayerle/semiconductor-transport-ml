import torch
import pytorch_lightning as L
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import numpy as np 
from src.data.dataset_raw import TransportDataset
from src.data.preprocessing import (
    build_xy_from_specs,
    sample_curve_with_temperature,
)
from src.data.sampling import (
    RandomWindowCollator,
    sample_curve_with_temperature_window,
)

class TransportDataModule(L.LightningDataModule):
    """
    LightningDataModule for transport data.

    Responsibilities:
    - load raw TransportDataset
    - build X/Y using input/target specs
    - optionally filter data
    - split train/val/test
    - normalize X/Y using train statistics only
    - create DataLoaders
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.scaler_X = None
        self.scaler_Y = None

        self.train_set = None
        self.val_set = None
        self.test_set = None
        self.train_collator = None
        self.train_generator = None

        self.input_dim = None
        self.output_dim = None

        self.train_idx = None
        self.val_idx = None
        self.test_idx = None

    def _validate_config(self):
        cfg = self.config

        if "input" not in cfg:
            raise ValueError("Config must contain an 'input' spec.")

        if "target" not in cfg:
            raise ValueError("Config must contain a 'target' spec.")

        sample_cfg = cfg.get("sample_temperature_points")
        if sample_cfg is not None:
            strategy = sample_cfg.get("strategy", "random_points")
            if strategy not in {"random_points", "contiguous_window"}:
                raise ValueError(f"Unknown temperature sampling strategy: {strategy!r}")
            representation = sample_cfg.get("representation", "set")
            if representation not in {"set", "masked_mlp"}:
                raise ValueError("Window representation must be 'set' or 'masked_mlp'.")
            if representation == "masked_mlp" and strategy != "contiguous_window":
                raise ValueError("masked_mlp representation requires contiguous_window sampling.")

            spec = cfg["input"]
            if (
                spec["type"] != "curves"
                or len(spec.get("curves", [])) != 1
                or not spec.get("flatten", True)
                or spec.get("add_first_derivative", False)
                or spec.get("add_second_derivative", False)
                or spec.get("temp_min") is not None
                or spec.get("temp_max") is not None
            ):
                raise ValueError(
                    "Temperature sampling requires one flattened full-axis curve "
                    "without derivatives or input.temp_min/temp_max cropping."
                )

            if strategy == "contiguous_window":
                if sample_cfg.get("flatten_output", False):
                    raise ValueError(
                        "contiguous_window requires flatten_output=False or omitted; "
                        "use representation='masked_mlp' for fixed-size masked inputs."
                    )
                if sample_cfg.get("n_train_repeats", 1) != 1:
                    raise ValueError(
                        "contiguous_window samples online; remove n_train_repeats "
                        "or set it to 1. Control the training budget via epochs."
                    )
                if "min_points" not in sample_cfg or "max_points" not in sample_cfg:
                    raise ValueError("contiguous_window requires min_points and max_points.")

        target_type = cfg["target"]["type"]

        if target_type == "classification" and cfg.get("normalize_y", False):
            raise ValueError(
                "normalize_y=True is not allowed for classification. "
                "Classification labels must remain discrete."
            )
        if target_type == "conditional_parameters":
            target = cfg["target"]
            if not target.get("params"):
                raise ValueError("conditional_parameters requires a non-empty params list.")
            class_param = target.get("class_param", "accdon")
            if class_param in target["params"]:
                raise ValueError("The conditional class parameter must not also be a regression target.")
            if class_param in (cfg.get("filters") or {}):
                raise ValueError(
                    "Do not filter the conditional class parameter; both classes are required."
                )

        split_sum = (
            cfg["train_fraction"]
            + cfg["val_fraction"]
            + cfg["test_fraction"]
        )

        if not np.isclose(split_sum, 1.0):
            raise ValueError(
                f"train/val/test fractions must sum to 1. Got {split_sum}"
            )

    def setup(self, stage=None):
        # Lightning calls setup() again for fit/validate/test. Build the data only
        # once: re-running would reload the dataset and refit the scalers each time.
        if self.train_set is not None:
            return
        self._validate_config()
        cfg = self.config
        self.train_collator = None
        self.train_generator = None

        # --------------------------------------------------
        # 1) Load raw cached dataset
        # --------------------------------------------------
        raw_dataset = TransportDataset(
            dataset_path=cfg["dataset_path"],
            cache_dir=cfg["cache_dir"],
            use_cache=cfg.get("use_cache", True),
            mmap_cache=cfg.get("mmap_cache", False),
        )

        # --------------------------------------------------
        # 2) Build task-specific X/Y
        # --------------------------------------------------
        X, Y = build_xy_from_specs(
            dataset=raw_dataset,
            input_spec=cfg["input"],
            target_spec=cfg["target"],
            filters=cfg.get("filters", None),
        )

        # Keep useful metadata
        self.input_spec = cfg["input"]
        self.target_spec = cfg["target"]
        self.filters = cfg.get("filters", None)

        # --------------------------------------------------
        # 3) Convert to numpy
        # --------------------------------------------------
        X = X.detach().cpu().numpy() if hasattr(X, "detach") else np.asarray(X)
        Y = Y.detach().cpu().numpy() if hasattr(Y, "detach") else np.asarray(Y)

        # Classification target can be shape (N,), regression often (N, D).
        # Conditional targets are [class_01, regression parameters...].
        target_type = cfg["target"]["type"]
        if target_type == "classification":
            Y = Y.reshape(-1)
        elif target_type == "conditional_parameters":
            labels = Y[:, 0]
            if not np.isin(labels, [0.0, 1.0]).all():
                raise ValueError("Conditional class labels must map to 0 or 1.")
            if np.unique(labels).size != 2:
                raise ValueError("conditional_parameters requires examples from both classes.")

        # --------------------------------------------------
        # 4) Deterministic split
        # --------------------------------------------------
        rng = np.random.default_rng(cfg.get("seed", 42))

        n = len(X)
        if target_type == "conditional_parameters":
            # Keep all accdon branches of the same continuous parameter point
            # in one split. A row-wise split could otherwise leak the paired
            # simulation into validation/test.
            _, group_ids = np.unique(Y[:, 1:], axis=0, return_inverse=True)
            groups = rng.permutation(group_ids.max() + 1)
            n_train_groups = round(len(groups) * cfg["train_fraction"])
            n_val_groups = round(len(groups) * cfg["val_fraction"])
            train_groups = groups[:n_train_groups]
            val_groups = groups[n_train_groups:n_train_groups + n_val_groups]
            test_groups = groups[n_train_groups + n_val_groups:]
            train_idx = np.flatnonzero(np.isin(group_ids, train_groups))
            val_idx = np.flatnonzero(np.isin(group_ids, val_groups))
            test_idx = np.flatnonzero(np.isin(group_ids, test_groups))
        else:
            idx = rng.permutation(n)
            n_train = round(n * cfg["train_fraction"])
            n_val = round(n * cfg["val_fraction"])
            train_idx = idx[:n_train]
            val_idx = idx[n_train:n_train + n_val]
            test_idx = idx[n_train + n_val:]

        X_train, Y_train = X[train_idx], Y[train_idx]
        X_val, Y_val = X[val_idx], Y[val_idx]
        X_test, Y_test = X[test_idx], Y[test_idx]
        if target_type == "conditional_parameters" and np.unique(Y_train[:, 0]).size != 2:
            raise ValueError("The conditional training split must contain both classes.")

        # --------------------------------------------------
        # 5) Normalize X using train only
        # --------------------------------------------------
        if cfg.get("normalize_x", False):
            self.scaler_X = StandardScaler()
            X_train = self.scaler_X.fit_transform(X_train)
            X_val = self.scaler_X.transform(X_val)
            X_test = self.scaler_X.transform(X_test)

        # --------------------------------------------------
        # Optional temperature sampling (AFTER full-curve normalization)
        # --------------------------------------------------
        sample_cfg = cfg.get("sample_temperature_points")

        if sample_cfg is not None:
            tempaxis = raw_dataset.get_tempaxis()
            if X_train.ndim != 2 or X_train.shape[1] != len(tempaxis):
                raise ValueError(
                    "Temperature sampling expects one full curve with shape (N, T) "
                    "matching the temperature axis."
                )
            base_seed = cfg.get("seed", 42)
            strategy = sample_cfg.get("strategy", "random_points")

            if strategy == "contiguous_window":
                # Keep training curves intact. Both representations use exactly
                # the same sampled indices; only their final formatting differs.
                representation = sample_cfg.get("representation", "set")
                self.train_collator = RandomWindowCollator(
                    tempaxis,
                    min_points=sample_cfg["min_points"],
                    max_points=sample_cfg["max_points"],
                    seed=base_seed,
                    length_distribution=sample_cfg.get("length_distribution", "uniform"),
                    length_mean=sample_cfg.get("length_mean", 25.0),
                    length_std=sample_cfg.get("length_std", 20.0),
                    representation=representation,
                )
                self.train_generator = torch.Generator().manual_seed(base_seed)

                # Fixed evaluation length and seeded positions give stable metrics,
                # independent of batching and all training RNG activity.
                eval_n_points = sample_cfg.get("eval_n_points", sample_cfg["max_points"])
                X_val = sample_curve_with_temperature_window(
                    torch.as_tensor(X_val), tempaxis,
                    n_points=eval_n_points, seed=base_seed + 10_000,
                    representation=representation,
                ).numpy()
                X_test = sample_curve_with_temperature_window(
                    torch.as_tensor(X_test), tempaxis,
                    n_points=eval_n_points, seed=base_seed + 20_000,
                    representation=representation,
                ).numpy()
            else:
                # Preserve the original offline random-point augmentation.
                flatten_output = sample_cfg.get("flatten_output", True)
                n_points = sample_cfg["n_points"]
                n_repeats = sample_cfg.get("n_train_repeats", 1)
                train_list = [
                    sample_curve_with_temperature(
                        torch.as_tensor(X_train),
                        tempaxis,
                        n_points=n_points,
                        seed=base_seed + i,
                        flatten_output=flatten_output,
                    )
                    for i in range(n_repeats)
                ]
                X_train = torch.concat(train_list, dim=0).numpy()
                Y_train = np.concatenate([Y_train] * n_repeats, axis=0)

                X_val = sample_curve_with_temperature(
                    torch.as_tensor(X_val),
                    tempaxis,
                    n_points=n_points,
                    seed=base_seed + 10_000,
                    flatten_output=flatten_output,
                ).numpy()

                X_test = sample_curve_with_temperature(
                    torch.as_tensor(X_test),
                    tempaxis,
                    n_points=n_points,
                    seed=base_seed + 20_000,
                    flatten_output=flatten_output,
                ).numpy()

        
        # --------------------------------------------------
        # 6) Normalize Y using train only, regression only
        # --------------------------------------------------
        if cfg.get("normalize_y", False):
            if target_type == "classification":
                raise ValueError("Y normalization is only allowed for regression.")

            self.scaler_Y = StandardScaler()
            if target_type == "conditional_parameters":
                # Keep the binary class label untouched and standardize only z.
                Y_train[:, 1:] = self.scaler_Y.fit_transform(Y_train[:, 1:])
                Y_val[:, 1:] = self.scaler_Y.transform(Y_val[:, 1:])
                Y_test[:, 1:] = self.scaler_Y.transform(Y_test[:, 1:])
            else:
                Y_train = self.scaler_Y.fit_transform(Y_train)
                Y_val = self.scaler_Y.transform(Y_val)
                Y_test = self.scaler_Y.transform(Y_test)

        # --------------------------------------------------
        # 7) Convert to tensors
        # --------------------------------------------------
        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        X_val_t = torch.tensor(X_val, dtype=torch.float32)
        X_test_t = torch.tensor(X_test, dtype=torch.float32)

        if target_type == "classification":
            Y_train_t = torch.tensor(Y_train, dtype=torch.long)
            Y_val_t = torch.tensor(Y_val, dtype=torch.long)
            Y_test_t = torch.tensor(Y_test, dtype=torch.long)
        else:
            Y_train_t = torch.tensor(Y_train, dtype=torch.float32)
            Y_val_t = torch.tensor(Y_val, dtype=torch.float32)
            Y_test_t = torch.tensor(Y_test, dtype=torch.float32)

        # --------------------------------------------------
        # 8) Store TensorDatasets
        # --------------------------------------------------
        self.train_set = TensorDataset(X_train_t, Y_train_t)
        self.val_set = TensorDataset(X_val_t, Y_val_t)
        self.test_set = TensorDataset(X_test_t, Y_test_t)

        self.train_idx = train_idx
        self.val_idx = val_idx
        self.test_idx = test_idx

        if self.train_collator is None:
            self.input_dim = X_train_t.shape[1]
        elif self.train_collator.representation == "masked_mlp":
            # Training storage remains (N, T); the collator emits values + mask.
            self.input_dim = 2 * X_train_t.shape[1]
        else:
            # Point sets have variable length; Deep Sets uses point_dim=2.
            self.input_dim = None

        if target_type == "classification":
            self.output_dim = 1
        elif target_type == "conditional_parameters":
            self.output_dim = Y_train_t.shape[1] - 1
        else:
            self.output_dim = Y_train_t.shape[1]

        self.n_train = len(self.train_set)
        self.n_val = len(self.val_set)
        self.n_test = len(self.test_set)
        self.tempaxis = raw_dataset.get_tempaxis()

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.config["batch_size"],
            shuffle=True,
            num_workers=self.config.get("num_workers", 0),
            pin_memory=self.config.get("pin_memory", False),
            collate_fn=self.train_collator,
            generator=self.train_generator,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.config["batch_size"],
            shuffle=False,
            num_workers=self.config.get("num_workers", 0),
            pin_memory=self.config.get("pin_memory", False),
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_set,
            batch_size=self.config["batch_size"],
            shuffle=False,
            num_workers=self.config.get("num_workers", 0),
            pin_memory=self.config.get("pin_memory", False),
        )
    def get_tempaxis(self):
        return self.tempaxis