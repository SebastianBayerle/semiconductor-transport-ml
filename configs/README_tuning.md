# Deep Sets tuning

`scripts/tunev2.py` reads search ranges and study settings from a tuning YAML:

```bash
python scripts/tunev2.py --tuning-config configs/tune_deepsets_normal_windows.yaml
```

This does **not** change `scripts/tune_mlp.py`, the separate legacy MLP tuner.

## Configuration

- `base_config`: normal training YAML with `data`, `model`, and `training` sections.
- `study`: `name`, `output_root`, `n_trials`, `sampler` (`tpe` or `random`), `seed`,
  and optional `timeout_seconds`. Trials run sequentially. A timeout is checked
  between trials, not used to interrupt an active training run.
- `training`: trial-only overrides. Supported fields are `max_epochs`, `max_steps`,
  `early_stopping`, `patience`, `min_delta`, `accelerator`, `devices`, `deterministic`,
  `log_every_n_steps`, and `gradient_clip_val`.
- `search_space`: maps dotted configuration field names to distributions.

`base_config` and `study.output_root` paths are relative to the **tuning YAML**.
CLI `--config` optionally overrides the base training YAML, relative to the current
working directory. `--n-trials` and `--study-name` can also override YAML settings.

Supported search fields:

- `training.lr`, `training.weight_decay`
- `data.batch_size`
- `model.point_hidden_dims`, `model.reg_hidden_dims`
- `model.activation`, `model.dropout`, `model.pooling`

The dataset, task, splits, sampling strategy, and validation windows are deliberately
not searchable: objective values should refer to the same validation problem.
Fields omitted from the search space retain their base-config values.

### Distribution examples

```yaml
search_space:
  training.lr:
    type: float
    low: 1.0e-5
    high: 3.0e-3
    log: true
  model.dropout:
    type: float
    low: 0.0
    high: 0.2
    step: 0.05
  data.batch_size:
    type: int
    low: 256
    high: 1024
    step: 256
  model.point_hidden_dims:
    type: categorical
    choices:
      - [128, 128, 128]
      - [384, 384, 384]
  model.activation:
    type: categorical
    choices: [relu, gelu]
  model.pooling:
    type: fixed
    value: mean_max
```

Architecture choices are encoded as JSON strings in Optuna's database, then decoded
back to integer lists in emitted training configs. Legacy comma-separated strings
are also accepted as architecture choices in YAML. Numeric `log` and `step` follow
Optuna's constraints (e.g. logarithmic float sampling cannot also specify a step).

## Training budgets and outputs

Set `max_epochs: -1` and a positive `max_steps` for an update-based budget. Alternatively,
set a positive `max_epochs`; if both limits are positive, whichever is reached first
ends the trial. Disable early stopping to keep update budgets comparable. If a step
budget ends mid-epoch, the tuner explicitly validates the final weights as well.
A trial fails if no finite validation loss is obtained; sanity-check losses are
never used as objectives.

The example compares smaller/larger networks and two learning rates, holding other
settings fixed. Encoder and head choices are independent. TPE/random search can
repeat configurations; `n_trials` is not a promise to enumerate a grid.

Every study creates a new timestamped folder under `study.output_root`, containing:

- `base_config.yaml` and `tuning_config.yaml`: snapshots including CLI overrides;
  the saved tuning YAML references the saved base snapshot.
- `study.db` and `trials.csv`: Optuna results (including failed GPU-OOM trials).
- `trial_XXXX/config.yaml`, `metrics.yaml`, and TensorBoard logs: effective settings,
  parameter counts, best validation loss/epoch/update, and total optimizer updates.
- `best_trial.yaml`: winning parameters and metadata.
- `best_config.yaml`: winning parameters with the **base training budget and
  checkpoint settings**, suitable for `scripts/train.py`.

The objective is the best `val_loss` observed during training, excluding sanity
checks. Test data are never evaluated for model selection. Tuning does not save
model checkpoints; the best model must be retrained using `best_config.yaml`:

```bash
python scripts/train.py --config tuning_runs/<study>/best_config.yaml
```

The study seed controls Optuna proposals. Model initialization uses the base top-level
`seed`; data splits/windows use `data.seed` (inheriting the top-level seed when absent).
Online window collation and the older precomputed random-point inputs are both supported.
