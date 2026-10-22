# YAML-driven MLP, Deep Sets and Transformer tuning

`scripts/tune.py` supports `mlp_regressor`, `deepsets_regressor`,
`set_transformer_regressor`, and `conditional_set_transformer`. The base training
YAML selects the model; the tuning YAML supplies the search space and monitored
validation objective.
Training configs live in `configs/train/`, tuning configs in `configs/tune/`;
old one-off configs are kept locally in `configs/archive/` (gitignored).

```bash
python scripts/tune.py --tuning-config configs/tune/tune_mlp_masked_windows.yaml
python scripts/tune.py --tuning-config configs/tune/tune_deepsets_normal_windows.yaml
python scripts/tune.py --tuning-config configs/tune/tune_transformer_normal_windows.yaml
python scripts/tune.py --tuning-config configs/tune/tune_conditional_transformer_combined.yaml
```

The MLP example searches architectures, learning rate, activation, dropout and
weight decay while fixing batch size, data, and normal-window sampling. The
Deep Sets example enumerates its 18 discrete capacity/learning-rate combinations.
The Transformer example searches width/depth, learning rate and weight decay with
coupled FFN width and head count (see below). All three examples enable checkpoint
saving. MLP/Deep Sets use 116,000 updates per trained trial; the Transformer screening
config uses 23,200 updates (100 epochs on the current dataset at batch size 512).

## Focused learning-rate sweep: efficient Transformer

```bash
python scripts/tune.py --tuning-config configs/tune/tune_transformer_efficient_256x6_lr.yaml
```

This five-trial grid uses `transformer_l11_to_params_efficient_256x6_4500epochs.yaml`
(the earlier trial 0013) as its base. Only learning rate varies: `1.5e-4`, `2.0e-4`,
`0.00028521953430195036` (the exact baseline), `4.0e-4`, and `6.0e-4`.
Hidden width 256, six layers, four heads, FFN width 1024, weight decay `1e-4`,
batch size 512, data settings, and seeds remain fixed. Learning rates are constant;
this is not a scheduler experiment.

Each trial starts from scratch for 500 epochs with no early stopping. Grid order
is seeded, not necessarily ascending learning rate. Best full checkpoints and
TensorBoard logs are saved. Based on the prior run, budget roughly 6–7 GPU hours
for all five trials; actual time depends on the allocation. No training is resumed.
Compare validation loss at matching epochs and confirm promising rates with longer
runs: a 500-epoch winner need not be optimal at 4500 epochs. The exported
`best_config.yaml` restores the base's 4500-epoch budget for fresh retraining.

## Conditional Transformer objectives

```bash
python scripts/tune.py --tuning-config configs/tune/tune_conditional_transformer_combined.yaml
```

This 15-trial, 100-epoch screening grid uses named presets to pair encoder
architectures with width-appropriate learning rates. It tests widths 128/256/512
at selected depths and learning rates, plus one 1024x6 probe, while keeping the
conditional head width (256), weight decay, data, equal loss weights and seeds fixed.
The estimated runtime is 9.5-11 GPU hours. It minimizes combined loss:

```yaml
training:
  monitor: val_loss
  monitor_mode: min
  classification_loss_weight: 1.0
  regression_loss_weight: 1.0
```

For every trial TensorBoard logs `val_loss`, `val_reg_loss`, `val_class_loss`, and
`val_class_accuracy` separately even though only one metric ranks trials and selects
the checkpoint. To run a separate regression-focused study, change the monitor to
`val_reg_loss`/`min`; for classification use `val_class_loss`/`min` or
`val_class_accuracy`/`max`. Changing the monitor changes selection, not the loss used
to train the network. The two loss weights control training gradients, must be
finite/non-negative, and may not both be zero. Do not search them while monitoring
`val_loss`: changing a weight changes that objective's scale and would make trial
scores incomparable. Use fixed weights per study, or monitor an unweighted component.

The regression metric uses ground-truth routing to the correct expert. It is not an
end-to-end predicted-routing parameter error. Combined `val_loss` is the weighted
BCE plus ground-truth-routed MSE, so equal weights are a policy choice rather than a
common physical unit.

## Configuration

- `base_config`: ordinary training YAML with `data`, `model`, and `training` sections.
- `study`: `name`, `output_root`, `n_trials`, `sampler` (`tpe`, `random`, or `grid`),
  `seed`, `reuse_duplicates` (default true), and optional `timeout_seconds`.
- `training`: trial-only overrides: `max_epochs`, `max_steps`, `early_stopping`,
  `patience`, `min_delta`, `accelerator`, `devices`, `deterministic`,
  `log_every_n_steps`, `gradient_clip_val`, `monitor`, `monitor_mode`, and the
  conditional classification/regression loss weights.
- `checkpointing`: `enabled`, `save_last`, and `save_weights_only` (all default false).
- `search_space`: dotted configuration fields mapped to search specifications.
- `presets` (optional): named, explicitly paired values for selected grid trials.
  Presets require the grid sampler; the remaining search space may contain only
  fixed/derived fields, preventing an accidental Cartesian product.

`base_config` and `study.output_root` paths are relative to the **tuning YAML**
(e.g. `../train/<base>.yaml` and `../../tuning_runs`). If `output_root` is omitted,
studies go to `<repo>/tuning_runs`.
CLI `--config` optionally overrides the base training YAML, relative to the current
working directory. `--n-trials` and `--study-name` override their YAML settings.
Trials run sequentially in a new timestamped study directory. The timeout is checked
between trials, not used to interrupt active training. Existing studies are not resumed.

### Search fields and distributions

Common fields:

- `training.lr`, `training.weight_decay`, `data.batch_size`
- `model.activation`, `model.dropout`

Model-specific fields:

- MLP: `model.hidden_dims`
- Deep Sets: `model.point_hidden_dims`, `model.reg_hidden_dims`, `model.pooling`
- Transformer: `model.hidden_dim`, `model.num_layers`, `model.feedforward_dim`,
  `model.num_heads`, `model.pooling`, `model.norm_first`
- Conditional Transformer: the Transformer fields plus `model.head_hidden_dim`,
  `training.classification_loss_weight`, and `training.regression_loss_weight`

Fields for the wrong model are rejected, not silently ignored. The dataset, task,
splits, sampling settings and validation inputs are deliberately not searchable.
Unspecified fields retain their base-config values.

```yaml
search_space:
  model.hidden_dims:
    type: categorical
    choices:
      - [512, 512]
      - [1024, 1024, 1024]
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
    type: fixed
    value: 512
```

`int` specifications also support `low`, `high`, `step`, and `log`. Optuna's numeric
constraints apply (e.g. logarithmic float sampling cannot specify a step).
Architectures are integer lists; legacy comma-separated strings are also accepted.
They are encoded as JSON strings in Optuna storage and decoded in training configs.
Duplicate categorical choices, including equivalent architecture spellings, are rejected.

### Coupled Transformer dimensions

`configs/tune/tune_transformer_normal_windows.yaml` defines:

- `hidden_dim`: 128, 256, 512
- `num_layers`: 2, 4, 6, 8
- `feedforward_dim`: 4 x hidden_dim (512, 1024, 2048)
- `num_heads`: hidden_dim / 64 (2, 4, 8)
- Learning rate: log-uniform 1e-5 to 1e-3
- Weight decay: 0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2

The two coupled dimensions use YAML-derived specifications, not independent trials:

```yaml
search_space:
  model.hidden_dim:
    type: categorical
    choices: [128, 256, 512]
  model.num_layers:
    type: categorical
    choices: [2, 4, 6, 8]
  model.feedforward_dim:
    type: derived
    source: model.hidden_dim
    multiplier: 4
  model.num_heads:
    type: derived
    source: model.hidden_dim
    divisor: 64
```

Derivations are evaluated after ordinary suggestions, regardless of YAML field order.
They support only these two Transformer targets with `source: model.hidden_dim`;
`multiplier` and `divisor` are positive integers, each defaulting to 1. The result must
be an exact positive integer, and the head count must divide the hidden width.
No arbitrary expressions or chained derivations are evaluated. Fixed/categorical/int
specifications are also supported for independent Transformer dimensions.

Trial configs, metadata and `best_config.yaml` contain the **resolved integer values**.
Derived fields are absent from Optuna's sampled parameters and add no grid dimension.
The optimizer setup is shared with `scripts/train.py`: AdamW excludes Transformer
biases and LayerNorm parameters from weight decay. MLP/Deep Sets behavior is unchanged.

The example keeps ReLU, zero dropout, batch size 512 and normal-window data settings
fixed. It starts with 30 TPE trials, not exhaustive coverage of the 12 architectures
and 6 decay choices plus continuous learning rates. Its 23,200-update budget is for
screening; deeper/slower-learning candidates may need longer confirmation runs.
It uses a constant learning rate; no warmup or scheduler is added. For longer-budget
studies change `training.max_steps` to 116000, 232000 or 464000 (500, 1000 or 2000
epochs at batch size 512), keeping `max_epochs: -1`. This starts a **new study**, not
a resume. The shorter budget does not guarantee all 30 trials fit a 12-hour allocation.

### Avoiding repeated training

**Grid search:** use `categorical`, `fixed` and optionally `derived` specifications. List numeric
values explicitly under `choices`. Every categorical combination is visited at most
once in this sequential runner. `n_trials` is capped at the grid size; a smaller
number or timeout runs only part of the grid. An all-fixed space has one combination.
The Deep Sets example has 3 encoder choices x 3 head choices x 2 learning rates = 18.

**TPE/random:** suitable for continuous or mixed search spaces. With
`study.reuse_duplicates: true`, exact repeated effective configurations reuse a
finite completed result from the **same study** instead of retraining. The signature
includes model/data/training settings, seeds, budget and checkpoint options.

Reused trials have `reused_from_trial`, `optimizer_steps: 0`, and
`source_optimizer_steps` attributes. Their `artifact_dir` and checkpoint paths point
to the original trained trial; their own folder contains the proposed config and
metrics. Missing required checkpoints/preprocessing artifacts trigger retraining.
Failed/nonfinite results are not reused. Repeated proposals still count toward
`n_trials`; this option saves compute but does not guarantee that all proposals are
unique. Set it false for intentional repeat training. New seed experiments should
normally be separate studies; deterministic repetitions are not seed-robustness tests.

## Representation and budgets

The tuner checks actual collated inputs, without advancing the training sampler:

- Deep Sets, set Transformer, and conditional Transformer require `(batch, n_points, 2)`.
- MLP requires `(batch, input_dim)`: ordinary flat inputs, precomputed flattened
  point pairs, or online `representation: masked_mlp` windows are supported.

Set `max_epochs: -1` and a positive `max_steps` for an update-based budget. If both
limits are positive, whichever is reached first ends training. Disable early stopping
to keep update budgets comparable. A mid-epoch step cutoff triggers a final validation
of those weights. The objective is the best finite configured monitor, excluding
sanity checks. Test data are not evaluated during tuning.

## Checkpoints and artifacts

```yaml
checkpointing:
  enabled: true
  save_last: false
  save_weights_only: false
```

When enabled, the metric-tracking callback writes/replaces `checkpoints/best.ckpt`
whenever validation improves, including a final mid-epoch-cutoff validation. This
checkpoint corresponds to the objective value, not just the last epoch. Optional
`last.ckpt` holds the final weights. Weight-only checkpoints omit optimizer state;
otherwise full Lightning checkpoints are saved. Exact restoration of online window
RNG state on training resume is still not implemented by the data collator.

Each trained trial contains:

- `config.yaml`: effective hyperparameters and trial training budget.
- `metadata.yaml`: model type, architecture, parameter count, input/output dimensions,
  representation, temperature axis and preprocessing specs.
- `scalers.pkl` and `split_indices.pkl`: training scalers and original-curve splits.
- `metrics.yaml`: objective, best epoch/update, actual optimizer updates and checkpoint paths.
- TensorBoard logs and optional checkpoint files.

Study-level outputs are `base_config.yaml`, `tuning_config.yaml`, `study.db`,
`trials.csv`, `best_trial.yaml`, and `best_config.yaml`. The saved tuning config
references the saved base snapshot. `best_trial.yaml` records the winning checkpoint
and artifact directory for direct evaluation. No rerun is needed when saving was enabled.
For checkpoint loading, construct the model from the **source trial's config.yaml**
and dimensions in **metadata.yaml**, then load the Lightning module's saved state.

`best_config.yaml` instead restores the **base training budget and checkpoint settings**
while applying winning hyperparameters, so it is a fresh-retraining configuration:

```bash
python scripts/train.py --config tuning_runs/<study>/best_config.yaml
```

The study seed controls search proposals. Model initialization uses the base top-level
`seed`; data uses `data.seed` (inheriting the top-level seed when absent).
