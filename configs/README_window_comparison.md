# Contiguous-window Deep Sets, set Transformer and masked MLP

Both representations use the same index sampler. There is **no interpolation,
extrapolation, noise, or additional subsampling inside the window**.

- One window length is drawn per training batch.
- Each curve gets an independent, uniformly selected valid start.
- Every temperature-grid point between start and end is retained.
- Validation/test use one precomputed, fixed 38-point window per curve, with
  separate deterministic seeds. These windows are not specifically 82-630 K.

## Representation

Under `data.sample_temperature_points`, keep `strategy: contiguous_window` and set:

- `representation: set` (default for backwards compatibility):
  `(batch, window_length, 2)`, with `[normalized L11, normalized log10(T)]` pairs.
- `representation: masked_mlp`:
  `(batch, 2*T)`, containing **all T values first, then all T mask flags**.
  For the current 100-temperature axis this is 200 MLP inputs.

In masked mode, only positions inside the window retain their normalized L11
values. Other values are zero. Mask entries are exactly 1 inside and 0 outside.
Zero filling happens **after** signed-log transformation and full-curve,
training-only standardization. The mask itself is not standardized. Temperature
coordinates are implicit in the fixed reference-grid positions.

`flatten_output` is a legacy option: omit it (or leave it false) for contiguous
windows. Use `representation`, not `flatten_output: true`, to select masked inputs.

Full training curves are stored once. The collator formats fresh windows during
batch assembly. Targets and their normalization remain unchanged. The standard
MLP implementation needs no changes because it already accepts a configurable
input dimension. Model/representation mismatches are rejected by `scripts/train.py`.

## Paired pilot configurations

```bash
python scripts/train.py --config configs/train/mlp_reg_l11_to_params_masked_windows.yaml
python scripts/train.py --config configs/train/setmlp_reg_l11_to_params_matched_windows.yaml
python scripts/train.py --config configs/train/transformer_reg_l11_to_params_matched_windows.yaml
```

The configs share data processing, splits, seeds, batch size, and training settings:

- Rounded normal lengths: underlying mean 25, std 20, restricted to 1-100 points.
- Fixed validation/test window length: 38 points.
- Batch size 512; 500 epochs (116,000 optimizer updates on the current dataset).
- Learning rate 0.0003, ReLU, no dropout or weight decay, no early stopping.
- Best and last checkpoints are saved through the normal training script.

The masked MLP uses hidden layers `[1024, 1024, 1024]` (2,311,174 parameters).
Deep Sets uses encoder `[384, 384, 384]` and head `[1024, 1024]` (2,140,038 parameters).
The set Transformer uses width 256, 2 encoder layers, 4 attention heads and FFN width
1024 (2,041,606 parameters), with the same `representation: set` as Deep Sets.
These are comparable-size baselines, not exactly parameter-matched experiments;
the MLP has about 8% more parameters than Deep Sets, and the Transformer about 5% fewer.
The Transformer is an untuned pilot; separate MLP tuning results do not change this
baseline configuration.

The existing Transformer architecture is unchanged: self-attention without positional
encoding, followed by mean/max pooling and a regression head. It accepts a different
point count per batch, but does not support padded variable lengths within a batch.
The encoder layers retain PyTorch's cloned initial weights (separate parameters).
Transformer support is available in both `scripts/train.py` and `scripts/tune.py`.
The tuning example `configs/tune/tune_transformer_normal_windows.yaml` searches width,
depth, learning rate and weight decay while keeping these data settings fixed.

For Transformer training, AdamW applies `training.weight_decay` to weights other than
LayerNorm parameters. All biases (including attention projection biases) and all
LayerNorm parameters receive zero decay. The policy is saved in Lightning checkpoint
hyperparameters. MLP and Deep Sets retain their existing uniform-decay behavior.
The matched pilot uses zero weight decay, so this grouping changes training only when
a nonzero value is selected.

To preserve paired observations, keep the **data seed, batch size, worker count,
sampling settings and training budget** identical. Formatting consumes no random
numbers. Tests check that both formats contain the same selected indices, values,
and targets, including with multiple workers. Exact RNG restoration when resuming
from a checkpoint is not implemented by the collator.

These are fresh-training configs; previous fixed-grid MLP checkpoints cannot accept
the extra 100 mask inputs unchanged. The shared tuner now supports both representations:

```bash
python scripts/tune.py --tuning-config configs/tune/tune_mlp_masked_windows.yaml
python scripts/tune.py --tuning-config configs/tune/tune_transformer_normal_windows.yaml
```

## Continuing an interrupted training run

```bash
python scripts/train.py --config configs/train/transformer_l11_to_params_best_1024x6_1500epochs.yaml --resume runs/20260911_111514_transformer_l11_to_params_best_1024x6_1500epochs/checkpoints/last.ckpt
```

`--resume` restores a trusted full Lightning checkpoint's model, optimizer, and
training progress. Use `last.ckpt` for the latest saved progress; weights-only
checkpoints cannot resume optimizer state. `training.max_epochs` is the **total**
target (1500 here), not an additional epoch count. Set it above the saved progress.
Keep the architecture, data, seeds and optimizer configuration compatible with the
source run. In particular, changing the YAML learning rate does not override the
optimizer learning rate restored from the checkpoint. Dataset splits/scalers are
reconstructed from the config, so the underlying dataset must also be unchanged.

Outputs, TensorBoard logs and checkpoints go into a **new timestamped run**;
`resume.yaml` records the source checkpoint. The original run is not overwritten.
Lightning resets most checkpoint-ranking state when the checkpoint directory
changes, so keep the original best checkpoint for comparison with the continuation.
The online window sampler/data-loader RNG state is not restored exactly: this is
training-state continuation, not bitwise reproduction of an uninterrupted run.
Without `--resume`, training still starts from scratch.

See [README_tuning.md](README_tuning.md) for search spaces, duplicate handling,
checkpoint saving and direct evaluation artifacts.
