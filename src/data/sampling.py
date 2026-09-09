"""Shared contiguous windows, formatted as point sets or masked MLP inputs."""

import math
from numbers import Integral, Real

import torch
from torch.utils.data import default_collate, get_worker_info


def _normalize_temperature(tempaxis):
    # Match the existing sampler: standardize log10(T) over the FULL axis.
    temp = torch.as_tensor(tempaxis, dtype=torch.float32, device="cpu")
    if temp.ndim != 1 or temp.numel() < 2:
        raise ValueError("Expected a temperature axis with at least two points.")
    if not torch.isfinite(temp).all() or (temp <= 0).any():
        raise ValueError("Temperatures must be finite and positive.")

    log_temp = torch.log10(temp)
    std = log_temp.std()
    if std <= 0:
        raise ValueError("Temperature axis must have nonzero variation.")
    return (log_temp - log_temp.mean()) / std


def _validate_bounds(min_points, max_points, n_temperatures):
    if any(
        isinstance(value, bool) or not isinstance(value, Integral)
        for value in (min_points, max_points)
    ):
        raise ValueError("Window lengths must be integers.")
    if not 1 <= min_points <= max_points <= n_temperatures:
        raise ValueError(
            "Require 1 <= min_points <= max_points <= temperature-axis length "
            f"({n_temperatures})."
        )


def _validate_representation(representation):
    if representation not in {"set", "masked_mlp"}:
        raise ValueError("Window representation must be 'set' or 'masked_mlp'.")


def _sample_window_indices(curves, normalized_temp, n_points, generator):
    if curves.ndim != 2:
        raise ValueError("Expected full curves with shape (batch, T).")
    if curves.shape[1] != len(normalized_temp):
        raise ValueError("Curve and temperature-axis lengths must match.")
    if curves.device.type != "cpu":
        raise ValueError("Window collation expects CPU curves before device transfer.")

    batch_size, n_temperatures = curves.shape
    # torch.randint has an exclusive upper bound; include the last valid start.
    starts = torch.randint(
        n_temperatures - n_points + 1,
        size=(batch_size,),
        generator=generator,
    )
    return starts[:, None] + torch.arange(n_points)[None, :]


def _format_windows(curves, normalized_temp, indices, representation):
    # Formatting consumes NO randomness: both representations see identical
    # observations when supplied the same seed, batches, and window settings.
    if representation == "masked_mlp":
        mask = torch.zeros_like(curves, dtype=torch.bool)
        mask.scatter_(dim=1, index=indices, value=True)
        # Mask AFTER full-curve normalization. Do not multiply by zero, since
        # that would retain NaNs in unavailable positions at inference time.
        values = torch.where(mask, curves, torch.zeros_like(curves))
        return torch.cat([values, mask.to(dtype=curves.dtype)], dim=1)

    curve_windows = curves.gather(dim=1, index=indices)
    temperature_windows = normalized_temp.to(dtype=curves.dtype)[indices]
    return torch.stack([curve_windows, temperature_windows], dim=-1)


def sample_curve_with_temperature_window(
    X, tempaxis, n_points, seed=42, *, representation="set",
):
    """Precompute one fixed-length, random-position window per CPU curve.

    Returns (N, n_points, 2) for 'set', or (N, 2*T) for 'masked_mlp'. The latter
    concatenates [T masked normalized values, T binary availability flags].
    Every point inside the window is observed; no interpolation is performed.
    A local RNG makes evaluation windows independent of training RNG state,
    batch size, and DataLoader worker count, with identical indices in both modes.
    """
    _validate_representation(representation)
    normalized_temp = _normalize_temperature(tempaxis)
    _validate_bounds(n_points, n_points, len(normalized_temp))
    generator = torch.Generator().manual_seed(seed)
    indices = _sample_window_indices(X, normalized_temp, n_points, generator)
    return _format_windows(X, normalized_temp, indices, representation)


class RandomWindowCollator:
    """Draw one length per batch and an independent start per full CPU curve.

    Lengths use either a uniform distribution (the backward-compatible default)
    or a rounded normal distribution, conditioned on the integer length being
    within [min_points, max_points]. Bounds change the realized mean/std; normal
    length_mean/length_std describe the underlying, unbounded distribution.
    Starts remain uniform over valid starts for the selected length (not uniform
    temperature coverage). Curves must already be normalized; targets are unchanged.
    representation='set' returns (batch, length, 2); 'masked_mlp' returns
    (batch, 2*T) containing full-grid masked values followed by a binary mask.
    All points inside each contiguous window are retained, without interpolation.

    The RNG advances between batches/epochs. Worker-local streams avoid copying
    identical RNG sequences into each worker. Reproducibility assumes the same
    seed, worker count and batching; exact checkpoint RNG restoration is not
    provided here.
    """

    def __init__(
        self, tempaxis, min_points, max_points, seed=42, *,
        length_distribution="uniform", length_mean=25.0, length_std=20.0,
        representation="set",
    ):
        _validate_representation(representation)
        self.representation = representation
        self.normalized_temp = _normalize_temperature(tempaxis)
        _validate_bounds(min_points, max_points, len(self.normalized_temp))
        self.min_points = min_points
        self.max_points = max_points
        self.seed = seed
        self._generator = None
        self._stream_seed = None
        self.length_distribution = length_distribution
        self.length_mean = length_mean
        self.length_std = length_std
        self._length_probabilities = None

        if length_distribution not in {"uniform", "normal"}:
            raise ValueError("length_distribution must be 'uniform' or 'normal'.")
        if length_distribution == "normal":
            if any(
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                for value in (length_mean, length_std)
            ) or length_std <= 0:
                raise ValueError("Normal length_mean must be finite and length_std finite and > 0.")

            # P(round(Z) = k) = CDF(k + 0.5) - CDF(k - 0.5).
            # Condition on valid lengths, rather than clipping invalid draws onto
            # the endpoints. Precomputing these masses avoids a rejection loop.
            edges = torch.arange(min_points, max_points + 2, dtype=torch.float64) - 0.5
            normal = torch.distributions.Normal(
                torch.tensor(length_mean, dtype=torch.float64),
                torch.tensor(length_std, dtype=torch.float64),
            )
            probabilities = torch.diff(normal.cdf(edges))
            total = probabilities.sum()
            if not torch.isfinite(total) or total <= 0:
                raise ValueError("Normal distribution has no numerically resolvable mass within length bounds.")
            self._length_probabilities = probabilities / total

    def _get_generator(self):
        worker = get_worker_info()
        stream_seed = self.seed
        if worker is not None:
            # worker.seed comes from the DataLoader's seeded generator and
            # changes when non-persistent workers are recreated next epoch.
            stream_seed = (stream_seed + worker.seed) % (2**64)
        if self._generator is None or self._stream_seed != stream_seed:
            self._generator = torch.Generator().manual_seed(stream_seed)
            self._stream_seed = stream_seed
        return self._generator

    def _sample_length(self, generator):
        if self.length_distribution == "normal":
            index = torch.multinomial(
                self._length_probabilities, num_samples=1, generator=generator
            ).item()
            return self.min_points + index
        return torch.randint(
            self.min_points,
            self.max_points + 1,
            size=(1,),
            generator=generator,
        ).item()

    def __call__(self, examples):
        curves, targets = default_collate(examples)
        generator = self._get_generator()
        n_points = self._sample_length(generator)
        indices = _sample_window_indices(
            curves, self.normalized_temp, n_points, generator
        )
        inputs = _format_windows(
            curves, self.normalized_temp, indices, self.representation
        )
        return inputs, targets
