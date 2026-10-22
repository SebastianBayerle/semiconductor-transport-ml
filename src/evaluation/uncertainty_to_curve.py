import numpy as np
import torch

from src.data.dataset_raw import TransportDataset
from src.data.preprocessing import (
    build_parameter_tensor,
    build_curve_tensor,
    apply_filters,
)


PARAM_NAMES = ["t", "alpha", "delta", "gamma", "eposs", "eweight"]


def build_parameter_curve_lookup(
    config,
    curve_name="L12",
):
    """
    Build parameter-grid -> curve lookup in the same preprocessing space
    used by the MVE model.

    Returns
    -------
    params_model_space : np.ndarray, shape (N, D)
        Parameters in the same space as MVE output.
        If normalize_y=True, this is standardized.
        If log_params are used, gamma/eweight are log10-transformed before scaling.

    curves : np.ndarray, shape (N, curve_dim)
        Corresponding target curves, e.g. L12.

    params_pre_scaler : np.ndarray, shape (N, D)
        Parameters after log transform but before StandardScaler.

    raw_dataset : TransportDataset
    """
    data_cfg = config["data"]

    raw_dataset = TransportDataset(
        dataset_path=data_cfg["dataset_path"],
        cache_dir=data_cfg["cache_dir"],
        use_cache=data_cfg.get("use_cache", True),
    )

    target_spec = data_cfg["target"]

    param_names = target_spec.get("params", PARAM_NAMES)
    log_params = target_spec.get("log_params", ())

    params = build_parameter_tensor(
        raw_dataset,
        param_names=param_names,
        log_params=log_params,
    )

    curve_spec = {
        "curves": [curve_name],
        "log": target_spec.get("log", False),
        "flatten": True,
    }

    curves = build_curve_tensor(
        raw_dataset,
        curve_names=curve_spec["curves"],
        log=curve_spec["log"],
        flatten=curve_spec["flatten"],
    )

    params, curves = apply_filters(
        raw_dataset,
        params,
        curves,
        filters=data_cfg.get("filters", None),
    )

    params_pre_scaler = params.detach().cpu().numpy()
    curves = curves.detach().cpu().numpy()

    # Put parameter grid into same space as model output
    if data_cfg.get("normalize_y", False):
        from sklearn.preprocessing import StandardScaler

        # Rebuild the same train-only scaler logic indirectly by using datamodule
        # if available outside this helper. Otherwise, pass scaler_Y explicitly.
        raise ValueError(
            "normalize_y=True requires passing datamodule.scaler_Y. "
            "Use build_parameter_curve_lookup_from_datamodule instead."
        )

    return params_pre_scaler, curves, params_pre_scaler, raw_dataset


def build_parameter_curve_lookup_from_datamodule(
    config,
    datamodule,
    curve_name="L12",
):
    """
    Same as build_parameter_curve_lookup, but uses datamodule.scaler_Y
    so the parameter grid is transformed into the exact normalized space
    used by the trained MVE model.
    """
    data_cfg = config["data"]

    raw_dataset = TransportDataset(
        dataset_path=data_cfg["dataset_path"],
        cache_dir=data_cfg["cache_dir"],
        use_cache=data_cfg.get("use_cache", True),
    )

    target_spec = data_cfg["target"]
    param_names = target_spec.get("params", PARAM_NAMES)
    log_params = target_spec.get("log_params", ())

    params = build_parameter_tensor(
        raw_dataset,
        param_names=param_names,
        log_params=log_params,
    )

    curves = build_curve_tensor(
        raw_dataset,
        curve_names=[curve_name],
        log=target_spec.get("log", False),
        flatten=True,
    )

    params, curves = apply_filters(
        raw_dataset,
        params,
        curves,
        filters=data_cfg.get("filters", None),
    )

    params_pre_scaler = params.detach().cpu().numpy()
    curves = curves.detach().cpu().numpy()

    if datamodule.scaler_Y is not None:
        params_model_space = datamodule.scaler_Y.transform(params_pre_scaler)
    else:
        params_model_space = params_pre_scaler

    return params_model_space, curves, params_pre_scaler, raw_dataset


def nearest_grid_curve(
    mean,
    params_model_space,
    curves,
):
    """
    Find curve whose parameters are closest to predicted mean.
    """
    mean = np.asarray(mean)

    dist = np.linalg.norm(params_model_space - mean[None, :], axis=1)
    idx = np.argmin(dist)

    return {
        "idx": idx,
        "distance": dist[idx],
        "params": params_model_space[idx],
        "curve": curves[idx],
    }


def candidate_curves_within_sigma(
    mean,
    std,
    params_model_space,
    curves,
    k=1.0,
    min_std=1e-8,
):
    """
    Select all grid points satisfying:

        abs(param_i - mean_i) <= k * std_i

    for all parameters i.
    """
    mean = np.asarray(mean)
    std = np.maximum(np.asarray(std), min_std)

    lower = mean - k * std
    upper = mean + k * std

    mask = np.all(
        (params_model_space >= lower[None, :])
        & (params_model_space <= upper[None, :]),
        axis=1,
    )

    candidate_idx = np.where(mask)[0]

    return candidate_idx, curves[candidate_idx], lower, upper


def curve_envelope_from_candidates(candidate_curves):
    """
    Compute pointwise minimum and maximum envelope.

    Note:
        These envelopes are not necessarily individual physical curves.
        They are the lower/upper pointwise bounds over all candidate curves.
    """
    if len(candidate_curves) == 0:
        return None, None

    curve_min = candidate_curves.min(axis=0)
    curve_max = candidate_curves.max(axis=0)

    return curve_min, curve_max


def closest_curve_to_reference(candidate_curves, candidate_idx, reference_curve):
    """
    Find the single physical candidate curve closest to a reference curve.
    """
    dist = np.linalg.norm(candidate_curves - reference_curve[None, :], axis=1)
    local = np.argmin(dist)

    return {
        "idx": candidate_idx[local],
        "distance": dist[local],
        "curve": candidate_curves[local],
    }


def uncertainty_curve_band(
    mean,
    std,
    params_model_space,
    curves,
    k=1.0,
):
    """
    Main helper.

    Returns:
        - nearest curve to predicted mean
        - all candidates inside k sigma box
        - pointwise min/max curve envelope
        - physical candidate curves closest to min/max envelope
    """
    nearest = nearest_grid_curve(
        mean=mean,
        params_model_space=params_model_space,
        curves=curves,
    )

    candidate_idx, candidate_curves, lower, upper = candidate_curves_within_sigma(
        mean=mean,
        std=std,
        params_model_space=params_model_space,
        curves=curves,
        k=k,
    )

    curve_min, curve_max = curve_envelope_from_candidates(candidate_curves)

    result = {
        "k": k,
        "nearest": nearest,
        "candidate_idx": candidate_idx,
        "n_candidates": len(candidate_idx),
        "lower": lower,
        "upper": upper,
        "curve_min": curve_min,
        "curve_max": curve_max,
        "candidate_curves": candidate_curves,
    }

    if len(candidate_curves) > 0:
        result["physical_min_like_curve"] = closest_curve_to_reference(
            candidate_curves,
            candidate_idx,
            curve_min,
        )
        result["physical_max_like_curve"] = closest_curve_to_reference(
            candidate_curves,
            candidate_idx,
            curve_max,
        )
    else:
        result["physical_min_like_curve"] = None
        result["physical_max_like_curve"] = None

    return result