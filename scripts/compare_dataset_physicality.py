#!/usr/bin/env python3
"""Compare two cached transport datasets and audit basic physical constraints.

The script intentionally loads TransportDataset (the raw cache layer used by
TransportDataModule), rather than task-ready DataModule tensors. Therefore no
filtering, signed-log transform, split, or standardization is applied.

Run from anywhere with, for example:
    python scripts/compare_dataset_physicality.py \
        --config configs/analysis/compare_gather_datasets_physicality.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import load_config
from src.data.dataset_raw import TransportDataset

CURVE_NAMES = ("L11", "L12", "L11B", "L12B")
PARAMETER_NAMES = ("t", "alpha", "delta", "gamma", "eposs", "eweight", "accdon")
QUANTILES = np.array([0.0, 0.01, 0.5, 0.99, 1.0])


def native(value: Any) -> Any:
    """Convert NumPy values recursively into JSON-compatible Python values."""
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def resolve(path: str | os.PathLike[str]) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_raw_dataset(entry: dict[str, Any], mmap_cache: bool) -> tuple[TransportDataset, dict[str, Any]]:
    task_config_path = resolve(entry["config_path"])
    task_config = load_config(task_config_path)
    data_config = task_config["data"]
    dataset = TransportDataset(
        dataset_path=data_config["dataset_path"],
        cache_dir=data_config["cache_dir"],
        use_cache=data_config.get("use_cache", True),
        mmap_cache=mmap_cache,
    )
    return dataset, {
        "task_config_path": str(task_config_path),
        "dataset_path": dataset.dataset_path,
        "cache_path": dataset.cache_path,
        "cache_is_older_than_hdf5": (
            os.path.exists(dataset.cache_path)
            and os.path.getmtime(dataset.cache_path) < os.path.getmtime(dataset.dataset_path)
        ),
    }


def evenly_spaced_indices(indices: np.ndarray, maximum: int) -> np.ndarray:
    if len(indices) <= maximum:
        return indices
    positions = np.linspace(0, len(indices) - 1, maximum, dtype=np.int64)
    return indices[positions]


def signed_log10(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log10(1.0 + np.abs(values))


def add_example(
    examples: list[dict[str, Any]],
    maximum: int,
    dataset_label: str,
    check: str,
    sample_index: int | None = None,
    curve: str | None = None,
    temperature_index: int | None = None,
    temperature: float | None = None,
    value: float | None = None,
    parameters: np.ndarray | None = None,
) -> None:
    if len(examples) >= maximum:
        return
    row: dict[str, Any] = {"dataset": dataset_label, "check": check}
    if sample_index is not None:
        row["sample_index"] = int(sample_index)
    if curve is not None:
        row["curve"] = curve
    if temperature_index is not None:
        row["temperature_index"] = int(temperature_index)
    if temperature is not None:
        row["temperature_K"] = float(temperature)
    if value is not None:
        row["value"] = float(value)
    if parameters is not None:
        row.update({name: float(parameters[i]) for i, name in enumerate(PARAMETER_NAMES)})
    examples.append(row)


def parameter_audit(
    parameters: np.ndarray,
    rules: dict[str, Any],
    label: str,
    examples: list[dict[str, Any]],
    max_examples: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "all_finite": bool(np.isfinite(parameters).all()),
        "nonfinite_values": int((~np.isfinite(parameters)).sum()),
        "unique_parameter_rows": 0,
        "duplicate_parameter_rows": 0,
        "parameters": {},
        "rule_violations": {},
    }

    keys = row_keys(parameters)
    n_unique = len(np.unique(keys))
    result["unique_parameter_rows"] = n_unique
    result["duplicate_parameter_rows"] = len(parameters) - n_unique

    for column, name in enumerate(PARAMETER_NAMES):
        values = parameters[:, column]
        unique = np.unique(values)
        result["parameters"][name] = {
            "min": float(np.nanmin(values)),
            "max": float(np.nanmax(values)),
            "n_unique": int(len(unique)),
            "unique_values": unique.tolist(),
        }
        rule = rules.get(name, {})
        invalid = ~np.isfinite(values)
        if "min_exclusive" in rule:
            invalid |= values <= float(rule["min_exclusive"])
        if "min_inclusive" in rule:
            invalid |= values < float(rule["min_inclusive"])
        if "max_exclusive" in rule:
            invalid |= values >= float(rule["max_exclusive"])
        if "max_inclusive" in rule:
            invalid |= values > float(rule["max_inclusive"])
        if "allowed" in rule:
            invalid |= ~np.isin(values, np.asarray(rule["allowed"], dtype=values.dtype))
        count = int(invalid.sum())
        result["rule_violations"][name] = count
        for index in np.flatnonzero(invalid)[: max(0, max_examples - len(examples))]:
            add_example(
                examples,
                max_examples,
                label,
                f"parameter_rule:{name}",
                sample_index=int(index),
                value=float(values[index]),
                parameters=parameters[index],
            )
    return result


def compute_derived(curves: np.ndarray, temperatures: np.ndarray) -> dict[str, np.ndarray]:
    l11, l12, l11b, l12b = (curves[:, i, :].astype(np.float64, copy=False) for i in range(4))
    temp = temperatures[np.newaxis, :]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return {
            "rho": 1.0 / l11,
            "S": -l12 / (temp * l11),
            "RH": l11b / (l11 * l11),
            "nu": -(l11b * l12 - l12b * l11) / (temp * l11 * l11),
            "muH": l11b / l11,
            "muT": l12b / l12,
        }


def dataset_audit(
    dataset: TransportDataset,
    label: str,
    analysis: dict[str, Any],
    examples: list[dict[str, Any]],
    subset_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    curves = dataset.get_curves().detach().cpu().numpy()
    parameters = dataset.get_parameters().detach().cpu().numpy()
    temperatures = np.asarray(dataset.get_tempaxis(), dtype=np.float64)
    indices = np.arange(len(curves), dtype=np.int64) if subset_indices is None else subset_indices
    chunk_size = int(analysis.get("chunk_size", 8192))
    max_examples = int(analysis.get("max_anomaly_examples", 50))
    positive_curves = set(analysis.get("positive_curves", ["L11"]))

    curve_stats = {
        name: {
            "finite_values": 0,
            "nonfinite_values": 0,
            "nan_values": 0,
            "inf_values": 0,
            "positive_values": 0,
            "negative_values": 0,
            "zero_values": 0,
            "curves_with_nonfinite": 0,
            "curves_with_sign_change": 0,
            "min": np.inf,
            "max": -np.inf,
            "nonpositive_physical_violations": 0,
        }
        for name in CURVE_NAMES
    }
    derived_stats = {
        name: {"finite_values": 0, "nonfinite_values": 0, "min": np.inf, "max": -np.inf}
        for name in ("rho", "S", "RH", "nu", "muH", "muT")
    }

    for start in range(0, len(indices), chunk_size):
        global_indices = indices[start : start + chunk_size]
        block = curves[global_indices]
        for curve_index, name in enumerate(CURVE_NAMES):
            values = block[:, curve_index, :]
            finite = np.isfinite(values)
            stats = curve_stats[name]
            stats["finite_values"] += int(finite.sum())
            stats["nonfinite_values"] += int((~finite).sum())
            stats["nan_values"] += int(np.isnan(values).sum())
            stats["inf_values"] += int(np.isinf(values).sum())
            stats["positive_values"] += int((values > 0).sum())
            stats["negative_values"] += int((values < 0).sum())
            stats["zero_values"] += int((values == 0).sum())
            stats["curves_with_nonfinite"] += int((~finite).any(axis=1).sum())
            stats["curves_with_sign_change"] += int(
                ((values[:, :-1] * values[:, 1:]) < 0).any(axis=1).sum()
            )
            if finite.any():
                stats["min"] = min(stats["min"], float(values[finite].min()))
                stats["max"] = max(stats["max"], float(values[finite].max()))

            hard_invalid = ~finite
            if name in positive_curves:
                hard_invalid |= values <= 0
                stats["nonpositive_physical_violations"] += int((values <= 0).sum())
            if hard_invalid.any() and len(examples) < max_examples:
                for local_curve, temp_index in np.argwhere(hard_invalid):
                    sample_index = int(global_indices[local_curve])
                    add_example(
                        examples,
                        max_examples,
                        label,
                        "nonfinite" if not finite[local_curve, temp_index] else f"nonpositive:{name}",
                        sample_index=sample_index,
                        curve=name,
                        temperature_index=int(temp_index),
                        temperature=float(temperatures[temp_index]),
                        value=float(values[local_curve, temp_index]),
                        parameters=parameters[sample_index],
                    )
                    if len(examples) >= max_examples:
                        break

        for name, values in compute_derived(block, temperatures).items():
            finite = np.isfinite(values)
            stats = derived_stats[name]
            stats["finite_values"] += int(finite.sum())
            stats["nonfinite_values"] += int((~finite).sum())
            if finite.any():
                stats["min"] = min(stats["min"], float(values[finite].min()))
                stats["max"] = max(stats["max"], float(values[finite].max()))

    # Deterministic bounded sample for distribution summaries.
    sampled_indices = evenly_spaced_indices(
        indices, int(analysis.get("max_quantile_curves", 10000))
    )
    sampled_curves = curves[sampled_indices]
    for curve_index, name in enumerate(CURVE_NAMES):
        transformed = signed_log10(sampled_curves[:, curve_index, :].astype(np.float64)).ravel()
        curve_stats[name]["signed_log10_quantiles"] = dict(
            zip((str(q) for q in QUANTILES), np.quantile(transformed, QUANTILES).tolist())
        )
        curve_stats[name]["temperature_slice_quantiles"] = {}
        for temp_index in (0, len(temperatures) // 2, len(temperatures) - 1):
            values = sampled_curves[:, curve_index, temp_index].astype(np.float64)
            curve_stats[name]["temperature_slice_quantiles"][str(float(temperatures[temp_index]))] = dict(
                zip((str(q) for q in QUANTILES), np.quantile(values, QUANTILES).tolist())
            )

    sampled_derived = compute_derived(sampled_curves, temperatures)
    low_count = min(int(analysis.get("low_temperature_points", 8)), len(temperatures))
    for name, values in sampled_derived.items():
        finite_values = values[np.isfinite(values)]
        derived_stats[name]["quantiles"] = dict(
            zip((str(q) for q in QUANTILES), np.quantile(finite_values, QUANTILES).tolist())
        )
        if name in {"S", "nu"} and low_count >= 2:
            first = np.abs(values[:, 0])
            edge = np.abs(values[:, low_count - 1])
            valid = np.isfinite(first) & np.isfinite(edge)
            derived_stats[name]["low_T_advisory"] = {
                "temperature_window_K": [float(temperatures[0]), float(temperatures[low_count - 1])],
                "fraction_abs_at_lowest_not_above_window_edge": float(np.mean(first[valid] <= edge[valid])),
                "note": "Advisory only; a finite 5 K grid cannot establish the T -> 0 limit.",
            }

    temperature_checks = {
        "all_finite": bool(np.isfinite(temperatures).all()),
        "all_positive": bool((temperatures > 0).all()),
        "strictly_increasing": bool((np.diff(temperatures) > 0).all()),
        "min_K": float(temperatures.min()),
        "max_K": float(temperatures.max()),
        "n_points": int(len(temperatures)),
    }
    parameter_result = parameter_audit(
        parameters[indices],
        analysis.get("parameter_rules", {}),
        label,
        examples,
        max_examples,
    )
    hard_violations = (
        sum(stats["nonfinite_values"] + stats["nonpositive_physical_violations"] for stats in curve_stats.values())
        + sum(parameter_result["rule_violations"].values())
        + (0 if all(temperature_checks[k] for k in ("all_finite", "all_positive", "strictly_increasing")) else 1)
    )

    return {
        "n_samples": int(len(indices)),
        "curve_shape": [int(len(indices)), int(curves.shape[1]), int(curves.shape[2])],
        "hard_violation_count": int(hard_violations),
        "temperature": temperature_checks,
        "parameters": parameter_result,
        "curves": curve_stats,
        "derived_scalar_observables": derived_stats,
        "physics_scope": {
            "hard_checks": [
                "finite temperatures, parameters, and curves",
                "positive, increasing temperature axis",
                "configured parameter bounds",
                "L11 > 0 (longitudinal conductivity)",
            ],
            "sign_unconstrained": ["L12", "L11B", "L12B"],
            "not_testable": [
                "L11*L22 - L12^2 >= 0 and thermal conductivity, because L22 is absent",
                "Onsager tensor symmetries, because only one stored component per coefficient is available",
                "strict T -> 0 behavior, because the grid starts at finite temperature",
            ],
            "derived_formula_caveat": "S, RH, nu, muH and muT use the scalar reduction of paper Eqs. (14,17-20).",
        },
    }


def row_keys(array: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(array)
    return contiguous.view(np.dtype((np.void, contiguous.dtype.itemsize * contiguous.shape[1]))).ravel()


def compare_overlap(
    old: TransportDataset,
    new: TransportDataset,
    analysis: dict[str, Any],
    examples: list[dict[str, Any]],
) -> tuple[dict[str, Any], np.ndarray]:
    old_parameters = old.get_parameters().detach().cpu().numpy()
    new_parameters = new.get_parameters().detach().cpu().numpy()
    old_keys = row_keys(old_parameters)
    new_keys = row_keys(new_parameters)
    common, old_indices, new_indices = np.intersect1d(
        old_keys, new_keys, assume_unique=False, return_indices=True
    )
    new_only_mask = np.ones(len(new_parameters), dtype=bool)
    new_only_mask[new_indices] = False
    new_only_indices = np.flatnonzero(new_only_mask)

    old_curves = old.get_curves().detach().cpu().numpy()
    new_curves = new.get_curves().detach().cpu().numpy()
    atol = float(analysis.get("overlap_atol", 0.0))
    rtol = float(analysis.get("overlap_rtol", 0.0))
    chunk_size = int(analysis.get("chunk_size", 8192))
    max_examples = int(analysis.get("max_anomaly_examples", 50))
    max_abs = np.zeros(len(CURVE_NAMES), dtype=np.float64)
    max_rel = np.zeros(len(CURVE_NAMES), dtype=np.float64)
    mismatch_points = np.zeros(len(CURVE_NAMES), dtype=np.int64)
    mismatch_curves = np.zeros(len(CURVE_NAMES), dtype=np.int64)

    for start in range(0, len(common), chunk_size):
        oi = old_indices[start : start + chunk_size]
        ni = new_indices[start : start + chunk_size]
        old_block = old_curves[oi].astype(np.float64)
        new_block = new_curves[ni].astype(np.float64)
        difference = np.abs(old_block - new_block)
        denominator = np.maximum(np.maximum(np.abs(old_block), np.abs(new_block)), np.finfo(np.float64).tiny)
        relative = difference / denominator
        close = np.isclose(old_block, new_block, atol=atol, rtol=rtol, equal_nan=True)
        for curve_index, name in enumerate(CURVE_NAMES):
            max_abs[curve_index] = max(max_abs[curve_index], float(np.nanmax(difference[:, curve_index, :])))
            max_rel[curve_index] = max(max_rel[curve_index], float(np.nanmax(relative[:, curve_index, :])))
            mismatch = ~close[:, curve_index, :]
            mismatch_points[curve_index] += int(mismatch.sum())
            mismatch_curves[curve_index] += int(mismatch.any(axis=1).sum())
            if mismatch.any() and len(examples) < max_examples:
                for local_curve, temp_index in np.argwhere(mismatch):
                    new_index = int(ni[local_curve])
                    add_example(
                        examples,
                        max_examples,
                        "old_vs_new_overlap",
                        "overlap_curve_mismatch",
                        sample_index=new_index,
                        curve=name,
                        temperature_index=int(temp_index),
                        temperature=float(np.asarray(new.get_tempaxis())[temp_index]),
                        value=float(new_block[local_curve, curve_index, temp_index]),
                        parameters=new_parameters[new_index],
                    )
                    if len(examples) >= max_examples:
                        break

    curve_comparison = {
        name: {
            "max_absolute_difference": float(max_abs[i]),
            "max_relative_difference": float(max_rel[i]),
            "mismatched_points": int(mismatch_points[i]),
            "mismatched_curves": int(mismatch_curves[i]),
        }
        for i, name in enumerate(CURVE_NAMES)
    }
    result = {
        "common_parameter_rows": int(len(common)),
        "old_only_parameter_rows": int(len(old_parameters) - len(common)),
        "new_only_parameter_rows": int(len(new_parameters) - len(common)),
        "old_is_exact_parameter_subset_of_new": bool(len(common) == len(old_parameters)),
        "temperature_axes_exactly_equal": bool(
            np.array_equal(np.asarray(old.get_tempaxis()), np.asarray(new.get_tempaxis()))
        ),
        "tolerances": {"atol": atol, "rtol": rtol},
        "curves_on_common_parameter_rows": curve_comparison,
        "all_common_curves_match": bool(mismatch_points.sum() == 0),
    }
    return result, new_only_indices


def write_examples(path: Path, examples: list[dict[str, Any]]) -> None:
    preferred = [
        "dataset", "check", "sample_index", "curve", "temperature_index", "temperature_K", "value",
        *PARAMETER_NAMES,
    ]
    extra = sorted({key for row in examples for key in row if key not in preferred})
    fieldnames = preferred + extra
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(examples)


def print_summary(report: dict[str, Any], report_path: Path, examples_path: Path) -> None:
    print("\nPhysicality summary")
    print("-------------------")
    for label in ("old", "new", "new_only"):
        audit = report["datasets"][label]
        print(
            f"{label:8s}: {audit['n_samples']:7d} samples | "
            f"hard violations: {audit['hard_violation_count']} | "
            f"L11 range: [{audit['curves']['L11']['min']:.6g}, {audit['curves']['L11']['max']:.6g}]"
        )
    overlap = report["comparison"]
    print(
        f"overlap : {overlap['common_parameter_rows']} common, "
        f"{overlap['old_only_parameter_rows']} old-only, "
        f"{overlap['new_only_parameter_rows']} new-only"
    )
    print(f"old subset of new: {overlap['old_is_exact_parameter_subset_of_new']}")
    print(f"common curves identical at configured tolerance: {overlap['all_common_curves_match']}")
    print(f"report   : {report_path}")
    print(f"examples : {examples_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/analysis/compare_gather_datasets_physicality.yaml",
        help="Comparison YAML path (default: %(default)s)",
    )
    args = parser.parse_args()
    comparison_config = load_config(resolve(args.config))
    analysis = comparison_config.get("analysis", {})
    examples: list[dict[str, Any]] = []

    old, old_source = load_raw_dataset(
        comparison_config["datasets"]["old"], bool(analysis.get("mmap_cache", True))
    )
    new, new_source = load_raw_dataset(
        comparison_config["datasets"]["new"], bool(analysis.get("mmap_cache", True))
    )

    overlap, new_only_indices = compare_overlap(old, new, analysis, examples)
    report = {
        "preprocessing": {
            "applied_by_this_script": "none",
            "loader": "src.data.dataset_raw.TransportDataset (same raw cache used by TransportDataModule)",
            "cache_note": "Cached curves/parameters are float32; temperature is loaded without a task transform.",
        },
        "sources": {"old": old_source, "new": new_source},
        "datasets": {
            "old": dataset_audit(old, "old", analysis, examples),
            "new": dataset_audit(new, "new", analysis, examples),
            "new_only": dataset_audit(new, "new_only", analysis, examples, new_only_indices),
        },
        "comparison": overlap,
        "anomaly_examples_recorded": len(examples),
    }

    output_dir = resolve(analysis.get("output_dir", "analysis/dataset_physicality"))
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "dataset_physicality_report.json"
    examples_path = output_dir / "dataset_physicality_anomalies.csv"
    with report_path.open("w") as handle:
        json.dump(native(report), handle, indent=2, allow_nan=False)
    write_examples(examples_path, examples)
    print_summary(report, report_path, examples_path)


if __name__ == "__main__":
    main()
