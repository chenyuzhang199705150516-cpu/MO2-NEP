#!/usr/bin/env python3
"""Plot TorchNEP training and optional test parity for energy, force, and virial."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

# Avoid cache-permission warnings on compute nodes with read-only home configs.
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "torchnep-matplotlib-cache")
)

import matplotlib.pyplot as plt
import numpy as np


COLORS = ("#1f77b4", "#2ca02c", "#ff7f0e")
TEST_COLOR = "#d62728"


def load_columns(
    path: Path, expected_columns: int, optional: bool = False
) -> np.ndarray | None:
    if not path.is_file():
        if optional:
            return None
        raise FileNotFoundError(f"Missing TorchNEP output file: {path}")
    if optional and path.stat().st_size == 0:
        return None
    data = np.loadtxt(path, ndmin=2)
    if optional and data.size == 0:
        return None
    if data.shape[1] != expected_columns:
        raise ValueError(
            f"{path} has {data.shape[1]} columns; expected {expected_columns}"
        )
    return data


def load_results(output_dir: Path, split: str = "train"):
    # TorchNEP stores prediction first and DFT reference second.
    optional = split == "test"
    energy = load_columns(output_dir / f"energy_{split}.out", 2, optional)
    force = load_columns(output_dir / f"force_{split}.out", 6, optional)
    virial = load_columns(output_dir / f"virial_{split}.out", 12, optional)

    results = [
        None if energy is None else (energy[:, 1], energy[:, 0]),
        None if force is None else (force[:, 3:6].ravel(), force[:, 0:3].ravel()),
        None if virial is None else (virial[:, 6:12].ravel(), virial[:, 0:6].ravel()),
    ]
    return [None if data is None else finite_pairs(*data) for data in results]


def finite_pairs(reference: np.ndarray, prediction: np.ndarray):
    keep = np.isfinite(reference) & np.isfinite(prediction)
    if not np.any(keep):
        raise ValueError("No finite reference/prediction pairs were found")
    return reference[keep], prediction[keep]


def metrics(reference: np.ndarray, prediction: np.ndarray):
    residual = prediction - reference
    mae = np.mean(np.abs(residual))
    rmse = np.sqrt(np.mean(residual**2))
    denominator = np.sum((reference - np.mean(reference)) ** 2)
    r2 = 1.0 - np.sum(residual**2) / denominator if denominator > 0.0 else np.nan
    return r2, mae, rmse, residual


def padded_limits(reference: np.ndarray, prediction: np.ndarray):
    low = min(np.min(reference), np.min(prediction))
    high = max(np.max(reference), np.max(prediction))
    span = high - low
    if span == 0.0:
        span = max(abs(low), 1.0)
    padding = 0.04 * span
    return low - padding, high + padding


def sampled_indices(size: int, maximum: int, seed: int):
    if maximum <= 0 or size <= maximum:
        return np.arange(size)
    return np.random.default_rng(seed).choice(size, maximum, replace=False)


def add_panel(
    axis,
    reference,
    prediction,
    color,
    label,
    quantity,
    unit,
    metric_scale,
    metric_unit,
    max_points,
    seed,
    point_size,
    test_data=None,
):
    datasets = [("Train", reference, prediction, color)]
    if test_data is not None:
        datasets.append(("Test", *test_data, TEST_COLOR))
    limits = padded_limits(
        np.concatenate([data[1] for data in datasets]),
        np.concatenate([data[2] for data in datasets]),
    )
    metric_text = []
    for dataset_index, (name, data_reference, data_prediction, data_color) in enumerate(
        datasets
    ):
        r2, mae, rmse, _ = metrics(data_reference, data_prediction)
        indices = sampled_indices(data_reference.size, max_points, seed + dataset_index)
        axis.scatter(
            data_reference[indices],
            data_prediction[indices],
            s=point_size,
            color=data_color,
            alpha=0.55,
            linewidths=0,
            rasterized=True,
            label=name,
        )
        metric_text.append(
            (f"{name}\n" if test_data is not None else "")
            + rf"$R^2 = {r2:.4f}$" "\n"
            + f"MAE = {mae * metric_scale:.2f} {metric_unit}\n"
            + f"RMSE = {rmse * metric_scale:.2f} {metric_unit}"
        )
    if test_data is not None:
        axis.legend(loc="lower right", fontsize=9)
    axis.plot(limits, limits, "--", color="#777777", linewidth=1.5)
    axis.set(xlim=limits, ylim=limits)
    axis.set_xlabel(f"DFT {quantity} ({unit})", fontweight="bold")
    axis.set_ylabel(f"NEP {quantity} ({unit})", fontweight="bold")
    axis.text(
        0.05,
        0.95,
        "\n\n".join(metric_text),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        fontweight="bold",
    )

    axis.text(
        -0.13,
        1.04,
        f"({label})",
        transform=axis.transAxes,
        fontsize=13,
        fontweight="bold",
    )
    axis.spines[["top", "right"]].set_visible(True)
    axis.tick_params(
        axis="both",
        direction="in",
        top=False,
        right=False,
        bottom=True,
        left=True,
        labelsize=11,
        length=5.5,
        width=1.2,
    )
    for tick_label in (*axis.get_xticklabels(), *axis.get_yticklabels()):
        tick_label.set_fontweight("bold")


def make_figure(
    output_dir: Path,
    image_path: Path,
    dpi: int,
    max_points: int,
    point_size: float,
):
    energy, force, virial = load_results(output_dir)
    test_results = load_results(output_dir, split="test")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.linewidth": 1.1,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    figure, axes = plt.subplots(1, 3, figsize=(12.6, 4.0), constrained_layout=False)
    axes = np.atleast_1d(axes).ravel()

    panel_specs = (
        (energy, COLORS[0], "d", "energy", "eV/atom", 1000.0, "meV/atom"),
        (force, COLORS[1], "e", "force", "eV/Å", 1000.0, "meV/Å"),
        (virial, COLORS[2], "f", "virial", "eV/atom", 1000.0, "meV/atom"),
    )
    for index, (data, color, label, quantity, unit, scale, metric_unit) in enumerate(
        panel_specs
    ):
        add_panel(
            axes[index],
            *data,
            color,
            label,
            quantity,
            unit,
            scale,
            metric_unit,
            max_points,
            seed=2026 + index,
            point_size=point_size,
            test_data=test_results[index],
        )

    figure.subplots_adjust(
        left=0.07,
        right=0.98,
        bottom=0.16,
        top=0.92,
        wspace=0.32,
    )
    image_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(image_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot TorchNEP energy, force, and virial results."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output") if Path("output").is_dir() else Path("."),
        help=(
            "Directory containing *_train.out and optional *_test.out files "
            "(default: output if it exists, otherwise the current directory)"
        ),
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=Path("nep_results.png"),
        help="Output image path (default: nep_results.png)",
    )
    parser.add_argument("--dpi", type=int, default=600, help="Image resolution")
    parser.add_argument(
        "--max-points",
        type=int,
        default=150_000,
        help="Maximum displayed points per dataset per panel; metrics always use all data",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=18.0,
        help="Scatter-point area in points squared (default: 18)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    make_figure(
        arguments.output_dir,
        arguments.save,
        arguments.dpi,
        arguments.max_points,
        arguments.point_size,
    )
    print(f"Saved figure to {arguments.save.resolve()}")
