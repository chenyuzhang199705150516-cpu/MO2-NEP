#!/usr/bin/env python3
"""Fit a third-order Birch-Murnaghan equation of state.

The default input is ``e-v.dat``. Its third and fourth columns are interpreted
as volume (A^3/atom) and energy (eV/atom), respectively.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-eos-cache")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit


EV_A3_TO_GPA = 160.21766208


def birch_murnaghan_3rd(volume, e0, v0, b0, bp):
    """Third-order Birch-Murnaghan energy; B0 is in eV/A^3."""
    eta = (v0 / np.asarray(volume)) ** (2.0 / 3.0)
    return e0 + 9.0 * v0 * b0 / 16.0 * (
        (eta - 1.0) ** 3 * bp + (eta - 1.0) ** 2 * (6.0 - 4.0 * eta)
    )


def load_data(path: Path, volume_col: int, energy_col: int):
    data = np.loadtxt(path, comments="#", ndmin=2)
    if data.shape[0] < 4:
        raise ValueError("At least four valid data rows are required.")
    max_col = max(volume_col, energy_col)
    if data.shape[1] <= max_col:
        raise ValueError(
            f"Input has {data.shape[1]} columns, but column {max_col + 1} was requested."
        )
    volume = data[:, volume_col]
    energy = data[:, energy_col]
    mask = np.isfinite(volume) & np.isfinite(energy) & (volume > 0.0)
    volume, energy = volume[mask], energy[mask]
    if volume.size < 4:
        raise ValueError("Fewer than four finite, positive-volume rows remain.")
    order = np.argsort(volume)
    return volume[order], energy[order]


def initial_guess(volume, energy):
    # A quadratic gives physically meaningful local estimates of V0 and B0.
    a, b, c = np.polyfit(volume, energy, 2)
    if a > 0.0:
        v0 = float(np.clip(-b / (2.0 * a), volume.min(), volume.max()))
        e0 = float(a * v0**2 + b * v0 + c)
        b0 = float(max(2.0 * a * v0, 1.0e-4))
    else:
        idx = int(np.argmin(energy))
        v0, e0, b0 = float(volume[idx]), float(energy[idx]), 1.0
    return e0, v0, b0, 4.0


def fit_eos(volume, energy):
    p0 = initial_guess(volume, energy)
    span = float(volume.max() - volume.min())
    bounds = (
        [-np.inf, max(1.0e-12, volume.min() - span), 1.0e-10, 0.0],
        [np.inf, volume.max() + span, np.inf, 20.0],
    )
    popt, pcov = curve_fit(
        birch_murnaghan_3rd,
        volume,
        energy,
        p0=p0,
        bounds=bounds,
        maxfev=100000,
    )
    errors = np.sqrt(np.maximum(np.diag(pcov), 0.0))
    predicted = birch_murnaghan_3rd(volume, *popt)
    residual = energy - predicted
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((energy - energy.mean()) ** 2))
    metrics = {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else np.nan,
        "max_abs_residual": float(np.max(np.abs(residual))),
    }
    return popt, errors, metrics


def write_results(path, source, npoints, popt, errors, metrics):
    e0, v0, b0, bp = popt
    de0, dv0, db0, dbp = errors
    lines = [
        "Third-order Birch-Murnaghan EOS fit",
        f"Input file                 : {source}",
        f"Number of points           : {npoints}",
        f"E0 (eV/atom)               : {e0:.10f} +/- {de0:.10f}",
        f"V0 (A^3/atom)              : {v0:.10f} +/- {dv0:.10f}",
        f"B0 (eV/A^3)                : {b0:.10f} +/- {db0:.10f}",
        f"B0 (GPa)                   : {b0 * EV_A3_TO_GPA:.6f} +/- {db0 * EV_A3_TO_GPA:.6f}",
        f"B0'                         : {bp:.8f} +/- {dbp:.8f}",
        f"RMSE (eV/atom)             : {metrics['rmse']:.10e}",
        f"Max |residual| (eV/atom)   : {metrics['max_abs_residual']:.10e}",
        f"R^2                         : {metrics['r2']:.10f}",
        "",
        "Uncertainties are 1-sigma estimates from the least-squares covariance matrix.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return "\n".join(lines)


def make_plot(volume, energy, popt, prefix: Path):
    e0, v0, b0, bp = popt
    dense_v = np.linspace(volume.min(), volume.max(), 600)
    dense_e = birch_murnaghan_3rd(dense_v, *popt)
    rel_data = (energy - e0) * 1000.0
    rel_curve = (dense_e - e0) * 1000.0

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(89 / 25.4, 66 / 25.4), constrained_layout=True)
    ax.plot(dense_v, rel_curve, color="#2369a1", lw=1.5, label="BM3 fit")
    ax.scatter(
        volume, rel_data, s=25, facecolor="white", edgecolor="#202020",
        linewidth=0.8, zorder=3, label="NEP data",
    )
    ax.scatter([v0], [0.0], marker="*", s=65, color="#c44e52", zorder=4)
    ax.axvline(v0, color="#c44e52", lw=0.7, ls="--", alpha=0.75)
    ax.set_xlabel(r"Volume ($\mathrm{\AA^3\,atom^{-1}}$)")
    ax.set_ylabel(r"$E-E_0$ (meV atom$^{-1}$)")
    ax.legend(loc="best")
    ax.text(
        0.97, 0.95,
        f"$V_0$ = {v0:.4f} $\mathrm{{\AA^3\,atom^{{-1}}}}$\n"
        f"$B_0$ = {b0 * EV_A3_TO_GPA:.2f} GPa\n"
        f"$B'_0$ = {bp:.3f}",
        transform=ax.transAxes, ha="right", va="top",
    )
    for suffix, kwargs in {
        ".svg": {}, ".pdf": {}, ".tiff": {"dpi": 600}, ".png": {"dpi": 300},
    }.items():
        fig.savefig(prefix.with_suffix(suffix), bbox_inches="tight", **kwargs)
    plt.close(fig)

    curve = np.column_stack((dense_v, dense_e, rel_curve))
    np.savetxt(
        prefix.with_name(prefix.name + "_curve.dat"), curve,
        header="Volume(A^3/atom)  Energy(eV/atom)  E-E0(meV/atom)",
        fmt="%.10f",
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default="e-v.dat", type=Path)
    parser.add_argument("--volume-col", type=int, default=3, help="1-based volume column (default: 3)")
    parser.add_argument("--energy-col", type=int, default=4, help="1-based energy column (default: 4)")
    parser.add_argument("--prefix", default="eos_fit", type=Path, help="output prefix")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.volume_col < 1 or args.energy_col < 1:
        raise SystemExit("Column numbers must be positive (1-based).")
    volume, energy = load_data(args.input, args.volume_col - 1, args.energy_col - 1)
    popt, errors, metrics = fit_eos(volume, energy)
    result_path = args.prefix.with_name(args.prefix.name + "_results.txt")
    text = write_results(result_path, args.input, volume.size, popt, errors, metrics)
    make_plot(volume, energy, popt, args.prefix)
    print(text)


if __name__ == "__main__":
    main()
