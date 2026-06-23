"""Plotting helpers for the grey radiative-transfer benchmark."""

from __future__ import annotations

import os
from pathlib import Path

MPL_CONFIG_DIR = Path.cwd() / ".cache" / "matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from exact_solution import BenchmarkConfig


def _extent() -> tuple[float, float, float, float]:
    return (0.0, 1.0, 0.0, 1.0)


def _save_field(
    field: np.ndarray,
    output_path: Path,
    *,
    title: str,
    label: str,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.0), constrained_layout=True)
    image = ax.imshow(
        field,
        origin="lower",
        extent=_extent(),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    fig.colorbar(image, ax=ax, label=label)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _quiver_plot(
    x: np.ndarray,
    y: np.ndarray,
    background: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    output_path: Path,
    *,
    title: str,
    colorbar_label: str,
) -> None:
    stride = max(1, min(x.shape) // 24)
    fmag = np.hypot(fx, fy)
    unit_fx = np.divide(fx, fmag, out=np.zeros_like(fx), where=fmag > 0.0)
    unit_fy = np.divide(fy, fmag, out=np.zeros_like(fy), where=fmag > 0.0)

    fig, ax = plt.subplots(figsize=(6.2, 5.0), constrained_layout=True)
    image = ax.imshow(
        background,
        origin="lower",
        extent=_extent(),
        cmap="magma",
        interpolation="nearest",
    )
    fig.colorbar(image, ax=ax, label=colorbar_label)
    ax.quiver(
        x[::stride, ::stride],
        y[::stride, ::stride],
        unit_fx[::stride, ::stride],
        unit_fy[::stride, ::stride],
        color="white",
        pivot="mid",
        scale=32,
        width=0.003,
    )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_stage1(
    exact: dict[str, np.ndarray],
    diagnostics: dict,
    config: BenchmarkConfig,
    output_dir: Path,
) -> None:
    """Write the required exact-solution and closure-diagnostic plots."""

    output_dir.mkdir(parents=True, exist_ok=True)
    _save_field(
        exact["kappa"],
        output_dir / "opacity.png",
        title="Grey opacity",
        label="kappa",
        cmap="cividis",
    )
    _save_field(
        np.log10(exact["E"] + 1.0e-30),
        output_dir / "exact_E.png",
        title="Exact radiation energy density",
        label="log10(E)",
        cmap="magma",
    )
    _quiver_plot(
        exact["x"],
        exact["y"],
        np.log10(exact["E"] + 1.0e-30),
        exact["Fx"],
        exact["Fy"],
        output_dir / "exact_flux_vectors.png",
        title="Exact flux directions",
        colorbar_label="log10(E)",
    )
    _save_field(
        exact["f"],
        output_dir / "reduced_flux_exact.png",
        title="Exact reduced flux",
        label="|F| / cE",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
    _save_field(
        np.log10(diagnostics["P_error_rel"] + 1.0e-12),
        output_dir / "P_closure_relative_error.png",
        title="M1 pressure closure relative error",
        label="log10(relative error)",
        cmap="inferno",
    )
    _save_field(
        np.degrees(diagnostics["axis_angle_error"]),
        output_dir / "P_axis_angle_error.png",
        title="Principal-axis angle error",
        label="degrees",
        cmap="plasma",
        vmin=0.0,
        vmax=90.0,
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    for ax, field, title in (
        (axes[0], diagnostics["anisotropy_exact"], "Exact P/E anisotropy"),
        (axes[1], diagnostics["anisotropy_m1"], "M1 P/E anisotropy"),
    ):
        image = ax.imshow(
            field,
            origin="lower",
            extent=_extent(),
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        fig.colorbar(image, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.savefig(output_dir / "exact_vs_m1_eddington_anisotropy.png", dpi=160)
    plt.close(fig)


def plot_stage2(
    exact: dict[str, np.ndarray],
    m1: dict[str, np.ndarray],
    diagnostics: dict,
    output_dir: Path,
) -> None:
    """Write optional PDE-solver plots."""

    _save_field(
        np.log10(m1["E"] + 1.0e-30),
        output_dir / "m1_E.png",
        title="Prototype M1 energy density",
        label="log10(E_M1)",
        cmap="magma",
    )
    rel_e = np.abs(m1["E"] - exact["E"]) / np.maximum(exact["E"], 1.0e-30)
    _save_field(
        np.log10(rel_e + 1.0e-12),
        output_dir / "relative_error_E.png",
        title="Prototype M1 relative E error",
        label="log10(relative error)",
        cmap="inferno",
    )
    _quiver_plot(
        exact["x"],
        exact["y"],
        np.log10(m1["E"] + 1.0e-30),
        m1["Fx"],
        m1["Fy"],
        output_dir / "m1_flux_vectors.png",
        title="Prototype M1 flux directions",
        colorbar_label="log10(E_M1)",
    )
    _save_field(
        np.degrees(diagnostics["flux_angle_error"]),
        output_dir / "flux_angle_error.png",
        title="Prototype M1 flux-angle error",
        label="degrees",
        cmap="plasma",
        vmin=0.0,
        vmax=180.0,
    )
    _save_field(
        m1["f"],
        output_dir / "reduced_flux_m1.png",
        title="Prototype M1 reduced flux",
        label="|F| / cE",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
