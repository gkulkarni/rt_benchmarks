"""Command-line entry point for the 2D grey RT benchmark."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from exact_solution import BenchmarkConfig, compute_exact_moments, config_to_dict
from m1_closure import closure_diagnostics
from m1_solver import run_m1_solver
from plot_results import plot_stage1, plot_stage2


def _norm_metrics(values: np.ndarray, mask: np.ndarray, prefix: str) -> dict[str, float]:
    selected = np.asarray(values)[mask]
    if selected.size == 0:
        return {
            f"{prefix}_L1": float("nan"),
            f"{prefix}_L2": float("nan"),
            f"{prefix}_Linf": float("nan"),
        }
    return {
        f"{prefix}_L1": float(np.mean(np.abs(selected))),
        f"{prefix}_L2": float(np.sqrt(np.mean(selected**2))),
        f"{prefix}_Linf": float(np.max(np.abs(selected))),
    }


def _finite_or_none(value: Any) -> float | None:
    value_float = float(value)
    return value_float if np.isfinite(value_float) else None


def _stage1_metrics(
    config: BenchmarkConfig,
    exact: dict[str, np.ndarray],
    diagnostics: dict,
) -> dict[str, Any]:
    mask = exact["valid_metric_mask"]
    metrics: dict[str, Any] = {
        "grid": {"nx": config.nx, "ny": config.ny, "dx": config.dx, "dy": config.dy},
        "physical_parameters": config_to_dict(config),
        "source_mask_radius": 2.0 * min(config.dx, config.dy),
        "m1_closure_pressure": {},
        "reduced_flux_exact": {},
        "principal_axis_angle_error_degrees": {},
    }
    metrics["m1_closure_pressure"].update(
        _norm_metrics(diagnostics["P_error_abs"], mask, "absolute_error")
    )
    metrics["m1_closure_pressure"].update(
        _norm_metrics(diagnostics["P_error_rel"], mask, "relative_error")
    )

    axis_error_degrees = np.degrees(diagnostics["axis_angle_error"])[mask]
    f_exact = exact["f"][mask]
    metrics["principal_axis_angle_error_degrees"] = {
        "median": float(np.median(axis_error_degrees)),
        "max": float(np.max(axis_error_degrees)),
    }
    metrics["reduced_flux_exact"] = {
        "median": float(np.median(f_exact)),
        "max": float(np.max(f_exact)),
    }
    return metrics


def _flux_angle_error(
    fx_reference: np.ndarray,
    fy_reference: np.ndarray,
    fx_model: np.ndarray,
    fy_model: np.ndarray,
) -> np.ndarray:
    ref_mag = np.hypot(fx_reference, fy_reference)
    model_mag = np.hypot(fx_model, fy_model)
    dot = fx_reference * fx_model + fy_reference * fy_model
    cosine = np.divide(
        dot,
        ref_mag * model_mag,
        out=np.ones_like(dot),
        where=(ref_mag > 0.0) & (model_mag > 0.0),
    )
    angle = np.arccos(np.clip(cosine, -1.0, 1.0))
    return np.where((ref_mag > 1.0e-14) & (model_mag > 1.0e-14), angle, 0.0)


def _stage2_metrics(
    exact: dict[str, np.ndarray],
    m1: dict[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    mask = exact["valid_metric_mask"]
    e_error_abs = np.abs(m1["E"] - exact["E"])
    e_error_rel = e_error_abs / np.maximum(exact["E"], 1.0e-30)
    fmag_error_abs = np.abs(m1["Fmag"] - exact["Fmag"])
    fmag_error_rel = fmag_error_abs / np.maximum(exact["Fmag"], 1.0e-30)
    flux_angle = _flux_angle_error(exact["Fx"], exact["Fy"], m1["Fx"], m1["Fy"])
    flux_angle_degrees = np.degrees(flux_angle)

    metrics: dict[str, Any] = {
        "solver": {
            "steps": int(m1["steps"]),
            "time": float(m1["time"]),
            "dt": float(m1["dt"]),
            "converged": bool(m1["converged"]),
            "last_relative_change": _finite_or_none(m1["last_relative_change"]),
            "source_model": "Gaussian S_E kernels normalized on the grid; S_F = 0",
        },
        "E": {},
        "Fmag": {},
        "flux_angle_error_degrees": {
            "median": float(np.median(flux_angle_degrees[mask])),
            "max": float(np.max(flux_angle_degrees[mask])),
        },
    }
    metrics["E"].update(_norm_metrics(e_error_abs, mask, "absolute_error"))
    metrics["E"].update(_norm_metrics(e_error_rel, mask, "relative_error"))
    metrics["Fmag"].update(_norm_metrics(fmag_error_abs, mask, "absolute_error"))
    metrics["Fmag"].update(_norm_metrics(fmag_error_rel, mask, "relative_error"))
    diagnostics = {"flux_angle_error": flux_angle}
    return metrics, diagnostics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=128, help="number of x cells")
    parser.add_argument("--ny", type=int, default=128, help="number of y cells")
    parser.add_argument(
        "--run-m1-solver",
        action="store_true",
        help="also run the experimental time-dependent M1 PDE solver",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=3000,
        help="maximum PDE steps when --run-m1-solver is enabled",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="directory for plots and metrics.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    config = replace(BenchmarkConfig(), nx=args.nx, ny=args.ny)
    exact = compute_exact_moments(config)
    diagnostics = closure_diagnostics(exact, c=config.c)
    metrics = _stage1_metrics(config, exact, diagnostics)
    plot_stage1(exact, diagnostics, config, output_dir)

    if args.run_m1_solver:
        m1 = run_m1_solver(exact, config, max_steps=args.max_steps)
        stage2_metrics, stage2_diagnostics = _stage2_metrics(exact, m1)
        metrics["prototype_m1_solver"] = stage2_metrics
        plot_stage2(exact, m1, stage2_diagnostics, output_dir)

    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, allow_nan=False)
        handle.write("\n")

    print(f"Wrote plots and metrics to {output_dir}")
    print(
        "Closure relative pressure error L2:",
        metrics["m1_closure_pressure"]["relative_error_L2"],
    )


if __name__ == "__main__":
    main()
