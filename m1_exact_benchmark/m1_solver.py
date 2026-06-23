"""Experimental grey M1 moment solver.

This module is intentionally simple. It is useful for qualitative comparisons
against the exact formal solution, but it is not a production radiation
transport code.
"""

from __future__ import annotations

import numpy as np

from exact_solution import BenchmarkConfig, opacity_field
from m1_closure import TINY, m1_pressure_from_ef


def gaussian_source_terms(
    x: np.ndarray,
    y: np.ndarray,
    config: BenchmarkConfig,
    sigma_s: float | None = None,
) -> np.ndarray:
    """Gaussian internal energy sources normalized on the discrete grid."""

    sigma = sigma_s if sigma_s is not None else 2.0 * min(config.dx, config.dy)
    source_e = np.zeros_like(x)
    cell_area = config.dx * config.dy
    for source in config.sources:
        radius2 = (x - source.x) ** 2 + (y - source.y) ** 2
        kernel = np.exp(-radius2 / (2.0 * sigma**2))
        norm = np.sum(kernel) * cell_area
        if norm > 0.0:
            source_e += source.luminosity * kernel / norm
    return source_e


def _rusanov_flux_x(
    e_l: np.ndarray,
    fx_l: np.ndarray,
    fy_l: np.ndarray,
    e_r: np.ndarray,
    fx_r: np.ndarray,
    fy_r: np.ndarray,
    c: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_l = m1_pressure_from_ef(e_l, fx_l, fy_l, c=c)
    p_r = m1_pressure_from_ef(e_r, fx_r, fy_r, c=c)
    flux_e = 0.5 * (fx_l + fx_r) - 0.5 * c * (e_r - e_l)
    flux_fx = 0.5 * c**2 * (p_l["Pxx"] + p_r["Pxx"]) - 0.5 * c * (fx_r - fx_l)
    flux_fy = 0.5 * c**2 * (p_l["Pxy"] + p_r["Pxy"]) - 0.5 * c * (fy_r - fy_l)
    return flux_e, flux_fx, flux_fy


def _rusanov_flux_y(
    e_l: np.ndarray,
    fx_l: np.ndarray,
    fy_l: np.ndarray,
    e_r: np.ndarray,
    fx_r: np.ndarray,
    fy_r: np.ndarray,
    c: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_l = m1_pressure_from_ef(e_l, fx_l, fy_l, c=c)
    p_r = m1_pressure_from_ef(e_r, fx_r, fy_r, c=c)
    flux_e = 0.5 * (fy_l + fy_r) - 0.5 * c * (e_r - e_l)
    flux_fx = 0.5 * c**2 * (p_l["Pxy"] + p_r["Pxy"]) - 0.5 * c * (fx_r - fx_l)
    flux_fy = 0.5 * c**2 * (p_l["Pyy"] + p_r["Pyy"]) - 0.5 * c * (fy_r - fy_l)
    return flux_e, flux_fx, flux_fy


def _rhs(
    e: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    kappa: np.ndarray,
    source_e: np.ndarray,
    config: BenchmarkConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Finite-volume right-hand side with zero-gradient boundaries."""

    c = config.c
    e_pad = np.pad(e, 1, mode="edge")
    fx_pad = np.pad(fx, 1, mode="edge")
    fy_pad = np.pad(fy, 1, mode="edge")

    fx_e, fx_fx, fx_fy = _rusanov_flux_x(
        e_pad[1:-1, :-1],
        fx_pad[1:-1, :-1],
        fy_pad[1:-1, :-1],
        e_pad[1:-1, 1:],
        fx_pad[1:-1, 1:],
        fy_pad[1:-1, 1:],
        c,
    )
    fy_e, fy_fx, fy_fy = _rusanov_flux_y(
        e_pad[:-1, 1:-1],
        fx_pad[:-1, 1:-1],
        fy_pad[:-1, 1:-1],
        e_pad[1:, 1:-1],
        fx_pad[1:, 1:-1],
        fy_pad[1:, 1:-1],
        c,
    )

    div_e = (fx_e[:, 1:] - fx_e[:, :-1]) / config.dx + (
        fy_e[1:, :] - fy_e[:-1, :]
    ) / config.dy
    div_fx = (fx_fx[:, 1:] - fx_fx[:, :-1]) / config.dx + (
        fy_fx[1:, :] - fy_fx[:-1, :]
    ) / config.dy
    div_fy = (fx_fy[:, 1:] - fx_fy[:, :-1]) / config.dx + (
        fy_fy[1:, :] - fy_fy[:-1, :]
    ) / config.dy

    rhs_e = -div_e - kappa * c * e + source_e
    rhs_fx = -div_fx - kappa * c * fx
    rhs_fy = -div_fy - kappa * c * fy
    return rhs_e, rhs_fx, rhs_fy


def _enforce_physical_flux(
    e: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    c: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip |F| to cE after an explicit update."""

    fmag = np.hypot(fx, fy)
    max_fmag = 0.999999 * c * np.maximum(e, 0.0)
    scale = np.divide(max_fmag, fmag, out=np.ones_like(fmag), where=fmag > max_fmag)
    return fx * scale, fy * scale


def run_m1_solver(
    exact: dict[str, np.ndarray],
    config: BenchmarkConfig,
    *,
    max_steps: int = 3000,
    cfl: float = 0.2,
    steady_tolerance: float = 1.0e-6,
    checkpoint_interval: int = 100,
) -> dict[str, np.ndarray | float | int | bool]:
    """Evolve the prototype grey M1 equations toward steady state."""

    x = exact["x"]
    y = exact["y"]
    kappa = opacity_field(x, y, config)
    source_e = gaussian_source_terms(x, y, config)

    e = np.full_like(kappa, TINY)
    fx = np.zeros_like(kappa)
    fy = np.zeros_like(kappa)

    dt = cfl * min(config.dx, config.dy) / config.c
    time = 0.0
    converged = False
    last_checkpoint_e = e.copy()
    rel_change = np.inf

    for step in range(1, max_steps + 1):
        rhs_e, rhs_fx, rhs_fy = _rhs(e, fx, fy, kappa, source_e, config)
        e_new = np.maximum(e + dt * rhs_e, TINY)
        fx_new = fx + dt * rhs_fx
        fy_new = fy + dt * rhs_fy
        fx_new, fy_new = _enforce_physical_flux(e_new, fx_new, fy_new, config.c)

        e, fx, fy = e_new, fx_new, fy_new
        time += dt

        if step % checkpoint_interval == 0:
            numerator = np.linalg.norm(e - last_checkpoint_e)
            denominator = max(np.linalg.norm(e), TINY)
            rel_change = float(numerator / denominator)
            last_checkpoint_e = e.copy()
            if rel_change < steady_tolerance:
                converged = True
                break

    fmag = np.hypot(fx, fy)
    reduced_flux = np.divide(
        fmag,
        config.c * e,
        out=np.zeros_like(e),
        where=e > TINY,
    )
    reduced_flux = np.clip(reduced_flux, 0.0, 1.0)

    return {
        "E": e,
        "Fx": fx,
        "Fy": fy,
        "Fmag": fmag,
        "f": reduced_flux,
        "source_E": source_e,
        "steps": step,
        "time": time,
        "dt": dt,
        "converged": converged,
        "last_relative_change": rel_change,
    }
