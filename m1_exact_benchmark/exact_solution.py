"""Exact formal solution for grey radiation from point sources in 2D."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import pi
from typing import Iterable

import numpy as np
from scipy.special import erf


TINY = 1.0e-14


@dataclass(frozen=True)
class Source:
    """Internal isotropic point source."""

    x: float
    y: float
    luminosity: float


DEFAULT_SOURCES = (
    Source(0.20, 0.25, 1.0),
    Source(0.80, 0.30, 0.8),
    Source(0.45, 0.82, 1.5),
)


@dataclass(frozen=True)
class BenchmarkConfig:
    """Configuration for the exact formal-solution benchmark."""

    nx: int = 128
    ny: int = 128
    kappa_bg: float = 0.1
    kappa_g: float = 15.0
    xc: float = 0.52
    yc: float = 0.52
    sigma: float = 0.08
    c: float = 1.0
    r_floor_factor: float = 0.5
    sources: tuple[Source, ...] = DEFAULT_SOURCES

    @property
    def dx(self) -> float:
        return 1.0 / self.nx

    @property
    def dy(self) -> float:
        return 1.0 / self.ny

    @property
    def r_floor(self) -> float:
        return self.r_floor_factor * min(self.dx, self.dy)

    @property
    def clump_center(self) -> tuple[float, float]:
        return (self.xc, self.yc)


def config_with_resolution(nx: int, ny: int) -> BenchmarkConfig:
    """Return the default config with a different grid resolution."""

    return replace(BenchmarkConfig(), nx=nx, ny=ny)


def config_to_dict(config: BenchmarkConfig) -> dict:
    """JSON-friendly configuration dictionary."""

    data = asdict(config)
    data["sources"] = [asdict(source) for source in config.sources]
    data["dx"] = config.dx
    data["dy"] = config.dy
    data["r_floor"] = config.r_floor
    return data


def make_grid(config: BenchmarkConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return cell-centred Cartesian coordinates on [0, 1] x [0, 1]."""

    x = (np.arange(config.nx, dtype=float) + 0.5) * config.dx
    y = (np.arange(config.ny, dtype=float) + 0.5) * config.dy
    return np.meshgrid(x, y, indexing="xy")


def opacity_field(
    x: np.ndarray,
    y: np.ndarray,
    config: BenchmarkConfig,
) -> np.ndarray:
    """Grey opacity field with a uniform background plus Gaussian clump."""

    radius2 = (x - config.xc) ** 2 + (y - config.yc) ** 2
    return config.kappa_bg + config.kappa_g * np.exp(
        -radius2 / (2.0 * config.sigma**2)
    )


def _as_source_xy(source: Source | Iterable[float]) -> tuple[float, float]:
    if isinstance(source, Source):
        return source.x, source.y
    source_tuple = tuple(source)
    return float(source_tuple[0]), float(source_tuple[1])


def analytic_gaussian_tau_between_points(
    source: Source | Iterable[float],
    target: Iterable[float],
    *,
    kappa_g: float,
    center: Iterable[float],
    sigma: float,
) -> float:
    """Analytic Gaussian optical depth between two points."""

    xs, ys = _as_source_xy(source)
    xt, yt = tuple(target)
    xc, yc = tuple(center)

    delta_x = xt - xs
    delta_y = yt - ys
    ray_length = float(np.hypot(delta_x, delta_y))
    if ray_length <= TINY:
        return 0.0

    nx = delta_x / ray_length
    ny = delta_y / ray_length
    dx0 = xs - xc
    dy0 = ys - yc
    d_dot_n = dx0 * nx + dy0 * ny
    s0 = -d_dot_n
    b_perp2 = max(dx0 * dx0 + dy0 * dy0 - d_dot_n * d_dot_n, 0.0)

    arg1 = (ray_length - s0) / (np.sqrt(2.0) * sigma)
    arg0 = (-s0) / (np.sqrt(2.0) * sigma)
    prefactor = kappa_g * np.exp(-b_perp2 / (2.0 * sigma**2))
    return float(prefactor * np.sqrt(pi / 2.0) * sigma * (erf(arg1) - erf(arg0)))


def analytic_optical_depth_between_points(
    source: Source | Iterable[float],
    target: Iterable[float],
    config: BenchmarkConfig,
) -> float:
    """Total analytic optical depth between one source and one target."""

    xs, ys = _as_source_xy(source)
    xt, yt = tuple(target)
    ray_length = float(np.hypot(xt - xs, yt - ys))
    return config.kappa_bg * ray_length + analytic_gaussian_tau_between_points(
        source,
        target,
        kappa_g=config.kappa_g,
        center=config.clump_center,
        sigma=config.sigma,
    )


def analytic_optical_depth_grid(
    x: np.ndarray,
    y: np.ndarray,
    source: Source,
    config: BenchmarkConfig,
) -> np.ndarray:
    """Vectorized total optical depth from one source to every grid cell."""

    delta_x = x - source.x
    delta_y = y - source.y
    ray_length = np.hypot(delta_x, delta_y)

    safe_length = np.where(ray_length > TINY, ray_length, 1.0)
    nx = np.where(ray_length > TINY, delta_x / safe_length, 0.0)
    ny = np.where(ray_length > TINY, delta_y / safe_length, 0.0)

    dx0 = source.x - config.xc
    dy0 = source.y - config.yc
    d_dot_n = dx0 * nx + dy0 * ny
    s0 = -d_dot_n
    b_perp2 = np.maximum(dx0 * dx0 + dy0 * dy0 - d_dot_n * d_dot_n, 0.0)

    arg1 = (ray_length - s0) / (np.sqrt(2.0) * config.sigma)
    arg0 = (-s0) / (np.sqrt(2.0) * config.sigma)
    tau_g = (
        config.kappa_g
        * np.exp(-b_perp2 / (2.0 * config.sigma**2))
        * np.sqrt(pi / 2.0)
        * config.sigma
        * (erf(arg1) - erf(arg0))
    )
    tau_bg = config.kappa_bg * ray_length
    tau = tau_bg + tau_g
    return np.where(ray_length > TINY, tau, 0.0)


def source_exclusion_mask(
    x: np.ndarray,
    y: np.ndarray,
    config: BenchmarkConfig,
    radius_in_dx: float = 2.0,
) -> np.ndarray:
    """Mask cells near point sources where singular-source errors are ignored."""

    radius = radius_in_dx * min(config.dx, config.dy)
    mask = np.zeros_like(x, dtype=bool)
    for source in config.sources:
        mask |= np.hypot(x - source.x, y - source.y) <= radius
    return mask


def compute_exact_moments(config: BenchmarkConfig) -> dict[str, np.ndarray | float]:
    """Compute exact E, F, and pressure tensor fields by ray integration."""

    x, y = make_grid(config)
    kappa = opacity_field(x, y, config)

    e_exact = np.zeros_like(x)
    fx_exact = np.zeros_like(x)
    fy_exact = np.zeros_like(x)
    pxx_exact = np.zeros_like(x)
    pxy_exact = np.zeros_like(x)
    pyy_exact = np.zeros_like(x)
    tau_by_source = []
    phi_by_source = []

    for source in config.sources:
        delta_x = x - source.x
        delta_y = y - source.y
        ray_length = np.hypot(delta_x, delta_y)
        r_eff = np.maximum(ray_length, config.r_floor)
        nx = delta_x / r_eff
        ny = delta_y / r_eff

        tau = analytic_optical_depth_grid(x, y, source, config)
        phi = source.luminosity / (4.0 * pi * r_eff**2) * np.exp(-tau)

        e_contribution = phi / config.c
        e_exact += e_contribution
        fx_exact += phi * nx
        fy_exact += phi * ny
        pxx_exact += e_contribution * nx * nx
        pxy_exact += e_contribution * nx * ny
        pyy_exact += e_contribution * ny * ny
        tau_by_source.append(tau)
        phi_by_source.append(phi)

    fmag_exact = np.hypot(fx_exact, fy_exact)
    f_exact = np.divide(
        fmag_exact,
        config.c * e_exact,
        out=np.zeros_like(e_exact),
        where=e_exact > TINY,
    )
    f_exact = np.clip(f_exact, 0.0, 1.0)
    near_source_mask = source_exclusion_mask(x, y, config)

    return {
        "x": x,
        "y": y,
        "kappa": kappa,
        "E": e_exact,
        "Fx": fx_exact,
        "Fy": fy_exact,
        "Pxx": pxx_exact,
        "Pxy": pxy_exact,
        "Pyy": pyy_exact,
        "Fmag": fmag_exact,
        "f": f_exact,
        "tau_by_source": np.asarray(tau_by_source),
        "phi_by_source": np.asarray(phi_by_source),
        "near_source_mask": near_source_mask,
        "valid_metric_mask": (~near_source_mask) & np.isfinite(e_exact) & (e_exact > TINY),
    }
