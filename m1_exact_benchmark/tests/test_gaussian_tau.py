from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from exact_solution import (
    BenchmarkConfig,
    analytic_gaussian_tau_between_points,
    compute_exact_moments,
)


def _numerical_gaussian_tau(source, target, config: BenchmarkConfig) -> float:
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    delta = target - source
    ray_length = float(np.linalg.norm(delta))
    n_hat = delta / ray_length
    center = np.array([config.xc, config.yc])

    def integrand(s: float) -> float:
        point = source + s * n_hat
        radius2 = float(np.sum((point - center) ** 2))
        return config.kappa_g * np.exp(-radius2 / (2.0 * config.sigma**2))

    result, _ = quad(integrand, 0.0, ray_length, epsabs=1.0e-12, epsrel=1.0e-12)
    return float(result)


def test_analytic_gaussian_tau_matches_quadrature() -> None:
    config = BenchmarkConfig()
    rng = np.random.default_rng(20260501)

    for _ in range(12):
        source = rng.uniform(0.05, 0.95, size=2)
        target = rng.uniform(0.05, 0.95, size=2)
        if np.linalg.norm(target - source) < 0.15:
            target = np.array([0.95, 0.08])

        analytic = analytic_gaussian_tau_between_points(
            source,
            target,
            kappa_g=config.kappa_g,
            center=config.clump_center,
            sigma=config.sigma,
        )
        numerical = _numerical_gaussian_tau(source, target, config)
        scale = max(abs(numerical), 1.0e-10)
        assert abs(analytic - numerical) / scale < 1.0e-5


def test_exact_moments_are_physical_and_finite() -> None:
    config = BenchmarkConfig(nx=32, ny=32)
    exact = compute_exact_moments(config)

    assert np.all(exact["E"] > 0.0)
    assert np.all(exact["f"] >= 0.0)
    assert np.all(exact["f"] <= 1.0)
    for key in ("Pxx", "Pxy", "Pyy"):
        assert np.all(np.isfinite(exact[key]))
