# m1_exact_benchmark

This repository contains a small standalone benchmark for grey radiative
transfer in 2D. The main experiment compares an exact formal solution from a
few internal sources against the pressure tensor predicted by the M1 closure
when M1 is given the exact radiation energy density and flux. This isolates
the intrinsic closure error from numerical PDE error, especially in regions
where beams overlap or cross.

The default run performs this closure-only diagnostic. An experimental
time-dependent grey M1 solver is also available behind an explicit command-line
flag; it uses simple Gaussian internal energy sources and is intended only as a
prototype comparison, not as a production radiation-transport code.

## Physical Setup

The domain is the unit square with a uniform Cartesian grid. The opacity is

```text
kappa(x, y) = kappa_bg
              + kappa_g exp(-((x - xc)^2 + (y - yc)^2) / (2 sigma^2)).
```

The default benchmark uses three internal point sources at `(0.20, 0.25)`,
`(0.80, 0.30)`, and `(0.45, 0.82)` with luminosities `1.0`, `0.8`, and `1.5`.
A small radius floor, `r_floor = 0.5 dx`, avoids evaluating the point-source
singularity directly.

## Exact Formal Solution

For a source at `x_s` and target point `x`, the ray is

```text
x(s) = x_s + s n,  0 <= s <= r,
r = |x - x_s|,
n = (x - x_s) / r.
```

With Gaussian clump centre `c0`, define `d = x_s - c0`,
`s0 = -d dot n`, and `b_perp^2 = |d|^2 - (d dot n)^2`. The analytic Gaussian
optical-depth contribution is

```text
tau_g = kappa_g exp(-b_perp^2 / (2 sigma^2)) sqrt(pi/2) sigma
        [erf((r - s0) / (sqrt(2) sigma))
         - erf((-s0) / (sqrt(2) sigma))].
```

The background contribution is `tau_bg = kappa_bg r`, so
`tau = tau_bg + tau_g`. Each source contributes

```text
Phi_i = L_i / (4 pi r_eff^2) exp(-tau_i),
```

and the exact moments are

```text
E   = sum_i Phi_i / c
F   = sum_i Phi_i n_i
P   = sum_i Phi_i n_i n_i / c.
```

## M1 Closure Diagnostic

The closure-only diagnostic uses the exact `E` and `F` to compute the M1
pressure tensor. The reduced flux is `f = |F| / (c E)`, clipped safely below
unity, and the Levermore Eddington factor is

```text
chi = (3 + 4 f^2) / (5 + 2 sqrt(4 - 3 f^2)).
```

For nonzero flux in 2D,

```text
D = ((1 - chi) / 2) I + ((3 chi - 1) / 2) n_hat n_hat,
P_M1 = E D.
```

For nearly zero reduced flux the code uses the isotropic 2D tensor `D = I/2`.
The benchmark reports Frobenius-norm pressure errors, reduced-flux statistics,
principal-axis angle errors, and eigenvalue-based anisotropy maps for both the
exact and M1 pressure tensors.

## Python Environment

Create and activate the project-local virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project requirements:

```bash
pip install -r requirements.txt
```

Run the environment smoke test:

```bash
python scripts/check_env.py
```

Run the test suite:

```bash
pytest
```

## Running the Benchmark

From the project root:

```bash
source .venv/bin/activate
python -m pytest
python run_benchmark.py
```

The default run writes Stage 1 plots and `outputs/metrics.json` under
`outputs/`. Useful options are:

```bash
python run_benchmark.py --nx 128 --ny 128 --output-dir outputs
python run_benchmark.py --run-m1-solver --max-steps 3000
```

The required Stage 1 plots include the opacity, exact energy density, exact
flux vectors, exact reduced flux, M1 pressure-closure relative error,
principal-axis angle error, and exact-versus-M1 Eddington anisotropy. When the
prototype PDE solver is enabled, additional M1 energy, flux, reduced-flux, and
comparison plots are written.

The PDE solver evolves a simple explicit Rusanov finite-volume discretization
of grey M1 moments with outflow boundaries, Gaussian source kernels normalized
on the grid, and `S_F = 0`. This source model is convenient for a first
experiment but does not exactly match isotropic point-source injection.
