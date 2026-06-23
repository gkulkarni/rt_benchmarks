"""M1 closure and closure-only diagnostics."""

from __future__ import annotations

import numpy as np


TINY = 1.0e-14


def levermore_chi(f: np.ndarray) -> np.ndarray:
    """Levermore Eddington factor for reduced flux magnitude f."""

    f_safe = np.clip(f, 0.0, 1.0 - 1.0e-12)
    return (3.0 + 4.0 * f_safe**2) / (
        5.0 + 2.0 * np.sqrt(np.maximum(4.0 - 3.0 * f_safe**2, 0.0))
    )


def m1_pressure_from_ef(
    e: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    *,
    c: float = 1.0,
    tiny: float = TINY,
) -> dict[str, np.ndarray]:
    """Return the 2D M1 pressure tensor implied by E and F."""

    fvec_x = np.divide(fx, c * e, out=np.zeros_like(e), where=e > tiny)
    fvec_y = np.divide(fy, c * e, out=np.zeros_like(e), where=e > tiny)
    f = np.hypot(fvec_x, fvec_y)
    f = np.clip(f, 0.0, 1.0 - 1.0e-12)
    chi = levermore_chi(f)

    fmag = np.hypot(fx, fy)
    nhat_x = np.divide(fx, fmag, out=np.ones_like(fx), where=fmag > tiny)
    nhat_y = np.divide(fy, fmag, out=np.zeros_like(fy), where=fmag > tiny)

    isotropic_weight = (1.0 - chi) / 2.0
    beamed_weight = (3.0 * chi - 1.0) / 2.0
    dxx = isotropic_weight + beamed_weight * nhat_x * nhat_x
    dxy = beamed_weight * nhat_x * nhat_y
    dyy = isotropic_weight + beamed_weight * nhat_y * nhat_y

    isotropic = f <= 1.0e-10
    dxx = np.where(isotropic, 0.5, dxx)
    dxy = np.where(isotropic, 0.0, dxy)
    dyy = np.where(isotropic, 0.5, dyy)

    return {
        "Pxx": e * dxx,
        "Pxy": e * dxy,
        "Pyy": e * dyy,
        "Dxx": dxx,
        "Dxy": dxy,
        "Dyy": dyy,
        "chi": chi,
        "f": f,
    }


def frobenius_norm_2d(
    pxx: np.ndarray,
    pxy: np.ndarray,
    pyy: np.ndarray,
) -> np.ndarray:
    """Frobenius norm of a symmetric 2x2 tensor field."""

    return np.sqrt(pxx * pxx + 2.0 * pxy * pxy + pyy * pyy)


def tensor_anisotropy_and_axis(
    pxx: np.ndarray,
    pxy: np.ndarray,
    pyy: np.ndarray,
    e: np.ndarray,
    *,
    tiny: float = TINY,
) -> tuple[np.ndarray, np.ndarray]:
    """Return eigenvalue anisotropy and principal-axis angle for P / E."""

    axx = np.divide(pxx, e, out=np.zeros_like(e), where=e > tiny)
    axy = np.divide(pxy, e, out=np.zeros_like(e), where=e > tiny)
    ayy = np.divide(pyy, e, out=np.zeros_like(e), where=e > tiny)

    trace = axx + ayy
    delta = np.sqrt((axx - ayy) ** 2 + 4.0 * axy**2)
    anisotropy = np.divide(
        delta,
        np.maximum(np.abs(trace), tiny),
        out=np.zeros_like(e),
        where=np.abs(trace) > tiny,
    )
    angle = 0.5 * np.arctan2(2.0 * axy, axx - ayy)
    return anisotropy, angle


def principal_axis_angle_difference(
    angle_a: np.ndarray,
    angle_b: np.ndarray,
    *,
    anisotropy_a: np.ndarray | None = None,
    anisotropy_b: np.ndarray | None = None,
    tiny: float = 1.0e-10,
) -> np.ndarray:
    """Smallest principal-axis angle difference in radians."""

    diff = np.abs(0.5 * np.angle(np.exp(2.0j * (angle_a - angle_b))))
    if anisotropy_a is not None:
        diff = np.where(anisotropy_a > tiny, diff, 0.0)
    if anisotropy_b is not None:
        diff = np.where(anisotropy_b > tiny, diff, 0.0)
    return diff


def closure_diagnostics(exact: dict[str, np.ndarray], *, c: float = 1.0) -> dict:
    """Compare the exact pressure tensor to the M1 tensor implied by exact E,F."""

    m1 = m1_pressure_from_ef(exact["E"], exact["Fx"], exact["Fy"], c=c)

    dp_xx = m1["Pxx"] - exact["Pxx"]
    dp_xy = m1["Pxy"] - exact["Pxy"]
    dp_yy = m1["Pyy"] - exact["Pyy"]
    p_error_abs = frobenius_norm_2d(dp_xx, dp_xy, dp_yy)
    p_norm = frobenius_norm_2d(exact["Pxx"], exact["Pxy"], exact["Pyy"])
    p_error_rel = p_error_abs / np.maximum(p_norm, TINY)

    anis_exact, angle_exact = tensor_anisotropy_and_axis(
        exact["Pxx"], exact["Pxy"], exact["Pyy"], exact["E"]
    )
    anis_m1, angle_m1 = tensor_anisotropy_and_axis(
        m1["Pxx"], m1["Pxy"], m1["Pyy"], exact["E"]
    )
    axis_angle_error = principal_axis_angle_difference(
        angle_exact,
        angle_m1,
        anisotropy_a=anis_exact,
        anisotropy_b=anis_m1,
    )

    return {
        "m1": m1,
        "P_error_abs": p_error_abs,
        "P_error_rel": p_error_rel,
        "anisotropy_exact": anis_exact,
        "anisotropy_m1": anis_m1,
        "axis_angle_exact": angle_exact,
        "axis_angle_m1": angle_m1,
        "axis_angle_error": axis_angle_error,
    }
