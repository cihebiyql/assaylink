"""Shared scale-invariant covariance validation and safe lmfit execution helpers."""

from __future__ import annotations

import warnings
from typing import Any

import lmfit
import numpy as np

DEFAULT_MIN_CORR_EIG: float = 1e-9


def is_covariance_positive_definite(
    cov: Any,
    *,
    min_corr_eig: float = DEFAULT_MIN_CORR_EIG,
) -> bool:
    """Validate covariance positive-definiteness via its scale-invariant correlation matrix.

    Operating on the correlation matrix avoids false rejections when parameters legitimately span
    many orders of magnitude (e.g., SPR k_on ~ 1e5 vs k_off ~ 1e-4) while catching indefinite,
    zero-diagonal, Cauchy-Schwarz-violating, and collinear rank-deficient covariance matrices
    even when BLAS inversion produces large positive garbage diagonals.
    """
    if cov is None:
        return False
    cov_arr = np.asarray(cov, dtype=float)
    if (
        cov_arr.ndim != 2
        or cov_arr.shape[0] != cov_arr.shape[1]
        or cov_arr.shape[0] == 0
        or (not bool(np.all(np.isfinite(cov_arr))))
    ):
        return False
    diag = np.diag(cov_arr)
    if bool(np.any(diag <= 0.0)):
        return False
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        inv_sd = 1.0 / np.sqrt(diag)
        corr_raw = (cov_arr * inv_sd[:, None]) * inv_sd[None, :]
    if not bool(np.all(np.isfinite(corr_raw))):
        return False
    if float(np.max(np.abs(corr_raw - corr_raw.T))) > 1e-6:
        return False
    corr = 0.5 * (corr_raw + corr_raw.T)
    if float(np.max(np.abs(corr))) > 1.0 + 1e-6:
        return False
    try:
        min_eig = float(np.min(np.linalg.eigvalsh(corr)))
    except np.linalg.LinAlgError:
        return False
    return bool(np.isfinite(min_eig) and min_eig > min_corr_eig)


def sanitize_lmfit_covariance(
    res: lmfit.minimizer.MinimizerResult,
    *,
    min_corr_eig: float = DEFAULT_MIN_CORR_EIG,
) -> bool:
    """Reject indefinite, collinear, or singular lmfit covariance matrices and suppress stderr/CI.

    Returns True when a degenerate covariance matrix was detected and invalidated.
    """
    cov = getattr(res, "covar", None)
    if cov is None:
        return False
    valid = bool(getattr(res, "errorbars", False)) and is_covariance_positive_definite(
        cov, min_corr_eig=min_corr_eig
    )
    if not valid:
        res.covar = None
        res.errorbars = False
        for par in res.params.values():
            par.stderr = None
            par.correl = None
        return True
    return False


def lmfit_minimize_safe(
    residuals_fn: Any,
    params: lmfit.Parameters,
    *,
    method: str,
    max_nfev: int | None = None,
    min_corr_eig: float = DEFAULT_MIN_CORR_EIG,
) -> tuple[lmfit.minimizer.MinimizerResult, bool]:
    """Run lmfit.minimize with targeted lmfit warning filtering and correlation-PD sanitization."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"invalid value encountered in sqrt",
            category=RuntimeWarning,
            module=r"lmfit\.minimizer",
        )
        warnings.filterwarnings(
            "ignore",
            message=r"invalid value encountered in (?:scalar )?divide",
            category=RuntimeWarning,
            module=r"lmfit\.minimizer",
        )
        res = lmfit.minimize(residuals_fn, params, method=method, max_nfev=max_nfev)
    cov_degenerate = sanitize_lmfit_covariance(res, min_corr_eig=min_corr_eig)
    return res, cov_degenerate
