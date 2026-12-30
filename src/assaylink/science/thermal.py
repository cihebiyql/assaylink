"""Clean-room SciPy / lmfit nanoDSF & DSF thermal unfolding engine (Single & Dual-Domain Fab/Fc + T_agg).

Hardened guarantees:
  - Handles narrow temperature scans cleanly without optimizer min==max crashes.
  - Constrained dual-domain parameterization guarantees `t_min + 1.5 < T_m1 < T_m2 < t_max - 1.5` and detects
    active bounds on all dual-domain parameters, suppressing symmetric CIs when pinned.
  - Robust Theil-Sen median-slope baseline in `extract_tagg_onset` with negative slope clamped at `0.0` (preventing
    cooling/equilibration drift false positives) and scale-invariant floor supporting both mAU and AU/OD turbidity.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal

import lmfit
import numpy as np
from scipy import signal, special, stats


def _lmfit_minimize_safe(
    residuals_fn: Any,
    params: lmfit.Parameters,
    *,
    method: str,
    max_nfev: int | None = None,
) -> lmfit.minimizer.MinimizerResult:
    """Run lmfit.minimize and invalidate indefinite/singular covariance matrices cleanly."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"invalid value encountered in sqrt",
            category=RuntimeWarning,
            module=r"lmfit\.minimizer",
        )
        res = lmfit.minimize(residuals_fn, params, method=method, max_nfev=max_nfev)
    cov = getattr(res, "covar", None)
    if cov is not None:
        cov_arr = np.asarray(cov, dtype=float)
        if (
            (not bool(getattr(res, "errorbars", False)))
            or cov_arr.ndim != 2
            or cov_arr.shape[0] != cov_arr.shape[1]
            or (not np.all(np.isfinite(cov_arr)))
            or bool(np.any(np.diag(cov_arr) < 0.0))
        ):
            res.covar = None
            res.errorbars = False
            for par in res.params.values():
                par.stderr = None
                par.correl = None
    return res


def _compute_info_criteria_raw(ss_res: float, n_points: int, n_fit_params: int) -> tuple[float, float]:
    n = max(1, int(n_points))
    k = int(n_fit_params) + 1
    rss = max(float(ss_res), 1e-18)
    aic = n * math.log(rss / n) + 2.0 * k
    denom = n - k - 1
    aicc = (aic + (2.0 * k * (k + 1.0)) / denom) if denom > 0 else (aic + 1e6)
    bic = n * math.log(rss / n) + k * math.log(n)
    return aicc, bic


def evaluate_boltzmann_two_state(
    temp_c: np.ndarray,
    tm: float,
    k_slope: float,
    y_n: float,
    m_n: float,
    y_u: float,
    m_u: float,
) -> np.ndarray:
    t = np.asarray(temp_c, dtype=float)
    dt = t - tm
    f_u = special.expit(dt / max(k_slope, 1e-4))
    return (y_n + m_n * dt) * (1.0 - f_u) + (y_u + m_u * dt) * f_u


def evaluate_boltzmann_dual_domain(
    temp_c: np.ndarray,
    tm1: float,
    delta_tm12: float,
    k1: float,
    k2: float,
    y_n: float,
    m_n: float,
    a1: float,
    a2: float,
    m_u: float,
) -> np.ndarray:
    """Evaluate additive dual-domain (Fab + Fc) two-state unfolding model with strict T_m1 < T_m2."""
    if delta_tm12 <= 0.0:
        raise ValueError(f"Dual-domain delta_tm12 must be strictly positive (got {delta_tm12}).")
    t = np.asarray(temp_c, dtype=float)
    tm2 = tm1 + delta_tm12
    f1 = special.expit((t - tm1) / max(k1, 1e-4))
    f2 = special.expit((t - tm2) / max(k2, 1e-4))
    return (y_n + m_n * (t - tm1)) + a1 * f1 + a2 * f2 + m_u * (t - tm2) * f2


def _savgol_smooth_and_deriv(temp_c: np.ndarray, ratio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(temp_c)
    if n < 7:
        grad = np.gradient(ratio, temp_c)
        return ratio.copy(), grad

    dt_med = float(np.median(np.diff(temp_c)))
    if dt_med <= 0:
        dt_med = 0.5
    win = int(round(4.5 / dt_med))
    win = max(5, min(win, n if n % 2 == 1 else n - 1))
    if win % 2 == 0:
        win = max(5, win - 1)
    poly = min(3, win - 2)

    smooth = signal.savgol_filter(ratio, window_length=win, polyorder=poly, deriv=0)
    diffs = np.diff(temp_c)
    if np.max(np.abs(diffs - dt_med)) <= 0.15 * dt_med:
        deriv = signal.savgol_filter(ratio, window_length=win, polyorder=poly, deriv=1, delta=dt_med)
    else:
        deriv = np.gradient(smooth, temp_c)
    return np.asarray(smooth, dtype=float), np.asarray(deriv, dtype=float)


def extract_tagg_onset(
    temp_c: np.ndarray,
    scattering: np.ndarray,
) -> dict[str, Any]:
    """Extract colloidal aggregation onset temperature (T_agg) via robust clamped baseline & scale-invariant floor."""
    t = np.asarray(temp_c, dtype=float)
    s = np.asarray(scattering, dtype=float)
    if t.ndim != 1 or s.ndim != 1 or len(t) != len(s):
        raise ValueError("temp_c and scattering must be 1D arrays of equal length.")
    if len(t) < 10:
        raise ValueError(f"T_agg extraction requires at least 10 temperature points (got {len(t)}).")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(s))):
        raise ValueError("temp_c and scattering traces must contain finite values only.")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("temp_c must be strictly increasing for T_agg extraction.")

    n = len(t)
    smooth_s, _ = _savgol_smooth_and_deriv(t, s)

    # Adaptive leading flat baseline window (starts at 25%, shrinks down to 8% if early-onset aggregation occurs!)
    n_min_base = max(5, int(0.08 * n))
    n_base = max(n_min_base, int(0.25 * n))

    init_s = s[:n_base]
    if len(init_s) >= 5:
        d2_init = np.diff(init_s, n=2)
        sigma_hf = max(float(np.median(np.abs(d2_init))) * 1.4826 / math.sqrt(6.0), 1e-5)
    else:
        sigma_hf = 1e-4

    while n_base > n_min_base:
        t_b = t[:n_base]
        s_b = s[:n_base]
        mid_i = n_base // 2
        rise_in_win = float(np.median(s_b[mid_i:]) - np.median(s_b[:mid_i]))
        dt_b = max(float(t_b[-1] - t_b[0]), 1.0)
        ts_tmp = stats.theilslopes(s_b, t_b)
        sl_tmp = float(ts_tmp.slope) if math.isfinite(float(ts_tmp.slope)) else 0.0
        if rise_in_win > max(4.0 * sigma_hf, 1e-3) or sl_tmp * dt_b > max(5.0 * sigma_hf, 1e-3):
            n_base = max(n_min_base, int(round(n_base * 0.72)))
        else:
            break

    t_base = t[:n_base]
    s_base = s[:n_base]
    ts_res = stats.theilslopes(s_base, t_base)
    raw_slope = float(ts_res.slope) if math.isfinite(float(ts_res.slope)) else 0.0
    t_span = max(float(t[-1] - t[0]), 1.0)
    dt_base = max(float(t_base[-1] - t_base[0]), 1.0)
    # Clamp slope >= 0 (cooling drift never fabricates positive rise) AND cap positive slope by noise-scaled bound
    s_med_abs = max(abs(float(np.median(s_base))), 1.0)
    pos_slope_cap = max(3.5 * sigma_hf / dt_base, 0.004 * s_med_abs)
    clamped_slope = float(np.clip(raw_slope, 0.0, pos_slope_cap))
    intercept_b = float(np.median(s_base - clamped_slope * t_base))
    baseline = intercept_b + clamped_slope * t
    delta_raw = s - baseline
    delta_smooth = smooth_s - baseline

    base_resid = delta_raw[:n_base]
    mad = float(np.median(np.abs(base_resid - np.median(base_resid)))) * 1.4826
    sigma_base = max(mad, float(np.std(base_resid)) * 0.5, sigma_hf, 1e-5)

    search_start = max(3, n_base // 2)
    post_delta = delta_smooth[search_start:]
    max_rise = float(np.max(post_delta)) if len(post_delta) else float(np.max(delta_smooth))
    min_rise = float(np.min(post_delta)) if len(post_delta) else float(np.min(delta_smooth))
    # Scale-invariant floor supporting both mAU (50-200) and AU/OD350 (0.05-2.0) turbidity!
    min_abs_rise = max(8.0 * sigma_base, 1e-3, 0.02 * max(abs(float(np.median(s_base))), 0.0))
    agg_detected = max_rise > min_abs_rise
    t_agg_c: float | None = None

    if agg_detected:
        thresh = max(5.0 * sigma_base, 0.05 * max_rise)
        for i in range(search_start, n - 1):
            is_sustained = (
                delta_smooth[i] >= thresh
                and delta_smooth[i + 1] >= thresh
                and (
                    (i + 2 < n and delta_smooth[i + 2] >= delta_smooth[i] * 0.98)
                    or (i + 2 >= n and delta_smooth[i + 1] >= delta_smooth[i] * 0.98)
                )
            )
            if is_sustained:
                if i > 0 and delta_smooth[i - 1] < thresh < delta_smooth[i]:
                    frac = (thresh - delta_smooth[i - 1]) / max(delta_smooth[i] - delta_smooth[i - 1], 1e-12)
                    t_agg_c = float(t[i - 1] + frac * (t[i] - t[i - 1]))
                else:
                    t_agg_c = float(t[i])
                break

    onset_in_baseline = bool(t_agg_c is not None and t_agg_c < float(t[n_base]))
    return {
        "detected": bool(agg_detected and t_agg_c is not None),
        "t_agg_c": round(t_agg_c, 3) if t_agg_c is not None else None,
        "onset_in_baseline_window": onset_in_baseline,
        "max_scattering_rise": round(max_rise, 4),
        "min_scattering_delta": round(min_rise, 4),
        "baseline_slope_clamped": round(clamped_slope, 6),
        "baseline_noise_sigma": round(sigma_base, 5),
        "t_span_c": round(t_span, 2),
        "scattering_raw": [round(float(v), 4) for v in s],
        "scattering_delta": [round(float(v), 4) for v in delta_smooth],
    }


def _fit_dual_domain_candidate(
    t: np.ndarray,
    y: np.ndarray,
    tm_deriv_peaks: list[float],
    y_span: float,
    max_slope: float,
) -> dict[str, Any] | None:
    """Fit constrained dual-domain (Fab + Fc) Boltzmann model guaranteeing t_min+1.5 < Tm1 < Tm2 < t_max-1.5."""
    n_pts = len(t)
    t_min, t_max = float(t[0]), float(t[-1])
    # Physically impossible to fit 2 transitions separated by >=4.5°C + baselines in <12°C span
    if n_pts < 18 or (t_max - t_min) < 12.0:
        return None

    tm1_lo = t_min + 1.5
    tm1_hi = t_max - 6.0  # guarantees at least 4.5°C room for tm2 <= t_max - 1.5
    tm2_max = t_max - 1.5

    def _compute_tm2(tm1_v: float, frac_v: float) -> tuple[float, float]:
        room = max(0.0, (tm2_max - (tm1_v + 4.0)))
        d12 = 4.0 + frac_v * room
        return tm1_v + d12, d12

    def _res(params: lmfit.Parameters) -> np.ndarray:
        tm1_v = float(params["tm1"].value)
        frac_v = float(params["tm2_frac"].value)
        _, d12_v = _compute_tm2(tm1_v, frac_v)
        pred = evaluate_boltzmann_dual_domain(
            t,
            tm1_v,
            d12_v,
            float(params["k1"].value),
            float(params["k2"].value),
            float(params["y_n"].value),
            float(params["m_n"].value),
            float(params["a1"].value),
            float(params["a2"].value),
            float(params["m_u"].value),
        )
        return y - pred

    sorted_peaks = sorted(tm_deriv_peaks)
    seed_pairs: list[tuple[float, float]] = []
    if len(sorted_peaks) >= 2:
        seed_pairs.append((sorted_peaks[0], sorted_peaks[-1]))
    center = sorted_peaks[0] if sorted_peaks else 0.5 * (t_min + t_max)
    seed_pairs.append((max(tm1_lo + 1.0, center - 7.0), min(tm2_max - 1.0, center + 7.0)))
    seed_pairs.append((max(tm1_lo + 1.0, center), min(tm2_max - 1.0, center + 12.0)))

    y0 = float(np.median(y[: max(3, n_pts // 6)]))
    y_end = float(np.median(y[-max(3, n_pts // 6) :]))
    half_amp = 0.5 * (y_end - y0)

    best_converged: lmfit.minimizer.MinimizerResult | None = None
    best_any: lmfit.minimizer.MinimizerResult | None = None
    for tm1_0, tm2_0 in seed_pairs:
        tm1_c = float(np.clip(tm1_0, tm1_lo + 0.5, tm1_hi - 0.5))
        room = max(0.5, tm2_max - (tm1_c + 4.0))
        f0 = float(np.clip((tm2_0 - (tm1_c + 4.0)) / room, 0.05, 0.95))
        params = lmfit.Parameters()
        params.add("tm1", value=tm1_c, min=tm1_lo, max=tm1_hi)
        params.add("tm2_frac", value=f0, min=0.0, max=1.0)
        params.add("k1", value=1.8, min=0.25, max=10.0)
        params.add("k2", value=1.8, min=0.25, max=10.0)
        params.add("y_n", value=y0)
        params.add("m_n", value=0.0, min=-max_slope, max=max_slope)
        params.add("a1", value=half_amp, min=-y_span * 2.0, max=y_span * 2.0)
        params.add("a2", value=half_amp, min=-y_span * 2.0, max=y_span * 2.0)
        params.add("m_u", value=0.0, min=-max_slope, max=max_slope)
        res = _lmfit_minimize_safe(_res, params, method="least_squares", max_nfev=500)
        if not math.isfinite(float(res.chisqr)):
            continue
        if best_any is None or res.chisqr < best_any.chisqr:
            best_any = res
        if res.success and (best_converged is None or res.chisqr < best_converged.chisqr):
            best_converged = res

    best_res = best_converged if best_converged is not None else best_any
    if best_res is None:
        return None
    converged = bool(best_res.success)

    p = best_res.params
    if (
        (tm1_lo + 0.3 < p["tm1"].value < tm1_hi - 0.3)
        and (0.02 < p["tm2_frac"].value < 0.98)
        and (0.3 < p["k1"].value < 9.5)
        and (0.3 < p["k2"].value < 9.5)
    ):
        try:
            pol = _lmfit_minimize_safe(_res, p.copy(), method="leastsq", max_nfev=250)
            if pol.success and math.isfinite(float(pol.chisqr)) and pol.chisqr <= best_res.chisqr * 1.0001:
                best_res = pol
                p = best_res.params
        except Exception:
            pass

    tm1 = float(p["tm1"].value)
    tm2_frac = float(p["tm2_frac"].value)
    tm2, d12 = _compute_tm2(tm1, tm2_frac)
    k1 = float(p["k1"].value)
    k2 = float(p["k2"].value)
    y_n = float(p["y_n"].value)
    m_n = float(p["m_n"].value)
    a1 = float(p["a1"].value)
    a2 = float(p["a2"].value)
    m_u = float(p["m_u"].value)

    if not all(math.isfinite(v) for v in (tm1, tm2, k1, k2, y_n, m_n, a1, a2, m_u)):
        return None

    fitted = evaluate_boltzmann_dual_domain(t, tm1, d12, k1, k2, y_n, m_n, a1, a2, m_u)
    residuals = y - fitted
    dof = max(1, n_pts - 9)
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_sq = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    rmsd = math.sqrt(ss_res / max(1, n_pts))
    aicc_raw, bic_raw = _compute_info_criteria_raw(ss_res, n_pts, 9)

    # Active bound detection on all dual-domain parameters
    tm1_bound = (tm1 <= tm1_lo + 0.05) or (tm1 >= tm1_hi - 0.05)
    tm2_bound = (tm2_frac <= 0.005) or (tm2_frac >= 0.995)
    k1_bound = (k1 <= 0.26) or (k1 >= 9.95)
    k2_bound = (k2 <= 0.26) or (k2 >= 9.95)
    bound_hits = [
        nm
        for nm, hit in (("tm1", tm1_bound), ("tm2_bound", tm2_bound), ("k1", k1_bound), ("k2", k2_bound))
        if hit
    ]

    t_crit = float(stats.t.ppf(0.975, dof))
    tm1_se = float(p["tm1"].stderr) if p["tm1"].stderr is not None and np.isfinite(p["tm1"].stderr) else None
    k1_se = float(p["k1"].stderr) if p["k1"].stderr is not None and np.isfinite(p["k1"].stderr) else None

    tm1_ci: list[float | None] = (
        [round(tm1 - t_crit * tm1_se, 3), round(tm1 + t_crit * tm1_se, 3)]
        if (not tm1_bound and tm1_se is not None)
        else [None, None]
    )

    # Exact delta-method CI for tm2 = tm1 * (1 - tm2_frac) + 4*(1 - tm2_frac) + tm2_frac * tm2_max
    # d(tm2)/d(tm1) = 1 - tm2_frac; d(tm2)/d(tm2_frac) = tm2_max - (tm1 + 4.0)
    tm2_ci: list[float | None] = [None, None]
    cov = best_res.covar
    vnames = list(getattr(best_res, "var_names", []) or [])
    if (not tm1_bound and not tm2_bound) and cov is not None and "tm1" in vnames and "tm2_frac" in vnames:
        i1, i2 = vnames.index("tm1"), vnames.index("tm2_frac")
        if np.all(np.isfinite([cov[i1, i1], cov[i2, i2], cov[i1, i2]])):
            g1 = 1.0 - tm2_frac
            g2 = tm2_max - (tm1 + 4.0)
            var_tm2 = float((g1**2) * cov[i1, i1] + (g2**2) * cov[i2, i2] + 2.0 * g1 * g2 * cov[i1, i2])
            se_tm2 = math.sqrt(max(0.0, var_tm2))
            tm2_ci = [round(tm2 - t_crit * se_tm2, 3), round(tm2 + t_crit * se_tm2, 3)]

    return {
        "tm1": tm1,
        "tm1_ci95": tm1_ci,
        "tm2": tm2,
        "tm2_ci95": tm2_ci,
        "delta_tm12": d12,
        "k1": k1,
        "k1_se": k1_se,
        "tm1_se": tm1_se,
        "k2": k2,
        "a1": a1,
        "a2": a2,
        "fitted": fitted,
        "residuals": residuals,
        "r_squared": r_sq,
        "reduced_chi_squared": ss_res / dof,
        "rmsd": rmsd,
        "dof": dof,
        "aicc_raw": aicc_raw,
        "bic_raw": bic_raw,
        "aicc": round(aicc_raw, 3),
        "bic": round(bic_raw, 3),
        "converged": converged,
        "boundary_hits": bound_hits,
        "tm1_bound": tm1_bound,
        "tm2_bound": tm2_bound,
        "k1_bound": k1_bound,
        "cov": cov,
        "var_names": vnames,
    }


def fit_single_thermal_curve(
    temperature_c: list[float] | np.ndarray,
    ratio: list[float] | np.ndarray,
    *,
    sample_id: str = "Sample_1",
    well: str | None = None,
    onset_fraction: float = 0.01,
    f350: list[float] | None = None,
    f330: list[float] | None = None,
    scattering: list[float] | None = None,
    model_selection: Literal["auto", "single", "dual"] = "auto",
    censored_observations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fit a single nanoDSF / DSF melt trace with Single vs Dual-Domain AICc selection and optional T_agg."""
    t = np.asarray(temperature_c, dtype=float)
    y = np.asarray(ratio, dtype=float)
    if t.ndim != 1 or y.ndim != 1 or len(t) != len(y):
        raise ValueError(f"Thermal sample `{sample_id}` has mismatched temperature_c and ratio array lengths.")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
        raise ValueError(f"Thermal sample `{sample_id}` contains NaN or Inf values.")
    order = np.argsort(t, kind="mergesort")
    t = t[order]
    y = y[order]
    if len(t) < 10:
        raise ValueError(f"Thermal sample `{sample_id}` requires at least 10 temperature points (got {len(t)}).")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError(f"Thermal sample `{sample_id}` contains duplicate or non-monotonic temperature coordinates.")
    if float(t[-1] - t[0]) <= 2.5:
        raise ValueError(
            f"Thermal sample `{sample_id}` temperature span ({float(t[-1] - t[0]):.2f} °C) is too narrow for Boltzmann fitting (> 2.5 °C required)."
        )

    # Validate scattering length loudly if supplied!
    if scattering is not None and len(scattering) != len(order):
        raise ValueError(
            f"Thermal sample `{sample_id}` scattering array length ({len(scattering)}) does not match temperature_c ({len(order)})."
        )

    smooth, deriv = _savgol_smooth_and_deriv(t, y)

    edge = max(2, int(0.06 * len(t)))
    inner_deriv = deriv[edge:-edge] if len(t) > 2 * edge + 3 else deriv
    inner_t = t[edge:-edge] if len(t) > 2 * edge + 3 else t
    abs_d = np.abs(inner_deriv)
    peak_idx = int(np.argmax(abs_d))
    tm_deriv = float(inner_t[peak_idx])
    transition_sign = 1.0 if float(inner_deriv[peak_idx]) >= 0.0 else -1.0

    prom_thresh = 0.28 * float(abs_d[peak_idx])
    dt_med = max(0.1, float(np.median(np.diff(t))))
    min_dist = max(2, int(round(5.0 / dt_med)))
    d_peaks, _ = signal.find_peaks(abs_d, prominence=prom_thresh, distance=min_dist)
    all_deriv_peaks = sorted(float(inner_t[i]) for i in d_peaks) if len(d_peaks) else [tm_deriv]
    secondary_tm_peaks = [round(p_t, 2) for p_t in all_deriv_peaks if abs(p_t - tm_deriv) >= 4.0]

    # --- 1. Single-Transition Two-State Boltzmann Fit (p=6) ---
    pre_mask = t < (tm_deriv - 6.0)
    post_mask = t > (tm_deriv + 6.0)
    if np.sum(pre_mask) >= 3:
        m_n0, b_n0 = np.polyfit(t[pre_mask] - tm_deriv, y[pre_mask], 1)
    else:
        m_n0, b_n0 = 0.0, float(np.median(y[: max(3, len(y) // 5)]))
    if np.sum(post_mask) >= 3:
        m_u0, b_u0 = np.polyfit(t[post_mask] - tm_deriv, y[post_mask], 1)
    else:
        m_u0, b_u0 = 0.0, float(np.median(y[-max(3, len(y) // 5) :]))

    t_min, t_max = float(t[0]), float(t[-1])
    y_span = max(float(np.ptp(y)), 1e-6)
    max_slope = y_span / max(t_max - t_min, 1.0) * 3.0

    def _residuals(params: lmfit.Parameters) -> np.ndarray:
        pred = evaluate_boltzmann_two_state(
            t,
            params["tm"].value,
            params["k_slope"].value,
            params["y_n"].value,
            params["m_n"].value,
            params["y_u"].value,
            params["m_u"].value,
        )
        return y - pred

    best_res: lmfit.minimizer.MinimizerResult | None = None
    for k_init in (1.5, 3.0, 0.8):
        params = lmfit.Parameters()
        params.add("tm", value=float(np.clip(tm_deriv, t_min + 1.2, t_max - 1.2)), min=t_min + 1.0, max=t_max - 1.0)
        params.add("k_slope", value=k_init, min=0.2, max=12.0)
        params.add("y_n", value=float(b_n0))
        params.add("m_n", value=float(np.clip(m_n0, -max_slope, max_slope)), min=-max_slope, max=max_slope)
        params.add("y_u", value=float(b_u0))
        params.add("m_u", value=float(np.clip(m_u0, -max_slope, max_slope)), min=-max_slope, max=max_slope)
        res = _lmfit_minimize_safe(_residuals, params, method="least_squares")
        if best_res is None or res.chisqr < best_res.chisqr:
            best_res = res

    if best_res is None:
        raise RuntimeError(f"Two-state Boltzmann thermal optimizer failed for `{sample_id}`.")
    p = best_res.params
    if (t_min + 1.2 < p["tm"].value < t_max - 1.2) and (0.25 < p["k_slope"].value < 11.5):
        try:
            pol = _lmfit_minimize_safe(_residuals, p.copy(), method="leastsq")
            if pol.chisqr <= best_res.chisqr * 1.0001:
                best_res = pol
                p = best_res.params
        except Exception:
            pass

    tm_s = float(p["tm"].value)
    k_s = float(p["k_slope"].value)
    y_n_s = float(p["y_n"].value)
    m_n_s = float(p["m_n"].value)
    y_u_s = float(p["y_u"].value)
    m_u_s = float(p["m_u"].value)

    fitted_s = evaluate_boltzmann_two_state(t, tm_s, k_s, y_n_s, m_n_s, y_u_s, m_u_s)
    residuals_s = y - fitted_s
    n_pts = len(t)
    dof_s = max(1, n_pts - 6)
    ss_res_s = float(np.sum(residuals_s**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_sq_s = float(1.0 - ss_res_s / ss_tot) if ss_tot > 1e-12 else 0.0
    rmsd_s = math.sqrt(ss_res_s / max(1, n_pts))
    aicc_s_raw, bic_s_raw = _compute_info_criteria_raw(ss_res_s, n_pts, 6)

    # --- 2. Optional Dual-Domain Fit & AICc Auto-Selection ---
    dual_fit = (
        _fit_dual_domain_candidate(t, y, all_deriv_peaks, y_span, max_slope)
        if model_selection in ("auto", "dual")
        else None
    )
    if model_selection == "dual" and dual_fit is None:
        raise ValueError(
            f"Dual-domain thermal fit unavailable for `{sample_id}` (requires >=18 points and >=12 °C temperature span)."
        )

    use_dual = False
    dual_supported_by_aicc = False
    rmsd_red_pct = 0.0
    delta_aicc = 0.0
    if dual_fit is not None:
        delta_aicc = round(aicc_s_raw - float(dual_fit["aicc_raw"]), 3)
        rmsd_red_pct = round(100.0 * (rmsd_s - dual_fit["rmsd"]) / max(rmsd_s, 1e-12), 2)
        amp_tot = abs(dual_fit["a1"]) + abs(dual_fit["a2"])
        min_amp = min(abs(dual_fit["a1"]), abs(dual_fit["a2"]))
        # P0-1: Both unfolding domains MUST share transition direction (prevents post-melt aggregation drop fabricating Tm2!)
        same_sign = (dual_fit["a1"] * dual_fit["a2"]) > 0.0 and (
            math.copysign(1.0, dual_fit["a1"]) == transition_sign
        )
        dual_physically_valid = (
            bool(dual_fit.get("converged", False))
            and same_sign
            and amp_tot > 1e-6
            and min_amp >= 0.15 * amp_tot
            and min_amp >= 4.0 * dual_fit["rmsd"]
            and dual_fit["delta_tm12"] >= 4.5
            and (t_min + 2.0 < dual_fit["tm1"] < dual_fit["tm2"] < t_max - 2.0)
            and (not dual_fit["boundary_hits"])
        )
        dual_supported_by_aicc = (
            (aicc_s_raw - float(dual_fit["aicc_raw"]) >= 10.0)
            and (rmsd_red_pct >= 15.0)
            and dual_physically_valid
        )
        if model_selection == "dual" or (model_selection == "auto" and dual_supported_by_aicc):
            use_dual = True

    of = float(np.clip(onset_fraction, 1e-4, 0.25))
    logit_onset = math.log(of / (1.0 - of))

    if use_dual and dual_fit is not None:
        selected_model = "dual_domain_two_state"
        tm = float(dual_fit["tm1"])
        tm_ci = list(dual_fit["tm1_ci95"])
        tm2_c: float | None = round(float(dual_fit["tm2"]), 3)
        tm2_ci95: list[float | None] | None = list(dual_fit["tm2_ci95"])
        k_slope = float(dual_fit["k1"])
        t_onset = tm + k_slope * logit_onset
        t_onset_basis = "first_domain_tm1_onset"
        fitted = dual_fit["fitted"]
        residuals = dual_fit["residuals"]
        r_squared = float(dual_fit["r_squared"])
        red_chi2 = float(dual_fit["reduced_chi_squared"])
        rmsd = float(dual_fit["rmsd"])
        dof = int(dual_fit["dof"])
        delta_ratio_signed = float(dual_fit["a1"]) + float(dual_fit["a2"])
        delta_signal = abs(delta_ratio_signed)
        bound_hits = list(dual_fit["boundary_hits"])
        t_crit = float(stats.t.ppf(0.975, dof))
        cov_d = dual_fit["cov"]
        vn_d = dual_fit["var_names"]
        if (
            (not dual_fit["tm1_bound"] and not dual_fit["k1_bound"])
            and cov_d is not None
            and "tm1" in vn_d
            and "k1" in vn_d
        ):
            i_tm, i_k = vn_d.index("tm1"), vn_d.index("k1")
            if np.all(np.isfinite([cov_d[i_tm, i_tm], cov_d[i_k, i_k], cov_d[i_tm, i_k]])):
                var_on = float(cov_d[i_tm, i_tm] + (logit_onset**2) * cov_d[i_k, i_k] + 2.0 * logit_onset * cov_d[i_tm, i_k])
                se_on = math.sqrt(max(0.0, var_on))
                t_onset_ci: list[float | None] = [round(t_onset - t_crit * se_on, 3), round(t_onset + t_crit * se_on, 3)]
            else:
                t_onset_ci = [None, None]
        else:
            t_onset_ci = [None, None]
    else:
        selected_model = "single_two_state"
        tm = tm_s
        tm2_c = None
        tm2_ci95 = None
        k_slope = k_s
        t_onset = tm + k_slope * logit_onset
        t_onset_basis = "single_transition_onset"
        fitted = fitted_s
        residuals = residuals_s
        r_squared = r_sq_s
        red_chi2 = ss_res_s / dof_s
        rmsd = rmsd_s
        dof = dof_s
        delta_ratio_signed = float(y_u_s - y_n_s)
        delta_signal = abs(delta_ratio_signed)

        t_crit = float(stats.t.ppf(0.975, dof))
        tm_se = float(p["tm"].stderr) if p["tm"].stderr is not None and np.isfinite(p["tm"].stderr) else None
        k_se = float(p["k_slope"].stderr) if p["k_slope"].stderr is not None and np.isfinite(p["k_slope"].stderr) else None
        tm_at_bound = (tm <= t_min + 1.05) or (tm >= t_max - 1.05)
        k_at_bound = (k_slope <= 0.21) or (k_slope >= 11.95)
        bound_hits = [name for name, hit in (("tm", tm_at_bound), ("k_slope", k_at_bound)) if hit]

        tm_ci = [round(tm - t_crit * tm_se, 3), round(tm + t_crit * tm_se, 3)] if (tm_se is not None and not tm_at_bound) else [None, None]

        cov = best_res.covar
        vnames = list(getattr(best_res, "var_names", []) or [])
        if (not bound_hits) and cov is not None and "tm" in vnames and "k_slope" in vnames:
            i_tm = vnames.index("tm")
            i_k = vnames.index("k_slope")
            if np.all(np.isfinite([cov[i_tm, i_tm], cov[i_k, i_k], cov[i_tm, i_k]])):
                var_onset = float(cov[i_tm, i_tm] + (logit_onset**2) * cov[i_k, i_k] + 2.0 * logit_onset * cov[i_tm, i_k])
                se_onset = math.sqrt(max(0.0, var_onset))
                t_onset_ci = [round(t_onset - t_crit * se_onset, 3), round(t_onset + t_crit * se_onset, 3)]
            else:
                t_onset_ci = [None, None]
        elif (not bound_hits) and tm_se is not None and k_se is not None:
            se_onset = math.sqrt(tm_se**2 + (logit_onset * k_se) ** 2)
            t_onset_ci = [round(t_onset - t_crit * se_onset, 3), round(t_onset + t_crit * se_onset, 3)]
        else:
            t_onset_ci = [None, None]

    # --- 3. Optional Scattering / Turbidity T_agg Analysis ---
    tagg_info: dict[str, Any] | None = None
    t_agg_c: float | None = None
    colloidal_margin_c: float | None = None
    if scattering is not None:
        scat_sorted = np.asarray([float(scattering[int(i)]) for i in order], dtype=float)
        tagg_info = extract_tagg_onset(t, scat_sorted)
        t_agg_c = tagg_info["t_agg_c"]
        if t_agg_c is not None:
            colloidal_margin_c = round(t_agg_c - tm, 3)

    transition_snr = delta_signal / max(rmsd, 1e-9)

    tm1_at_scan_edge = bool(dual_fit["tm1_bound"]) if (use_dual and dual_fit is not None) else (
        (tm <= t_min + 1.05) or (tm >= t_max - 1.05)
    )
    tm2_at_scan_edge = bool(dual_fit["tm2_bound"]) if (use_dual and dual_fit is not None) else False
    tm_at_scan_edge = tm1_at_scan_edge or tm2_at_scan_edge
    tm_identifiable = (not tm1_at_scan_edge) and (transition_snr >= 4.0)
    tm2_identifiable: bool | None = (
        ((not tm2_at_scan_edge) and (transition_snr >= 4.0)) if (use_dual and tm2_c is not None) else None
    )
    if not tm_identifiable:
        tm_ci = [None, None]
        t_onset_ci = [None, None]
        colloidal_margin_c = None
    if tm2_identifiable is False:
        tm2_ci95 = [None, None]

    # --- 4. Thermal & Colloidal QC Alarms ---
    qc_alarms: list[dict[str, Any]] = []
    if transition_snr < 8.0 or delta_signal < 0.005:
        qc_alarms.append(
            {
                "code": "LOW_UNFOLDING_SNR",
                "severity": "FAIL" if transition_snr < 4.0 else "WARN",
                "metric": f"SNR={transition_snr:.1f}, ΔR={delta_signal:.4f}",
                "threshold": "SNR >= 8.0",
                "message": "Weak unfolding amplitude relative to noise; check protein concentration or Trp/Tyr content.",
            }
        )
    if tm_at_scan_edge:
        pinned_labels = [
            lbl
            for lbl, hit in (
                ("T_m1" if use_dual else "T_m", tm1_at_scan_edge),
                ("T_m2", tm2_at_scan_edge),
            )
            if hit
        ]
        pinned_str = "/".join(pinned_labels)
        fit_vals_str = (
            f"T_m1={tm:.2f} °C, T_m2={tm2_c:.2f} °C" if (use_dual and tm2_c is not None) else f"T_m={tm:.2f} °C"
        )
        qc_alarms.append(
            {
                "code": "TM_EXTRAPOLATED_UNIDENTIFIABLE",
                "severity": "FAIL",
                "metric": f"{pinned_str} pinned at scan limit [{t_min:.1f}, {t_max:.1f}] °C ({fit_vals_str})",
                "threshold": "Interior T_m strictly inside thermal scan window",
                "message": (
                    f"Fitted {pinned_str} is pinned at the temperature scan boundary; unfolding transition lies outside "
                    "the measured window and the boundary-pinned point estimate / 95% CI cannot be reliably identified."
                ),
            }
        )
    elif (tm - t_min) < 5.0 or (t_max - (tm2_c if tm2_c is not None else tm)) < 5.0:
        qc_alarms.append(
            {
                "code": "TM_NEAR_SCAN_BOUNDARY",
                "severity": "WARN",
                "metric": f"T_m={tm:.2f} °C in [{t_min:.1f}, {t_max:.1f}] °C",
                "threshold": ">= 5 °C margin from scan limits",
                "message": "T_m lies close to temperature ramp edge; pre- or post-transition baseline may be under-constrained.",
            }
        )
    if use_dual and tm2_c is not None:
        if dual_supported_by_aicc:
            qc_alarms.append(
                {
                    "code": "DUAL_DOMAIN_RESOLVED",
                    "severity": "PASS",
                    "metric": f"T_m1={tm:.2f} °C, T_m2={tm2_c:.2f} °C (ΔAICc={delta_aicc:.1f}, RMSD -{rmsd_red_pct:.0f}%)",
                    "threshold": "Dual-domain AICc preferred (ΔAICc >= 10)",
                    "message": f"Two-domain unfolding (e.g. Fab/Fc) resolved cleanly via AICc dual-transition fit (T_m1={tm:.2f} °C, T_m2={tm2_c:.2f} °C).",
                }
            )
        else:
            dual_conv = bool(dual_fit.get("converged", False)) if dual_fit is not None else False
            qc_alarms.append(
                {
                    "code": "DUAL_DOMAIN_UNSUPPORTED",
                    "severity": "FAIL" if not dual_conv else "WARN",
                    "metric": f"Forced dual fit: ΔAICc={delta_aicc:.1f}, RMSD -{rmsd_red_pct:.1f}%, converged={dual_conv}",
                    "threshold": "Converged dual-domain fit with ΔAICc >= 10, coherent signs & interior bounds",
                    "message": (
                        "Forced dual-domain optimizer did not converge; reported Tm1/Tm2 are unreliable."
                        if not dual_conv
                        else "Dual-domain model was forced manually but is not supported over a single-transition fit by AICc or physical sign/bound rules."
                    ),
                }
            )
    elif secondary_tm_peaks:
        qc_alarms.append(
            {
                "code": "MULTIDOMAIN_TRANSITION",
                "severity": "WARN",
                "metric": f"Secondary dR/dT peaks at {secondary_tm_peaks} °C",
                "threshold": "Single two-state unfolding transition",
                "message": "Multiple derivative peaks detected; protein may exhibit multi-domain unfolding.",
            }
        )
    if t_agg_c is not None and colloidal_margin_c is not None:
        if colloidal_margin_c < -3.0:
            qc_alarms.append(
                {
                    "code": "PREMATURE_AGGREGATION",
                    "severity": "FAIL",
                    "metric": f"T_agg={t_agg_c:.2f} °C vs T_m1={tm:.2f} °C (margin {colloidal_margin_c:+.1f} °C)",
                    "threshold": "T_agg >= T_m1 - 3 °C",
                    "message": (
                        f"Colloidal aggregation begins well before thermal unfolding (T_agg={t_agg_c:.2f} °C < T_m1={tm:.2f} °C). "
                        "High self-association/formulation risk."
                    ),
                }
            )
        elif colloidal_margin_c < 0.0 or t_agg_c < 55.0:
            qc_alarms.append(
                {
                    "code": "LOW_COLLOIDAL_STABILITY",
                    "severity": "WARN",
                    "metric": f"T_agg={t_agg_c:.2f} °C (margin {colloidal_margin_c:+.1f} °C)",
                    "threshold": "T_agg >= T_m1 and >= 55 °C",
                    "message": "Aggregation onset occurs near or slightly below T_m1; screen buffer pH/excipients.",
                }
            )
        if tagg_info and tagg_info.get("onset_in_baseline_window"):
            qc_alarms.append(
                {
                    "code": "TAGG_ONSET_IN_BASELINE_WINDOW",
                    "severity": "WARN",
                    "metric": f"T_agg={t_agg_c:.2f} °C detected inside early scan baseline",
                    "threshold": "Flat low-temperature scattering baseline prior to T_agg",
                    "message": "Scattering rise begins very early in the temperature ramp; lower initial scan temperature to refine T_agg baseline.",
                }
            )
    if r_squared < 0.95:
        qc_alarms.append(
            {
                "code": "POOR_BOLTZMANN_FIT",
                "severity": "FAIL" if r_squared < 0.85 else "WARN",
                "metric": f"R^2={r_squared:.4f}",
                "threshold": "R^2 >= 0.95",
                "message": "Boltzmann model leaves substantial residuals; inspect aggregation or multi-state melt.",
            }
        )
    if bound_hits:
        qc_alarms.append(
            {
                "code": "BOUNDARY_HIT",
                "severity": "WARN",
                "metric": f"Active bounds: {', '.join(bound_hits)}",
                "threshold": "Strictly interior Boltzmann parameters",
                "message": f"Thermal fit hit parameter bound(s) ({', '.join(bound_hits)}); symmetric covariance CIs suppressed.",
            }
        )
    cens_obs = list(censored_observations or [])
    if cens_obs:
        qc_alarms.append(
            {
                "code": "CENSORED_OBSERVATIONS_PRESENT",
                "severity": "WARN",
                "metric": f"{len(cens_obs)} censored fluorescence point(s)",
                "threshold": "0 censored/saturated points in thermal ramp",
                "message": (
                    f"{len(cens_obs)} censored/out-of-range observation(s) were detected during ingestion; "
                    "verify detector gain or capillary saturation."
                ),
            }
        )
    if not qc_alarms:
        qc_alarms.append(
            {
                "code": "THERMAL_FIT_OK",
                "severity": "PASS",
                "metric": f"T_m={tm:.2f} °C, R^2={r_squared:.4f}, SNR={transition_snr:.1f}",
                "threshold": "R^2 >= 0.95 & SNR >= 8",
                "message": "Clean single-state two-state Boltzmann transition with well-constrained baselines.",
            }
        )

    sevs = {a["severity"] for a in qc_alarms}
    qc_status = "FAIL" if "FAIL" in sevs else ("WARN" if "WARN" in sevs else "PASS")

    return {
        "sample_id": sample_id,
        "well": well,
        "selected_model": selected_model,
        "tm_identifiable": tm_identifiable,
        "tm2_identifiable": tm2_identifiable,
        "tm_c": round(tm, 3),
        "tm_ci95_c": tm_ci,
        "tm2_c": tm2_c,
        "tm2_ci95_c": tm2_ci95,
        "tm_deriv_c": round(tm_deriv, 3),
        "t_onset_c": round(t_onset, 3),
        "t_onset_ci95_c": t_onset_ci,
        "t_onset_basis": t_onset_basis,
        "t_agg_c": t_agg_c,
        "colloidal_stability_margin_c": colloidal_margin_c,
        "max_scattering_rise": tagg_info["max_scattering_rise"] if tagg_info else None,
        "onset_fraction": of,
        "cooperativity_k_c": round(k_slope, 4),
        "delta_ratio": round(delta_ratio_signed, 5),
        "transition_direction": "increasing" if transition_sign >= 0 else "decreasing",
        "transition_snr": round(transition_snr, 2),
        "secondary_tm_peaks_c": secondary_tm_peaks,
        "model_comparison": {
            "selected_model": selected_model,
            "aicc_single": round(aicc_s_raw, 3),
            "bic_single": round(bic_s_raw, 3),
            "aicc_dual": dual_fit["aicc"] if dual_fit else None,
            "bic_dual": dual_fit["bic"] if dual_fit else None,
            "delta_aicc_single_minus_dual": delta_aicc if dual_fit else None,
            "rmsd_single": round(rmsd_s, 6),
            "rmsd_dual": round(dual_fit["rmsd"], 6) if dual_fit else None,
            "rmsd_reduction_pct": rmsd_red_pct if dual_fit else 0.0,
        },
        "goodness_of_fit": {
            "r_squared": round(r_squared, 6),
            "reduced_chi_squared": round(red_chi2, 8),
            "rmsd": round(rmsd, 6),
            "n_points": n_pts,
            "dof": dof,
        },
        "qc_status": qc_status,
        "qc_alarms": qc_alarms,
        "trace": {
            "temperature_c": [round(float(v), 3) for v in t],
            "ratio": [round(float(v), 6) for v in y],
            "smoothed": [round(float(v), 6) for v in smooth],
            "fitted": [round(float(v), 6) for v in fitted],
            "first_derivative": [round(float(v), 6) for v in deriv],
            "residuals": [round(float(v), 6) for v in residuals],
            "f350": [round(float(f350[int(i)]), 3) for i in order] if f350 is not None and len(f350) == len(order) else None,
            "f330": [round(float(f330[int(i)]), 3) for i in order] if f330 is not None and len(f330) == len(order) else None,
            "scattering": tagg_info["scattering_raw"] if tagg_info else None,
            "scattering_delta": tagg_info["scattering_delta"] if tagg_info else None,
        },
    }


def fit_nanodsf_batch(
    samples: list[dict[str, Any]],
    *,
    reference_sample_id: str | None = None,
    onset_fraction: float = 0.01,
    model_selection: Literal["auto", "single", "dual"] = "auto",
) -> dict[str, Any]:
    """Fit a batch of nanoDSF / DSF melt curves (Single vs Dual-Domain AICc + optional T_agg) and compute ΔT_m."""
    if not samples:
        raise ValueError("No thermal melt samples provided.")

    results = [
        fit_single_thermal_curve(
            s["temperature_c"],
            s["ratio"],
            sample_id=str(s.get("sample_id") or f"Sample_{i}"),
            well=s.get("well"),
            onset_fraction=onset_fraction,
            f350=s.get("f350"),
            f330=s.get("f330"),
            scattering=s.get("scattering"),
            model_selection=model_selection,
            censored_observations=s.get("censored_observations"),
        )
        for i, s in enumerate(samples, start=1)
    ]

    ref_id = reference_sample_id
    if ref_id:
        known_ids = [r["sample_id"] for r in results]
        if ref_id not in known_ids:
            raise ValueError(f"Requested reference_sample_id `{ref_id}` not found; available: {known_ids}")
    else:
        wt_cand = next((r["sample_id"] for r in results if "wt" in r["sample_id"].lower()), None)
        ref_id = wt_cand or results[0]["sample_id"]

    ref_rec = next((r for r in results if r["sample_id"] == ref_id), results[0])
    ref_ident = bool(ref_rec.get("tm_identifiable", True)) and ref_rec.get("tm_c") is not None
    ref_tm: float | None = float(ref_rec["tm_c"]) if ref_ident else None
    for r in results:
        r_ident = bool(r.get("tm_identifiable", True)) and r.get("tm_c") is not None
        if ref_ident and r_ident and ref_tm is not None:
            r["delta_tm_c"] = round(float(r["tm_c"]) - ref_tm, 3)
        else:
            r["delta_tm_c"] = None

    pass_count = sum(1 for r in results if r["qc_status"] == "PASS")
    warn_count = sum(1 for r in results if r["qc_status"] == "WARN")
    fail_count = sum(1 for r in results if r["qc_status"] == "FAIL")

    return {
        "assay_type": "nanodsf_thermal",
        "model": "Savitzky-Golay dR/dT + Single/Dual-Domain Boltzmann (AICc) + optional T_agg",
        "reference_sample_id": ref_id,
        "reference_tm_c": ref_tm,
        "n_samples": len(results),
        "dual_domain_count": sum(1 for r in results if r["selected_model"] == "dual_domain_two_state"),
        "tagg_detected_count": sum(1 for r in results if r["t_agg_c"] is not None),
        "qc_summary": {"PASS": pass_count, "WARN": warn_count, "FAIL": fail_count},
        "samples": results,
    }
