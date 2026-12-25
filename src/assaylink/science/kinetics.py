"""Clean-room SciPy / lmfit SPR & BLI 1:1 Langmuir global association-dissociation kinetics engine.

Mathematical model (1:1 Langmuir binding with shared global Rmax):
  Association (t_0 <= t <= t_d):
    k_obs(C) = k_on * C + k_off
    R_eq(C)  = R_max * (k_on * C) / k_obs(C)
    R(t; C)  = R_eq(C) * (1 - exp(-k_obs(C) * (t - t_0)))
  Dissociation (t > t_d):
    R_d(C)   = R_eq(C) * (1 - exp(-k_obs(C) * (t_d - t_0)))
    R(t; C)  = R_d(C) * exp(-k_off * (t - t_d))

Industrial QC gates implemented:
  1. FLAT_DISSOCIATION_KOFF_UNIDENTIFIABLE: 5% dissociation decay rule (Katsamba/Myszka/Biacore standard).
  2. LOCAL_RMAX_DISPERSION: independent per-concentration Rmax spread > 1.25x (mass transport / aggregation).
  3. SURFACE_OVERLOAD: Rmax exceeds SPR (150 RU) / BLI (2.5 nm) or theoretical Rmax limit.
  4. BASELINE_DRIFT: non-zero pre-injection slope, upward dissociation drift, or correlated residual drift.
  5. CONC_RANGE_COVERAGE: verifies analyte concentrations bracket K_D.
  6. FIT_QUALITY: global R^2 and normalized residual RMSD check.
"""

from __future__ import annotations

import math
from typing import Any

import lmfit
import numpy as np
from scipy import stats


def simulate_langmuir_1to1(
    time_s: np.ndarray,
    conc_m: float,
    k_on: float,
    k_off: float,
    r_max: float,
    t_assoc_start: float = 0.0,
    t_diss_start: float = 120.0,
) -> np.ndarray:
    """Evaluate exact 1:1 Langmuir association-dissociation binding model for a single concentration."""
    t = np.asarray(time_s, dtype=float)
    out = np.zeros_like(t, dtype=float)
    if conc_m <= 0.0 or r_max <= 0.0 or k_on <= 0.0 or k_off <= 0.0:
        return out

    k_obs = k_on * conc_m + k_off
    r_eq = r_max * (k_on * conc_m) / k_obs
    assoc_dur = max(0.0, t_diss_start - t_assoc_start)
    r_at_diss = r_eq * (1.0 - math.exp(-min(700.0, k_obs * assoc_dur)))

    assoc_mask = (t >= t_assoc_start) & (t <= t_diss_start)
    diss_mask = t > t_diss_start

    if np.any(assoc_mask):
        ta = np.maximum(0.0, t[assoc_mask] - t_assoc_start)
        out[assoc_mask] = r_eq * (1.0 - np.exp(-np.minimum(700.0, k_obs * ta)))
    if np.any(diss_mask):
        td = np.maximum(0.0, t[diss_mask] - t_diss_start)
        out[diss_mask] = r_at_diss * np.exp(-np.minimum(700.0, k_off * td))
    return out


def _estimate_initial_params(
    active_curves: list[dict[str, Any]],
    t_assoc: float,
    t_diss: float,
) -> tuple[float, float, float]:
    """Data-driven heuristic initial guesses for (log10_kon, log10_koff, r_max)."""
    top = max(active_curves, key=lambda c: c["concentration_nm"])
    t = np.asarray(top["time_s"], dtype=float)
    y = np.asarray(top["response"], dtype=float)
    c_max_m = top["concentration_nm"] * 1e-9

    # Estimate R_d near dissociation transition
    near_diss = np.abs(t - t_diss)
    idx_d = int(np.argmin(near_diss))
    r_d = float(np.median(y[max(0, idx_d - 2) : min(len(y), idx_d + 2)]))
    r_d = max(r_d, float(np.percentile(y, 95)), 1.0)

    # Estimate k_off from dissociation phase log-linear decay
    diss_mask = t > t_diss
    k_off_est = 1e-3
    if np.sum(diss_mask) >= 4:
        td = t[diss_mask] - t_diss
        yd = y[diss_mask]
        pos = yd > max(0.05 * r_d, 1e-6)
        if np.sum(pos) >= 3:
            slope, _ = np.polyfit(td[pos], np.log(yd[pos]), 1)
            if slope < -1e-7:
                k_off_est = float(np.clip(-slope, 1e-6, 1.0))
            else:
                k_off_est = 1e-5

    # Estimate k_obs from association half-time of top curve
    assoc_mask = (t >= t_assoc) & (t <= t_diss)
    k_on_est = 1e5
    if np.sum(assoc_mask) >= 4:
        ta = t[assoc_mask] - t_assoc
        ya = y[assoc_mask]
        half_target = 0.5 * r_d
        above = np.where(ya >= half_target)[0]
        if len(above) > 0:
            t_half = max(1.0, float(ta[above[0]]))
            k_obs_est = math.log(2.0) / t_half
            k_on_est = float(np.clip(max(1e2, (k_obs_est - k_off_est) / max(c_max_m, 1e-12)), 1e2, 1e8))

    r_max_est = max(5.0, r_d * 1.15)
    return math.log10(k_on_est), math.log10(k_off_est), r_max_est


def _numerical_covariance(
    res_fn: Any,
    best_vals: np.ndarray,
    redchi: float,
) -> np.ndarray | None:
    """Compute parameter covariance (J^T J)^-1 * redchi via central finite differences when lmfit covar is unavailable."""
    r0 = np.asarray(res_fn(best_vals), dtype=float)
    n_pts = len(r0)
    n_p = len(best_vals)
    if n_pts <= n_p:
        return None
    J = np.zeros((n_pts, n_p), dtype=float)
    for j in range(n_p):
        step = max(1e-6, abs(best_vals[j]) * 1e-5)
        vp = best_vals.copy()
        vm = best_vals.copy()
        vp[j] += step
        vm[j] -= step
        J[:, j] = (np.asarray(res_fn(vp), dtype=float) - np.asarray(res_fn(vm), dtype=float)) / (2.0 * step)
    jtj = J.T @ J
    try:
        cond = float(np.linalg.cond(jtj))
        if not np.isfinite(cond) or cond > 1e14:
            return None
        cov = np.linalg.inv(jtj) * max(redchi, 1e-12)
        if np.all(np.isfinite(cov)) and np.all(np.diag(cov) >= 0):
            return cov
    except np.linalg.LinAlgError:
        return None
    return None


def _compute_local_rmax_diagnostic(
    active_curves: list[dict[str, Any]],
    log10_kon: float,
    log10_koff: float,
    t_assoc: float,
    t_diss: float,
) -> dict[str, Any]:
    """Run a Biacore-grade variable-projection Local-Rmax fit (global k_on/k_off, independent Rmax_i per curve).

    Optimizing (log10_kon, log10_koff) while analytically projecting optimal Rmax_i per curve prevents a
    monotonically decaying surface capacity from being masked by an artificially inflated global k_on.
    """
    slices: list[tuple[float, np.ndarray, np.ndarray, float]] = []
    for c in active_curves:
        t = np.asarray(c["time_s"], dtype=float)
        y = np.asarray(c["response"], dtype=float)
        mask = t >= t_assoc
        t_fit = t[mask]
        y_fit = y[mask]
        peak = float(np.max(y_fit)) if len(y_fit) else 0.0
        slices.append((float(c["concentration_nm"]), t_fit, y_fit, peak))

    global_peak = max((s[3] for s in slices), default=1.0)

    def _vp_residuals(params: lmfit.Parameters) -> np.ndarray:
        kon = 10.0 ** float(params["log10_kon"].value)
        koff = 10.0 ** float(params["log10_koff"].value)
        parts: list[np.ndarray] = []
        for c_nm, t_fit, y_fit, _ in slices:
            u = simulate_langmuir_1to1(t_fit, c_nm * 1e-9, kon, koff, 1.0, t_assoc, t_diss)
            denom = float(np.dot(u, u))
            r_loc = max(1e-3, float(np.dot(y_fit, u) / denom)) if denom > 1e-12 else 0.0
            parts.append(y_fit - r_loc * u)
        return np.concatenate(parts)

    vp_params = lmfit.Parameters()
    vp_params.add("log10_kon", value=float(np.clip(log10_kon, 1.5, 8.5)), min=1.0, max=9.0)
    vp_params.add("log10_koff", value=float(np.clip(log10_koff, -6.5, 0.5)), min=-7.0, max=1.0)
    try:
        vp_res = lmfit.minimize(_vp_residuals, vp_params, method="least_squares")
        k_on = 10.0 ** float(vp_res.params["log10_kon"].value)
        k_off = 10.0 ** float(vp_res.params["log10_koff"].value)
    except Exception:
        k_on = 10.0**log10_kon
        k_off = 10.0**log10_koff

    per_curve: list[dict[str, Any]] = []
    valid_rmaxes: list[float] = []
    for c_nm, t_fit, y_fit, curve_peak in slices:
        unit_model = simulate_langmuir_1to1(t_fit, c_nm * 1e-9, k_on, k_off, 1.0, t_assoc, t_diss)
        denom = float(np.dot(unit_model, unit_model))
        r_loc = float(np.dot(y_fit, unit_model) / denom) if denom > 1e-12 else float("nan")
        included = np.isfinite(r_loc) and r_loc > 0 and curve_peak >= 0.15 * global_peak
        if included:
            valid_rmaxes.append(r_loc)
        per_curve.append(
            {
                "concentration_nm": c_nm,
                "local_rmax": round(r_loc, 3) if np.isfinite(r_loc) else None,
                "included_in_spread": bool(included),
            }
        )

    if len(valid_rmaxes) >= 2 and min(valid_rmaxes) > 0:
        spread = float(max(valid_rmaxes) / min(valid_rmaxes))
    else:
        spread = 1.0

    return {
        "per_curve": per_curve,
        "valid_count": len(valid_rmaxes),
        "spread_ratio": round(spread, 4),
    }


def fit_spr_kinetics(
    curves: list[dict[str, Any]],
    *,
    association_start_s: float = 0.0,
    dissociation_start_s: float = 120.0,
    response_unit: str = "RU",
    sample_id: str = "SPR_Sample",
    well: str | None = None,
    rmax_overload_threshold: float | None = None,
    theoretical_rmax: float | None = None,
) -> dict[str, Any]:
    """Perform global 1:1 Langmuir NLLS fit across multi-concentration SPR/BLI traces with full industrial QC."""
    if not curves:
        raise ValueError("No SPR/BLI curves provided.")
    if not (math.isfinite(association_start_s) and math.isfinite(dissociation_start_s)):
        raise ValueError("association_start_s and dissociation_start_s must be finite numbers.")

    # Validate shapes, finiteness & strict monotonicity on every curve before fitting
    cleaned_curves: list[dict[str, Any]] = []
    for idx, c in enumerate(curves):
        c_nm = float(c["concentration_nm"])
        if not math.isfinite(c_nm) or c_nm < 0.0:
            raise ValueError(f"Invalid concentration_nm `{c_nm}` on curve #{idx}.")
        t_arr = np.asarray(c["time_s"], dtype=float)
        y_arr = np.asarray(c["response"], dtype=float)
        if t_arr.ndim != 1 or y_arr.ndim != 1 or len(t_arr) != len(y_arr) or len(t_arr) < 5:
            raise ValueError(f"Curve #{idx} ({c_nm} nM) has mismatched or too-short time_s/response arrays.")
        if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError(f"Curve #{idx} ({c_nm} nM) contains NaN or Inf values.")
        order = np.argsort(t_arr, kind="mergesort")
        t_arr = t_arr[order]
        y_arr = y_arr[order]
        if np.any(np.diff(t_arr) <= 0.0):
            raise ValueError(f"Curve #{idx} ({c_nm} nM) contains duplicate or non-monotonic time_s coordinates.")
        cleaned_curves.append({"concentration_nm": c_nm, "time_s": t_arr, "response": y_arr})

    # Separate optional 0 nM reference blank curve for double-referencing
    blank_curves = [c for c in cleaned_curves if float(c["concentration_nm"]) <= 0.0]
    active_raw = sorted([c for c in cleaned_curves if float(c["concentration_nm"]) > 0.0], key=lambda c: c["concentration_nm"])
    if len(active_raw) < 2:
        raise ValueError("Global 1:1 Langmuir kinetics fitting requires at least 2 positive analyte concentrations.")

    blank_subtracted = False
    active_curves: list[dict[str, Any]] = []
    if blank_curves:
        bt = np.asarray(blank_curves[0]["time_s"], dtype=float)
        by = np.asarray(blank_curves[0]["response"], dtype=float)
        blank_subtracted = True
        for c in active_raw:
            t = np.asarray(c["time_s"], dtype=float)
            y = np.asarray(c["response"], dtype=float)
            y_corr = y - np.interp(t, bt, by)
            active_curves.append({"concentration_nm": float(c["concentration_nm"]), "time_s": t, "response": y_corr})
    else:
        for c in active_raw:
            active_curves.append(
                {
                    "concentration_nm": float(c["concentration_nm"]),
                    "time_s": np.asarray(c["time_s"], dtype=float),
                    "response": np.asarray(c["response"], dtype=float),
                }
            )

    # Validate dissociation window exists
    max_time = max(float(np.max(c["time_s"])) for c in active_curves)
    if dissociation_start_s <= association_start_s:
        raise ValueError(
            f"dissociation_start_s ({dissociation_start_s}) must exceed association_start_s ({association_start_s})."
        )
    if max_time <= dissociation_start_s:
        raise ValueError(
            f"Sensorgram ends at {max_time} s before dissociation_start_s ({dissociation_start_s} s)."
        )

    # Pre-slice fitting masks (t >= association_start_s)
    fit_slices: list[tuple[float, np.ndarray, np.ndarray]] = []
    for c in active_curves:
        mask = c["time_s"] >= association_start_s
        if np.sum(mask) < 5:
            continue
        fit_slices.append((c["concentration_nm"] * 1e-9, c["time_s"][mask], c["response"][mask]))
    if len(fit_slices) < 2:
        raise ValueError("Fewer than 2 curves contain sufficient points after association_start_s.")

    def _residuals_vec(vec: np.ndarray) -> np.ndarray:
        k_on = 10.0 ** float(vec[0])
        k_off = 10.0 ** float(vec[1])
        r_max = float(vec[2])
        parts = []
        for c_m, t_arr, y_arr in fit_slices:
            pred = simulate_langmuir_1to1(t_arr, c_m, k_on, k_off, r_max, association_start_s, dissociation_start_s)
            parts.append(y_arr - pred)
        return np.concatenate(parts)

    def _lmfit_residuals(params: lmfit.Parameters) -> np.ndarray:
        return _residuals_vec(
            np.array([params["log10_kon"].value, params["log10_koff"].value, params["rmax"].value], dtype=float)
        )

    lkon0, lkoff0, rmax0 = _estimate_initial_params(active_curves, association_start_s, dissociation_start_s)
    seeds = [
        (lkon0, lkoff0, rmax0),
        (min(7.5, lkon0 + 0.8), max(-5.5, lkoff0 - 0.8), rmax0 * 1.1),
        (max(3.0, lkon0 - 0.8), min(-1.0, lkoff0 + 0.8), max(5.0, rmax0 * 0.85)),
    ]

    best_res: lmfit.minimizer.MinimizerResult | None = None
    for s_kon, s_koff, s_rmax in seeds:
        params = lmfit.Parameters()
        params.add("log10_kon", value=float(np.clip(s_kon, 1.5, 8.5)), min=1.0, max=9.0)
        params.add("log10_koff", value=float(np.clip(s_koff, -6.5, 0.5)), min=-7.0, max=1.0)
        params.add("rmax", value=max(1.0, float(s_rmax)), min=1e-3, max=1e5)
        res = lmfit.minimize(_lmfit_residuals, params, method="least_squares")
        if best_res is None or res.chisqr < best_res.chisqr:
            best_res = res

    if best_res is None:
        raise RuntimeError("SPR global 1:1 Langmuir optimizer failed to converge on all initial seeds.")
    # Polish with Levenberg-Marquardt for clean covariance when strictly interior
    p_opt = best_res.params
    lkon = float(p_opt["log10_kon"].value)
    lkoff = float(p_opt["log10_koff"].value)
    rmax = float(p_opt["rmax"].value)
    if (1.05 < lkon < 8.95) and (-6.95 < lkoff < 0.95) and (rmax > 0.01):
        try:
            polish = lmfit.minimize(_lmfit_residuals, p_opt.copy(), method="leastsq")
            if polish.chisqr <= best_res.chisqr * 1.0001:
                best_res = polish
                p_opt = best_res.params
                lkon = float(p_opt["log10_kon"].value)
                lkoff = float(p_opt["log10_koff"].value)
                rmax = float(p_opt["rmax"].value)
        except Exception:
            pass

    k_on = 10.0**lkon
    k_off = 10.0**lkoff
    kd_m = k_off / k_on
    kd_nm = kd_m * 1e9
    log10_kd = lkoff - lkon

    # Global goodness-of-fit statistics
    y_all = np.concatenate([y for _, _, y in fit_slices])
    resid_all = _residuals_vec(np.array([lkon, lkoff, rmax], dtype=float))
    n_points = int(len(y_all))
    n_params = 3
    dof = max(1, n_points - n_params)
    ss_res = float(np.sum(resid_all**2))
    ss_tot = float(np.sum((y_all - np.mean(y_all)) ** 2))
    r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    red_chi2 = ss_res / dof
    rmsd = math.sqrt(ss_res / max(1, n_points))

    # Parameter covariance & exact 95% Student-t CIs (with full covariance propagation for K_D)
    covar = best_res.covar
    if covar is None or covar.shape != (3, 3) or not np.all(np.isfinite(covar)):
        covar = _numerical_covariance(_residuals_vec, np.array([lkon, lkoff, rmax], dtype=float), red_chi2)

    def _safe_pow10_ci(center: float, se: float, crit: float, scale: float = 1.0) -> list[float | None]:
        half = crit * se
        if not math.isfinite(half) or half > 12.0:
            return [None, None]
        lo_exp = center - half
        hi_exp = center + half
        if abs(lo_exp) > 250.0 or abs(hi_exp) > 250.0:
            return [None, None]
        return [float((10.0**lo_exp) * scale), float((10.0**hi_exp) * scale)]

    t_crit = float(stats.t.ppf(0.975, dof))
    kon_ci: list[float | None]
    koff_ci: list[float | None]
    kd_nm_ci: list[float | None]
    rmax_ci: list[float | None]
    # Active optimizer bound checks (symmetric covariance CIs are unreliable at an active bound!)
    boundary_hits: list[str] = []
    kon_at_bound = (lkon <= 1.005) or (lkon >= 8.995)
    koff_at_bound = (lkoff <= -6.995) or (lkoff >= 0.995)
    rmax_at_bound = (rmax <= 0.002) or (rmax >= 99990.0)
    if kon_at_bound:
        boundary_hits.append("log10_kon")
    if koff_at_bound:
        boundary_hits.append("log10_koff")
    if rmax_at_bound:
        boundary_hits.append("rmax")

    if covar is not None:
        se_lkon = math.sqrt(max(0.0, float(covar[0, 0])))
        se_lkoff = math.sqrt(max(0.0, float(covar[1, 1])))
        se_rmax = math.sqrt(max(0.0, float(covar[2, 2])))
        var_lkd = max(0.0, float(covar[1, 1] + covar[0, 0] - 2.0 * covar[0, 1]))
        se_lkd = math.sqrt(var_lkd)
        kon_ci = [None, None] if kon_at_bound else _safe_pow10_ci(lkon, se_lkon, t_crit)
        koff_ci = [None, None] if koff_at_bound else _safe_pow10_ci(lkoff, se_lkoff, t_crit)
        kd_nm_ci = [None, None] if (kon_at_bound or koff_at_bound) else _safe_pow10_ci(log10_kd, se_lkd, t_crit, scale=1e9)
        if not rmax_at_bound and math.isfinite(se_rmax) and t_crit * se_rmax < 1e6:
            rmax_ci = [float(max(0.0, rmax - t_crit * se_rmax)), float(rmax + t_crit * se_rmax)]
        else:
            rmax_ci = [None, None]
        cov_available = True
    else:
        kon_ci = [None, None]
        koff_ci = [None, None]
        kd_nm_ci = [None, None]
        rmax_ci = [None, None]
        cov_available = False

    # Build per-curve fitted traces & residuals
    curve_outputs: list[dict[str, Any]] = []
    diss_decays: list[tuple[float, float]] = []
    upward_diss_flags = 0
    pre_baseline_drifts: list[float] = []
    lag1_autocorrs: list[float] = []

    top_peak = max(float(np.max(c["response"])) for c in active_curves)
    diss_window_s = max(0.0, max_time - dissociation_start_s)

    for c in active_curves:
        t = c["time_s"]
        y = c["response"]
        c_m = c["concentration_nm"] * 1e-9
        y_fit = simulate_langmuir_1to1(t, c_m, k_on, k_off, rmax, association_start_s, dissociation_start_s)
        res_c = y - y_fit

        # Dissociation decay measurement on high-SNR curves (>= 35% of top peak)
        diss_mask = t > dissociation_start_s
        curve_decay_pct: float | None = None
        if np.sum(diss_mask) >= 4:
            yd = y[diss_mask]
            r_start = float(np.median(yd[: min(3, len(yd))]))
            r_end = float(np.median(yd[-min(5, len(yd)) :]))
            if r_start >= max(0.35 * top_peak, 3.0 * rmsd, 1.0):
                curve_decay_pct = 100.0 * (r_start - r_end) / r_start
                diss_decays.append((float(c["concentration_nm"]), curve_decay_pct))
                if r_end > r_start + max(2.5 * rmsd, 0.02 * r_start):
                    upward_diss_flags += 1

        # Pre-injection baseline drift check (t < association_start_s)
        pre_mask = t < association_start_s
        if np.sum(pre_mask) >= 4:
            slope_pre, _ = np.polyfit(t[pre_mask], y[pre_mask], 1)
            pre_span = float(np.max(t[pre_mask]) - np.min(t[pre_mask]))
            pre_baseline_drifts.append(abs(float(slope_pre)) * pre_span)

        # Residual lag-1 autocorrelation
        fit_mask = t >= association_start_s
        rc = res_c[fit_mask]
        if len(rc) >= 8 and float(np.std(rc)) > 1e-9:
            ac = float(np.corrcoef(rc[:-1], rc[1:])[0, 1])
            if np.isfinite(ac):
                lag1_autocorrs.append(ac)

        curve_outputs.append(
            {
                "concentration_nm": float(c["concentration_nm"]),
                "time_s": [round(float(v), 4) for v in t],
                "response": [round(float(v), 5) for v in y],
                "fitted": [round(float(v), 5) for v in y_fit],
                "residuals": [round(float(v), 5) for v in res_c],
                "rmsd": round(float(np.sqrt(np.mean(rc**2))) if len(rc) else 0.0, 5),
                "dissociation_decay_pct": round(curve_decay_pct, 2) if curve_decay_pct is not None else None,
            }
        )

    # Industrial QC Alarm Engine
    qc_alarms: list[dict[str, Any]] = []

    # QC 1: 5% Dissociation Decay Rule (Biacore/Myszka practice: gate on top-conc qualifying curve & model decay)
    decay_vals = [d for _, d in diss_decays]
    top_conc_decay_pct = max(diss_decays, key=lambda pair: pair[0])[1] if diss_decays else 0.0
    observed_decay_pct = float(np.median(decay_vals)) if decay_vals else 0.0
    min_observed_decay_pct = float(min(decay_vals)) if decay_vals else 0.0
    model_decay_pct = 100.0 * (1.0 - math.exp(-min(700.0, k_off * diss_window_s)))
    k_off_identifiable = True
    k_off_upper_bound = (-math.log(0.95) / diss_window_s) if diss_window_s > 0 else None
    kd_nm_upper_bound = ((k_off_upper_bound / k_on) * 1e9) if (k_off_upper_bound and k_on > 0) else None

    if (not diss_decays) or (top_conc_decay_pct < 5.0) or (model_decay_pct < 5.0):
        k_off_identifiable = False
        koff_ci = [None, None]
        kd_nm_ci = [None, None]
        needed_s = -math.log(0.95) / max(k_off, 1e-7)
        qc_alarms.append(
            {
                "code": "FLAT_DISSOCIATION_KOFF_UNIDENTIFIABLE",
                "severity": "FAIL",
                "metric": f"top={top_conc_decay_pct:.2f}% / med={observed_decay_pct:.2f}% observed ({model_decay_pct:.2f}% fitted) over {diss_window_s:.0f} s",
                "threshold": ">= 5.0% dissociation decay on top qualifying curve",
                "message": (
                    f"Dissociation decay fails the >=5% rule (top curve {top_conc_decay_pct:.2f}%). "
                    f"k_off cannot be uniquely determined; report only censored upper bound "
                    f"k_off <= {k_off_upper_bound:.2e} s^-1 (K_D <= {kd_nm_upper_bound:.3g} nM) "
                    f"and extend dissociation phase (estimated ~{min(needed_s, 36000):.0f} s needed)."
                ),
            }
        )
    elif min_observed_decay_pct < 5.0:
        qc_alarms.append(
            {
                "code": "DISSOCIATION_DECAY_INCONSISTENT",
                "severity": "WARN",
                "metric": f"top={top_conc_decay_pct:.1f}%, min={min_observed_decay_pct:.1f}% over {diss_window_s:.0f} s",
                "threshold": ">= 5.0% decay across all qualifying curves",
                "message": "Top concentration exceeds 5% decay, but a lower qualifying trace shows <5% decay; inspect biphasic dissociation or drift.",
            }
        )
    else:
        qc_alarms.append(
            {
                "code": "DISSOCIATION_DECAY_OK",
                "severity": "PASS",
                "metric": f"{top_conc_decay_pct:.1f}% top-curve ({observed_decay_pct:.1f}% median) over {diss_window_s:.0f} s",
                "threshold": ">= 5.0% dissociation decay",
                "message": "Dissociation phase achieves >=5% signal decay; k_off is kinetically identifiable.",
            }
        )

    if boundary_hits and k_off_identifiable:
        qc_alarms.append(
            {
                "code": "BOUNDARY_HIT",
                "severity": "WARN",
                "metric": f"Active bounds: {', '.join(boundary_hits)}",
                "threshold": "Strictly interior optimum",
                "message": (
                    f"Optimizer hit hard parameter bound(s) ({', '.join(boundary_hits)}); symmetric covariance CIs "
                    "are suppressed for bound-constrained parameters."
                ),
            }
        )

    # QC 2: Local Rmax Dispersion (> 1.25x)
    local_rmax_diag = _compute_local_rmax_diagnostic(active_curves, lkon, lkoff, association_start_s, dissociation_start_s)
    spread = float(local_rmax_diag["spread_ratio"])
    if spread > 1.25:
        sev = "FAIL" if spread > 1.50 else "WARN"
        qc_alarms.append(
            {
                "code": "LOCAL_RMAX_DISPERSION",
                "severity": sev,
                "metric": f"{spread:.2f}x spread across {local_rmax_diag['valid_count']} curves",
                "threshold": "<= 1.25x",
                "message": (
                    f"Independent per-concentration local Rmax varies by {spread:.2f}x (>1.25x threshold). "
                    "Indicates mass-transport limitation, incomplete regeneration, analyte aggregation, or non-1:1 heterogeneity."
                ),
            }
        )
    else:
        qc_alarms.append(
            {
                "code": "LOCAL_RMAX_CONSISTENT",
                "severity": "PASS",
                "metric": f"{spread:.2f}x spread",
                "threshold": "<= 1.25x",
                "message": "Local Rmax values are consistent across concentrations (<=1.25x), supporting global 1:1 stoichiometry.",
            }
        )

    # QC 3: Surface Overload
    overload_limit = (
        float(rmax_overload_threshold)
        if rmax_overload_threshold is not None
        else (2.5 if response_unit.lower() == "nm" else 150.0)
    )
    if theoretical_rmax is not None and theoretical_rmax > 0:
        overload_limit = min(overload_limit, theoretical_rmax * 1.15)
    if rmax > overload_limit:
        qc_alarms.append(
            {
                "code": "SURFACE_OVERLOAD",
                "severity": "WARN",
                "metric": f"Rmax = {rmax:.1f} {response_unit}",
                "threshold": f"<= {overload_limit:.1f} {response_unit}",
                "message": (
                    f"Fitted Rmax ({rmax:.1f} {response_unit}) exceeds recommended kinetic surface capacity "
                    f"({overload_limit:.1f} {response_unit}). High ligand density elevates mass-transport artifacts; lower immobilization density."
                ),
            }
        )
    else:
        qc_alarms.append(
            {
                "code": "SURFACE_CAPACITY_OK",
                "severity": "PASS",
                "metric": f"Rmax = {rmax:.1f} {response_unit}",
                "threshold": f"<= {overload_limit:.1f} {response_unit}",
                "message": "Immobilization density / Rmax is within recommended kinetic operating limits.",
            }
        )

    # QC 4: Baseline / Dissociation Drift
    max_pre_drift = max(pre_baseline_drifts) if pre_baseline_drifts else 0.0
    max_autocorr = max(lag1_autocorrs) if lag1_autocorrs else 0.0
    drift_triggered = (
        upward_diss_flags > 0
        or max_pre_drift > max(2.0, 0.05 * rmax)
        or (max_autocorr > 0.80 and rmsd > 0.03 * rmax)
    )
    if drift_triggered:
        qc_alarms.append(
            {
                "code": "BASELINE_DRIFT",
                "severity": "WARN" if upward_diss_flags == 0 else "FAIL",
                "metric": f"upward_diss={upward_diss_flags}, pre_drift={max_pre_drift:.2f} {response_unit}, lag1_r={max_autocorr:.2f}",
                "threshold": "no upward dissociation & pre_drift <= 5% Rmax",
                "message": (
                    "Systematic baseline drift or non-physical upward dissociation detected. "
                    "Apply double-referencing (0 nM blank subtraction), verify running buffer matching, or check non-specific binding."
                ),
            }
        )
    else:
        qc_alarms.append(
            {
                "code": "BASELINE_STABLE",
                "severity": "PASS",
                "metric": f"lag1_r={max_autocorr:.2f}",
                "threshold": "stable baseline & random residuals",
                "message": "No significant baseline drift or non-physical upward dissociation detected.",
            }
        )

    # QC 5: Concentration range vs K_D coverage (exact two-sided bracketing: min <= 0.5x K_D and max >= 2x K_D)
    concs_nm = [c["concentration_nm"] for c in active_curves]
    min_c, max_c = min(concs_nm), max(concs_nm)
    if k_off_identifiable and (max_c < 2.0 * kd_nm or min_c > 0.5 * kd_nm):
        qc_alarms.append(
            {
                "code": "CONC_RANGE_COVERAGE",
                "severity": "WARN",
                "metric": f"[{min_c:.3g}, {max_c:.3g}] nM vs K_D={kd_nm:.3g} nM",
                "threshold": "min <= 0.5x K_D & max >= 2x K_D",
                "message": "Tested analyte concentrations do not bracket K_D on both sides (<=0.5x to >=2x K_D); expand titration series.",
            }
        )

    # QC 6: Goodness of Fit
    rel_rmsd_pct = (100.0 * rmsd / max(rmax, 1e-9))
    if r_squared < 0.95 or rel_rmsd_pct > 5.0:
        qc_alarms.append(
            {
                "code": "FIT_QUALITY",
                "severity": "FAIL" if r_squared < 0.90 else "WARN",
                "metric": f"R^2={r_squared:.4f}, RMSD={rmsd:.3f} {response_unit} ({rel_rmsd_pct:.1f}% Rmax)",
                "threshold": "R^2 >= 0.95 & RMSD <= 5% Rmax",
                "message": "Global 1:1 Langmuir residuals exceed target tolerance; evaluate 2-state or heterogeneous analyte models.",
            }
        )

    severities = {a["severity"] for a in qc_alarms}
    overall_qc = "FAIL" if "FAIL" in severities else ("WARN" if "WARN" in severities else "PASS")

    return {
        "assay_type": "spr_bli_kinetics",
        "model": "1:1 Langmuir global association-dissociation (shared Rmax)",
        "sample_id": sample_id,
        "well": well,
        "response_unit": response_unit,
        "blank_subtracted": blank_subtracted,
        "association_start_s": float(association_start_s),
        "dissociation_start_s": float(dissociation_start_s),
        "dissociation_window_s": round(diss_window_s, 3),
        "n_curves": len(active_curves),
        "n_points": n_points,
        "dof": dof,
        "parameters": {
            "k_on_m_inv_s_inv": k_on,
            "k_on_ci95": kon_ci,
            "k_off_s_inv": k_off,
            "k_off_ci95": koff_ci,
            "kd_m": kd_m,
            "kd_nm": kd_nm,
            "kd_nm_ci95": kd_nm_ci,
            "rmax": rmax,
            "rmax_ci95": rmax_ci,
            "k_off_identifiable": k_off_identifiable,
            "k_off_upper_bound_s_inv": k_off_upper_bound if not k_off_identifiable else None,
            "kd_nm_upper_bound": kd_nm_upper_bound if not k_off_identifiable else None,
            "covariance_available": cov_available,
        },
        "goodness_of_fit": {
            "r_squared": round(r_squared, 6),
            "chi_squared": round(ss_res, 6),
            "reduced_chi_squared": round(red_chi2, 6),
            "rmsd": round(rmsd, 5),
            "rel_rmsd_pct_rmax": round(rel_rmsd_pct, 3),
        },
        "diagnostics": {
            "observed_dissociation_decay_pct": round(observed_decay_pct, 3),
            "model_dissociation_decay_pct": round(model_decay_pct, 3),
            "local_rmax": local_rmax_diag,
            "max_lag1_residual_autocorr": round(max_autocorr, 4),
        },
        "qc_status": overall_qc,
        "qc_alarms": qc_alarms,
        "curves": curve_outputs,
    }
