"""Clean-room SciPy / lmfit SEC-HPLC & SEC-MALS chromatogram baseline correction, EMG peak deconvolution & purity QC.

Capabilities:
  - Dual baseline estimators: physical-spacing-invariant Asymmetric Least Squares (AsLS, Eilers & Boelens 2005)
    fitted strictly inside the pre-salt chromatogram window, or robust linear endpoint baseline.
  - Automatic uniform resampling prior to Savitzky-Golay smoothing & -d²y/dx² shoulder detection when input `x`
    coordinates are non-uniform, while fitting parametric models on exact observed coordinates.
  - Clean-room area-parameterized right-tailing Exponentially Modified Gaussian (EMG, tau >= 0, overflow-free
    `scipy.special.erfcx`) & Gaussian multi-peak deconvolution gated strictly by optimizer convergence (`res.success`)
    and AICc parsimony (ΔAICc >= 15, >= 25% RMSD reduction, >= 1.5% peak area).
  - Full USP <621> / EP 2.2.46 chromatography QC metrics & alarms:
      * Monomer purity gate (>=95% PASS / 85-95% WARN / <85% FAIL) + monomer identity ambiguity guard
      * HMW aggregate & LMW fragment thresholds + void-volume V_0 aggregate flag
      * USP Tailing Factor T_f = W_0.05 / (2*f), fronting detection & out-of-range model bound detection
      * Theoretical Plates N = 5.54 * (V_R / FWHM)^2 (protein SEC efficiency gate N >= 1000)
      * Adjacent-peak USP Resolution R_s = 1.18 * (V_R2 - V_R1) / (FWHM_1 + FWHM_2)
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal

import lmfit
import numpy as np
from scipy import integrate, signal, sparse
from scipy.sparse.linalg import spsolve
from scipy.special import erfcx

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)
_REF_DX = 0.05  # Reference physical grid spacing (e.g. 0.05 mL) where lam=1e6 defines standard baseline stiffness


def evaluate_gaussian_peak(x: np.ndarray, area: float, mu: float, sigma: float) -> np.ndarray:
    """Area-normalized Gaussian peak with exact integral equal to `area`."""
    x_arr = np.asarray(x, dtype=float)
    sig = max(float(sigma), 1e-9)
    u = (x_arr - float(mu)) / sig
    return (float(area) / (sig * _SQRT2PI)) * np.exp(-0.5 * u * u)


def evaluate_emg_peak(
    x: np.ndarray,
    area: float,
    mu: float,
    sigma: float,
    tau: float,
) -> np.ndarray:
    """Overflow-free area-normalized Exponentially Modified Gaussian (EMG) via scaled `erfcx`.

    For tau > 0 (right-tailing chromatography peak), the analytical integral over (-inf, +inf) equals `area`.
    For |tau| <= 1e-3 * sigma, smoothly reduces to the exact Gaussian limit without numerical cancellation.
    For tau < 0 (fronting), evaluates the reflected profile symmetrically around `mu`.
    """
    x_arr = np.asarray(x, dtype=float)
    a = float(area)
    m = float(mu)
    sig = max(float(sigma), 1e-9)
    t_val = float(tau)

    if abs(t_val) <= 1e-3 * sig:
        return evaluate_gaussian_peak(x_arr, a, m, sig)
    if t_val < 0.0:
        return evaluate_emg_peak(2.0 * m - x_arr, a, m, sig, -t_val)

    dx = x_arr - m
    u = dx / sig
    z = (sig / (_SQRT2 * t_val)) - (u / _SQRT2)

    out = np.empty_like(x_arr, dtype=float)
    pos = z >= 0.0
    if np.any(pos):
        out[pos] = (0.5 * a / t_val) * np.exp(-0.5 * u[pos] * u[pos]) * erfcx(z[pos])
    if np.any(~pos):
        neg_u = u[~pos]
        neg_z = z[~pos]
        exp_arg = 0.5 * (sig / t_val) ** 2 - (dx[~pos] / t_val)
        term1 = (a / t_val) * np.exp(np.clip(exp_arg, -700.0, 0.0))
        term2 = (0.5 * a / t_val) * np.exp(-0.5 * neg_u * neg_u) * erfcx(-neg_z)
        out[~pos] = np.maximum(0.0, term1 - term2)
    return out


def estimate_asls_baseline(
    y: np.ndarray,
    lam: float = 1e6,
    p: float = 0.015,
    n_iter: int = 12,
    x: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate smooth asymmetric baseline using Eilers & Boelens (2005) AsLS with physical-grid scaling."""
    if not (np.isfinite(lam) and lam > 0.0):
        raise ValueError(f"AsLS `lam` must be finite and positive (got {lam}).")
    if not (np.isfinite(p) and 0.0 < p < 1.0):
        raise ValueError(f"AsLS `p` must lie strictly in (0, 1) (got {p}).")
    if not np.all(np.isfinite(y)):
        raise ValueError("AsLS baseline input contains NaN or Inf values.")
    n = len(y)
    if n < 6:
        return np.full_like(y, float(np.min(y)))

    scale = max(float(np.max(np.abs(y))), 1.0)
    y_scaled = y / scale

    if x is not None and len(x) == n:
        x_arr = np.asarray(x, dtype=float)
        # Physical-scale-invariant penalty: ∫ (z''(x))^2 dx ≈ Σ ((Δ²z / dx^2)^2 * dx) = (1/dx^3) * Σ (Δ²z)^2
        # Normalize to reference spacing _REF_DX = 0.05 so any point count or physical span keeps identical stiffness!
        dx_med = max(float(np.median(np.diff(x_arr))), 1e-6)
        eff_lam = float(lam) * ((_REF_DX / dx_med) ** 3)
        # Non-uniform x: interpolate onto uniform grid if step varies >5%, solve AsLS, map back cleanly
        diffs = np.diff(x_arr)
        if float(np.max(diffs)) / max(float(np.min(diffs)), 1e-12) > 1.05:
            n_u = int(np.clip(round((float(x_arr[-1] - x_arr[0])) / dx_med) + 1, 20, 2000))
            x_u = np.linspace(float(x_arr[0]), float(x_arr[-1]), n_u)
            y_u = np.interp(x_u, x_arr, y)
            z_u = estimate_asls_baseline(y_u, lam=lam, p=p, n_iter=n_iter, x=x_u)
            return np.interp(x_arr, x_u, z_u)
    else:
        eff_lam = float(lam) * ((n / 180.0) ** 3)

    eff_lam = float(np.clip(eff_lam, 1e2, 1e13))
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    pen = eff_lam * (d2.T @ d2)
    w = np.ones(n, dtype=float)
    z = y_scaled.copy()
    for _ in range(n_iter):
        mat = sparse.diags(w, 0, shape=(n, n), format="csc") + pen
        z = np.asarray(spsolve(mat, w * y_scaled), dtype=float)
        if not np.all(np.isfinite(z)):
            raise ValueError("AsLS baseline sparse solver produced non-finite values.")
        w = p * (y_scaled > z) + (1.0 - p) * (y_scaled <= z)
    z = z * scale
    diff = y - z
    low_q = float(np.percentile(diff, 45))
    base_pts = diff[diff <= max(low_q, float(np.median(diff)))]
    if len(base_pts) >= 5:
        mad = float(np.median(np.abs(base_pts - np.median(base_pts)))) * 1.4826
        inliers = diff[np.abs(diff - float(np.median(base_pts))) <= max(2.5 * mad, 1e-6)]
        if len(inliers) >= 5:
            z = z + float(np.median(inliers))
    if not np.all(np.isfinite(z)):
        raise ValueError("Baseline correction resulted in non-finite values.")
    return z


def estimate_linear_baseline(x: np.ndarray, y: np.ndarray, max_idx: int | None = None) -> np.ndarray:
    """Estimate robust linear chromatographic baseline connecting left and right low-signal anchor windows."""
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Linear baseline input contains NaN or Inf values.")
    hi = len(x) - 1 if max_idx is None else min(len(x) - 1, max(3, int(max_idx)))
    win = max(3, min(15, int(0.06 * (hi + 1))))
    x_left = float(np.median(x[:win]))
    y_left = float(np.percentile(y[:win], 25))
    x_right = float(np.median(x[max(win, hi - win + 1) : hi + 1]))
    y_right = float(np.percentile(y[max(win, hi - win + 1) : hi + 1], 25))
    if abs(x_right - x_left) < 1e-9:
        return np.full_like(y, min(y_left, y_right))
    slope = (y_right - y_left) / (x_right - x_left)
    return y_left + slope * (x - x_left)


def _compute_info_criteria(ss_res: float, n_points: int, n_params: int) -> tuple[float, float]:
    """Gaussian NLLS AICc & BIC (with k = n_params + 1 including residual variance)."""
    k = n_params + 1
    mse = max(ss_res / max(n_points, 1), 1e-30)
    aic = n_points * math.log(mse) + 2.0 * k
    denom = max(n_points - k - 1, 1)
    aicc = aic + (2.0 * k * (k + 1.0)) / denom
    bic = n_points * math.log(mse) + k * math.log(max(n_points, 2))
    return aicc, bic


def _measure_profile_metrics(
    x: np.ndarray,
    y_profile: np.ndarray,
    lb: int,
    rb: int,
) -> dict[str, Any]:
    """Compute exact peak apex V_R, height, FWHM, USP tailing factor T_f, fronting ratio, and theoretical plates N."""
    seg_x = x[lb : rb + 1]
    seg_y = np.maximum(0.0, y_profile[lb : rb + 1])
    rel_apex = int(np.argmax(seg_y))
    pk_i = lb + rel_apex
    height = float(seg_y[rel_apex])
    vr = float(x[pk_i])

    def _cross(level: float) -> tuple[float, float]:
        xl = float(seg_x[0])
        for k in range(pk_i, lb, -1):
            if y_profile[k - 1] <= level <= y_profile[k] and y_profile[k] > y_profile[k - 1]:
                frac = (level - y_profile[k - 1]) / (y_profile[k] - y_profile[k - 1])
                xl = float(x[k - 1] + frac * (x[k] - x[k - 1]))
                break
        xr = float(seg_x[-1])
        for k in range(pk_i, rb):
            if y_profile[k + 1] <= level <= y_profile[k] and y_profile[k] > y_profile[k + 1]:
                frac = (level - y_profile[k + 1]) / (y_profile[k] - y_profile[k + 1])
                xr = float(x[k + 1] - frac * (x[k + 1] - x[k]))
                break
        return xl, xr

    l50, r50 = _cross(0.5 * height)
    fwhm = max(1e-6, r50 - l50)
    lead_half = max(1e-6, vr - l50)
    trail_half = max(1e-6, r50 - vr)
    front_ratio_50 = lead_half / trail_half

    l05, r05 = _cross(0.05 * height)
    w05 = max(1e-6, r05 - l05)
    front_f = max(1e-6, vr - l05)
    tailing_factor = w05 / (2.0 * front_f)
    theo_plates = 5.54 * ((vr / fwhm) ** 2)

    return {
        "peak_index": pk_i,
        "retention_x": round(vr, 4),
        "start_x": round(float(x[lb]), 4),
        "end_x": round(float(x[rb]), 4),
        "start_idx": lb,
        "end_idx": rb,
        "height": round(height, 4),
        "fwhm": round(fwhm, 4),
        "width_05": round(w05, 4),
        "front_half_ratio": round(float(front_ratio_50), 3),
        "usp_tailing_factor": round(float(tailing_factor), 3),
        "theoretical_plates": round(float(theo_plates), 1),
    }


def _find_peak_bounds_and_metrics(
    x: np.ndarray,
    y_corr: np.ndarray,
    peak_indices: np.ndarray,
    valley_floor_frac: float = 0.005,
    max_idx: int | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Determine valley-to-valley perpendicular drop boundaries and USP chromatography peak metrics."""
    n = len(x)
    upper_bound = (n - 1) if max_idx is None else min(n - 1, max(0, int(max_idx)))
    if len(peak_indices) == 0:
        return [], False
    max_y = max(float(np.max(y_corr[: upper_bound + 1])), 1e-9)
    floor = valley_floor_frac * max_y

    sorted_peaks = np.sort(peak_indices)
    left_bounds = np.zeros(len(sorted_peaks), dtype=int)
    right_bounds = np.full(len(sorted_peaks), upper_bound, dtype=int)
    salt_clamped = False

    for i, pk in enumerate(sorted_peaks):
        if i > 0:
            prev_pk = int(sorted_peaks[i - 1])
            valley = prev_pk + int(np.argmin(y_corr[prev_pk : pk + 1]))
            left_bounds[i] = valley
        else:
            lb = int(pk)
            while lb > 0 and y_corr[lb] > floor:
                lb -= 1
            left_bounds[i] = lb

        if i < len(sorted_peaks) - 1:
            next_pk = int(sorted_peaks[i + 1])
            valley = int(pk) + int(np.argmin(y_corr[pk : next_pk + 1]))
            right_bounds[i] = min(valley, upper_bound)
        else:
            rb = int(pk)
            while rb < upper_bound and y_corr[rb] > floor:
                rb += 1
            if rb == upper_bound and upper_bound < n - 1 and y_corr[upper_bound] > floor:
                salt_clamped = True
            right_bounds[i] = rb

    for i, pk in enumerate(sorted_peaks):
        pk_i = int(pk)
        pk_floor = max(floor, 0.01 * float(y_corr[pk_i]))
        lb = int(left_bounds[i])
        for k in range(pk_i, lb, -1):
            if y_corr[k] <= pk_floor:
                lb = k
                break
        left_bounds[i] = lb

        rb = int(right_bounds[i])
        for k in range(pk_i, rb):
            if y_corr[k] <= pk_floor:
                rb = k
                break
        right_bounds[i] = min(rb, upper_bound)

    peaks_out: list[dict[str, Any]] = []
    for i, _pk in enumerate(sorted_peaks):
        lb = int(left_bounds[i])
        rb = int(right_bounds[i])
        if rb <= lb:
            continue
        xs = x[lb : rb + 1]
        ys = np.maximum(0.0, y_corr[lb : rb + 1])
        area = float(integrate.trapezoid(ys, xs))
        if area <= 0.0:
            continue
        m = _measure_profile_metrics(x, y_corr, lb, rb)
        m["area"] = round(area, 5)
        m["obs_area"] = round(area, 5)
        m["is_shoulder"] = False
        m["tail_truncated"] = False
        peaks_out.append(m)
    return peaks_out, salt_clamped


def _fit_parametric_components(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    seeds: list[dict[str, float]],
    *,
    shape: Literal["emg", "gaussian"],
    dx: float,
) -> dict[str, Any] | None:
    """Fit sum of area-parameterized EMG (tau >= 0) or Gaussian components via clean-room lmfit least_squares."""
    k_comp = len(seeds)
    if k_comp == 0 or len(x_fit) < max(12, 4 * k_comp + 2):
        return None

    x_lo = float(x_fit[0])
    x_hi = float(x_fit[-1])
    x_span = max(x_hi - x_lo, 1e-3)
    y_peak = max(float(np.max(y_fit)), 1e-6)
    total_area_est = max(float(integrate.trapezoid(np.maximum(0.0, y_fit), x_fit)), y_peak * dx)
    sig_min = max(1.2 * dx, 0.002 * x_span)
    sig_max = max(sig_min * 6.0, 0.35 * x_span)
    tau_max = max(0.02, 0.25 * x_span)

    params = lmfit.Parameters()
    for i, sd in enumerate(seeds):
        mu0 = float(np.clip(sd["mu"], x_lo + dx, x_hi - dx))
        sig0 = float(np.clip(sd["sigma"], sig_min * 1.2, sig_max * 0.8))
        area0 = max(1e-6, float(sd["area"]))
        mu_pad = float(sd.get("mu_pad", max(3.0 * sig0, 0.08 * x_span)))
        params.add(f"a_{i}", value=area0, min=1e-8, max=total_area_est * 3.0)
        params.add(f"mu_{i}", value=mu0, min=max(x_lo, mu0 - mu_pad), max=min(x_hi, mu0 + mu_pad))
        params.add(f"sig_{i}", value=sig0, min=sig_min, max=sig_max)
        if shape == "emg":
            tau0 = float(np.clip(sd.get("tau", 0.20 * sig0), 0.0, tau_max * 0.5))
            # Enforce tau >= 0 so right-tailing monomer never absorbs an unresolved HMW leading-edge shoulder
            params.add(f"tau_{i}", value=tau0, min=0.0, max=tau_max)

    def _eval_sum(p: lmfit.Parameters, xv: np.ndarray) -> np.ndarray:
        total = np.zeros_like(xv, dtype=float)
        for i in range(k_comp):
            ai = float(p[f"a_{i}"].value)
            mi = float(p[f"mu_{i}"].value)
            si = float(p[f"sig_{i}"].value)
            if shape == "emg":
                ti = float(p[f"tau_{i}"].value)
                total += evaluate_emg_peak(xv, ai, mi, si, ti)
            else:
                total += evaluate_gaussian_peak(xv, ai, mi, si)
        return total

    def _residuals(p: lmfit.Parameters) -> np.ndarray:
        return y_fit - _eval_sum(p, x_fit)

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"invalid value encountered in sqrt",
                category=RuntimeWarning,
                module=r"lmfit\.minimizer",
            )
            res = lmfit.minimize(_residuals, params, method="least_squares", max_nfev=min(750, 140 * k_comp + 220))
    except Exception:
        return None

    if not math.isfinite(float(res.chisqr)):
        return None

    p_opt = res.params
    fitted = _eval_sum(p_opt, x_fit)
    resid = y_fit - fitted
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y_fit - np.mean(y_fit)) ** 2))
    r_sq = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    n_pts = len(x_fit)
    n_params = (4 if shape == "emg" else 3) * k_comp
    dof = max(1, n_pts - n_params)
    rmsd = math.sqrt(ss_res / max(1, n_pts))
    aicc, bic = _compute_info_criteria(ss_res, n_pts, n_params)

    comps: list[dict[str, Any]] = []
    bound_hits: list[str] = []
    for i in range(k_comp):
        ai = float(p_opt[f"a_{i}"].value)
        mi = float(p_opt[f"mu_{i}"].value)
        si = float(p_opt[f"sig_{i}"].value)
        ti = float(p_opt[f"tau_{i}"].value) if shape == "emg" else 0.0
        if si <= sig_min * 1.02 or si >= sig_max * 0.98:
            bound_hits.append(f"sigma_{i}")
        if shape == "emg" and ti >= tau_max * 0.98:
            bound_hits.append(f"tau_{i}")
        comp_y = evaluate_emg_peak(x_fit, ai, mi, si, ti) if shape == "emg" else evaluate_gaussian_peak(x_fit, ai, mi, si)
        comps.append(
            {
                "area": ai,
                "mu": mi,
                "sigma": si,
                "tau": ti,
                "is_shoulder": bool(seeds[i].get("is_shoulder", False)),
                "y_fit": comp_y,
            }
        )

    comps.sort(key=lambda c: float(x_fit[int(np.argmax(c["y_fit"]))]))
    return {
        "shape": shape,
        "n_params": n_params,
        "dof": dof,
        "r_squared": r_sq,
        "reduced_chi_squared": ss_res / dof,
        "rmsd": rmsd,
        "aicc": aicc,
        "bic": bic,
        "converged": bool(res.success),
        "boundary_hits": bound_hits,
        "fitted": fitted,
        "residuals": resid,
        "components": comps,
    }


def _find_shoulder_seed(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    base_fit: dict[str, Any],
    dx: float,
    noise_sigma: float,
    is_non_uniform: bool = False,
) -> dict[str, float] | None:
    """Detect a single high-confidence unresolved shoulder from positive fit residuals or -d²y/dx² inflection."""
    y_max = max(float(np.max(y_fit)), 1e-6)
    existing_centers = [float(x_fit[int(np.argmax(c["y_fit"]))]) for c in base_fit["components"]]
    existing_sigmas = [float(c["sigma"]) for c in base_fit["components"]]
    min_sep = max(3.0 * dx, 0.35 * float(np.median(existing_sigmas)) if existing_sigmas else 0.25)

    # Resample onto a uniform physical grid if spacing is non-uniform before Savitzky-Golay differentiation!
    if is_non_uniform:
        n_u = int(np.clip(round(float(x_fit[-1] - x_fit[0]) / max(dx, 1e-6)) + 1, 25, 2000))
        x_s = np.linspace(float(x_fit[0]), float(x_fit[-1]), n_u)
        y_s = np.interp(x_s, x_fit, y_fit)
        r_s = np.interp(x_s, x_fit, base_fit["residuals"])
        dx_s = float(x_s[1] - x_s[0])
    else:
        x_s, y_s, r_s, dx_s = x_fit, y_fit, base_fit["residuals"], dx

    win = max(5, int(round(0.14 / max(dx_s, 1e-6))))
    if win % 2 == 0:
        win += 1
    win = min(win, len(x_s) if len(x_s) % 2 == 1 else len(x_s) - 1)
    resid_s = signal.savgol_filter(r_s, window_length=win, polyorder=min(2, win - 2)) if win >= 5 else r_s

    cand_thresh = max(0.03 * y_max, 4.0 * noise_sigma)
    r_peaks, _ = signal.find_peaks(resid_s, height=cand_thresh, distance=max(3, int(round(min_sep / max(dx_s, 1e-6)))))

    best_idx: int | None = None
    best_score = 0.0
    for idx in r_peaks:
        cx = float(x_s[idx])
        if float(y_s[idx]) < 0.03 * y_max:
            continue
        if any(abs(cx - ex) < min_sep for ex in existing_centers):
            continue
        score = float(resid_s[idx])
        if score > best_score:
            best_score = score
            best_idx = int(idx)

    if best_idx is None and win >= 5 and len(x_s) >= win + 4:
        d2_win = max(win, 7)
        if d2_win % 2 == 0:
            d2_win += 1
        d2_win = min(d2_win, len(x_s) if len(x_s) % 2 == 1 else len(x_s) - 1)
        if d2_win >= 5:
            d2 = signal.savgol_filter(y_s, window_length=d2_win, polyorder=3, deriv=2, delta=dx_s)
            neg_d2 = -d2
            nd2_max = float(np.max(neg_d2))
            if nd2_max > 1e-6:
                d2_pks, _ = signal.find_peaks(neg_d2, height=0.06 * nd2_max, prominence=0.04 * nd2_max)
                for idx in d2_pks:
                    cx = float(x_s[idx])
                    if float(y_s[idx]) < 0.05 * y_max:
                        continue
                    if any(abs(cx - ex) < max(min_sep * 1.15, 0.30) for ex in existing_centers):
                        continue
                    if float(resid_s[idx]) > max(0.015 * y_max, 2.0 * noise_sigma):
                        best_idx = int(idx)
                        break

    if best_idx is None:
        return None

    sig_est = float(np.median(existing_sigmas)) * 0.9 if existing_sigmas else max(0.2, 4.0 * dx_s)
    h_est = max(float(resid_s[best_idx]), 0.05 * y_max)
    return {
        "mu": float(x_s[best_idx]),
        "sigma": sig_est,
        "tau": 0.15 * sig_est,
        "area": h_est * sig_est * _SQRT2PI,
        "mu_pad": max(2.2 * sig_est, 0.45),
        "is_shoulder": True,
    }


def _compute_adjacent_resolutions(peaks: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    """Attach USP half-height resolution R_s = 1.18 * ΔV_R / (FWHM_1 + FWHM_2) between adjacent peaks."""
    if len(peaks) < 2:
        for pk in peaks:
            pk["resolution_to_prev"] = None
        return None, None

    peaks[0]["resolution_to_prev"] = None
    all_rs: list[float] = []
    monomer_adj_rs: list[float] = []
    for i in range(1, len(peaks)):
        prev_pk = peaks[i - 1]
        cur_pk = peaks[i]
        d_vr = abs(float(cur_pk["retention_x"]) - float(prev_pk["retention_x"]))
        denom = max(float(prev_pk["fwhm"]) + float(cur_pk["fwhm"]), 1e-6)
        rs = round(1.18 * d_vr / denom, 3)
        cur_pk["resolution_to_prev"] = rs
        all_rs.append(rs)
        if prev_pk.get("species") == "Monomer" or cur_pk.get("species") == "Monomer":
            monomer_adj_rs.append(rs)
    return (min(all_rs) if all_rs else None), (min(monomer_adj_rs) if monomer_adj_rs else None)


def integrate_sec_chromatogram(
    x: list[float] | np.ndarray,
    signal_uv: list[float] | np.ndarray,
    *,
    sample_id: str = "SEC_Sample_1",
    well: str | None = None,
    x_unit: str = "mL",
    y_unit: str = "mAU",
    monomer_target_x: float | None = None,
    void_volume_x: float | None = None,
    salt_cutoff_x: float | None = None,
    baseline_mode: Literal["asls", "linear"] = "asls",
    deconvolution_mode: Literal["auto", "emg", "gaussian", "perpendicular"] = "auto",
    baseline_lam: float = 1e6,
    min_peak_rel_height: float = 0.008,
    censored_observations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Perform baseline correction, EMG/Gaussian peak deconvolution, and HMW/Monomer/LMW purity QC."""
    if baseline_mode not in ("asls", "linear"):
        raise ValueError(f"Invalid baseline_mode `{baseline_mode}`; expected 'asls' or 'linear'.")
    if deconvolution_mode not in ("auto", "emg", "gaussian", "perpendicular"):
        raise ValueError(
            f"Invalid deconvolution_mode `{deconvolution_mode}`; expected 'auto', 'emg', 'gaussian', or 'perpendicular'."
        )
    for name, val in (
        ("monomer_target_x", monomer_target_x),
        ("void_volume_x", void_volume_x),
        ("salt_cutoff_x", salt_cutoff_x),
    ):
        if val is not None and not math.isfinite(float(val)):
            raise ValueError(f"{name} must be finite (got {val}).")

    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(signal_uv, dtype=float)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or len(x_arr) != len(y_arr):
        raise ValueError(f"SEC trace `{sample_id}` has mismatched x and signal array lengths.")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError(f"SEC trace `{sample_id}` contains NaN or Inf values.")
    order = np.argsort(x_arr, kind="mergesort")
    x_arr = x_arr[order]
    y_arr = y_arr[order]
    if len(x_arr) < 15:
        raise ValueError(f"SEC trace `{sample_id}` requires at least 15 points (got {len(x_arr)}).")
    diffs = np.diff(x_arr)
    if np.any(diffs <= 0.0):
        raise ValueError(f"SEC trace `{sample_id}` contains duplicate or non-monotonic x coordinates.")

    x_span = float(x_arr[-1] - x_arr[0])
    if salt_cutoff_x is not None:
        valid_mask = x_arr <= float(salt_cutoff_x)
        if int(np.sum(valid_mask)) < 10:
            raise ValueError(
                f"salt_cutoff_x={salt_cutoff_x} leaves fewer than 10 points ({int(np.sum(valid_mask))}) in [{x_arr[0]:.2f}, {x_arr[-1]:.2f}]."
            )
    else:
        eff_salt_cutoff = float(x_arr[-1] - 0.05 * x_span)
        valid_mask = x_arr <= eff_salt_cutoff
        if int(np.sum(valid_mask)) < 10:
            valid_mask = np.ones_like(x_arr, dtype=bool)

    valid_indices = np.flatnonzero(valid_mask)
    max_valid_idx = int(valid_indices[-1]) if len(valid_indices) > 0 else len(x_arr) - 1

    # P1-1: Fit baseline strictly inside valid pre-salt region so post-salt buffer spikes NEVER pull baseline!
    x_fit = x_arr[: max_valid_idx + 1]
    y_raw_valid = y_arr[: max_valid_idx + 1]
    if baseline_mode == "linear":
        baseline = estimate_linear_baseline(x_arr, y_arr, max_idx=max_valid_idx)
    else:
        base_valid = estimate_asls_baseline(y_raw_valid, lam=baseline_lam, p=0.015, n_iter=12, x=x_fit)
        baseline = np.empty_like(y_arr, dtype=float)
        baseline[: max_valid_idx + 1] = base_valid
        if max_valid_idx < len(x_arr) - 1:
            # Linearly extend baseline endpoint smoothly across excluded post-salt tail
            tail_slope = (
                (base_valid[-1] - base_valid[-2]) / max(float(x_fit[-1] - x_fit[-2]), 1e-9)
                if len(base_valid) >= 2
                else 0.0
            )
            baseline[max_valid_idx + 1 :] = base_valid[-1] + tail_slope * (x_arr[max_valid_idx + 1 :] - x_fit[-1])

    signed_corr = y_arr - baseline
    y_corr = np.maximum(0.0, signed_corr)
    y_fit = y_corr[: max_valid_idx + 1]
    clipped_neg_area = float(integrate.trapezoid(np.maximum(0.0, -signed_corr[: max_valid_idx + 1]), x_fit))

    dx_valid = np.diff(x_fit)
    dx = max(1e-6, float(np.median(dx_valid)))
    is_non_uniform = bool(float(np.max(dx_valid)) / max(float(np.min(dx_valid)), 1e-12) > 1.05)

    # P1-3: Uniform physical grid before Savitzky-Golay smoothing & peak finding when x spacing is irregular
    if is_non_uniform:
        n_u = int(np.clip(round(float(x_fit[-1] - x_fit[0]) / dx) + 1, 25, 2000))
        x_find = np.linspace(float(x_fit[0]), float(x_fit[-1]), n_u)
        y_find_in = np.interp(x_find, x_fit, y_fit)
        dx_find = float(x_find[1] - x_find[0])
    else:
        x_find, y_find_in, dx_find = x_fit, y_fit, dx

    smooth_win = max(5, int(round(0.15 / max(dx_find, 1e-6))))
    if smooth_win % 2 == 0:
        smooth_win += 1
    smooth_win = min(smooth_win, len(x_find) if len(x_find) % 2 == 1 else len(x_find) - 1)
    y_find = (
        signal.savgol_filter(y_find_in, window_length=smooth_win, polyorder=min(3, smooth_win - 2))
        if smooth_win >= 5
        else y_find_in
    )

    peak_max = float(np.max(y_find))
    if peak_max <= 1e-6:
        raise ValueError(f"SEC chromatogram `{sample_id}` shows no detectable UV signal above baseline.")

    min_dist_pts = max(3, int(round(0.35 / max(dx_find, 1e-6))))
    raw_peak_idx, _ = signal.find_peaks(
        y_find,
        height=peak_max * min_peak_rel_height,
        prominence=peak_max * max(0.005, min_peak_rel_height * 0.7),
        distance=min_dist_pts,
    )
    if len(raw_peak_idx) == 0:
        raw_peak_idx = np.array([int(np.argmax(y_find))], dtype=int)

    if is_non_uniform:
        mapped = [int(np.argmin(np.abs(x_fit - float(x_find[i])))) for i in raw_peak_idx]
        peak_idx = np.unique(np.asarray(mapped, dtype=int))
    else:
        peak_idx = raw_peak_idx

    perp_peaks, salt_clamped = _find_peak_bounds_and_metrics(x_arr, y_corr, peak_idx, max_idx=max_valid_idx)
    if not perp_peaks:
        raise ValueError(f"Failed to integrate any chromatographic peaks for `{sample_id}`.")

    if len(y_find_in) >= 10:
        d2_noise = np.diff(y_find_in, n=2)
        noise_sigma = max(float(np.median(np.abs(d2_noise))) * 1.4826 / math.sqrt(6.0), 1e-5 * peak_max)
    else:
        noise_sigma = 1e-4 * peak_max

    # --- Optional Parametric EMG / Gaussian Deconvolution + Unresolved Shoulder Discovery ---
    deconv_fit: dict[str, Any] | None = None
    active_method: Literal["emg_deconvolution", "gaussian_deconvolution", "perpendicular_drop"] = "perpendicular_drop"
    shoulders_resolved = 0
    deconv_non_converged = False

    if deconvolution_mode != "perpendicular" and len(perp_peaks) <= 6:
        init_seeds = [
            {
                "mu": float(pk["retention_x"]),
                "sigma": max(float(pk["fwhm"]) / 2.355, 1.5 * dx),
                "tau": max(0.0, float(pk["fwhm"]) * 0.12),
                "area": float(pk["area"]),
                "mu_pad": max(float(pk["fwhm"]) * 1.5, 0.35),
                "is_shoulder": False,
            }
            for pk in perp_peaks
        ]

        emg_fit = (
            _fit_parametric_components(x_fit, y_fit, init_seeds, shape="emg", dx=dx)
            if deconvolution_mode in ("auto", "emg")
            else None
        )
        gauss_fit = (
            _fit_parametric_components(x_fit, y_fit, init_seeds, shape="gaussian", dx=dx)
            if deconvolution_mode in ("auto", "gaussian")
            else None
        )

        # Iterative unresolved shoulder discovery (up to 2 shoulders, strictly requiring optimizer convergence!)
        base_for_shoulder = (
            emg_fit
            if (emg_fit is not None and emg_fit["converged"] and deconvolution_mode in ("auto", "emg"))
            else (gauss_fit if (gauss_fit is not None and gauss_fit["converged"]) else None)
        )
        if base_for_shoulder is not None and len(init_seeds) < 6:
            cur_fit = base_for_shoulder
            cur_shape: Literal["emg", "gaussian"] = cur_fit["shape"]
            for _ in range(2):
                if len(cur_fit["components"]) >= 6:
                    break
                sh_seed = _find_shoulder_seed(x_fit, y_fit, cur_fit, dx, noise_sigma, is_non_uniform=is_non_uniform)
                if sh_seed is None:
                    break
                expanded_seeds = [
                    {
                        "mu": float(c["mu"]),
                        "sigma": float(c["sigma"]),
                        "tau": float(c["tau"]),
                        "area": float(c["area"]),
                        "mu_pad": max(2.2 * float(c["sigma"]), 0.45),
                        "is_shoulder": bool(c["is_shoulder"]),
                    }
                    for c in cur_fit["components"]
                ] + [sh_seed]
                cand_fit = _fit_parametric_components(x_fit, y_fit, expanded_seeds, shape=cur_shape, dx=dx)
                if cand_fit is None or not cand_fit["converged"]:
                    break
                cand_areas = [c["area"] for c in cand_fit["components"]]
                tot_cand = max(sum(cand_areas), 1e-12)
                min_area_frac = min(a / tot_cand for a in cand_areas)
                min_comp_height = min(float(np.max(c["y_fit"])) for c in cand_fit["components"])
                centers_sorted = [float(x_fit[int(np.argmax(c["y_fit"]))]) for c in cand_fit["components"]]
                sigs_sorted = [float(c["sigma"]) for c in cand_fit["components"]]
                well_separated = all(
                    (centers_sorted[j + 1] - centers_sorted[j]) >= 0.25 * (sigs_sorted[j] + sigs_sorted[j + 1])
                    for j in range(len(centers_sorted) - 1)
                )
                rmsd_drop_pct = 100.0 * (cur_fit["rmsd"] - cand_fit["rmsd"]) / max(cur_fit["rmsd"], 1e-12)
                delta_aicc = cur_fit["aicc"] - cand_fit["aicc"]
                if (
                    delta_aicc >= 15.0
                    and rmsd_drop_pct >= 25.0
                    and min_area_frac >= 0.015
                    and min_comp_height >= 5.0 * noise_sigma
                    and well_separated
                ):
                    cur_fit = cand_fit
                    shoulders_resolved += 1
                else:
                    break
            if cur_shape == "emg":
                emg_fit = cur_fit
            else:
                gauss_fit = cur_fit

        # P1-5: Require `converged == True` for auto model selection; warn loudly if forced mode failed convergence
        if deconvolution_mode == "emg":
            if emg_fit is not None and emg_fit["converged"] and emg_fit["r_squared"] >= 0.85:
                deconv_fit = emg_fit
                active_method = "emg_deconvolution"
            else:
                deconv_non_converged = True
        elif deconvolution_mode == "gaussian":
            if gauss_fit is not None and gauss_fit["converged"] and gauss_fit["r_squared"] >= 0.85:
                deconv_fit = gauss_fit
                active_method = "gaussian_deconvolution"
            else:
                deconv_non_converged = True
        else:
            emg_ok = emg_fit is not None and emg_fit["converged"] and emg_fit["r_squared"] >= 0.94
            gauss_ok = gauss_fit is not None and gauss_fit["converged"] and gauss_fit["r_squared"] >= 0.94
            if emg_ok and emg_fit is not None:
                if (
                    gauss_ok
                    and gauss_fit is not None
                    and len(gauss_fit["components"]) == len(emg_fit["components"])
                    and (gauss_fit["aicc"] - emg_fit["aicc"]) < 10.0
                ):
                    deconv_fit = gauss_fit
                    active_method = "gaussian_deconvolution"
                else:
                    deconv_fit = emg_fit
                    active_method = "emg_deconvolution"
            elif gauss_ok and gauss_fit is not None:
                deconv_fit = gauss_fit
                active_method = "gaussian_deconvolution"

    # Build final peak list from active method
    peaks: list[dict[str, Any]]
    component_traces: list[dict[str, Any]] = []
    fitted_full = np.zeros_like(x_arr, dtype=float)
    residuals_full = np.zeros_like(x_arr, dtype=float)
    tail_truncated_species: list[str] = []

    if deconv_fit is not None:
        peaks = []
        fitted_full[: max_valid_idx + 1] = deconv_fit["fitted"]
        residuals_full[: max_valid_idx + 1] = deconv_fit["residuals"]
        for c in deconv_fit["components"]:
            comp_y = c["y_fit"]
            h_max = float(np.max(comp_y))
            if h_max <= 1e-9:
                continue
            above = np.flatnonzero(comp_y >= 0.005 * h_max)
            lb = int(above[0]) if len(above) else 0
            rb = int(above[-1]) if len(above) else len(x_fit) - 1
            if rb <= lb:
                continue
            # P1-6: Never silently extrapolate past truncation boundary! Only use analytical integral when >=98% lies inside window.
            obs_area = float(integrate.trapezoid(comp_y, x_fit))
            ana_area = float(c["area"])
            is_trunc = obs_area < 0.98 * ana_area
            eff_area = obs_area if is_trunc else ana_area
            m = _measure_profile_metrics(x_fit, comp_y, lb, rb)
            m["area"] = round(eff_area, 5)
            m["obs_area"] = round(obs_area, 5)
            m["mu"] = round(float(c["mu"]), 4)
            m["sigma"] = round(float(c["sigma"]), 4)
            m["tau"] = round(float(c["tau"]), 4)
            m["is_shoulder"] = bool(c["is_shoulder"])
            m["tail_truncated"] = is_trunc
            peaks.append(m)
            comp_full = np.zeros_like(x_arr, dtype=float)
            comp_full[: max_valid_idx + 1] = comp_y
            component_traces.append(
                {
                    "retention_x": m["retention_x"],
                    "mu": m["mu"],
                    "sigma": m["sigma"],
                    "tau": m["tau"],
                    "is_shoulder": m["is_shoulder"],
                    "y_fit": [round(float(v), 4) for v in comp_full],
                }
            )
        if not peaks:
            peaks = perp_peaks
            active_method = "perpendicular_drop"
            deconv_fit = None
            component_traces = []
    else:
        peaks = perp_peaks
        fitted_full[: max_valid_idx + 1] = y_fit
        residuals_full[:] = 0.0

    # P0-2: Monomer identity assignment with void-volume & earlier-peak ambiguity protection
    monomer_assignment_basis: Literal["target_x", "non_void_largest_peak", "largest_peak_heuristic"]
    monomer_identity_ambiguous = False
    if monomer_target_x is not None:
        monomer_idx = min(range(len(peaks)), key=lambda i: abs(peaks[i]["retention_x"] - float(monomer_target_x)))
        monomer_assignment_basis = "target_x"
    else:
        non_void_indices = [
            i
            for i, pk in enumerate(peaks)
            if void_volume_x is None or abs(float(pk["retention_x"]) - float(void_volume_x)) > 0.6
        ]
        if void_volume_x is not None and non_void_indices and len(non_void_indices) < len(peaks):
            monomer_idx = max(non_void_indices, key=lambda i: peaks[i]["area"])
            monomer_assignment_basis = "non_void_largest_peak"
        else:
            monomer_idx = max(range(len(peaks)), key=lambda i: peaks[i]["area"])
            monomer_assignment_basis = "largest_peak_heuristic"

    monomer_vr = peaks[monomer_idx]["retention_x"]
    total_area = sum(p["area"] for p in peaks)
    total_obs_peak_area = sum(float(p.get("obs_area", p["area"])) for p in peaks)

    # Check if largest peak elutes earlier than a substantial (>=20%) later peak without monomer_target_x (HMW > Monomer trap!)
    if monomer_target_x is None:
        later_major = [
            p for i, p in enumerate(peaks)
            if i != monomer_idx and p["retention_x"] > monomer_vr and (p["area"] / max(total_area, 1e-12)) >= 0.20
        ]
        at_void = void_volume_x is not None and abs(monomer_vr - float(void_volume_x)) <= 0.6
        if later_major or at_void:
            monomer_identity_ambiguous = True

    # P1-6: Honest positive-signal coverage (never force detected_area_fraction = 1.0 via max(..., total_area)!)
    positive_corr_area = float(integrate.trapezoid(y_fit, x_fit))
    signed_net_area = float(integrate.trapezoid(signed_corr[: max_valid_idx + 1], x_fit))
    detected_area_fraction = (
        min(1.0, total_obs_peak_area / max(positive_corr_area, 1e-12))
        if positive_corr_area > 1e-12
        else 1.0
    )

    hmw_area = 0.0
    monomer_area = 0.0
    lmw_area = 0.0
    void_peak_detected = False

    for i, pk in enumerate(peaks):
        pct = 100.0 * pk["area"] / max(total_area, 1e-12)
        pk["area_pct"] = round(pct, 3)
        if i == monomer_idx:
            pk["species"] = "Monomer"
            monomer_area += pk["area"]
        elif pk["retention_x"] < monomer_vr:
            pk["species"] = "HMW"
            hmw_area += pk["area"]
        else:
            pk["species"] = "LMW"
            lmw_area += pk["area"]
        if pk["species"] == "HMW" and void_volume_x is not None and abs(pk["retention_x"] - float(void_volume_x)) <= 0.6:
            void_peak_detected = True
            pk["void_volume_flag"] = True
        if pk.get("tail_truncated"):
            tail_truncated_species.append(pk["species"])
        if i < len(component_traces):
            component_traces[i]["species"] = pk["species"]
            component_traces[i]["area_pct"] = pk["area_pct"]
            component_traces[i]["label"] = (
                f"{pk['species']}{' (shoulder)' if pk.get('is_shoulder') else ''} {pk['retention_x']:.2f}"
            )

    min_adj_rs, monomer_adj_rs = _compute_adjacent_resolutions(peaks)

    hmw_pct = 100.0 * hmw_area / max(total_area, 1e-12)
    monomer_pct = 100.0 * monomer_area / max(total_area, 1e-12)
    lmw_pct = 100.0 * lmw_area / max(total_area, 1e-12)
    monomer_peak = peaks[monomer_idx]
    # P1-1: Measure baseline drift strictly across the valid pre-salt chromatogram window!
    baseline_drift = float(abs(baseline[max_valid_idx] - baseline[0]))

    perp_tot = max(sum(p["area"] for p in perp_peaks), 1e-12)
    perp_mono_i = (
        min(range(len(perp_peaks)), key=lambda i: abs(perp_peaks[i]["retention_x"] - monomer_vr))
        if perp_peaks
        else 0
    )
    perp_mono_pct = round(100.0 * perp_peaks[perp_mono_i]["area"] / perp_tot, 2) if perp_peaks else round(monomer_pct, 2)

    # --- Industrial SEC Chromatography QC Alarms ---
    qc_alarms: list[dict[str, Any]] = []
    if monomer_identity_ambiguous:
        qc_alarms.append(
            {
                "code": "MONOMER_IDENTITY_UNVERIFIED",
                "severity": "FAIL" if (void_volume_x is not None and abs(monomer_vr - float(void_volume_x)) <= 0.6) else "WARN",
                "metric": f"Assigned peak at V_R={monomer_vr:.2f} {x_unit} without monomer_target_x",
                "threshold": "Provide monomer_target_x when major earlier/void peaks exist",
                "message": (
                    "Largest-area peak elutes earlier than another substantial (>=20%) species or sits near V_0; "
                    "an HMW aggregate may be misassigned as monomer. Supply calibrated `monomer_target_x`."
                ),
            }
        )
    if monomer_pct < 95.0:
        qc_alarms.append(
            {
                "code": "LOW_MONOMER_PURITY",
                "severity": "FAIL" if monomer_pct < 85.0 else "WARN",
                "metric": f"Monomer = {monomer_pct:.2f}%",
                "threshold": ">= 95.0% PASS | 85-95% WARN | < 85% FAIL",
                "message": f"Monomer purity ({monomer_pct:.2f}%) is below 95% biotherapeutic release target.",
            }
        )
    if hmw_pct > 5.0:
        qc_alarms.append(
            {
                "code": "HIGH_AGGREGATION",
                "severity": "FAIL" if hmw_pct > 15.0 else "WARN",
                "metric": f"HMW = {hmw_pct:.2f}%",
                "threshold": "<= 5.0% HMW aggregates",
                "message": f"Elevated HMW aggregate content ({hmw_pct:.2f}%). Check surface hydrophobic patches or buffer formulation.",
            }
        )
    if lmw_pct > 5.0:
        qc_alarms.append(
            {
                "code": "HIGH_FRAGMENTATION",
                "severity": "WARN",
                "metric": f"LMW = {lmw_pct:.2f}%",
                "threshold": "<= 5.0% LMW fragments",
                "message": f"Elevated LMW species ({lmw_pct:.2f}%), indicating proteolytic clipping or partial degradation.",
            }
        )
    if void_peak_detected:
        qc_alarms.append(
            {
                "code": "VOID_VOLUME_AGGREGATE",
                "severity": "WARN",
                "metric": f"Peak near V_0={void_volume_x} {x_unit}",
                "threshold": "No void-volume soluble aggregates",
                "message": "Soluble high-order aggregate eluting near column void volume (V_0).",
            }
        )
    if monomer_adj_rs is not None and monomer_adj_rs < 1.5:
        qc_alarms.append(
            {
                "code": "LOW_PEAK_RESOLUTION",
                "severity": "WARN",
                "metric": f"R_s = {monomer_adj_rs:.2f} (USP)",
                "threshold": "R_s >= 1.50 (baseline separation)",
                "message": (
                    f"Adjacent species overlap monomer peak (USP R_s = {monomer_adj_rs:.2f} < 1.50). "
                    + (
                        f"EMG deconvolution resolved {shoulders_resolved} hidden shoulder(s) "
                        f"(Monomer={monomer_pct:.1f}% vs {perp_mono_pct:.1f}% perpendicular drop)."
                        if shoulders_resolved > 0
                        else "Quantified via parametric peak deconvolution; consider higher-resolution SEC column or slower flow."
                    )
                ),
            }
        )
    if monomer_peak["usp_tailing_factor"] > 1.8:
        qc_alarms.append(
            {
                "code": "ASYMMETRIC_PEAK",
                "severity": "WARN",
                "metric": f"USP T_f = {monomer_peak['usp_tailing_factor']:.2f}",
                "threshold": "0.90 <= T_f <= 1.80",
                "message": "Monomer peak exhibits significant tailing (>1.8), suggesting secondary column interaction or fouling.",
            }
        )
    if (
        monomer_peak["usp_tailing_factor"] < 0.90
        or monomer_peak["front_half_ratio"] > 1.25
        or (
            perp_peaks
            and (
                perp_peaks[perp_mono_i]["usp_tailing_factor"] < 0.90
                or perp_peaks[perp_mono_i]["front_half_ratio"] > 1.25
            )
        )
    ):
        raw_front_ratio = (
            perp_peaks[perp_mono_i]["front_half_ratio"]
            if perp_peaks
            else monomer_peak["front_half_ratio"]
        )
        qc_alarms.append(
            {
                "code": "PEAK_FRONTING",
                "severity": "WARN",
                "metric": f"USP T_f = {monomer_peak['usp_tailing_factor']:.2f}, raw lead/trail FWHM = {raw_front_ratio:.2f}",
                "threshold": "T_f >= 0.90 & lead/trail <= 1.25",
                "message": (
                    f"Composite monomer trace exhibited leading-edge fronting; EMG deconvolution resolved "
                    f"{shoulders_resolved} overlapping HMW shoulder(s)."
                    if shoulders_resolved > 0
                    else (
                        "Composite monomer trace showed leading-edge asymmetry from an adjacent HMW species "
                        "separated by parametric peak deconvolution."
                        if (deconv_fit is not None and len(peaks) > 1 and monomer_peak["front_half_ratio"] <= 1.25 and monomer_peak["usp_tailing_factor"] >= 0.90)
                        else "Monomer peak exhibits fronting or an asymmetric leading edge, consistent with an unresolved HMW dimer/aggregate shoulder co-eluting into the monomer peak."
                    )
                ),
            }
        )
    if monomer_peak["theoretical_plates"] < 1000.0:
        qc_alarms.append(
            {
                "code": "LOW_COLUMN_EFFICIENCY",
                "severity": "WARN",
                "metric": f"N = {monomer_peak['theoretical_plates']:.0f} plates",
                "threshold": "N >= 1000 theoretical plates (protein SEC)",
                "message": "Monomer peak theoretical plate count N < 1000; verify column packing, injection volume, or dead volume.",
            }
        )
    if deconv_non_converged:
        qc_alarms.append(
            {
                "code": "DECONVOLUTION_NON_CONVERGED",
                "severity": "WARN",
                "metric": f"Requested `{deconvolution_mode}` did not converge cleanly",
                "threshold": "Converged NLLS fit (R^2 >= 0.85)",
                "message": "Parametric peak deconvolution did not converge; fell back to perpendicular-drop integration.",
            }
        )
    if deconv_fit is not None and deconv_fit.get("boundary_hits"):
        qc_alarms.append(
            {
                "code": "PEAK_MODEL_BOUND_HIT",
                "severity": "WARN",
                "metric": f"Active bounds: {', '.join(deconv_fit['boundary_hits'])}",
                "threshold": "Peak widths & tailing strictly interior to model bounds",
                "message": "One or more peak width/tailing parameters hit optimizer limits; inspect extreme peak width or severe tailing.",
            }
        )
    if salt_clamped:
        qc_alarms.append(
            {
                "code": "SALT_FRONT_CLAMPED",
                "severity": "WARN",
                "metric": f"Clamped at x={x_arr[max_valid_idx]:.2f} {x_unit}",
                "threshold": "Baseline return before salt cutoff",
                "message": "Right integration boundary was clamped at `salt_cutoff_x` to prevent post-column buffer/salt integration.",
            }
        )
    if detected_area_fraction < 0.96:
        qc_alarms.append(
            {
                "code": "UNINTEGRATED_SIGNAL_AREA",
                "severity": "WARN",
                "metric": f"Detected peaks capture {detected_area_fraction * 100:.1f}% of positive chromatogram area",
                "threshold": ">= 96.0% positive chromatogram area captured",
                "message": (
                    "Substantial UV280 area lies outside detected peaks (broad baseline-elevated smear or sub-threshold "
                    "species); purity % is normalized to detected peaks only."
                ),
            }
        )
    if baseline_drift > 0.15 * peak_max:
        qc_alarms.append(
            {
                "code": "BASELINE_DRIFT",
                "severity": "WARN",
                "metric": f"Drift = {baseline_drift:.2f} {y_unit}",
                "threshold": "<= 15% of max peak height",
                "message": f"Substantial UV baseline drift corrected via {baseline_mode.upper()}; verify mobile-phase equilibration.",
            }
        )
    boundary_truncated = list(dict.fromkeys(tail_truncated_species))
    for pk in peaks:
        if (
            (pk["start_idx"] == 0 and y_corr[0] > 0.05 * pk["height"])
            or (pk["end_idx"] == max_valid_idx and y_corr[max_valid_idx] > 0.05 * pk["height"])
        ) and pk["species"] not in boundary_truncated:
            boundary_truncated.append(pk["species"])
    if (not boundary_truncated) and (y_corr[0] > 0.05 * peak_max or y_corr[max_valid_idx] > 0.05 * peak_max):
        boundary_truncated.append("TraceEdge")
    if boundary_truncated:
        qc_alarms.append(
            {
                "code": "BOUNDARY_TRUNCATED_PEAK",
                "severity": "WARN",
                "metric": f"Truncated species: {', '.join(boundary_truncated)}",
                "threshold": "Peaks return to baseline within trace bounds",
                "message": "Chromatogram signal is elevated at trace boundary before returning to baseline; area % may be censored.",
            }
        )
    cens_obs = list(censored_observations or [])
    if cens_obs:
        n_right_c = sum(1 for o in cens_obs if o.get("direction") == "right")
        qc_alarms.append(
            {
                "code": "CENSORED_OBSERVATIONS_PRESENT",
                "severity": "FAIL" if n_right_c > 0 else "WARN",
                "metric": f"{len(cens_obs)} censored UV point(s) (right={n_right_c})",
                "threshold": "0 censored/saturated detector points",
                "message": (
                    f"{len(cens_obs)} censored/saturated chromatogram point(s) were detected; "
                    "peak clipping invalidates monomer/HMW area percentage quantification."
                ),
            }
        )
    if not qc_alarms:
        rs_txt = f", R_s={monomer_adj_rs:.2f}" if monomer_adj_rs is not None else ""
        qc_alarms.append(
            {
                "code": "SEC_PURITY_OK",
                "severity": "PASS",
                "metric": (
                    f"Monomer={monomer_pct:.2f}%, T_f={monomer_peak['usp_tailing_factor']:.2f}, "
                    f"N={monomer_peak['theoretical_plates']:.0f}{rs_txt}"
                ),
                "threshold": "Monomer >= 95%, HMW <= 5%, 0.90 <= T_f <= 1.80, N >= 1000, R_s >= 1.5",
                "message": "High-purity monodisperse monomer profile passing all SEC-HPLC chromatography QC criteria.",
            }
        )

    sevs = {a["severity"] for a in qc_alarms}
    qc_status = "FAIL" if "FAIL" in sevs else ("WARN" if "WARN" in sevs else "PASS")

    deconv_meta = (
        {
            "method": active_method,
            "r_squared": round(float(deconv_fit["r_squared"]), 6),
            "rmsd": round(float(deconv_fit["rmsd"]), 4),
            "reduced_chi_squared": round(float(deconv_fit["reduced_chi_squared"]), 5),
            "aicc": round(float(deconv_fit["aicc"]), 2),
            "bic": round(float(deconv_fit["bic"]), 2),
            "converged": bool(deconv_fit["converged"]),
            "boundary_hits": list(deconv_fit.get("boundary_hits") or []),
            "n_components": len(deconv_fit["components"]),
            "shoulders_resolved": shoulders_resolved,
            "perpendicular_monomer_pct": perp_mono_pct,
        }
        if deconv_fit is not None
        else {
            "method": "perpendicular_drop",
            "r_squared": None,
            "rmsd": None,
            "reduced_chi_squared": None,
            "aicc": None,
            "bic": None,
            "converged": not deconv_non_converged,
            "boundary_hits": [],
            "n_components": len(peaks),
            "shoulders_resolved": 0,
            "perpendicular_monomer_pct": perp_mono_pct,
        }
    )

    return {
        "sample_id": sample_id,
        "well": well,
        "x_unit": x_unit,
        "y_unit": y_unit,
        "baseline_mode": baseline_mode,
        "integration_method": active_method,
        "summary": {
            "hmw_pct": round(hmw_pct, 3),
            "monomer_pct": round(monomer_pct, 3),
            "lmw_pct": round(lmw_pct, 3),
            "total_area": round(total_area, 4),
            "chromatogram_area": round(positive_corr_area, 4),
            "signed_net_area": round(signed_net_area, 4),
            "clipped_negative_area": round(clipped_neg_area, 4),
            "detected_area_fraction": round(detected_area_fraction, 4),
            "normalization_basis": "deconvolved_components_sum" if deconv_fit is not None else "detected_peaks_sum",
            "monomer_assignment_basis": monomer_assignment_basis,
            "monomer_retention_x": monomer_peak["retention_x"],
            "monomer_fwhm": monomer_peak["fwhm"],
            "monomer_tailing_factor": monomer_peak["usp_tailing_factor"],
            "monomer_theoretical_plates": monomer_peak["theoretical_plates"],
            "min_adjacent_resolution": min_adj_rs,
            "monomer_adjacent_resolution": monomer_adj_rs,
            "n_peaks": len(peaks),
            "shoulders_resolved": shoulders_resolved,
            "baseline_drift": round(baseline_drift, 4),
        },
        "deconvolution": deconv_meta,
        "peaks": peaks,
        "qc_status": qc_status,
        "qc_alarms": qc_alarms,
        "trace": {
            "x": [round(float(v), 4) for v in x_arr],
            "raw_signal": [round(float(v), 4) for v in y_arr],
            "baseline": [round(float(v), 4) for v in baseline],
            "corrected_signal": [round(float(v), 4) for v in y_corr],
            "fitted_signal": [round(float(v), 4) for v in fitted_full],
            "residuals": [round(float(v), 4) for v in residuals_full],
            "components": component_traces,
        },
    }


def fit_sec_batch(
    samples: list[dict[str, Any]],
    *,
    monomer_target_x: float | None = None,
    void_volume_x: float | None = None,
    salt_cutoff_x: float | None = None,
    baseline_mode: Literal["asls", "linear"] = "asls",
    deconvolution_mode: Literal["auto", "emg", "gaussian", "perpendicular"] = "auto",
) -> dict[str, Any]:
    """Integrate a batch of SEC-HPLC / FPLC chromatograms with EMG/Gaussian deconvolution and USP QC."""
    if not samples:
        raise ValueError("No SEC chromatogram samples provided.")

    results = [
        integrate_sec_chromatogram(
            s["x"],
            s["signal"],
            sample_id=str(s.get("sample_id") or f"SEC_{i}"),
            well=s.get("well"),
            x_unit=str(s.get("x_unit") or "mL"),
            y_unit=str(s.get("y_unit") or "mAU"),
            monomer_target_x=monomer_target_x,
            void_volume_x=void_volume_x,
            salt_cutoff_x=salt_cutoff_x,
            baseline_mode=baseline_mode,
            deconvolution_mode=deconvolution_mode,
            censored_observations=s.get("censored_observations"),
        )
        for i, s in enumerate(samples, start=1)
    ]

    pass_n = sum(1 for r in results if r["qc_status"] == "PASS")
    warn_n = sum(1 for r in results if r["qc_status"] == "WARN")
    fail_n = sum(1 for r in results if r["qc_status"] == "FAIL")

    return {
        "assay_type": "sec_hplc_purity",
        "model": f"{baseline_mode.upper()} baseline + EMG / Gaussian peak deconvolution ({deconvolution_mode})",
        "baseline_mode": baseline_mode,
        "deconvolution_mode": deconvolution_mode,
        "n_samples": len(results),
        "qc_summary": {"PASS": pass_n, "WARN": warn_n, "FAIL": fail_n},
        "samples": results,
    }
