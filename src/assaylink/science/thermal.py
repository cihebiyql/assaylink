"""Clean-room SciPy / lmfit nanoDSF & DSF thermal unfolding engine.

Capabilities:
  - Dual-wavelength 350/330 nm ratio computation or precomputed thermal signal ingestion.
  - Savitzky-Golay smoothing and analytical first derivative (dR/dT) for model-free T_m detection.
  - Sloping-baseline two-state Boltzmann unfolding fit via `lmfit` using overflow-safe `scipy.special.expit`:
      y(T) = (y_N + m_N * (T - T_m)) * (1 - f_U(T)) + (y_U + m_U * (T - T_m)) * f_U(T)
      f_U(T) = 1 / (1 + exp(-(T - T_m) / k))
  - Exact 95% Student-t CIs for T_m and T_onset (temperature where fitted unfolded fraction f_U reaches onset_fraction, default 1%).
  - Automated thermal QC alarms (low transition SNR, boundary proximity, bimodal/multi-domain derivative peaks, poor fit).
"""

from __future__ import annotations

import math
from typing import Any

import lmfit
import numpy as np
from scipy import signal, special, stats


def evaluate_boltzmann_two_state(
    temp_c: np.ndarray,
    tm: float,
    k_slope: float,
    y_n: float,
    m_n: float,
    y_u: float,
    m_u: float,
) -> np.ndarray:
    """Evaluate two-state Boltzmann unfolding curve with linear native/unfolded baselines."""
    t = np.asarray(temp_c, dtype=float)
    dt = t - tm
    f_u = special.expit(dt / max(k_slope, 1e-4))
    return (y_n + m_n * dt) * (1.0 - f_u) + (y_u + m_u * dt) * f_u


def _savgol_smooth_and_deriv(temp_c: np.ndarray, ratio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply Savitzky-Golay smoothing and first-derivative dR/dT on sorted thermal trace."""
    n = len(temp_c)
    if n < 7:
        grad = np.gradient(ratio, temp_c)
        return ratio.copy(), grad

    dt_med = float(np.median(np.diff(temp_c)))
    if dt_med <= 0:
        dt_med = 0.5
    # Window spanning ~4.5 °C, odd, within [5, n]
    win = int(round(4.5 / dt_med))
    win = max(5, min(win, n if n % 2 == 1 else n - 1))
    if win % 2 == 0:
        win = max(5, win - 1)
    poly = min(3, win - 2)

    smooth = signal.savgol_filter(ratio, window_length=win, polyorder=poly, deriv=0)
    # Check grid uniformity; use savgol deriv=1 on uniform grid else gradient of smoothed trace
    diffs = np.diff(temp_c)
    if np.max(np.abs(diffs - dt_med)) <= 0.15 * dt_med:
        deriv = signal.savgol_filter(ratio, window_length=win, polyorder=poly, deriv=1, delta=dt_med)
    else:
        deriv = np.gradient(smooth, temp_c)
    return np.asarray(smooth, dtype=float), np.asarray(deriv, dtype=float)


def fit_single_thermal_curve(
    temperature_c: list[float] | np.ndarray,
    ratio: list[float] | np.ndarray,
    *,
    sample_id: str = "Sample_1",
    well: str | None = None,
    onset_fraction: float = 0.01,
    f350: list[float] | None = None,
    f330: list[float] | None = None,
) -> dict[str, Any]:
    """Fit a single nanoDSF / DSF thermal unfolding trace with derivative + two-state Boltzmann NLLS."""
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

    smooth, deriv = _savgol_smooth_and_deriv(t, y)

    # Trim edge artifacts (5% from each boundary) when locating derivative extrema
    edge = max(2, int(0.06 * len(t)))
    inner_deriv = deriv[edge:-edge] if len(t) > 2 * edge + 3 else deriv
    inner_t = t[edge:-edge] if len(t) > 2 * edge + 3 else t
    abs_d = np.abs(inner_deriv)
    peak_idx = int(np.argmax(abs_d))
    tm_deriv = float(inner_t[peak_idx])
    transition_sign = 1.0 if float(inner_deriv[peak_idx]) >= 0.0 else -1.0

    # Detect secondary derivative peaks (possible multi-domain unfolding)
    prom_thresh = 0.35 * float(abs_d[peak_idx])
    dt_med = max(0.1, float(np.median(np.diff(t))))
    min_dist = max(2, int(round(5.0 / dt_med)))
    d_peaks, _ = signal.find_peaks(abs_d, prominence=prom_thresh, distance=min_dist)
    secondary_tm_peaks = [
        round(float(inner_t[i]), 2) for i in d_peaks if abs(float(inner_t[i]) - tm_deriv) >= 4.0
    ]

    # Initial baseline parameters from pre- and post-transition segments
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
        params.add("tm", value=float(np.clip(tm_deriv, t_min + 2.0, t_max - 2.0)), min=t_min + 1.0, max=t_max - 1.0)
        params.add("k_slope", value=k_init, min=0.2, max=12.0)
        params.add("y_n", value=float(b_n0))
        params.add("m_n", value=float(np.clip(m_n0, -max_slope, max_slope)), min=-max_slope, max=max_slope)
        params.add("y_u", value=float(b_u0))
        params.add("m_u", value=float(np.clip(m_u0, -max_slope, max_slope)), min=-max_slope, max=max_slope)
        res = lmfit.minimize(_residuals, params, method="least_squares")
        if best_res is None or res.chisqr < best_res.chisqr:
            best_res = res

    if best_res is None:
        raise RuntimeError(f"Two-state Boltzmann thermal optimizer failed for `{sample_id}`.")
    p = best_res.params
    if (t_min + 1.2 < p["tm"].value < t_max - 1.2) and (0.25 < p["k_slope"].value < 11.5):
        try:
            pol = lmfit.minimize(_residuals, p.copy(), method="leastsq")
            if pol.chisqr <= best_res.chisqr * 1.0001:
                best_res = pol
                p = best_res.params
        except Exception:
            pass

    tm = float(p["tm"].value)
    k_slope = float(p["k_slope"].value)
    y_n = float(p["y_n"].value)
    m_n = float(p["m_n"].value)
    y_u = float(p["y_u"].value)
    m_u = float(p["m_u"].value)

    fitted = evaluate_boltzmann_two_state(t, tm, k_slope, y_n, m_n, y_u, m_u)
    residuals = y - fitted

    n_pts = len(t)
    dof = max(1, n_pts - 6)
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    red_chi2 = ss_res / dof
    rmsd = math.sqrt(ss_res / max(1, n_pts))

    # T_onset where unfolded fraction f_U(T) reaches `onset_fraction` (default 0.01 -> logit = ln(0.01/0.99) = -4.5951)
    of = float(np.clip(onset_fraction, 1e-4, 0.25))
    logit_onset = math.log(of / (1.0 - of))  # negative
    t_onset = tm + k_slope * logit_onset

    # 95% Student-t CI for T_m and T_onset (propagating cov(tm, k_slope)!)
    t_crit = float(stats.t.ppf(0.975, dof))
    tm_se = float(p["tm"].stderr) if p["tm"].stderr is not None and np.isfinite(p["tm"].stderr) else None
    k_se = float(p["k_slope"].stderr) if p["k_slope"].stderr is not None and np.isfinite(p["k_slope"].stderr) else None

    # Active bound detection
    tm_at_bound = (tm <= t_min + 1.05) or (tm >= t_max - 1.05)
    k_at_bound = (k_slope <= 0.21) or (k_slope >= 11.95)
    bound_hits = [name for name, hit in (("tm", tm_at_bound), ("k_slope", k_at_bound)) if hit]

    if tm_se is not None and not tm_at_bound:
        tm_ci = [round(tm - t_crit * tm_se, 3), round(tm + t_crit * tm_se, 3)]
    else:
        tm_ci = [None, None]  # type: ignore[list-item]

    cov = best_res.covar
    vnames = list(getattr(best_res, "var_names", []) or [])
    if (
        (not bound_hits)
        and cov is not None
        and "tm" in vnames
        and "k_slope" in vnames
    ):
        i_tm = vnames.index("tm")
        i_k = vnames.index("k_slope")
        if np.all(np.isfinite([cov[i_tm, i_tm], cov[i_k, i_k], cov[i_tm, i_k]])):
            var_onset = float(cov[i_tm, i_tm] + (logit_onset**2) * cov[i_k, i_k] + 2.0 * logit_onset * cov[i_tm, i_k])
            se_onset = math.sqrt(max(0.0, var_onset))
            t_onset_ci = [round(t_onset - t_crit * se_onset, 3), round(t_onset + t_crit * se_onset, 3)]
        else:
            t_onset_ci = [None, None]  # type: ignore[list-item]
    elif (not bound_hits) and tm_se is not None and k_se is not None:
        se_onset = math.sqrt(tm_se**2 + (logit_onset * k_se) ** 2)
        t_onset_ci = [round(t_onset - t_crit * se_onset, 3), round(t_onset + t_crit * se_onset, 3)]
    else:
        t_onset_ci = [None, None]  # type: ignore[list-item]

    delta_signal = abs(y_u - y_n)
    transition_snr = delta_signal / max(rmsd, 1e-9)

    # QC Alarms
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
    if (tm - t_min) < 5.0 or (t_max - tm) < 5.0:
        qc_alarms.append(
            {
                "code": "TM_NEAR_SCAN_BOUNDARY",
                "severity": "WARN",
                "metric": f"T_m={tm:.2f} °C in [{t_min:.1f}, {t_max:.1f}] °C",
                "threshold": ">= 5 °C margin from scan limits",
                "message": "T_m lies close to temperature ramp edge; pre- or post-transition baseline may be under-constrained.",
            }
        )
    if secondary_tm_peaks:
        qc_alarms.append(
            {
                "code": "MULTIDOMAIN_TRANSITION",
                "severity": "WARN",
                "metric": f"Secondary dR/dT peaks at {secondary_tm_peaks} °C",
                "threshold": "Single two-state unfolding transition",
                "message": "Multiple derivative peaks detected; protein may exhibit multi-domain (e.g. Fab/Fc) unfolding.",
            }
        )
    if r_squared < 0.95:
        qc_alarms.append(
            {
                "code": "POOR_BOLTZMANN_FIT",
                "severity": "FAIL" if r_squared < 0.85 else "WARN",
                "metric": f"R^2={r_squared:.4f}",
                "threshold": "R^2 >= 0.95",
                "message": "Two-state Boltzmann model leaves substantial residuals; inspect aggregation or multi-state melt.",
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
        "tm_c": round(tm, 3),
        "tm_ci95_c": tm_ci,
        "tm_deriv_c": round(tm_deriv, 3),
        "t_onset_c": round(t_onset, 3),
        "t_onset_ci95_c": t_onset_ci,
        "onset_fraction": of,
        "cooperativity_k_c": round(k_slope, 4),
        "delta_ratio": round(y_u - y_n, 5),
        "transition_direction": "increasing" if transition_sign >= 0 else "decreasing",
        "transition_snr": round(transition_snr, 2),
        "secondary_tm_peaks_c": secondary_tm_peaks,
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
            "f350": [round(float(f350[i]), 3) for i in order] if f350 is not None and len(f350) == len(order) else None,
            "f330": [round(float(f330[i]), 3) for i in order] if f330 is not None and len(f330) == len(order) else None,
        },
    }


def fit_nanodsf_batch(
    samples: list[dict[str, Any]],
    *,
    reference_sample_id: str | None = None,
    onset_fraction: float = 0.01,
) -> dict[str, Any]:
    """Fit a batch of nanoDSF / DSF melt curves and compute ΔT_m relative to reference (WT)."""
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

    ref_tm = next((r["tm_c"] for r in results if r["sample_id"] == ref_id), results[0]["tm_c"])
    for r in results:
        r["delta_tm_c"] = round(float(r["tm_c"]) - float(ref_tm), 3)

    pass_count = sum(1 for r in results if r["qc_status"] == "PASS")
    warn_count = sum(1 for r in results if r["qc_status"] == "WARN")
    fail_count = sum(1 for r in results if r["qc_status"] == "FAIL")

    return {
        "assay_type": "nanodsf_thermal",
        "model": "Savitzky-Golay dR/dT + sloping-baseline two-state Boltzmann",
        "reference_sample_id": ref_id,
        "reference_tm_c": ref_tm,
        "n_samples": len(results),
        "qc_summary": {"PASS": pass_count, "WARN": warn_count, "FAIL": fail_count},
        "samples": results,
    }
