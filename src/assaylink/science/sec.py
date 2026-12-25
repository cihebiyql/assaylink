"""Clean-room SciPy SEC-HPLC / FPLC chromatogram baseline correction, peak detection & purity integration.

Capabilities:
  - Asymmetric Least Squares (AsLS, Eilers & Boelens 2005) baseline estimation solved via sparse SciPy Cholesky/SPLU.
  - Automated peak detection (`scipy.signal.find_peaks`) + valley-to-valley perpendicular-drop integration (`trapezoid`).
  - Automatic classification of HMW (aggregates / oligomers), Monomer (target main peak), and LMW (clipped fragments),
    excluding post-column buffer/salt front beyond `salt_cutoff_x`.
  - USP tailing factor T_f = W_0.05 / (2*f), FWHM, theoretical plates N, and biophysical purity QC alarms.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import integrate, signal, sparse
from scipy.sparse.linalg import spsolve


def estimate_asls_baseline(
    y: np.ndarray,
    lam: float = 1e6,
    p: float = 0.015,
    n_iter: int = 12,
) -> np.ndarray:
    """Estimate smooth asymmetric baseline using Eilers & Boelens (2005) AsLS with numerical stability guards."""
    if not (np.isfinite(lam) and lam > 0.0):
        raise ValueError(f"AsLS `lam` must be finite and positive (got {lam}).")
    if not (np.isfinite(p) and 0.0 < p < 1.0):
        raise ValueError(f"AsLS `p` must lie strictly in (0, 1) (got {p}).")
    if not np.all(np.isfinite(y)):
        raise ValueError("AsLS baseline input contains NaN or Inf values.")
    n = len(y)
    if n < 6:
        return np.full_like(y, float(np.min(y)))
    # Rescale extreme signals before solving sparse linear system to guarantee conditioning
    scale = max(float(np.max(np.abs(y))), 1.0)
    y_scaled = y / scale
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    pen = lam * (d2.T @ d2)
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
    for i, pk in enumerate(sorted_peaks):
        pk_i = int(pk)
        lb = int(left_bounds[i])
        rb = int(right_bounds[i])
        if rb <= lb:
            continue
        xs = x[lb : rb + 1]
        ys = np.maximum(0.0, y_corr[lb : rb + 1])
        area = float(integrate.trapezoid(ys, xs))
        if area <= 0.0:
            continue
        height = float(y_corr[pk_i])
        vr = float(x[pk_i])

        def _crossing_x(
            level: float,
            _xs: np.ndarray = xs,
            _pk_i: int = pk_i,
            _lb: int = lb,
            _rb: int = rb,
        ) -> tuple[float, float]:
            xl = float(_xs[0])
            for k in range(_pk_i, _lb, -1):
                if y_corr[k - 1] <= level <= y_corr[k] and y_corr[k] > y_corr[k - 1]:
                    frac = (level - y_corr[k - 1]) / (y_corr[k] - y_corr[k - 1])
                    xl = float(x[k - 1] + frac * (x[k] - x[k - 1]))
                    break
            xr = float(_xs[-1])
            for k in range(_pk_i, _rb):
                if y_corr[k + 1] <= level <= y_corr[k] and y_corr[k] > y_corr[k + 1]:
                    frac = (level - y_corr[k + 1]) / (y_corr[k] - y_corr[k + 1])
                    xr = float(x[k + 1] - frac * (x[k + 1] - x[k]))
                    break
            return xl, xr

        l50, r50 = _crossing_x(0.5 * height)
        fwhm = max(1e-6, r50 - l50)
        lead_half = max(1e-6, vr - l50)
        trail_half = max(1e-6, r50 - vr)
        front_ratio_50 = lead_half / trail_half
        l05, r05 = _crossing_x(0.05 * height)
        w05 = max(1e-6, r05 - l05)
        front_f = max(1e-6, vr - l05)
        tailing_factor = w05 / (2.0 * front_f)
        theo_plates = 5.54 * ((vr / fwhm) ** 2)

        peaks_out.append(
            {
                "peak_index": pk_i,
                "retention_x": round(vr, 4),
                "start_x": round(float(x[lb]), 4),
                "end_x": round(float(x[rb]), 4),
                "start_idx": lb,
                "end_idx": rb,
                "height": round(height, 4),
                "area": round(area, 5),
                "fwhm": round(fwhm, 4),
                "front_half_ratio": round(float(front_ratio_50), 3),
                "usp_tailing_factor": round(float(tailing_factor), 3),
                "theoretical_plates": round(float(theo_plates), 1),
            }
        )
    return peaks_out, salt_clamped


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
    baseline_lam: float = 1e6,
    min_peak_rel_height: float = 0.008,
) -> dict[str, Any]:
    """Perform AsLS baseline correction, peak detection, and HMW/Monomer/LMW purity integration."""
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
    if np.any(np.diff(x_arr) <= 0.0):
        raise ValueError(f"SEC trace `{sample_id}` contains duplicate or non-monotonic x coordinates.")

    baseline = estimate_asls_baseline(y_arr, lam=baseline_lam, p=0.015, n_iter=12)
    y_corr = np.maximum(0.0, y_arr - baseline)

    dx = max(1e-6, float(np.median(np.diff(x_arr))))
    smooth_win = max(5, int(round(0.15 / dx)))
    if smooth_win % 2 == 0:
        smooth_win += 1
    smooth_win = min(smooth_win, len(x_arr) if len(x_arr) % 2 == 1 else len(x_arr) - 1)
    y_find = (
        signal.savgol_filter(y_corr, window_length=smooth_win, polyorder=min(3, smooth_win - 2))
        if smooth_win >= 5
        else y_corr
    )

    # Strictly enforce caller-provided salt_cutoff_x (never silently re-include excluded salt region!)
    x_span = float(x_arr[-1] - x_arr[0])
    if salt_cutoff_x is not None:
        if not np.isfinite(salt_cutoff_x):
            raise ValueError(f"salt_cutoff_x must be finite (got {salt_cutoff_x}).")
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

    y_valid = np.where(valid_mask, y_find, 0.0)
    peak_max = float(np.max(y_valid))
    if peak_max <= 1e-6:
        raise ValueError(f"SEC chromatogram `{sample_id}` shows no detectable UV signal above baseline.")

    min_dist_pts = max(3, int(round(0.35 / dx)))
    peak_idx, _ = signal.find_peaks(
        y_valid,
        height=peak_max * min_peak_rel_height,
        prominence=peak_max * max(0.005, min_peak_rel_height * 0.7),
        distance=min_dist_pts,
    )
    if len(peak_idx) == 0:
        peak_idx = np.array([int(np.argmax(y_valid))], dtype=int)

    valid_indices = np.flatnonzero(valid_mask)
    max_valid_idx = int(valid_indices[-1]) if len(valid_indices) > 0 else len(x_arr) - 1
    peaks, salt_clamped = _find_peak_bounds_and_metrics(x_arr, y_corr, peak_idx, max_idx=max_valid_idx)
    if not peaks:
        raise ValueError(f"Failed to integrate any chromatographic peaks for `{sample_id}`.")

    # Identify Monomer peak: closest to monomer_target_x if supplied, else largest-area peak
    if monomer_target_x is not None:
        monomer_idx = min(range(len(peaks)), key=lambda i: abs(peaks[i]["retention_x"] - monomer_target_x))
    else:
        monomer_idx = max(range(len(peaks)), key=lambda i: peaks[i]["area"])

    monomer_vr = peaks[monomer_idx]["retention_x"]
    total_area = sum(p["area"] for p in peaks)
    # Compare sum of detected peaks against net (signed) baseline-subtracted chromatogram area so zero-mean noise cancels!
    net_signal = y_arr[: max_valid_idx + 1] - baseline[: max_valid_idx + 1]
    chromatogram_area = max(float(integrate.trapezoid(net_signal, x_arr[: max_valid_idx + 1])), total_area)
    detected_area_fraction = min(1.0, total_area / max(chromatogram_area, 1e-12)) if chromatogram_area > 1e-12 else 1.0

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
            if void_volume_x is not None and abs(pk["retention_x"] - void_volume_x) <= 0.6:
                void_peak_detected = True
                pk["void_volume_flag"] = True
        else:
            pk["species"] = "LMW"
            lmw_area += pk["area"]

    hmw_pct = 100.0 * hmw_area / max(total_area, 1e-12)
    monomer_pct = 100.0 * monomer_area / max(total_area, 1e-12)
    lmw_pct = 100.0 * lmw_area / max(total_area, 1e-12)
    monomer_peak = peaks[monomer_idx]
    baseline_drift = float(abs(baseline[-1] - baseline[0]))

    # QC Alarms
    qc_alarms: list[dict[str, Any]] = []
    if monomer_pct < 95.0:
        qc_alarms.append(
            {
                "code": "LOW_MONOMER_PURITY",
                "severity": "FAIL" if monomer_pct < 85.0 else "WARN",
                "metric": f"Monomer = {monomer_pct:.2f}%",
                "threshold": ">= 95.0% monomer purity",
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
    if monomer_peak["usp_tailing_factor"] < 0.90 or monomer_peak["front_half_ratio"] > 1.25:
        qc_alarms.append(
            {
                "code": "PEAK_FRONTING",
                "severity": "WARN",
                "metric": f"USP T_f = {monomer_peak['usp_tailing_factor']:.2f}, lead/trail FWHM = {monomer_peak['front_half_ratio']:.2f}",
                "threshold": "T_f >= 0.90 & lead/trail <= 1.25",
                "message": (
                    "Monomer peak exhibits fronting or an asymmetric leading edge, consistent with an unresolved "
                    "HMW dimer/aggregate shoulder co-eluting into the monomer peak."
                ),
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
                "metric": f"Detected peaks capture {detected_area_fraction * 100:.1f}% of net chromatogram area",
                "threshold": ">= 96.0% net chromatogram area captured",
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
                "message": "Substantial UV baseline drift corrected via AsLS; verify mobile-phase equilibration.",
            }
        )
    boundary_truncated = [
        pk["species"]
        for pk in peaks
        if (pk["start_idx"] == 0 and y_corr[0] > 0.05 * pk["height"])
        or (pk["end_idx"] == max_valid_idx and y_corr[max_valid_idx] > 0.05 * pk["height"])
    ]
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
    if not qc_alarms:
        qc_alarms.append(
            {
                "code": "SEC_PURITY_OK",
                "severity": "PASS",
                "metric": f"Monomer={monomer_pct:.2f}%, HMW={hmw_pct:.2f}%, LMW={lmw_pct:.2f}%",
                "threshold": "Monomer >= 95%, HMW <= 5%, LMW <= 5%",
                "message": "High-purity monodisperse monomer profile passing all SEC-HPLC QC criteria.",
            }
        )

    sevs = {a["severity"] for a in qc_alarms}
    qc_status = "FAIL" if "FAIL" in sevs else ("WARN" if "WARN" in sevs else "PASS")

    return {
        "sample_id": sample_id,
        "well": well,
        "x_unit": x_unit,
        "y_unit": y_unit,
        "summary": {
            "hmw_pct": round(hmw_pct, 3),
            "monomer_pct": round(monomer_pct, 3),
            "lmw_pct": round(lmw_pct, 3),
            "total_area": round(total_area, 4),
            "chromatogram_area": round(chromatogram_area, 4),
            "detected_area_fraction": round(detected_area_fraction, 4),
            "normalization_basis": "detected_peaks_sum",
            "monomer_retention_x": monomer_peak["retention_x"],
            "monomer_fwhm": monomer_peak["fwhm"],
            "monomer_tailing_factor": monomer_peak["usp_tailing_factor"],
            "monomer_theoretical_plates": monomer_peak["theoretical_plates"],
            "n_peaks": len(peaks),
            "baseline_drift": round(baseline_drift, 4),
        },
        "peaks": peaks,
        "qc_status": qc_status,
        "qc_alarms": qc_alarms,
        "trace": {
            "x": [round(float(v), 4) for v in x_arr],
            "raw_signal": [round(float(v), 4) for v in y_arr],
            "baseline": [round(float(v), 4) for v in baseline],
            "corrected_signal": [round(float(v), 4) for v in y_corr],
        },
    }


def fit_sec_batch(
    samples: list[dict[str, Any]],
    *,
    monomer_target_x: float | None = None,
    void_volume_x: float | None = None,
    salt_cutoff_x: float | None = None,
) -> dict[str, Any]:
    """Integrate a batch of SEC-HPLC / FPLC chromatograms."""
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
        )
        for i, s in enumerate(samples, start=1)
    ]

    pass_n = sum(1 for r in results if r["qc_status"] == "PASS")
    warn_n = sum(1 for r in results if r["qc_status"] == "WARN")
    fail_n = sum(1 for r in results if r["qc_status"] == "FAIL")

    return {
        "assay_type": "sec_hplc_purity",
        "model": "Asymmetric Least Squares (AsLS) baseline + perpendicular-drop peak integration",
        "n_samples": len(results),
        "qc_summary": {"PASS": pass_n, "WARN": warn_n, "FAIL": fail_n},
        "samples": results,
    }
