"""Clean-room SciPy / lmfit 4-Parameter Logistic (4PL) ELISA / cell-viability engine with BH-FDR control.

Model (log10-concentration parameterization guaranteeing strictly positive IC50 / EC50):
  Activation (EC50, rising):
    y(x) = Bottom + (Top - Bottom) / (1 + 10^((log10_EC50 - x) * h)),   h > 0
  Inhibition (IC50, falling):
    y(x) = Bottom + (Top - Bottom) / (1 + 10^((x - log10_IC50) * h)),   h > 0
  where x = log10(concentration_nM) and h is the positive Hill slope magnitude (reported signed for inhibition as -h
  alongside explicit `hill_slope` & `mode`).

Multi-variant statistical QC (clean-room nested F-test + Benjamini-Hochberg FDR):
  - Nested F-test comparing 4PL (p=4) against constant null model (p=1) -> exact p-value via scipy.stats.f.sf.
  - Benjamini-Hochberg step-up FDR q-values across all curves in the plate/batch.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import lmfit
import numpy as np
from scipy import stats


def evaluate_4pl(
    log10_conc_nm: np.ndarray,
    log10_xc50_nm: float,
    hill_slope_mag: float,
    bottom: float,
    top: float,
    mode: Literal["inhibition", "activation"] = "activation",
) -> np.ndarray:
    """Evaluate 4-Parameter Logistic model in log10(nM) space without numerical overflow."""
    x = np.asarray(log10_conc_nm, dtype=float)
    h = max(1e-4, float(hill_slope_mag))
    exponent = (x - log10_xc50_nm) * h if mode == "inhibition" else (log10_xc50_nm - x) * h
    exponent = np.clip(exponent, -30.0, 30.0)
    return bottom + (top - bottom) / (1.0 + np.power(10.0, exponent))


def benjamini_hochberg_fdr(p_values: list[float]) -> list[float]:
    """Compute exact Benjamini-Hochberg FDR-adjusted q-values preserving original input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        orig_idx, pval = indexed[rank_idx]
        q_raw = float(pval) * m / rank
        running_min = min(running_min, q_raw)
        q_sorted[rank_idx] = min(1.0, max(0.0, running_min))
    q_out = [1.0] * m
    for rank_idx, (orig_idx, _) in enumerate(indexed):
        q_out[orig_idx] = q_sorted[rank_idx]
    return q_out


def _infer_mode(log_x: np.ndarray, y: np.ndarray) -> Literal["inhibition", "activation"]:
    """Auto-detect whether curve decreases (inhibition/IC50) or increases (activation/EC50) with concentration."""
    order = np.argsort(log_x)
    n = len(order)
    k = max(1, n // 4)
    low_y = float(np.median(y[order[:k]]))
    high_y = float(np.median(y[order[-k:]]))
    return "inhibition" if high_y < low_y else "activation"


def _summarize_replicates(conc_nm: np.ndarray, resp: np.ndarray) -> list[dict[str, Any]]:
    """Aggregate replicates by concentration for plotting mean +/- SD error bars."""
    buckets: dict[float, list[float]] = {}
    for c, r in zip(conc_nm, resp, strict=True):
        key = round(float(c), 9)
        buckets.setdefault(key, []).append(float(r))
    out = []
    for c in sorted(buckets.keys()):
        vals = np.asarray(buckets[c], dtype=float)
        out.append(
            {
                "concentration_nm": c,
                "log10_conc_nm": round(math.log10(c), 5),
                "mean": round(float(np.mean(vals)), 5),
                "sd": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 5),
                "n": int(len(vals)),
                "values": [round(float(v), 5) for v in vals],
            }
        )
    return out


def fit_single_4pl(
    concentration_nm: list[float] | np.ndarray,
    response: list[float] | np.ndarray,
    *,
    sample_id: str = "Variant_1",
    mode: Literal["auto", "inhibition", "activation"] = "auto",
    well: str | None = None,
) -> dict[str, Any]:
    """Fit a single 4PL dose-response curve with Student-t 95% CIs and nested F-test vs flat null."""
    c = np.asarray(concentration_nm, dtype=float)
    y = np.asarray(response, dtype=float)
    if c.ndim != 1 or y.ndim != 1 or len(c) != len(y):
        raise ValueError(f"4PL fit for `{sample_id}` received mismatched concentration/response array lengths.")
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(y))):
        raise ValueError(f"4PL fit for `{sample_id}` contains NaN or Inf values.")
    if np.any(c <= 0.0):
        raise ValueError(f"4PL fit for `{sample_id}` requires strictly positive concentrations.")
    if len(c) < 5:
        raise ValueError(f"4PL fit for `{sample_id}` requires at least 5 valid positive-concentration points.")

    log_x = np.log10(c)
    unique_x = np.unique(np.round(log_x, 6))
    if len(unique_x) < 4:
        raise ValueError(f"4PL fit for `{sample_id}` requires at least 4 distinct concentrations.")

    resolved_mode: Literal["inhibition", "activation"] = (
        _infer_mode(log_x, y) if mode == "auto" else mode
    )
    x_min, x_max = float(np.min(log_x)), float(np.max(log_x))
    y_min, y_max = float(np.min(y)), float(np.max(y))
    y_span = max(y_max - y_min, 1e-6)
    x_mid = 0.5 * (x_min + x_max)

    # Parameterize directly with non-negative `span = top - bottom >= 0` so `top >= bottom` ALWAYS holds during NLLS!
    def _residuals(params: lmfit.Parameters) -> np.ndarray:
        bot = float(params["bottom"].value)
        sp = float(params["span"].value)
        pred = evaluate_4pl(
            log_x,
            float(params["log10_xc50"].value),
            float(params["hill"].value),
            bot,
            bot + sp,
            mode=resolved_mode,
        )
        return y - pred

    best_res: lmfit.minimizer.MinimizerResult | None = None
    for x0 in (x_mid, x_min + 0.3 * (x_max - x_min), x_min + 0.7 * (x_max - x_min)):
        for h0 in (1.0, 2.0):
            params = lmfit.Parameters()
            params.add("log10_xc50", value=float(x0), min=x_min - 2.0, max=x_max + 2.0)
            params.add("hill", value=h0, min=0.1, max=8.0)
            params.add("bottom", value=y_min, min=y_min - 0.5 * y_span, max=y_max + 0.2 * y_span)
            params.add("span", value=y_span, min=0.0, max=y_span * 2.5 + 1.0)
            res = lmfit.minimize(_residuals, params, method="least_squares")
            if best_res is None or res.chisqr < best_res.chisqr:
                best_res = res

    if best_res is None:
        raise RuntimeError(f"4PL optimizer failed for `{sample_id}`.")
    p = best_res.params
    if (
        (x_min - 1.9 < p["log10_xc50"].value < x_max + 1.9)
        and (0.12 < p["hill"].value < 7.8)
        and (p["span"].value > 1e-6)
    ):
        try:
            pol = lmfit.minimize(_residuals, p.copy(), method="leastsq")
            if pol.chisqr <= best_res.chisqr * 1.0001 and pol.params["span"].value >= 0.0:
                best_res = pol
                p = best_res.params
        except Exception:
            pass

    log10_xc50 = float(p["log10_xc50"].value)
    hill_mag = float(p["hill"].value)
    bottom = float(p["bottom"].value)
    span = float(p["span"].value)
    top = bottom + span

    xc50_nm = float(10.0**log10_xc50)
    pxc50 = float(9.0 - log10_xc50)
    hill_signed = -hill_mag if resolved_mode == "inhibition" else hill_mag

    fitted_pts = evaluate_4pl(log_x, log10_xc50, hill_mag, bottom, top, mode=resolved_mode)
    residuals = y - fitted_pts

    n_pts = int(len(y))
    dof = max(1, n_pts - 4)
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    red_chi2 = ss_res / dof
    rmsd = math.sqrt(ss_res / max(1, n_pts))

    df1 = 3
    df2 = max(1, n_pts - 4)
    if ss_res <= 1e-15 and ss_tot > 1e-12:
        f_stat = 1e6
        p_value = 0.0
    elif ss_tot > ss_res and ss_res > 0:
        f_stat = float(((ss_tot - ss_res) / df1) / (ss_res / df2))
        p_value = float(stats.f.sf(f_stat, df1, df2))
    else:
        f_stat = 0.0
        p_value = 1.0

    # Active optimizer bound checks
    lx_at_bound = (log10_xc50 <= x_min - 1.98) or (log10_xc50 >= x_max + 1.98)
    hill_at_bound = (hill_mag <= 0.105) or (hill_mag >= 7.98)
    span_at_bound = span <= 1e-6
    bound_hits = [nm for nm, hit in (("log10_xc50", lx_at_bound), ("hill", hill_at_bound), ("span", span_at_bound)) if hit]

    t_crit = float(stats.t.ppf(0.975, dof))
    se_lx = float(p["log10_xc50"].stderr) if p["log10_xc50"].stderr is not None and np.isfinite(p["log10_xc50"].stderr) else None
    se_h = float(p["hill"].stderr) if p["hill"].stderr is not None and np.isfinite(p["hill"].stderr) else None
    se_bot = float(p["bottom"].stderr) if p["bottom"].stderr is not None and np.isfinite(p["bottom"].stderr) else None
    se_span = float(p["span"].stderr) if p["span"].stderr is not None and np.isfinite(p["span"].stderr) else None

    # Exact variance propagation for top = bottom + span using named covariance indices
    se_top: float | None = None
    cov = best_res.covar
    vnames = list(getattr(best_res, "var_names", []) or [])
    if cov is not None and "bottom" in vnames and "span" in vnames:
        ib = vnames.index("bottom")
        ispan = vnames.index("span")
        if np.all(np.isfinite([cov[ib, ib], cov[ispan, ispan], cov[ib, ispan]])):
            var_top = float(cov[ib, ib] + cov[ispan, ispan] + 2.0 * cov[ib, ispan])
            se_top = math.sqrt(max(0.0, var_top))
    if se_top is None and se_bot is not None and se_span is not None:
        se_top = math.sqrt(se_bot**2 + se_span**2)

    xc50_ci = (
        [float(10.0 ** (log10_xc50 - t_crit * se_lx)), float(10.0 ** (log10_xc50 + t_crit * se_lx))]
        if (not lx_at_bound and se_lx is not None and t_crit * se_lx < 12.0)
        else [None, None]
    )
    hill_ci = (
        [round(hill_mag - t_crit * se_h, 4), round(hill_mag + t_crit * se_h, 4)]
        if (not hill_at_bound and se_h is not None)
        else [None, None]
    )
    bottom_ci = (
        [round(bottom - t_crit * se_bot, 4), round(bottom + t_crit * se_bot, 4)]
        if se_bot is not None
        else [None, None]
    )
    top_ci = (
        [round(top - t_crit * se_top, 4), round(top + t_crit * se_top, 4)]
        if (not span_at_bound and se_top is not None)
        else [None, None]
    )

    x_grid = np.linspace(x_min - 0.15, x_max + 0.15, 120)
    y_grid = evaluate_4pl(x_grid, log10_xc50, hill_mag, bottom, top, mode=resolved_mode)
    metric_label = "IC50" if resolved_mode == "inhibition" else "EC50"

    return {
        "sample_id": sample_id,
        "well": well,
        "mode": resolved_mode,
        "metric_name": metric_label,
        "xc50_nm": xc50_nm,
        "xc50_ci95_nm": xc50_ci,
        "log10_xc50_nm": round(log10_xc50, 5),
        "pxc50": round(pxc50, 4),
        "hill_slope": round(hill_signed, 4),
        "hill_slope_magnitude": round(hill_mag, 4),
        "hill_ci95": hill_ci,
        "bottom": round(bottom, 5),
        "bottom_ci95": bottom_ci,
        "top": round(top, 5),
        "top_ci95": top_ci,
        "span": round(span, 5),
        "boundary_hits": bound_hits,
        "goodness_of_fit": {
            "r_squared": round(r_squared, 6),
            "reduced_chi_squared": round(red_chi2, 6),
            "rmsd": round(rmsd, 5),
            "n_points": n_pts,
            "dof": dof,
        },
        "statistics": {
            "f_statistic": round(f_stat, 4),
            "p_value": p_value,
            "q_value_bh": p_value,  # updated across batch by fit_elisa_4pl_batch
            "fdr_pass": p_value < 0.05,
        },
        "conc_range_log10_nm": [round(x_min, 4), round(x_max, 4)],
        "replicates": _summarize_replicates(c, y),
        "points": {
            "concentration_nm": [float(v) for v in c],
            "log10_conc_nm": [round(float(v), 5) for v in log_x],
            "response": [round(float(v), 5) for v in y],
            "fitted": [round(float(v), 5) for v in fitted_pts],
            "residuals": [round(float(v), 5) for v in residuals],
        },
        "curve_grid": {
            "log10_conc_nm": [round(float(v), 5) for v in x_grid],
            "concentration_nm": [float(10.0**v) for v in x_grid],
            "fitted": [round(float(v), 5) for v in y_grid],
        },
    }


def _assign_4pl_qc(curve: dict[str, Any], fdr_alpha: float) -> None:
    """Attach biophysical & statistical QC flags to a fitted 4PL variant curve."""
    qc_alarms: list[dict[str, Any]] = []
    q_val = float(curve["statistics"]["q_value_bh"])
    r2 = float(curve["goodness_of_fit"]["r_squared"])
    hill_mag = float(curve["hill_slope_magnitude"])
    lx = float(curve["log10_xc50_nm"])
    x_min, x_max = curve["conc_range_log10_nm"]
    rmsd = float(curve["goodness_of_fit"]["rmsd"])
    span = float(curve["span"])

    fdr_ok = (q_val < fdr_alpha) and (span >= max(3.0 * rmsd, 1e-6))
    curve["statistics"]["fdr_pass"] = fdr_ok

    if not fdr_ok:
        qc_alarms.append(
            {
                "code": "FDR_NOT_SIGNIFICANT",
                "severity": "FAIL",
                "metric": f"BH q={q_val:.4g}, F={curve['statistics']['f_statistic']:.2f}, span={span:.3g}",
                "threshold": f"BH q < {fdr_alpha} & span >= 3x RMSD",
                "message": "Dose-response curve is not statistically distinguishable from a flat inactive baseline after BH-FDR correction.",
            }
        )
        curve["qc_status"] = "FAIL"
        curve["qc_alarms"] = qc_alarms
        return

    if curve.get("boundary_hits"):
        qc_alarms.append(
            {
                "code": "BOUNDARY_HIT",
                "severity": "WARN",
                "metric": f"Active bounds: {', '.join(curve['boundary_hits'])}",
                "threshold": "Strictly interior 4PL optimum",
                "message": "4PL optimizer hit parameter bound(s); symmetric covariance CIs are suppressed for pinned parameters.",
            }
        )
    if (lx < x_min + 0.35) or (lx > x_max - 0.35):
        qc_alarms.append(
            {
                "code": "INCOMPLETE_ASYMPTOTE",
                "severity": "WARN",
                "metric": f"{curve['metric_name']}={curve['xc50_nm']:.3g} nM near [{10**x_min:.3g}, {10**x_max:.3g}] nM",
                "threshold": ">= 0.35 log10 margin on both asymptotes",
                "message": "EC50/IC50 lies near the edge of tested dilutions; top or bottom asymptote is poorly constrained.",
            }
        )
    if hill_mag > 3.0:
        qc_alarms.append(
            {
                "code": "STEEP_HILL_SLOPE",
                "severity": "WARN",
                "metric": f"|Hill|={hill_mag:.2f}",
                "threshold": "0.4 <= |Hill| <= 3.0",
                "message": "Unusually steep Hill slope (>3.0) suggests colloidal aggregation, tight-binding depletion, or steep assay cliff.",
            }
        )
    elif hill_mag < 0.4:
        qc_alarms.append(
            {
                "code": "SHALLOW_HILL_SLOPE",
                "severity": "WARN",
                "metric": f"|Hill|={hill_mag:.2f}",
                "threshold": "0.4 <= |Hill| <= 3.0",
                "message": "Shallow Hill slope (<0.4) suggests heterogeneous binding sites or non-specific partial inhibition.",
            }
        )
    if r2 < 0.90 and fdr_ok:
        qc_alarms.append(
            {
                "code": "POOR_FIT",
                "severity": "FAIL" if r2 < 0.75 else "WARN",
                "metric": f"R^2={r2:.4f}",
                "threshold": "R^2 >= 0.90",
                "message": "4PL goodness-of-fit R^2 is below 0.90; inspect outlier replicates or hook effect.",
            }
        )

    if not qc_alarms:
        qc_alarms.append(
            {
                "code": "DOSE_RESPONSE_OK",
                "severity": "PASS",
                "metric": f"{curve['metric_name']}={curve['xc50_nm']:.3g} nM, Hill={curve['hill_slope']:.2f}, q={q_val:.2e}",
                "threshold": f"BH q < {fdr_alpha}, R^2 >= 0.90, 0.4 <= |Hill| <= 3.0",
                "message": "Statistically significant 4PL curve with well-defined asymptotes and standard Hill cooperativity.",
            }
        )

    sevs = {a["severity"] for a in qc_alarms}
    curve["qc_status"] = "FAIL" if "FAIL" in sevs else ("WARN" if "WARN" in sevs else "PASS")
    curve["qc_alarms"] = qc_alarms


def fit_elisa_4pl_batch(
    samples: list[dict[str, Any]],
    *,
    mode: Literal["auto", "inhibition", "activation"] = "auto",
    fdr_alpha: float = 0.05,
    response_label: str = "Response",
) -> dict[str, Any]:
    """Fit a plate/batch of ELISA or cell-viability 4PL curves with joint Benjamini-Hochberg FDR control."""
    if not samples:
        raise ValueError("No dose-response samples provided.")

    curves = [
        fit_single_4pl(
            s["concentration_nm"],
            s["response"],
            sample_id=str(s.get("sample_id") or f"Variant_{i}"),
            mode=mode,
            well=s.get("well"),
        )
        for i, s in enumerate(samples, start=1)
    ]

    p_vals = [float(c["statistics"]["p_value"]) for c in curves]
    q_vals = benjamini_hochberg_fdr(p_vals)
    for curve, qv in zip(curves, q_vals, strict=True):
        curve["statistics"]["q_value_bh"] = qv
        _assign_4pl_qc(curve, fdr_alpha=fdr_alpha)

    pass_n = sum(1 for c in curves if c["qc_status"] == "PASS")
    warn_n = sum(1 for c in curves if c["qc_status"] == "WARN")
    fail_n = sum(1 for c in curves if c["qc_status"] == "FAIL")

    return {
        "assay_type": "elisa_4pl_dose_response",
        "model": "4-Parameter Logistic (4PL) with nested F-test & Benjamini-Hochberg FDR",
        "fdr_alpha": fdr_alpha,
        "response_label": response_label,
        "n_samples": len(curves),
        "fdr_significant_count": sum(1 for c in curves if c["statistics"]["fdr_pass"]),
        "qc_summary": {"PASS": pass_n, "WARN": warn_n, "FAIL": fail_n},
        "samples": curves,
    }
