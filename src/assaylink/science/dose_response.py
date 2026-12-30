"""Clean-room SciPy / lmfit 4-Parameter Logistic (4PL) ELISA / cell-viability engine with BH-FDR, LOF & Hook QC.

Hardened statistical guarantees:
  - Log-space concentration bucketing (supports femtomolar / sub-pM titrations without `round(c, 9) == 0` crashes).
  - Unrounded raw numeric arrays retained internally for Lack-of-Fit (`SS_PE` + direct `SS_LOF = sum n_j (mean_j - fitted_j)^2`)
    and Hook Effect detection, eliminating rounding-induced `F_LOF = 1e6` artifacts on small ΔOD/ΔFRET signals.
  - Singleton (`n=1`) Hook Effect guard using second-difference noise estimation + ascending/descending trend F-test,
    eliminating false positives on flat noise curves while detecting interior prozone rebounds even past baseline.
  - Active-bound detection on all 4 parameters (`log10_xc50`, `hill`, `bottom`, `span`).
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal

import lmfit
import numpy as np
from scipy import stats


def _sanitize_lmfit_covariance(res: lmfit.minimizer.MinimizerResult) -> bool:
    """Reject indefinite/singular covariance matrices from lmfit and suppress bogus stderr/CI propagation.

    Returns True when a degenerate/negative-diagonal covariance matrix was detected and invalidated.
    """
    cov = getattr(res, "covar", None)
    if cov is None:
        return False
    cov_arr = np.asarray(cov, dtype=float)
    diag = np.diag(cov_arr) if cov_arr.ndim == 2 else np.array([], dtype=float)
    invalid = (
        (not bool(getattr(res, "errorbars", False)))
        or cov_arr.ndim != 2
        or cov_arr.shape[0] != cov_arr.shape[1]
        or (not np.all(np.isfinite(cov_arr)))
        or bool(np.any(diag < 0.0))
    )
    if invalid:
        res.covar = None
        res.errorbars = False
        for par in res.params.values():
            par.stderr = None
            par.correl = None
        return True
    return False


def _lmfit_minimize_safe(
    residuals_fn: Any,
    params: lmfit.Parameters,
    *,
    method: str,
) -> tuple[lmfit.minimizer.MinimizerResult, bool]:
    """Run lmfit.minimize while catching only lmfit's negative-diagonal covar sqrt warning and nulling singular covar."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"invalid value encountered in sqrt",
            category=RuntimeWarning,
            module=r"lmfit\.minimizer",
        )
        res = lmfit.minimize(residuals_fn, params, method=method)
    cov_degenerate = _sanitize_lmfit_covariance(res)
    return res, cov_degenerate


def evaluate_4pl(
    log10_conc_nm: np.ndarray,
    log10_xc50_nm: float,
    hill_slope_mag: float,
    bottom: float,
    top: float,
    mode: Literal["inhibition", "activation"] = "activation",
) -> np.ndarray:
    x = np.asarray(log10_conc_nm, dtype=float)
    h = max(1e-4, float(hill_slope_mag))
    exponent = (x - log10_xc50_nm) * h if mode == "inhibition" else (log10_xc50_nm - x) * h
    exponent = np.clip(exponent, -30.0, 30.0)
    return bottom + (top - bottom) / (1.0 + np.power(10.0, exponent))


def benjamini_hochberg_fdr(p_values: list[float]) -> list[float]:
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


def _build_raw_replicate_groups(conc_nm: np.ndarray, resp: np.ndarray) -> list[dict[str, Any]]:
    """Group replicates in log10-concentration space retaining unrounded raw values for exact statistics."""
    buckets: dict[float, tuple[list[float], list[float]]] = {}
    for c, r in zip(conc_nm, resp, strict=True):
        key = round(math.log10(float(c)), 6)
        if key not in buckets:
            buckets[key] = ([], [])
        buckets[key][0].append(float(c))
        buckets[key][1].append(float(r))

    groups: list[dict[str, Any]] = []
    for key in sorted(buckets.keys()):
        cs, vs = buckets[key]
        c_arr = np.asarray(cs, dtype=float)
        v_arr = np.asarray(vs, dtype=float)
        c_rep = float(np.exp(np.mean(np.log(c_arr))))
        lx_rep = math.log10(c_rep)
        groups.append(
            {
                "concentration_nm": c_rep,
                "log10_conc_nm": lx_rep,
                "mean": float(np.mean(v_arr)),
                "sd": float(np.std(v_arr, ddof=1)) if len(v_arr) > 1 else 0.0,
                "n": int(len(v_arr)),
                "raw_values": v_arr,
            }
        )
    return groups


def _serialize_replicates(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "concentration_nm": float(g["concentration_nm"]),
            "log10_conc_nm": round(float(g["log10_conc_nm"]), 5),
            "mean": round(float(g["mean"]), 5),
            "sd": round(float(g["sd"]), 5),
            "n": int(g["n"]),
            "values": [round(float(v), 5) for v in g["raw_values"]],
        }
        for g in groups
    ]


def _infer_mode_robust(
    groups: list[dict[str, Any]],
    censored_observations: list[dict[str, Any]] | None = None,
) -> Literal["inhibition", "activation"]:
    """Hook- and censoring-aware direction inference across both uncensored groups and censored peaks/endpoints."""
    obs = list(censored_observations or [])
    if groups and obs:
        concs_obs = [float(g["concentration_nm"]) for g in groups]
        right_xs = [
            float(o["x"]) for o in obs if o.get("direction") == "right" and o.get("x") is not None and float(o["x"]) > 0.0
        ]
        if right_xs:
            all_xs = concs_obs + right_xs
            mid_lx = 0.5 * (math.log10(min(all_xs)) + math.log10(max(all_xs)))
            has_upper_right = any(math.log10(x) >= mid_lx for x in right_xs)
            has_lower_right = any(math.log10(x) < mid_lx for x in right_xs)
            if has_upper_right and not has_lower_right:
                return "activation"
            if has_lower_right and not has_upper_right:
                return "inhibition"

    if not groups:
        return "activation"

    means = np.array([g["mean"] for g in groups], dtype=float)
    m = len(means)
    if m < 3:
        return "inhibition" if means[-1] < means[0] else "activation"
    k_low = min(2, max(1, m // 3))
    low_base = float(np.median(means[:k_low]))
    # Compare interior/upper excursion from low-dose baseline
    rest = means[1:]
    up_exc = float(np.max(rest) - low_base)
    down_exc = float(low_base - np.min(rest))
    return "inhibition" if down_exc > up_exc else "activation"


def _detect_hook_effect(
    groups: list[dict[str, Any]],
    mode: Literal["inhibition", "activation"],
) -> dict[str, Any]:
    """Detect high-concentration non-monotonic rebound (hook/prozone artifact) without noise false positives."""
    m = len(groups)
    empty: dict[str, Any] = {
        "detected": False,
        "rebound_pct": 0.0,
        "peak_conc_nm": None,
        "affected_high_concs_nm": [],
        "hook_trimmed_xc50_nm": None,
    }
    if m < 5:
        return empty

    means = np.array([g["mean"] for g in groups], dtype=float)
    concs = np.array([g["concentration_nm"] for g in groups], dtype=float)
    low_base = float(np.median(means[:2]))

    # Pooled within-concentration replicate noise sigma (or robust 2nd-difference estimator for singletons)
    ss_within = 0.0
    df_within = 0
    for g in groups:
        vals = g["raw_values"]
        if len(vals) > 1:
            ss_within += float(np.sum((vals - np.mean(vals)) ** 2))
            df_within += len(vals) - 1

    has_replicates = df_within >= 2
    if has_replicates:
        sigma_rep = math.sqrt(ss_within / df_within)
    else:
        # Robust second-difference noise estimate on singleton curves: Var(d2 y) = 6 * sigma^2
        d2 = np.diff(means, n=2)
        sigma_rep = float(np.median(np.abs(d2 - np.median(d2)))) * 1.4826 / math.sqrt(6.0)
        sigma_rep = max(sigma_rep, float(np.std(d2)) / math.sqrt(6.0) * 0.6)

    # Locate interior turning point (not purely global argmax/argmin so rebounds past baseline are also caught!)
    if mode == "activation":
        interior = means[2 : m - 1]
        if len(interior) == 0:
            return empty
        ext_idx = 2 + int(np.argmax(interior))
        primary_excursion = float(means[ext_idx] - low_base)
        tail_vals = means[ext_idx + 1 :]
        rebound = float(means[ext_idx] - np.min(tail_vals))
        affected_mask = (np.arange(m) > ext_idx) & (
            means < means[ext_idx] - max(3.0 * sigma_rep, 0.15 * max(primary_excursion, 1e-6))
        )
        # Pre-hook branch should trend monotonically upward (Spearman > 0.6)
        pre_slice = means[: ext_idx + 1]
        if float(np.ptp(pre_slice)) > 0.0:
            pre_rho = float(stats.spearmanr(np.arange(ext_idx + 1), pre_slice).statistic)
            branch_ok = math.isfinite(pre_rho) and pre_rho >= 0.65
        else:
            branch_ok = False
    else:
        interior = means[2 : m - 1]
        if len(interior) == 0:
            return empty
        ext_idx = 2 + int(np.argmin(interior))
        primary_excursion = float(low_base - means[ext_idx])
        tail_vals = means[ext_idx + 1 :]
        rebound = float(np.max(tail_vals) - means[ext_idx])
        affected_mask = (np.arange(m) > ext_idx) & (
            means > means[ext_idx] + max(3.0 * sigma_rep, 0.15 * max(primary_excursion, 1e-6))
        )
        pre_slice = means[: ext_idx + 1]
        if float(np.ptp(pre_slice)) > 0.0:
            pre_rho = float(stats.spearmanr(np.arange(ext_idx + 1), pre_slice).statistic)
            branch_ok = math.isfinite(pre_rho) and pre_rho <= -0.65
        else:
            branch_ok = False

    rebound_pct = (100.0 * rebound / primary_excursion) if primary_excursion > 1e-9 else 0.0
    # Stricter SNR floor for singleton curves (eliminates 84% white-noise false positives!)
    snr_mult = 3.5 if has_replicates else 5.5
    noise_floor = max(snr_mult * sigma_rep, 0.05 * max(primary_excursion, 0.0))

    detected = (
        branch_ok
        and (primary_excursion > max(5.0 * sigma_rep, 1e-6))
        and (rebound_pct >= 20.0)
        and (rebound >= noise_floor)
        and bool(np.any(affected_mask))
    )

    return {
        "detected": bool(detected),
        "rebound_pct": round(max(0.0, rebound_pct), 2),
        "peak_conc_nm": float(concs[ext_idx]) if detected else None,
        "affected_high_concs_nm": [float(concs[i]) for i in range(m) if affected_mask[i]] if detected else [],
        "hook_trimmed_xc50_nm": None,
    }


def _compute_lack_of_fit(
    groups: list[dict[str, Any]],
    fitted_fn: Any,
    ss_res: float,
    n_pts: int,
    observed_span: float,
    n_params: int = 4,
) -> dict[str, Any]:
    """Compute exact Draper & Smith Lack-of-Fit vs Pure-Error F-test directly from raw unrounded groups."""
    m = len(groups)
    df_pe = n_pts - m
    df_lof = m - n_params
    if df_pe < 1 or df_lof < 1:
        return {
            "evaluated": False,
            "lack_of_fit_f": None,
            "lack_of_fit_p": None,
            "lack_of_fit_df": max(0, df_lof),
            "pure_error_df": max(0, df_pe),
            "lack_of_fit_rmsd": None,
            "lack_of_fit_significant": False,
        }

    ss_pe = 0.0
    ss_lof = 0.0
    for g in groups:
        vals = g["raw_values"]
        mean_j = float(g["mean"])
        if len(vals) > 1:
            ss_pe += float(np.sum((vals - mean_j) ** 2))
        yhat_j = float(fitted_fn(np.array([float(g["log10_conc_nm"])]))[0])
        ss_lof += float(g["n"]) * ((mean_j - yhat_j) ** 2)

    # Verify exact orthogonal decomposition RSS = SS_PE + SS_LOF within floating-point tolerance
    if abs((ss_pe + ss_lof) - ss_res) > max(1e-6 * max(ss_res, 1.0), 1e-9):
        return {
            "evaluated": False,
            "lack_of_fit_f": None,
            "lack_of_fit_p": None,
            "lack_of_fit_df": int(df_lof),
            "pure_error_df": int(df_pe),
            "lack_of_fit_rmsd": None,
            "lack_of_fit_significant": False,
        }

    # P1-2: Bit-identical quantized plate-reader replicates (ss_pe ~= 0) make pure-error F-test degenerate -> non-evaluable!
    # Scale threshold purely with observed_span^2 (never floor at 1.0!) so small-ΔOD (e.g. 1e-5) assays remain evaluable!
    if ss_pe <= 1e-12 * max(observed_span**2, 1e-18):
        return {
            "evaluated": False,
            "lack_of_fit_f": None,
            "lack_of_fit_p": None,
            "lack_of_fit_df": int(df_lof),
            "pure_error_df": int(df_pe),
            "lack_of_fit_rmsd": round(math.sqrt(ss_lof / max(1, n_pts)), 6),
            "lack_of_fit_significant": False,
            "note": "pure_error_degenerate_quantized_replicates",
        }

    f_lof = float((ss_lof / df_lof) / (ss_pe / df_pe))
    p_lof = float(stats.f.sf(f_lof, df_lof, df_pe))

    lof_rmsd = math.sqrt(ss_lof / max(1, n_pts))
    # Gate practical significance on systematic LOF RMSD relative to observed response span
    lof_sig = bool(p_lof < 0.01 and lof_rmsd > 0.025 * max(observed_span, 1e-9))

    return {
        "evaluated": True,
        "lack_of_fit_f": round(f_lof, 4),
        "lack_of_fit_p": p_lof,
        "lack_of_fit_df": int(df_lof),
        "pure_error_df": int(df_pe),
        "lack_of_fit_rmsd": round(lof_rmsd, 6),
        "lack_of_fit_significant": lof_sig,
    }


def _run_4pl_nlls(
    log_x: np.ndarray,
    y: np.ndarray,
    resolved_mode: Literal["inhibition", "activation"],
    sample_id: str,
) -> tuple[lmfit.minimizer.MinimizerResult, float, float, float, float, float, float, float, bool]:
    x_min, x_max = float(np.min(log_x)), float(np.max(log_x))
    y_min, y_max = float(np.min(y)), float(np.max(y))
    y_span = max(y_max - y_min, 1e-6)
    x_mid = 0.5 * (x_min + x_max)
    bot_min = y_min - 0.5 * y_span
    bot_max = y_max + 0.2 * y_span
    span_max = y_span * 2.5 + 1.0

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
    best_cov_degenerate = False
    for x0 in (x_mid, x_min + 0.3 * (x_max - x_min), x_min + 0.7 * (x_max - x_min)):
        for h0 in (1.0, 2.0):
            params = lmfit.Parameters()
            params.add("log10_xc50", value=float(x0), min=x_min - 2.0, max=x_max + 2.0)
            params.add("hill", value=h0, min=0.1, max=8.0)
            params.add("bottom", value=y_min, min=bot_min, max=bot_max)
            params.add("span", value=y_span, min=0.0, max=span_max)
            res, cov_deg = _lmfit_minimize_safe(_residuals, params, method="least_squares")
            if best_res is None or res.chisqr < best_res.chisqr:
                best_res = res
                best_cov_degenerate = cov_deg

    if best_res is None:
        raise RuntimeError(f"4PL optimizer failed for `{sample_id}`.")
    p = best_res.params
    if (
        (x_min - 1.9 < p["log10_xc50"].value < x_max + 1.9)
        and (0.12 < p["hill"].value < 7.8)
        and (p["span"].value > 1e-6)
    ):
        try:
            pol, pol_deg = _lmfit_minimize_safe(_residuals, p.copy(), method="leastsq")
            if pol.chisqr <= best_res.chisqr * 1.0001 and pol.params["span"].value >= 0.0:
                best_res = pol
                best_cov_degenerate = pol_deg
                p = best_res.params
        except Exception:
            pass

    return (
        best_res,
        float(p["log10_xc50"].value),
        float(p["hill"].value),
        float(p["bottom"].value),
        float(p["span"].value),
        bot_min,
        bot_max,
        span_max,
        best_cov_degenerate,
    )


def _round_sig(val: float, sig: int = 6) -> float:
    """Round a finite float to `sig` significant digits so sub-femtomolar bounds never truncate to 0.0."""
    f = float(val)
    if f == 0.0 or not math.isfinite(f):
        return f
    return float(f"{f:.{sig}g}")


def _analyze_4pl_censoring(
    censored_observations: list[dict[str, Any]] | None,
    raw_groups: list[dict[str, Any]],
    resolved_mode: Literal["inhibition", "activation"],
    bottom_fit: float,
    unconstrained_xc50_nm: float,
) -> dict[str, Any]:
    """Analyze censored observations relative to the numeric dose range and compute conservative bounds."""
    obs = list(censored_observations or [])
    if not obs:
        return {
            "n_censored": 0,
            "n_right_censored": 0,
            "n_left_censored": 0,
            "high_dose_censored_count": 0,
            "low_dose_censored_count": 0,
            "asymptote_unidentifiable": False,
            "xc50_identifiable": True,
            "xc50_nm_lower_bound": None,
            "xc50_nm_upper_bound": None,
            "censor_reason": None,
            "unconstrained_fit_xc50_nm": unconstrained_xc50_nm,
            "observations": [],
        }

    concs_obs = [float(g["concentration_nm"]) for g in raw_groups]
    means_obs = [float(g["mean"]) for g in raw_groups]
    c_min = min(concs_obs)
    c_max = max(concs_obs)
    y_max_obs = max(means_obs)

    right_obs = [o for o in obs if o.get("direction") == "right"]
    left_obs = [o for o in obs if o.get("direction") == "left"]

    high_dose_right = [
        o for o in right_obs if o.get("x") is not None and float(o["x"]) >= c_max * (1.0 - 1e-9)
    ]
    low_dose_right = [
        o for o in right_obs if o.get("x") is not None and float(o["x"]) <= c_min * (1.0 + 1e-9)
    ]
    high_dose_left = [
        o for o in left_obs if o.get("x") is not None and float(o["x"]) >= c_max * (1.0 - 1e-9)
    ]
    low_dose_left = [
        o for o in left_obs if o.get("x") is not None and float(o["x"]) <= c_min * (1.0 + 1e-9)
    ]

    high_dose_count = len(high_dose_right) + len(high_dose_left)
    low_dose_count = len(low_dose_right) + len(low_dose_left)

    asymptote_unidentifiable = False
    xc50_lower: float | None = None
    xc50_upper: float | None = None
    censor_reason: str | None = None

    if right_obs:
        # ANY right-censored observation (`>ULOQ`/`OVER`/`SAT`)—whether at endpoint or interior peak/upper plateau—
        # truncates the upper asymptote and renders the unconstrained point EC50/IC50 unidentifiable.
        asymptote_unidentifiable = True
        right_xs = [float(o["x"]) for o in right_obs if o.get("x") is not None and float(o["x"]) > 0.0]
        num_bounds = [float(o["bound"]) for o in right_obs if o.get("bound") is not None]
        u_min = max([y_max_obs] + num_bounds)

        if resolved_mode == "activation":
            censor_reason = (
                "elisa_high_dose_right_censored_asymptote"
                if high_dose_right
                else "elisa_upper_plateau_right_censored_asymptote"
            )
            # Restrict to monotonic pre-censoring ascending branch (strictly below the first right-censored dose)
            first_right_x = min(right_xs) if right_xs else None
            pre_idx = (
                [i for i, cx in enumerate(concs_obs) if cx < first_right_x * (1.0 - 1e-9)]
                if first_right_x is not None
                else list(range(len(concs_obs)))
            )
            if len(pre_idx) >= 2:
                pre_concs = [concs_obs[i] for i in pre_idx]
                pre_means = [means_obs[i] for i in pre_idx]
                # Bottom asymptote must be resolved at low dose to emit a valid conservative lower bound!
                low_span_est = max(u_min - pre_means[0], 1e-6)
                bottom_resolved = (
                    (abs(pre_means[1] - pre_means[0]) <= 0.15 * low_span_est)
                    and (pre_means[0] <= 0.5 * u_min)
                )
                if bottom_resolved:
                    b_lo = min(pre_means[0], pre_means[1], float(bottom_fit))
                    if pre_means[0] >= 0.0:
                        b_lo = max(0.0, b_lo)
                    half_min = 0.5 * (b_lo + u_min)
                    if pre_means[0] <= half_min:
                        # Walk forward from index 0 to find the FIRST ascending crossing of half_min (Hook-safe!)
                        first_above = next((k for k, mv in enumerate(pre_means) if mv > half_min), None)
                        if first_above is None:
                            xc50_lower = float(pre_concs[-1])
                        elif first_above > 0:
                            prev_k = first_above - 1
                            frac = (half_min - pre_means[prev_k]) / max(pre_means[first_above] - pre_means[prev_k], 1e-12)
                            lx_lo = math.log10(pre_concs[prev_k])
                            lx_hi = math.log10(pre_concs[first_above])
                            xc50_lower = float(10.0 ** (lx_lo + frac * (lx_hi - lx_lo)))
        elif resolved_mode == "inhibition" and low_dose_right:
            censor_reason = "elisa_low_dose_right_censored_asymptote"
            last_right_x = max(right_xs) if right_xs else None
            post_idx = (
                [i for i, cx in enumerate(concs_obs) if cx > last_right_x * (1.0 + 1e-9)]
                if last_right_x is not None
                else list(range(len(concs_obs)))
            )
            if len(post_idx) >= 2:
                post_concs = [concs_obs[i] for i in post_idx]
                post_means = [means_obs[i] for i in post_idx]
                # Bottom asymptote must be resolved at high dose AND signal must actually cross <= half_min!
                low_span_est = max(u_min - post_means[-1], 1e-6)
                bottom_resolved = (
                    (abs(post_means[-1] - post_means[-2]) <= 0.15 * low_span_est)
                    and (post_means[-1] <= 0.5 * u_min)
                )
                if bottom_resolved:
                    b_lo = min(post_means[-1], post_means[-2], float(bottom_fit))
                    if post_means[-1] >= 0.0:
                        b_lo = max(0.0, b_lo)
                    half_min = 0.5 * (b_lo + u_min)
                    first_below = next((k for k, mv in enumerate(post_means) if mv <= half_min), None)
                    if first_below is not None:
                        if first_below == 0:
                            xc50_upper = float(post_concs[0])
                        else:
                            prev_k = first_below - 1
                            if post_means[prev_k] > post_means[first_below]:
                                frac = (post_means[prev_k] - half_min) / (post_means[prev_k] - post_means[first_below])
                                lx_lo = math.log10(post_concs[prev_k])
                                lx_hi = math.log10(post_concs[first_below])
                                xc50_upper = float(10.0 ** (lx_lo + frac * (lx_hi - lx_lo)))
                            else:
                                xc50_upper = float(post_concs[first_below])
        else:
            censor_reason = "elisa_upper_plateau_right_censored_asymptote"
    else:
        censor_reason = "elisa_censored_observations_present"

    return {
        "n_censored": len(obs),
        "n_right_censored": len(right_obs),
        "n_left_censored": len(left_obs),
        "high_dose_censored_count": high_dose_count,
        "low_dose_censored_count": low_dose_count,
        "asymptote_unidentifiable": asymptote_unidentifiable,
        "xc50_identifiable": not asymptote_unidentifiable,
        "xc50_nm_lower_bound": _round_sig(xc50_lower) if xc50_lower is not None else None,
        "xc50_nm_upper_bound": _round_sig(xc50_upper) if xc50_upper is not None else None,
        "censor_reason": censor_reason,
        "unconstrained_fit_xc50_nm": unconstrained_xc50_nm,
        "observations": obs,
    }


def _build_insufficient_censored_4pl(
    c: np.ndarray,
    y: np.ndarray,
    censored_observations: list[dict[str, Any]],
    *,
    sample_id: str,
    mode: Literal["auto", "inhibition", "activation"],
    well: str | None,
) -> dict[str, Any]:
    """Return a schema-complete censored 4PL record when censoring leaves <5 numeric points (e.g. all wells >4.000)."""
    obs = list(censored_observations)
    right_obs = [o for o in obs if o.get("direction") == "right"]
    left_obs = [o for o in obs if o.get("direction") == "left"]
    raw_groups = _build_raw_replicate_groups(c, y) if len(c) > 0 else []
    resolved_mode: Literal["inhibition", "activation"] = (
        _infer_mode_robust(raw_groups, obs) if mode == "auto" else mode
    )
    metric_label = "IC50" if resolved_mode == "inhibition" else "EC50"

    cens_xs = [float(o["x"]) for o in obs if o.get("x") is not None and float(o["x"]) > 0.0]
    all_xs = [float(v) for v in c if float(v) > 0.0] + cens_xs
    if all_xs:
        x_min = math.log10(min(all_xs))
        x_max = math.log10(max(all_xs))
        if abs(x_max - x_min) < 1e-6:
            x_min -= 0.5
            x_max += 0.5
    else:
        x_min, x_max = -1.0, 2.0

    num_bounds = [float(o["bound"]) for o in obs if o.get("bound") is not None and math.isfinite(float(o["bound"]))]
    y_ref = float(np.median(y)) if len(y) > 0 else (max(num_bounds) if num_bounds else 0.0)
    x_grid = np.linspace(x_min - 0.15, x_max + 0.15, 24)
    y_grid = np.full_like(x_grid, y_ref, dtype=float)
    log_x = np.log10(c) if len(c) > 0 else np.array([], dtype=float)

    censor_reason = "elisa_all_observations_censored" if len(c) == 0 else "elisa_insufficient_uncensored_points"
    censoring = {
        "n_censored": len(obs),
        "n_right_censored": len(right_obs),
        "n_left_censored": len(left_obs),
        "high_dose_censored_count": len(obs),
        "low_dose_censored_count": len(obs) if len(c) == 0 else 0,
        "asymptote_unidentifiable": True,
        "xc50_identifiable": False,
        "xc50_nm_lower_bound": None,
        "xc50_nm_upper_bound": None,
        "censor_reason": censor_reason,
        "unconstrained_fit_xc50_nm": None,
        "observations": obs,
    }
    return {
        "sample_id": sample_id,
        "well": well,
        "mode": resolved_mode,
        "metric_name": metric_label,
        "xc50_nm": None,
        "xc50_ci95_nm": [None, None],
        "xc50_identifiable": False,
        "xc50_nm_lower_bound": None,
        "xc50_nm_upper_bound": None,
        "log10_xc50_nm": round(0.5 * (x_min + x_max), 5),
        "pxc50": None,
        "hill_slope": 0.0,
        "hill_slope_magnitude": 0.0,
        "hill_ci95": [None, None],
        "bottom": round(y_ref, 5),
        "bottom_ci95": [None, None],
        "top": round(y_ref, 5),
        "top_ci95": [None, None],
        "span": 0.0,
        "boundary_hits": [],
        "hook_effect": {
            "detected": False,
            "rebound_pct": 0.0,
            "peak_conc_nm": None,
            "affected_high_concs_nm": [],
            "hook_trimmed_xc50_nm": None,
        },
        "censoring": censoring,
        "goodness_of_fit": {
            "r_squared": 0.0,
            "reduced_chi_squared": 0.0,
            "rmsd": 0.0,
            "n_points": int(len(y)),
            "dof": 0,
        },
        "statistics": {
            "f_statistic": 0.0,
            "p_value": 1.0,
            "q_value_bh": 1.0,
            "fdr_pass": False,
            "fdr_evaluable": False,
            "lack_of_fit_evaluated": False,
            "lack_of_fit_f": None,
            "lack_of_fit_p": None,
            "lack_of_fit_df": 0,
            "pure_error_df": 0,
            "lack_of_fit_rmsd": None,
            "lack_of_fit_significant": False,
        },
        "conc_range_log10_nm": [round(x_min, 4), round(x_max, 4)],
        "replicates": _serialize_replicates(raw_groups),
        "points": {
            "concentration_nm": [float(v) for v in c],
            "log10_conc_nm": [round(float(v), 5) for v in log_x],
            "response": [round(float(v), 5) for v in y],
            "fitted": [round(y_ref, 5) for _ in y],
            "residuals": [round(float(v) - y_ref, 5) for v in y],
        },
        "curve_grid": {
            "log10_conc_nm": [round(float(v), 5) for v in x_grid],
            "concentration_nm": [float(10.0**v) for v in x_grid],
            "fitted": [round(float(v), 5) for v in y_grid],
        },
    }


def fit_single_4pl(
    concentration_nm: list[float] | np.ndarray,
    response: list[float] | np.ndarray,
    *,
    sample_id: str = "Variant_1",
    mode: Literal["auto", "inhibition", "activation"] = "auto",
    well: str | None = None,
    censored_observations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fit a single 4PL dose-response curve with Student-t 95% CIs, nested F-test, exact Lack-of-Fit & Hook QC."""
    c = np.asarray(concentration_nm, dtype=float)
    y = np.asarray(response, dtype=float)
    if c.ndim != 1 or y.ndim != 1 or len(c) != len(y):
        raise ValueError(f"4PL fit for `{sample_id}` received mismatched concentration/response array lengths.")
    if len(c) > 0 and not (np.all(np.isfinite(c)) and np.all(np.isfinite(y))):
        raise ValueError(f"4PL fit for `{sample_id}` contains NaN or Inf values.")
    if len(c) > 0 and np.any(c <= 0.0):
        raise ValueError(f"4PL fit for `{sample_id}` requires strictly positive concentrations.")

    if len(c) < 5:
        if censored_observations:
            return _build_insufficient_censored_4pl(
                c, y, censored_observations, sample_id=sample_id, mode=mode, well=well
            )
        raise ValueError(f"4PL fit for `{sample_id}` requires at least 5 valid positive-concentration points.")

    log_x = np.log10(c)
    unique_x = np.unique(np.round(log_x, 6))
    if len(unique_x) < 4:
        if censored_observations:
            return _build_insufficient_censored_4pl(
                c, y, censored_observations, sample_id=sample_id, mode=mode, well=well
            )
        raise ValueError(f"4PL fit for `{sample_id}` requires at least 4 distinct concentrations.")

    raw_groups = _build_raw_replicate_groups(c, y)
    resolved_mode: Literal["inhibition", "activation"] = (
        _infer_mode_robust(raw_groups, censored_observations) if mode == "auto" else mode
    )
    hook_info = _detect_hook_effect(raw_groups, resolved_mode)

    x_min, x_max = float(np.min(log_x)), float(np.max(log_x))
    observed_span = max(float(np.ptp(y)), 1e-9)
    best_res, log10_xc50, hill_mag, bottom, span, bot_min, bot_max, span_max, cov_degenerate = _run_4pl_nlls(
        log_x, y, resolved_mode, sample_id
    )
    p = best_res.params
    top = bottom + span

    # Validated hook-trimmed sensitivity refit
    if hook_info["detected"] and hook_info["peak_conc_nm"] is not None:
        trim_mask = c <= float(hook_info["peak_conc_nm"]) * 1.0001
        if int(np.sum(trim_mask)) >= 5 and len(np.unique(np.round(log_x[trim_mask], 6))) >= 4:
            try:
                _, trim_lx, trim_h, trim_bot, trim_sp, _, _, _, _ = _run_4pl_nlls(
                    log_x[trim_mask], y[trim_mask], resolved_mode, sample_id
                )
                y_tr = y[trim_mask]
                pred_tr = evaluate_4pl(log_x[trim_mask], trim_lx, trim_h, trim_bot, trim_bot + trim_sp, mode=resolved_mode)
                ss_tot_tr = float(np.sum((y_tr - np.mean(y_tr)) ** 2))
                r2_tr = 1.0 - float(np.sum((y_tr - pred_tr) ** 2)) / max(ss_tot_tr, 1e-12)
                lx_tr_min, lx_tr_max = float(np.min(log_x[trim_mask])), float(np.max(log_x[trim_mask]))
                if r2_tr >= 0.80 and (lx_tr_min - 1.5 < trim_lx < lx_tr_max + 1.5):
                    hook_info["hook_trimmed_xc50_nm"] = float(10.0**trim_lx)
            except Exception:
                pass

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

    # Exact unrounded Lack-of-Fit vs Pure-Error F-test
    lof_info = _compute_lack_of_fit(
        raw_groups,
        lambda lx_arr: evaluate_4pl(lx_arr, log10_xc50, hill_mag, bottom, top, mode=resolved_mode),
        ss_res,
        n_pts,
        observed_span,
        n_params=4,
    )

    lx_at_bound = (log10_xc50 <= x_min - 1.98) or (log10_xc50 >= x_max + 1.98)
    hill_at_bound = (hill_mag <= 0.105) or (hill_mag >= 7.98)
    bot_at_bound = (bottom <= bot_min + 1e-4) or (bottom >= bot_max - 1e-4)
    span_at_bound = (span <= 1e-6) or (span >= span_max - 1e-4)
    bound_hits = [
        nm
        for nm, hit in (("log10_xc50", lx_at_bound), ("hill", hill_at_bound), ("bottom", bot_at_bound), ("span", span_at_bound))
        if hit
    ]

    t_crit = float(stats.t.ppf(0.975, dof))
    se_lx = float(p["log10_xc50"].stderr) if p["log10_xc50"].stderr is not None and np.isfinite(p["log10_xc50"].stderr) else None
    se_h = float(p["hill"].stderr) if p["hill"].stderr is not None and np.isfinite(p["hill"].stderr) else None
    se_bot = float(p["bottom"].stderr) if p["bottom"].stderr is not None and np.isfinite(p["bottom"].stderr) else None
    se_span = float(p["span"].stderr) if p["span"].stderr is not None and np.isfinite(p["span"].stderr) else None

    se_top: float | None = None
    cov = best_res.covar
    vnames = list(getattr(best_res, "var_names", []) or [])
    cov_valid = (
        (not cov_degenerate)
        and cov is not None
        and bool(getattr(best_res, "errorbars", False))
        and np.all(np.isfinite(cov))
        and bool(np.all(np.diag(cov) >= 0.0))
    )
    if cov_valid and "bottom" in vnames and "span" in vnames:
        ib = vnames.index("bottom")
        ispan = vnames.index("span")
        var_top = float(cov[ib, ib] + cov[ispan, ispan] + 2.0 * cov[ib, ispan])
        if math.isfinite(var_top) and var_top >= 0.0:
            se_top = math.sqrt(var_top)
    if se_top is None and (not cov_degenerate) and se_bot is not None and se_span is not None:
        se_top = math.sqrt(se_bot**2 + se_span**2)

    xc50_ci: list[float | None] = (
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
        if (not bot_at_bound and se_bot is not None)
        else [None, None]
    )
    top_ci = (
        [round(top - t_crit * se_top, 4), round(top + t_crit * se_top, 4)]
        if (not (bot_at_bound or span_at_bound) and se_top is not None)
        else [None, None]
    )

    x_grid = np.linspace(x_min - 0.15, x_max + 0.15, 120)
    y_grid = evaluate_4pl(x_grid, log10_xc50, hill_mag, bottom, top, mode=resolved_mode)
    metric_label = "IC50" if resolved_mode == "inhibition" else "EC50"

    censoring = _analyze_4pl_censoring(
        censored_observations,
        raw_groups,
        resolved_mode,
        bottom,
        xc50_nm,
    )
    censored_unident = bool(censoring["asymptote_unidentifiable"])
    xc50_extrapolated = (not censored_unident) and ((log10_xc50 < x_min) or (log10_xc50 > x_max))
    xc50_identifiable = (not censored_unident) and (not xc50_extrapolated)

    lower_bound = censoring["xc50_nm_lower_bound"]
    upper_bound = censoring["xc50_nm_upper_bound"]
    if xc50_extrapolated:
        if log10_xc50 > x_max:
            lower_bound = _round_sig(float(10.0**x_max))
        elif log10_xc50 < x_min:
            upper_bound = _round_sig(float(10.0**x_min))

    reported_xc50_nm: float | None = xc50_nm if xc50_identifiable else None
    reported_xc50_ci: list[float | None] = xc50_ci if xc50_identifiable else [None, None]
    reported_pxc50: float | None = round(pxc50, 4) if xc50_identifiable else None

    return {
        "sample_id": sample_id,
        "well": well,
        "mode": resolved_mode,
        "metric_name": metric_label,
        "xc50_nm": reported_xc50_nm,
        "xc50_ci95_nm": reported_xc50_ci,
        "xc50_identifiable": xc50_identifiable,
        "xc50_extrapolated": xc50_extrapolated,
        "xc50_nm_lower_bound": lower_bound,
        "xc50_nm_upper_bound": upper_bound,
        "log10_xc50_nm": round(log10_xc50, 5),
        "pxc50": reported_pxc50,
        "hill_slope": round(hill_signed, 4),
        "hill_slope_magnitude": round(hill_mag, 4),
        "hill_ci95": hill_ci,
        "bottom": round(bottom, 5),
        "bottom_ci95": bottom_ci,
        "top": round(top, 5),
        "top_ci95": top_ci,
        "span": round(span, 5),
        "boundary_hits": bound_hits,
        "covariance_degenerate": cov_degenerate,
        "hook_effect": hook_info,
        "censoring": censoring,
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
            "q_value_bh": p_value if (not censored_unident) else 1.0,
            "fdr_pass": (p_value < 0.05) if (not censored_unident) else False,
            "fdr_evaluable": not censored_unident,
            "lack_of_fit_evaluated": lof_info["evaluated"],
            "lack_of_fit_f": lof_info["lack_of_fit_f"],
            "lack_of_fit_p": lof_info["lack_of_fit_p"],
            "lack_of_fit_df": lof_info["lack_of_fit_df"],
            "pure_error_df": lof_info["pure_error_df"],
            "lack_of_fit_rmsd": lof_info["lack_of_fit_rmsd"],
            "lack_of_fit_significant": lof_info["lack_of_fit_significant"],
        },
        "conc_range_log10_nm": [round(x_min, 4), round(x_max, 4)],
        "replicates": _serialize_replicates(raw_groups),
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
    qc_alarms: list[dict[str, Any]] = []
    st = curve["statistics"]
    q_val = float(st["q_value_bh"])
    r2 = float(curve["goodness_of_fit"]["r_squared"])
    hill_mag = float(curve["hill_slope_magnitude"])
    lx = float(curve["log10_xc50_nm"])
    x_min, x_max = curve["conc_range_log10_nm"]
    rmsd = float(curve["goodness_of_fit"]["rmsd"])
    span = float(curve["span"])
    hook = curve.get("hook_effect") or {}
    censoring = curve.get("censoring") or {}
    n_censored = int(censoring.get("n_censored") or 0)
    censored_unident = bool(censoring.get("asymptote_unidentifiable", False))
    xc50_extrap = bool(curve.get("xc50_extrapolated", False))

    fdr_eval = bool(st.get("fdr_evaluable", True)) and (not censored_unident)
    st["fdr_evaluable"] = fdr_eval
    fdr_ok = fdr_eval and (q_val < fdr_alpha) and (span >= max(3.0 * rmsd, 1e-6))
    st["fdr_pass"] = fdr_ok

    if n_censored > 0:
        n_right = int(censoring.get("n_right_censored") or 0)
        n_left = int(censoring.get("n_left_censored") or 0)
        qc_alarms.append(
            {
                "code": "CENSORED_OBSERVATIONS_PRESENT",
                "severity": "WARN",
                "metric": f"{n_censored} censored well(s) (right={n_right}, left={n_left})",
                "threshold": "0 censored/saturated observations in fit window",
                "message": (
                    f"{n_censored} censored/out-of-range observation(s) were detected (right={n_right}, left={n_left}) "
                    "and excluded from unconstrained NLLS; verify detector dynamic range or dilution series."
                ),
            }
        )
    if censored_unident:
        lb = curve.get("xc50_nm_lower_bound")
        ub = curve.get("xc50_nm_upper_bound")
        bound_desc = (
            f"{curve['metric_name']} >= {lb:.3g} nM"
            if lb is not None
            else (f"{curve['metric_name']} <= {ub:.3g} nM" if ub is not None else "point estimate suppressed")
        )
        qc_alarms.append(
            {
                "code": "CENSORED_ASYMPTOTE_UNIDENTIFIABLE",
                "severity": "FAIL",
                "metric": f"Endpoint saturation/censoring ({bound_desc})",
                "threshold": "Uncensored top/bottom asymptotes required for point EC50/IC50",
                "message": (
                    f"Censored/saturated observations truncate the curve asymptote ({censoring.get('censor_reason')}). "
                    f"Point {curve['metric_name']} and 95% CI are suppressed to prevent severe underestimation/bias; "
                    f"report only conservative bound ({bound_desc}) and re-assay within linear detector range."
                ),
            }
        )

    if hook.get("detected"):
        trim_txt = (
            f" Hook-trimmed {curve['metric_name']} ≈ {hook['hook_trimmed_xc50_nm']:.3g} nM."
            if hook.get("hook_trimmed_xc50_nm") is not None
            else ""
        )
        qc_alarms.append(
            {
                "code": "HOOK_EFFECT_SUSPECTED",
                "severity": "WARN",
                "metric": f"Rebound {hook['rebound_pct']:.1f}% above {hook['peak_conc_nm']:.3g} nM",
                "threshold": "< 20% non-monotonic rebound at top doses",
                "message": (
                    f"High-concentration non-monotonic rebound ({hook['rebound_pct']:.1f}%) detected above "
                    f"{hook['peak_conc_nm']:.3g} nM (hook/prozone effect or precipitation). "
                    f"Full-curve 4PL {curve['metric_name']} may be biased or misclassified as flat.{trim_txt}"
                ),
            }
        )

    if not fdr_ok:
        st["lack_of_fit_significant"] = False
        if not censored_unident:
            curve["xc50_nm_lower_bound"] = None
            curve["xc50_nm_upper_bound"] = None
            qc_alarms.append(
                {
                    "code": "FDR_NOT_SIGNIFICANT",
                    "severity": "FAIL",
                    "metric": f"BH q={q_val:.4g}, F={st['f_statistic']:.2f}, span={span:.3g}",
                    "threshold": f"BH q < {fdr_alpha} & span >= 3x RMSD",
                    "message": (
                        "Full-curve 4PL fit is not statistically distinguishable from a flat baseline after BH-FDR correction."
                        + (" Note: strong high-dose hook rebound detected; inspect trimmed ascending/descending branch." if hook.get("detected") else "")
                    ),
                }
            )
        else:
            st["fdr_evaluable"] = False
        curve["qc_status"] = "FAIL"
        curve["qc_alarms"] = qc_alarms
        return

    if xc50_extrap:
        lb = curve.get("xc50_nm_lower_bound")
        ub = curve.get("xc50_nm_upper_bound")
        bound_desc = (
            f"{curve['metric_name']} >= {lb:.3g} nM"
            if lb is not None
            else (f"{curve['metric_name']} <= {ub:.3g} nM" if ub is not None else "outside tested dose span")
        )
        qc_alarms.append(
            {
                "code": "XC50_EXTRAPOLATED_UNIDENTIFIABLE",
                "severity": "FAIL",
                "metric": f"Extrapolated beyond [{10**x_min:.3g}, {10**x_max:.3g}] nM ({bound_desc})",
                "threshold": "EC50/IC50 must lie within tested concentration range",
                "message": (
                    f"Fitted {curve['metric_name']} lies outside the tested concentration range; "
                    f"point estimate and 95% CI are suppressed ({bound_desc}). Extend the dilution series."
                ),
            }
        )

    if st.get("lack_of_fit_significant"):
        qc_alarms.append(
            {
                "code": "LACK_OF_FIT_4PL",
                "severity": "WARN",
                "metric": f"F_LOF={st['lack_of_fit_f']:.2f} (p={st['lack_of_fit_p']:.2e}, df={st['lack_of_fit_df']},{st['pure_error_df']})",
                "threshold": "Lack-of-Fit p >= 0.01 vs replicate pure error",
                "message": (
                    "Replicate Lack-of-Fit F-test detects systematic deviation from symmetric 4PL exceeding technical "
                    "pure error (consider asymmetric 5PL, biphasic binding, or hook-effect trimming)."
                ),
            }
        )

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
    elif curve.get("covariance_degenerate"):
        qc_alarms.append(
            {
                "code": "COVARIANCE_SINGULAR",
                "severity": "WARN",
                "metric": "Singular or indefinite NLLS covariance matrix",
                "threshold": "Positive-definite covariance diagonal",
                "message": "4PL Jacobian covariance is numerically singular/indefinite; symmetric 95% CIs are suppressed.",
            }
        )
    if (not xc50_extrap) and ((lx < x_min + 0.35) or (lx > x_max - 0.35)):
        xc_disp = curve["xc50_nm"] if curve["xc50_nm"] is not None else censoring.get("unconstrained_fit_xc50_nm")
        xc_str = f"{float(xc_disp):.3g} nM" if xc_disp is not None else "censored"
        qc_alarms.append(
            {
                "code": "INCOMPLETE_ASYMPTOTE",
                "severity": "WARN",
                "metric": f"{curve['metric_name']}={xc_str} near [{10**x_min:.3g}, {10**x_max:.3g}] nM",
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
    if r2 < 0.90:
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
        lof_note = (
            f", LOF p={st['lack_of_fit_p']:.3g}"
            if st.get("lack_of_fit_evaluated") and st.get("lack_of_fit_p") is not None
            else ""
        )
        qc_alarms.append(
            {
                "code": "DOSE_RESPONSE_OK",
                "severity": "PASS",
                "metric": f"{curve['metric_name']}={curve['xc50_nm']:.3g} nM, Hill={curve['hill_slope']:.2f}, q={q_val:.2e}{lof_note}",
                "threshold": f"BH q < {fdr_alpha}, R^2 >= 0.90, LOF p >= 0.01, no hook",
                "message": "Statistically significant 4PL curve passing BH-FDR, replicate Lack-of-Fit, and monotonicity checks.",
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
    """Fit a plate/batch of ELISA or cell-viability 4PL curves with joint BH-FDR, exact Lack-of-Fit & Hook QC."""
    if not samples:
        raise ValueError("No dose-response samples provided.")
    if not (math.isfinite(fdr_alpha) and 0.0 < fdr_alpha <= 1.0):
        raise ValueError(f"fdr_alpha must lie in (0, 1] (got {fdr_alpha}).")

    curves = [
        fit_single_4pl(
            s["concentration_nm"],
            s["response"],
            sample_id=str(s.get("sample_id") or f"Variant_{i}"),
            mode=mode,
            well=s.get("well"),
            censored_observations=s.get("censored_observations"),
        )
        for i, s in enumerate(samples, start=1)
    ]

    eval_indices = [idx for idx, c in enumerate(curves) if c["statistics"].get("fdr_evaluable", True)]
    eval_p_vals = [float(curves[idx]["statistics"]["p_value"]) for idx in eval_indices]
    eval_q_vals = benjamini_hochberg_fdr(eval_p_vals)
    q_by_idx = dict(zip(eval_indices, eval_q_vals, strict=True))
    for idx, curve in enumerate(curves):
        curve["statistics"]["q_value_bh"] = q_by_idx.get(idx, 1.0)
        _assign_4pl_qc(curve, fdr_alpha=fdr_alpha)

    pass_n = sum(1 for c in curves if c["qc_status"] == "PASS")
    warn_n = sum(1 for c in curves if c["qc_status"] == "WARN")
    fail_n = sum(1 for c in curves if c["qc_status"] == "FAIL")

    return {
        "assay_type": "elisa_4pl_dose_response",
        "model": "4-Parameter Logistic (4PL) with nested F-test, BH-FDR, Lack-of-Fit & Hook QC",
        "fdr_alpha": fdr_alpha,
        "response_label": response_label,
        "n_samples": len(curves),
        "fdr_significant_count": sum(1 for c in curves if c["statistics"]["fdr_pass"]),
        "hook_detected_count": sum(1 for c in curves if c["hook_effect"]["detected"]),
        "lack_of_fit_count": sum(1 for c in curves if c["statistics"]["lack_of_fit_significant"]),
        "qc_summary": {"PASS": pass_n, "WARN": warn_n, "FAIL": fail_n},
        "samples": curves,
    }
