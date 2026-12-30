"""Clean-room SciPy / lmfit SPR & BLI global kinetics engine with AICc/BIC auto-model selection.

Supported mechanistic models (all global shared-Rmax nonlinear least squares):
  1. `langmuir_1to1` (p=3: k_on, k_off, R_max) — exact closed-form 1:1 Langmuir binding.
  2. `mass_transport_limited` (p=4: k_on, k_off, R_max, Da = k_on * R_max / k_t) — exact Biacore/Myszka (1998)
     quasi-steady-state surface-compartment ODE solved analytically to machine precision via principal-branch
     Lambert-W (`scipy.special.lambertw`) / exact log-domain Newton refinement. Zero stiff ringing, zero
     substepping DoS for arbitrarily long dissociation windows, and 100% unit-invariant across SPR (RU) and BLI (nm).
  3. `two_state_conformational` (p=5: k_a1, k_d1, k_a2, k_d2, R_max) — exact analytical 2x2 matrix exponential
     (Putzer / Cayley-Hamilton with cancellation-free `expm1`) for A + B <-> AB <-> AB*.

Model Selection & Industrial QC:
  - Compares all 3 models via full-precision Gaussian NLLS AICc, BIC, ΔAICc, Akaike weights, and RMSD reduction.
  - Enforces strict parsimony (ΔAICc >= 10, >= 5% RMSD reduction, interior optimum `boundary_hits == []`, and
    physical non-degeneracy) before upgrading from 1:1 Langmuir.
  - Preserves all industrial QC gates: model-coherent 5% flat-dissociation censoring (propagated to all serialized
    views), active-model local R_max dispersion (>1.25x), surface overload, baseline drift, and two-sided K_D bracketing.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal

import lmfit
import numpy as np
from scipy import special, stats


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


def _compute_info_criteria_raw(ss_res: float, n_points: int, n_fit_params: int) -> dict[str, float]:
    """Compute full-precision Gaussian NLLS AIC, AICc, and BIC (K = p + 1 including variance)."""
    n = max(1, int(n_points))
    k = int(n_fit_params) + 1
    rss = max(float(ss_res), 1e-18)
    aic = n * math.log(rss / n) + 2.0 * k
    denom = n - k - 1
    aicc = (aic + (2.0 * k * (k + 1.0)) / denom) if denom > 0 else (aic + 1e6)
    bic = n * math.log(rss / n) + k * math.log(n)
    return {"aic": aic, "aicc": aicc, "bic": bic, "n_params": float(n_fit_params)}


def _validate_sim_scalars(t: np.ndarray, conc_m: float, r_max: float, t_assoc: float, t_diss: float) -> bool:
    if t.size == 0 or not np.all(np.isfinite(t)):
        raise ValueError("time_s must be a non-empty finite array.")
    if not (math.isfinite(conc_m) and math.isfinite(r_max) and math.isfinite(t_assoc) and math.isfinite(t_diss)):
        raise ValueError("Simulator scalar parameters must be finite.")
    if t_diss < t_assoc:
        raise ValueError(f"t_diss_start ({t_diss}) must be >= t_assoc_start ({t_assoc}).")
    return conc_m > 0.0 and r_max > 0.0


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
    if not _validate_sim_scalars(t, conc_m, r_max, t_assoc_start, t_diss_start):
        return np.zeros_like(t, dtype=float)
    if not (math.isfinite(k_on) and math.isfinite(k_off)) or k_on <= 0.0 or k_off <= 0.0:
        return np.zeros_like(t, dtype=float)

    out = np.zeros_like(t, dtype=float)
    k_obs = k_on * conc_m + k_off
    r_eq = r_max * (k_on * conc_m) / k_obs
    assoc_dur = max(0.0, t_diss_start - t_assoc_start)
    r_at_diss = r_eq * (1.0 - math.exp(-min(700.0, k_obs * assoc_dur)))

    assoc_mask = (t >= t_assoc_start) & (t <= t_diss_start)
    diss_mask = t > t_diss_start

    if np.any(assoc_mask):
        ta = np.maximum(0.0, t[assoc_mask] - t_assoc_start)
        out[assoc_mask] = r_eq * (-np.expm1(-np.minimum(700.0, k_obs * ta)))
    if np.any(diss_mask):
        td = np.maximum(0.0, t[diss_mask] - t_diss_start)
        out[diss_mask] = r_at_diss * np.exp(-np.minimum(700.0, k_off * td))
    return out


def _solve_mtl_phase_exact(
    dt_arr: np.ndarray,
    r0: float,
    r_eq: float,
    q_rate: float,
    r_max: float,
    da: float,
) -> np.ndarray:
    """Exact analytical solution of Biacore/Myszka 1D MTL ODE over arbitrary dt array via Lambert-W / log-Newton.

    ODE: dR/dt = Q * (R_eq - R) / (1 + Da * (1 - R / R_max))
    With w = R - R_eq, v = Da / R_max, gamma = 1 + v * (R_max - R_eq) > 0, z = -(v / gamma) * w:
      z * exp(z) = z0 * exp(z0 - (Q / gamma) * dt)
    Zero oscillation at any stiffness, O(N) vectorized, exact to machine precision for arbitrary dt!
    """
    dt = np.maximum(0.0, np.asarray(dt_arr, dtype=float))
    w0 = r0 - r_eq
    if abs(w0) < 1e-15 or q_rate <= 0.0:
        return np.full_like(dt, r_eq, dtype=float)
    if da <= 1e-9:
        # Exact 1:1 Langmuir limit (zero division by v)
        return np.clip(r_eq + w0 * np.exp(-np.minimum(700.0, q_rate * dt)), 0.0, r_max)

    v = da / max(r_max, 1e-30)
    gamma = 1.0 + v * max(0.0, r_max - r_eq)
    z0 = -(v / gamma) * w0  # > 0 for association (r0 < r_eq); in (-1, 0) for dissociation (r0 > r_eq=0)
    decay = (q_rate / gamma) * dt

    if z0 > 0.0:
        # Association branch: solve ln(z) + z = log_rhs = ln(z0) + z0 - decay for z in (0, z0]
        log_rhs = math.log(z0) + z0 - decay
        z = np.empty_like(dt, dtype=float)
        small = log_rhs < 60.0
        if np.any(small):
            rhs = np.exp(np.maximum(-700.0, log_rhs[small]))
            z[small] = np.real(special.lambertw(rhs, k=0))
        if np.any(~small):
            # Overflow-safe asymptotic initialization + 4 Halley/Newton steps on ln(z) + z = log_rhs
            lr = log_rhs[~small]
            zk = np.maximum(1e-12, lr - np.log(np.maximum(1.0, lr)))
            for _ in range(5):
                f = np.log(zk) + zk - lr
                zk = np.maximum(1e-15, zk - f / (1.0 / zk + 1.0))
            z[~small] = zk
    else:
        # Dissociation branch: z0 in (-1, 0), so z0 * exp(z0 - decay) is strictly in (-1/e, 0) -> real W_0!
        arg = z0 * np.exp(np.clip(z0 - decay, -700.0, 0.0))
        arg = np.maximum(arg, -math.exp(-1.0) + 1e-15)
        z = np.real(special.lambertw(arg, k=0))

    r_out = r_eq - (gamma / v) * z
    return np.clip(r_out, 0.0, r_max)


def simulate_mtl_1to1(
    time_s: np.ndarray,
    conc_m: float,
    k_on: float,
    k_off: float,
    r_max: float,
    k_t: float,
    t_assoc_start: float = 0.0,
    t_diss_start: float = 120.0,
) -> np.ndarray:
    """Evaluate exact analytical Mass-Transport-Limited (MTL) 1:1 sensorgram (order-independent, O(N), zero ringing)."""
    t = np.asarray(time_s, dtype=float)
    if not _validate_sim_scalars(t, conc_m, r_max, t_assoc_start, t_diss_start):
        return np.zeros_like(t, dtype=float)
    if not (math.isfinite(k_on) and math.isfinite(k_off) and math.isfinite(k_t)) or k_on <= 0.0 or k_off <= 0.0 or k_t <= 0.0:
        return np.zeros_like(t, dtype=float)

    da = (k_on * r_max) / k_t
    k_obs = k_on * conc_m + k_off
    r_eq = r_max * (k_on * conc_m) / k_obs
    assoc_dur = max(0.0, t_diss_start - t_assoc_start)

    out = np.zeros_like(t, dtype=float)
    assoc_mask = (t >= t_assoc_start) & (t <= t_diss_start)
    diss_mask = t > t_diss_start

    if np.any(assoc_mask):
        ta = np.maximum(0.0, t[assoc_mask] - t_assoc_start)
        out[assoc_mask] = _solve_mtl_phase_exact(ta, 0.0, r_eq, k_obs, r_max, da)
    if np.any(diss_mask):
        r_at_diss = float(_solve_mtl_phase_exact(np.array([assoc_dur]), 0.0, r_eq, k_obs, r_max, da)[0])
        td = np.maximum(0.0, t[diss_mask] - t_diss_start)
        out[diss_mask] = _solve_mtl_phase_exact(td, r_at_diss, 0.0, k_off, r_max, da)
    return out


def _apply_expm_2x2(
    m00: float,
    m01: float,
    m10: float,
    m11: float,
    dt_arr: np.ndarray,
    z0: float,
    z1: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact closed-form exp(M * t) @ [z0, z1]^T for any stable 2x2 matrix M (cancellation-free)."""
    tr = m00 + m11
    mu = 0.5 * tr
    a = m00 - mu
    b = m01
    c = m10
    d = m11 - mu
    disc = a * a + b * c

    if disc > 1e-20:
        delta = math.sqrt(disc)
        lam1 = mu + delta
        lam2 = mu - delta
        e1 = np.exp(np.clip(lam1 * dt_arr, -700.0, 50.0))
        e2 = np.exp(np.clip(lam2 * dt_arr, -700.0, 50.0))
        c_term = 0.5 * (e1 + e2)
        # Cancellation-free sinh(delta*t)/delta * exp(mu*t) = 0.5 * e1 * (-expm1(-2*delta*t)) / delta
        s_term = 0.5 * e1 * (-np.expm1(-np.minimum(700.0, 2.0 * delta * dt_arr))) / delta
        mz0 = a * z0 + b * z1
        mz1 = c * z0 + d * z1
        return c_term * z0 + s_term * mz0, c_term * z1 + s_term * mz1
    if disc < -1e-20:
        omega = math.sqrt(-disc)
        em = np.exp(np.clip(mu * dt_arr, -700.0, 50.0))
        c_term = em * np.cos(omega * dt_arr)
        s_term = em * np.sin(omega * dt_arr) / omega
        mz0 = a * z0 + b * z1
        mz1 = c * z0 + d * z1
        return c_term * z0 + s_term * mz0, c_term * z1 + s_term * mz1

    em = np.exp(np.clip(mu * dt_arr, -700.0, 50.0))
    mz0 = a * z0 + b * z1
    mz1 = c * z0 + d * z1
    return em * (z0 + dt_arr * mz0), em * (z1 + dt_arr * mz1)


def simulate_two_state(
    time_s: np.ndarray,
    conc_m: float,
    k_a1: float,
    k_d1: float,
    k_a2: float,
    k_d2: float,
    r_max: float,
    t_assoc_start: float = 0.0,
    t_diss_start: float = 120.0,
) -> np.ndarray:
    """Evaluate exact analytical 2-state conformational change model: A + B <-> AB <-> AB*."""
    t = np.asarray(time_s, dtype=float)
    if not _validate_sim_scalars(t, conc_m, r_max, t_assoc_start, t_diss_start):
        return np.zeros_like(t, dtype=float)
    if not all(math.isfinite(x) and x > 0.0 for x in (k_a1, k_d1, k_a2, k_d2)):
        return np.zeros_like(t, dtype=float)

    out = np.zeros_like(t, dtype=float)
    kc = k_a1 * conc_m
    ma00 = -(kc + k_d1 + k_a2)
    ma01 = -(kc - k_d2)
    ma10 = k_a2
    ma11 = -k_d2

    denom_inf = kc * (k_a2 + k_d2) + k_d1 * k_d2
    x1_inf = r_max * (kc * k_d2) / max(denom_inf, 1e-30)
    x2_inf = r_max * (kc * k_a2) / max(denom_inf, 1e-30)

    assoc_dur = max(0.0, t_diss_start - t_assoc_start)
    assoc_mask = (t >= t_assoc_start) & (t <= t_diss_start)
    diss_mask = t > t_diss_start

    if np.any(assoc_mask):
        ta = np.maximum(0.0, t[assoc_mask] - t_assoc_start)
        zx1, zx2 = _apply_expm_2x2(ma00, ma01, ma10, ma11, ta, -x1_inf, -x2_inf)
        out[assoc_mask] = np.maximum(0.0, (x1_inf + zx1) + (x2_inf + zx2))

    if np.any(diss_mask):
        zx1_d, zx2_d = _apply_expm_2x2(ma00, ma01, ma10, ma11, np.array([assoc_dur]), -x1_inf, -x2_inf)
        x1_d = float(x1_inf + zx1_d[0])
        x2_d = float(x2_inf + zx2_d[0])
        md00 = -(k_d1 + k_a2)
        md01 = k_d2
        md10 = k_a2
        md11 = -k_d2
        td = np.maximum(0.0, t[diss_mask] - t_diss_start)
        dx1, dx2 = _apply_expm_2x2(md00, md01, md10, md11, td, x1_d, x2_d)
        out[diss_mask] = np.maximum(0.0, dx1 + dx2)

    return out


def _two_state_slow_diss_rate(k_d1: float, k_a2: float, k_d2: float) -> float:
    """Return the magnitude of the slower dissociation eigenvalue |lambda_slow| of M_d."""
    tr = k_d1 + k_a2 + k_d2
    det = k_d1 * k_d2
    disc = max(0.0, tr * tr - 4.0 * det)
    return max(1e-9, 0.5 * (tr - math.sqrt(disc)))


def _estimate_initial_params(
    active_curves: list[dict[str, Any]],
    t_assoc: float,
    t_diss: float,
) -> tuple[float, float, float]:
    top = max(active_curves, key=lambda c: c["concentration_nm"])
    t = np.asarray(top["time_s"], dtype=float)
    y = np.asarray(top["response"], dtype=float)
    c_max_m = top["concentration_nm"] * 1e-9

    near_diss = np.abs(t - t_diss)
    idx_d = int(np.argmin(near_diss))
    r_d = float(np.median(y[max(0, idx_d - 2) : min(len(y), idx_d + 2)]))
    r_d = max(r_d, float(np.percentile(y, 95)), 1e-3)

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

    r_max_est = max(1e-2, r_d * 1.15)
    return math.log10(k_on_est), math.log10(k_off_est), r_max_est


def _numerical_covariance(res_fn: Any, best_vals: np.ndarray, redchi: float) -> np.ndarray | None:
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


def _safe_pow10_ci(center: float, se: float, crit: float, scale: float = 1.0) -> list[float | None]:
    half = crit * se
    if not math.isfinite(half) or half > 12.0:
        return [None, None]
    lo_exp = center - half
    hi_exp = center + half
    if abs(lo_exp) > 250.0 or abs(hi_exp) > 250.0:
        return [None, None]
    return [float((10.0**lo_exp) * scale), float((10.0**hi_exp) * scale)]


def _compute_local_rmax_diagnostic(
    active_curves: list[dict[str, Any]],
    selected_id: str,
    active_params: dict[str, Any],
    lkon_1to1: float,
    lkoff_1to1: float,
    t_assoc: float,
    t_diss: float,
) -> dict[str, Any]:
    """Compute per-concentration Local-Rmax spread under the active selected model (preventing false 1:1 alarms on 2-state/MTL)."""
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
    per_curve: list[dict[str, Any]] = []
    valid_rmaxes: list[float] = []

    if selected_id == "langmuir_1to1":
        # Full Biacore variable-projection fit over (log10_kon, log10_koff) + analytic per-curve Rmax_i
        def _vp_residuals(params: lmfit.Parameters) -> np.ndarray:
            kon = 10.0 ** float(params["log10_kon"].value)
            koff = 10.0 ** float(params["log10_koff"].value)
            parts: list[np.ndarray] = []
            for c_nm, t_fit, y_fit, _ in slices:
                u = simulate_langmuir_1to1(t_fit, c_nm * 1e-9, kon, koff, 1.0, t_assoc, t_diss)
                denom = float(np.dot(u, u))
                r_loc = max(1e-6, float(np.dot(y_fit, u) / denom)) if denom > 1e-12 else 0.0
                parts.append(y_fit - r_loc * u)
            return np.concatenate(parts)

        vp_params = lmfit.Parameters()
        vp_params.add("log10_kon", value=float(np.clip(lkon_1to1, 1.5, 8.5)), min=1.0, max=9.0)
        vp_params.add("log10_koff", value=float(np.clip(lkoff_1to1, -6.5, 0.5)), min=-7.0, max=1.0)
        try:
            vp_res = _lmfit_minimize_safe(_vp_residuals, vp_params, method="least_squares")
            k_on = 10.0 ** float(vp_res.params["log10_kon"].value)
            k_off = 10.0 ** float(vp_res.params["log10_koff"].value)
        except Exception:
            k_on, k_off = 10.0**lkon_1to1, 10.0**lkoff_1to1

        for c_nm, t_fit, y_fit, curve_peak in slices:
            u = simulate_langmuir_1to1(t_fit, c_nm * 1e-9, k_on, k_off, 1.0, t_assoc, t_diss)
            denom = float(np.dot(u, u))
            r_loc = float(np.dot(y_fit, u) / denom) if denom > 1e-12 else float("nan")
            included = np.isfinite(r_loc) and r_loc > 0 and curve_peak >= 0.15 * global_peak
            if included:
                valid_rmaxes.append(r_loc)
            per_curve.append(
                {"concentration_nm": c_nm, "local_rmax": round(r_loc, 4) if np.isfinite(r_loc) else None, "included_in_spread": bool(included)}
            )
    elif selected_id == "two_state_conformational":
        # Two-state model is strictly linear in R_max -> exact closed-form projection under active 2-state kinetics!
        ka1 = float(active_params["k_on_m_inv_s_inv"])
        kd1 = float(active_params["k_off_s_inv"])
        ka2 = float(active_params["k_a2_s_inv"])
        kd2 = float(active_params["k_d2_s_inv"])
        for c_nm, t_fit, y_fit, curve_peak in slices:
            u = simulate_two_state(t_fit, c_nm * 1e-9, ka1, kd1, ka2, kd2, 1.0, t_assoc, t_diss)
            denom = float(np.dot(u, u))
            r_loc = float(np.dot(y_fit, u) / denom) if denom > 1e-12 else float("nan")
            included = np.isfinite(r_loc) and r_loc > 0 and curve_peak >= 0.15 * global_peak
            if included:
                valid_rmaxes.append(r_loc)
            per_curve.append(
                {"concentration_nm": c_nm, "local_rmax": round(r_loc, 4) if np.isfinite(r_loc) else None, "included_in_spread": bool(included)}
            )
    else:
        # MTL: scalar per-curve local R_max fit holding global (k_on, k_off, k_t) fixed
        kon = float(active_params["k_on_m_inv_s_inv"])
        koff = float(active_params["k_off_s_inv"])
        kt = float(active_params["k_t_unit_m_inv_s_inv"])
        r_global = max(1e-3, float(active_params["rmax"]))
        mtl_any_failed = False
        for c_nm, t_fit, y_fit, curve_peak in slices:
            qualifying = curve_peak >= 0.15 * global_peak
            p1 = lmfit.Parameters()
            p1.add("rmax_loc", value=r_global, min=1e-4, max=r_global * 10.0 + 10.0)
            converged_loc = False
            try:
                r1 = _lmfit_minimize_safe(
                    lambda pr, _t=t_fit, _y=y_fit, _c=c_nm * 1e-9: _y - simulate_mtl_1to1(_t, _c, kon, koff, float(pr["rmax_loc"].value), kt, t_assoc, t_diss),
                    p1,
                    method="least_squares",
                    max_nfev=200,
                )
                converged_loc = bool(r1.success)
                r_loc = float(r1.params["rmax_loc"].value) if converged_loc else float("nan")
            except Exception:
                r_loc = float("nan")
            if qualifying and not converged_loc:
                mtl_any_failed = True
            included = converged_loc and np.isfinite(r_loc) and r_loc > 0 and qualifying
            if included:
                valid_rmaxes.append(r_loc)
            per_curve.append(
                {
                    "concentration_nm": c_nm,
                    "local_rmax": round(r_loc, 4) if np.isfinite(r_loc) else None,
                    "included_in_spread": bool(included),
                    "converged": converged_loc,
                }
            )
        evaluated = (len(valid_rmaxes) >= 2 and min(valid_rmaxes) > 0 and not mtl_any_failed)
        spread_val: float | None = round(float(max(valid_rmaxes) / min(valid_rmaxes)), 4) if evaluated else None
        return {
            "evaluated_under_model": selected_id,
            "evaluated": evaluated,
            "per_curve": per_curve,
            "valid_count": len(valid_rmaxes),
            "spread_ratio": spread_val,
        }

    evaluated_lin = len(valid_rmaxes) >= 2 and min(valid_rmaxes) > 0
    spread = round(float(max(valid_rmaxes) / min(valid_rmaxes)), 4) if evaluated_lin else None
    return {
        "evaluated_under_model": selected_id,
        "evaluated": evaluated_lin,
        "per_curve": per_curve,
        "valid_count": len(valid_rmaxes),
        "spread_ratio": spread,
    }


def _fit_mtl_model(
    fit_slices: list[tuple[float, np.ndarray, np.ndarray]],
    y_all: np.ndarray,
    ss_tot: float,
    lkon_base: float,
    lkoff_base: float,
    rmax_base: float,
    t_assoc: float,
    t_diss: float,
) -> dict[str, Any]:
    """Unit-invariant MTL global fit parameterized by dimensionless `log10_da = log10(k_on * R_max / k_t)`."""
    n_points = len(y_all)
    dof = max(1, n_points - 4)

    def _res_vec(vec: np.ndarray) -> np.ndarray:
        kon = 10.0 ** float(vec[0])
        koff = 10.0 ** float(vec[1])
        rm = float(vec[2])
        da = 10.0 ** float(vec[3])
        kt = (kon * rm) / max(da, 1e-30)
        return np.concatenate(
            [y_arr - simulate_mtl_1to1(t_arr, c_m, kon, koff, rm, kt, t_assoc, t_diss) for c_m, t_arr, y_arr in fit_slices]
        )

    def _lm_res(params: lmfit.Parameters) -> np.ndarray:
        return _res_vec(
            np.array(
                [params["log10_kon"].value, params["log10_koff"].value, params["rmax"].value, params["log10_da"].value],
                dtype=float,
            )
        )

    rm_safe = max(1e-3, float(rmax_base))
    seeds = [
        (lkon_base + 0.1, lkoff_base, rm_safe, -0.3),  # Da = 0.5
        (lkon_base + 0.4, lkoff_base + 0.2, rm_safe * 1.05, 0.7),  # Da = 5.0
        (lkon_base + 0.8, lkoff_base + 0.4, rm_safe * 1.15, 1.4),  # Da = 25.0
    ]

    best_res: lmfit.minimizer.MinimizerResult | None = None
    for s_kon, s_koff, s_rm, s_lda in seeds:
        params = lmfit.Parameters()
        params.add("log10_kon", value=float(np.clip(s_kon, 1.5, 8.8)), min=1.0, max=9.5)
        params.add("log10_koff", value=float(np.clip(s_koff, -6.5, 0.5)), min=-7.0, max=1.0)
        params.add("rmax", value=max(1e-3, float(s_rm)), min=1e-4, max=1e5)
        params.add("log10_da", value=float(np.clip(s_lda, -2.0, 2.5)), min=-2.5, max=3.0)
        res = _lmfit_minimize_safe(_lm_res, params, method="least_squares", max_nfev=200)
        if best_res is None or res.chisqr < best_res.chisqr:
            best_res = res

    if best_res is None:
        raise RuntimeError("MTL optimizer failed to converge.")

    p = best_res.params
    lkon = float(p["log10_kon"].value)
    lkoff = float(p["log10_koff"].value)
    rmax = float(p["rmax"].value)
    lda = float(p["log10_da"].value)

    resid = _res_vec(np.array([lkon, lkoff, rmax, lda], dtype=float))
    ss_res = float(np.sum(resid**2))
    r_sq = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    red_chi2 = ss_res / dof
    rmsd = math.sqrt(ss_res / max(1, n_points))

    covar = best_res.covar
    if covar is None or covar.shape != (4, 4) or not np.all(np.isfinite(covar)) or np.any(np.diag(covar) < 0.0):
        covar = _numerical_covariance(_res_vec, np.array([lkon, lkoff, rmax, lda], dtype=float), red_chi2)

    k_on = 10.0**lkon
    k_off = 10.0**lkoff
    da = 10.0**lda
    k_t = (k_on * rmax) / max(da, 1e-30)
    lkt = math.log10(max(k_t, 1e-30))
    kd_m = k_off / k_on
    kd_nm = kd_m * 1e9

    t_crit = float(stats.t.ppf(0.975, dof))
    kon_bound = (lkon <= 1.005) or (lkon >= 9.495)
    koff_bound = (lkoff <= -6.995) or (lkoff >= 0.995)
    rmax_bound = (rmax <= 2e-4) or (rmax >= 99990.0)
    da_low_bound = lda <= -2.48
    da_high_bound = lda >= 2.98
    b_hits = [
        nm
        for nm, h in (
            ("log10_kon", kon_bound),
            ("log10_koff", koff_bound),
            ("rmax", rmax_bound),
            ("log10_da", da_low_bound or da_high_bound),
        )
        if h
    ]

    kon_ci: list[float | None] = [None, None]
    koff_ci: list[float | None] = [None, None]
    kd_ci: list[float | None] = [None, None]
    rmax_ci: list[float | None] = [None, None]
    kt_ci: list[float | None] = [None, None]
    if covar is not None:
        se_kon = math.sqrt(max(0.0, float(covar[0, 0])))
        se_koff = math.sqrt(max(0.0, float(covar[1, 1])))
        se_rm = math.sqrt(max(0.0, float(covar[2, 2])))
        se_kd = math.sqrt(max(0.0, float(covar[1, 1] + covar[0, 0] - 2.0 * covar[0, 1])))
        if not kon_bound:
            kon_ci = _safe_pow10_ci(lkon, se_kon, t_crit)
        if not koff_bound:
            koff_ci = _safe_pow10_ci(lkoff, se_koff, t_crit)
        if not (kon_bound or koff_bound):
            kd_ci = _safe_pow10_ci(lkoff - lkon, se_kd, t_crit, scale=1e9)
        if not rmax_bound and math.isfinite(se_rm) and t_crit * se_rm < 1e6:
            rmax_ci = [float(max(0.0, rmax - t_crit * se_rm)), float(rmax + t_crit * se_rm)]
        # Propagate log10(k_t) = log10_kon + log10(rmax) - log10_da
        if not (kon_bound or rmax_bound or da_low_bound or da_high_bound):
            grad_kt = np.array([1.0, 0.0, 1.0 / (rmax * math.log(10.0)), -1.0], dtype=float)
            var_lkt = float(grad_kt @ covar @ grad_kt)
            if math.isfinite(var_lkt) and var_lkt >= 0.0:
                kt_ci = _safe_pow10_ci(lkt, math.sqrt(var_lkt), t_crit)

    ic_raw = _compute_info_criteria_raw(ss_res, n_points, 4)
    return {
        "model_id": "mass_transport_limited",
        "display_name": "1:1 Mass-Transport-Limited (MTL)",
        "dof": dof,
        "n_params": 4,
        "aic": round(ic_raw["aic"], 3),
        "aicc": round(ic_raw["aicc"], 3),
        "bic": round(ic_raw["bic"], 3),
        "_aicc_raw": ic_raw["aicc"],
        "_da_low_bound": da_low_bound,
        "r_squared": round(r_sq, 6),
        "chi_squared": round(ss_res, 6),
        "reduced_chi_squared": round(red_chi2, 6),
        "rmsd": round(rmsd, 5),
        "converged": bool(best_res.success),
        "boundary_hits": b_hits,
        "parameters": {
            "k_on_m_inv_s_inv": k_on,
            "k_on_ci95": kon_ci,
            "k_off_s_inv": k_off,
            "k_off_ci95": koff_ci,
            "kd_m": kd_m,
            "kd_nm": kd_nm,
            "kd_nm_ci95": kd_ci,
            "rmax": rmax,
            "rmax_ci95": rmax_ci,
            "k_t_unit_m_inv_s_inv": k_t,
            "k_t_response_unit_m_inv_s_inv": k_t,
            "k_t_ci95": kt_ci,
            "damkohler_number": round(da, 4),
        },
        "_eval_curve": lambda t_arr, c_m: simulate_mtl_1to1(t_arr, c_m, k_on, k_off, rmax, k_t, t_assoc, t_diss),
    }


def _fit_two_state_model(
    fit_slices: list[tuple[float, np.ndarray, np.ndarray]],
    y_all: np.ndarray,
    ss_tot: float,
    lkon_base: float,
    lkoff_base: float,
    rmax_base: float,
    t_assoc: float,
    t_diss: float,
) -> dict[str, Any]:
    """Fit global 2-state conformational change model (A + B <-> AB <-> AB*) via exact 2x2 expm."""
    n_points = len(y_all)
    dof = max(1, n_points - 5)

    def _res_vec(vec: np.ndarray) -> np.ndarray:
        ka1 = 10.0 ** float(vec[0])
        kd1 = 10.0 ** float(vec[1])
        ka2 = 10.0 ** float(vec[2])
        kd2 = 10.0 ** float(vec[3])
        rm = float(vec[4])
        return np.concatenate(
            [y_arr - simulate_two_state(t_arr, c_m, ka1, kd1, ka2, kd2, rm, t_assoc, t_diss) for c_m, t_arr, y_arr in fit_slices]
        )

    def _lm_res(params: lmfit.Parameters) -> np.ndarray:
        return _res_vec(
            np.array(
                [
                    params["log10_ka1"].value,
                    params["log10_kd1"].value,
                    params["log10_ka2"].value,
                    params["log10_kd2"].value,
                    params["rmax"].value,
                ],
                dtype=float,
            )
        )

    rm_safe = max(1e-3, float(rmax_base))
    seeds = [
        (lkon_base + 0.1, min(0.0, lkoff_base + 0.8), -2.0, -3.2, rm_safe * 1.05),
        (lkon_base, min(-0.5, lkoff_base + 0.4), -2.6, -3.8, rm_safe * 1.10),
    ]

    best_res: lmfit.minimizer.MinimizerResult | None = None
    for s_ka1, s_kd1, s_ka2, s_kd2, s_rm in seeds:
        params = lmfit.Parameters()
        params.add("log10_ka1", value=float(np.clip(s_ka1, 1.5, 8.8)), min=1.0, max=9.5)
        params.add("log10_kd1", value=float(np.clip(s_kd1, -5.5, 0.5)), min=-6.0, max=1.0)
        params.add("log10_ka2", value=float(np.clip(s_ka2, -5.5, 0.2)), min=-6.0, max=0.5)
        params.add("log10_kd2", value=float(np.clip(s_kd2, -5.5, 0.2)), min=-6.0, max=0.5)
        params.add("rmax", value=max(1e-3, float(s_rm)), min=1e-4, max=1e5)
        res = _lmfit_minimize_safe(_lm_res, params, method="least_squares", max_nfev=220)
        if best_res is None or res.chisqr < best_res.chisqr:
            best_res = res

    if best_res is None:
        raise RuntimeError("Two-state conformational optimizer failed to converge.")

    p = best_res.params
    lka1 = float(p["log10_ka1"].value)
    lkd1 = float(p["log10_kd1"].value)
    lka2 = float(p["log10_ka2"].value)
    lkd2 = float(p["log10_kd2"].value)
    rmax = float(p["rmax"].value)

    resid = _res_vec(np.array([lka1, lkd1, lka2, lkd2, rmax], dtype=float))
    ss_res = float(np.sum(resid**2))
    r_sq = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    red_chi2 = ss_res / dof
    rmsd = math.sqrt(ss_res / max(1, n_points))

    covar = best_res.covar
    if covar is None or covar.shape != (5, 5) or not np.all(np.isfinite(covar)) or np.any(np.diag(covar) < 0.0):
        covar = _numerical_covariance(_res_vec, np.array([lka1, lkd1, lka2, lkd2, rmax], dtype=float), red_chi2)

    ka1 = 10.0**lka1
    kd1 = 10.0**lkd1
    ka2 = 10.0**lka2
    kd2 = 10.0**lkd2
    kd_app_m = (kd1 / ka1) * (kd2 / (ka2 + kd2))
    kd_app_nm = kd_app_m * 1e9
    ab_star_frac = ka2 / (ka2 + kd2)
    slow_eig = _two_state_slow_diss_rate(kd1, ka2, kd2)

    t_crit = float(stats.t.ppf(0.975, dof))
    b_flags = {
        "log10_ka1": (lka1 <= 1.005) or (lka1 >= 9.495),
        "log10_kd1": (lkd1 <= -5.995) or (lkd1 >= 0.995),
        "log10_ka2": (lka2 <= -5.995) or (lka2 >= 0.495),
        "log10_kd2": (lkd2 <= -5.995) or (lkd2 >= 0.495),
        "rmax": (rmax <= 2e-4) or (rmax >= 99990.0),
    }
    b_hits = [k for k, v in b_flags.items() if v]

    ka1_ci: list[float | None] = [None, None]
    kd1_ci: list[float | None] = [None, None]
    ka2_ci: list[float | None] = [None, None]
    kd2_ci: list[float | None] = [None, None]
    rmax_ci: list[float | None] = [None, None]
    kd_app_ci: list[float | None] = [None, None]

    if covar is not None:
        if not b_flags["log10_ka1"]:
            ka1_ci = _safe_pow10_ci(lka1, math.sqrt(max(0.0, float(covar[0, 0]))), t_crit)
        if not b_flags["log10_kd1"]:
            kd1_ci = _safe_pow10_ci(lkd1, math.sqrt(max(0.0, float(covar[1, 1]))), t_crit)
        if not b_flags["log10_ka2"]:
            ka2_ci = _safe_pow10_ci(lka2, math.sqrt(max(0.0, float(covar[2, 2]))), t_crit)
        if not b_flags["log10_kd2"]:
            kd2_ci = _safe_pow10_ci(lkd2, math.sqrt(max(0.0, float(covar[3, 3]))), t_crit)
        se_rm = math.sqrt(max(0.0, float(covar[4, 4])))
        if not b_flags["rmax"] and math.isfinite(se_rm) and t_crit * se_rm < 1e6:
            rmax_ci = [float(max(0.0, rmax - t_crit * se_rm)), float(rmax + t_crit * se_rm)]
        # Exact analytical gradient of log10(K_D_app) = lkd1 - lka1 + lkd2 - log10(10^lka2 + 10^lkd2):
        # d/d(lka2) = -ka2/(ka2+kd2) = -ab_star_frac; d/d(lkd2) = 1 - kd2/(ka2+kd2) = +ab_star_frac
        if not any(b_flags[k] for k in ("log10_ka1", "log10_kd1", "log10_ka2", "log10_kd2")):
            grad = np.array([-1.0, 1.0, -ab_star_frac, ab_star_frac, 0.0], dtype=float)
            var_lkd_app = float(grad @ covar @ grad)
            if math.isfinite(var_lkd_app) and var_lkd_app >= 0.0:
                kd_app_ci = _safe_pow10_ci(math.log10(max(kd_app_m, 1e-30)), math.sqrt(var_lkd_app), t_crit, scale=1e9)

    ic_raw = _compute_info_criteria_raw(ss_res, n_points, 5)
    return {
        "model_id": "two_state_conformational",
        "display_name": "Two-State Conformational Change",
        "dof": dof,
        "n_params": 5,
        "aic": round(ic_raw["aic"], 3),
        "aicc": round(ic_raw["aicc"], 3),
        "bic": round(ic_raw["bic"], 3),
        "_aicc_raw": ic_raw["aicc"],
        "_slow_diss_eig": slow_eig,
        "r_squared": round(r_sq, 6),
        "chi_squared": round(ss_res, 6),
        "reduced_chi_squared": round(red_chi2, 6),
        "rmsd": round(rmsd, 5),
        "converged": bool(best_res.success),
        "boundary_hits": b_hits,
        "parameters": {
            "k_on_m_inv_s_inv": ka1,
            "k_on_ci95": ka1_ci,
            "k_off_s_inv": kd1,
            "k_off_ci95": kd1_ci,
            "k_a2_s_inv": ka2,
            "k_a2_ci95": ka2_ci,
            "k_d2_s_inv": kd2,
            "k_d2_ci95": kd2_ci,
            "kd_m": kd_app_m,
            "kd_nm": kd_app_nm,
            "kd_nm_ci95": kd_app_ci,
            "rmax": rmax,
            "rmax_ci95": rmax_ci,
            "ab_star_equilibrium_fraction": round(ab_star_frac, 4),
        },
        "_eval_curve": lambda t_arr, c_m: simulate_two_state(t_arr, c_m, ka1, kd1, ka2, kd2, rmax, t_assoc, t_diss),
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
    model_selection: Literal["auto", "1to1", "mtl", "two_state"] = "auto",
    censored_observations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Perform global SPR/BLI NLLS fitting (1:1 Langmuir, MTL, Two-State) with AICc/BIC selection & full QC."""
    if not curves:
        raise ValueError("No SPR/BLI curves provided.")
    if not (math.isfinite(association_start_s) and math.isfinite(dissociation_start_s)):
        raise ValueError("association_start_s and dissociation_start_s must be finite numbers.")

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

    blank_curves = [c for c in cleaned_curves if float(c["concentration_nm"]) <= 0.0]
    active_raw = sorted([c for c in cleaned_curves if float(c["concentration_nm"]) > 0.0], key=lambda c: c["concentration_nm"])
    if len(active_raw) < 2:
        raise ValueError("Global kinetics fitting requires at least 2 positive analyte concentrations.")

    blank_subtracted = False
    active_curves: list[dict[str, Any]] = []
    if blank_curves:
        bt = np.asarray(blank_curves[0]["time_s"], dtype=float)
        by = np.asarray(blank_curves[0]["response"], dtype=float)
        blank_subtracted = True
        for c in active_raw:
            t = np.asarray(c["time_s"], dtype=float)
            y = np.asarray(c["response"], dtype=float)
            active_curves.append({"concentration_nm": float(c["concentration_nm"]), "time_s": t, "response": y - np.interp(t, bt, by)})
    else:
        for c in active_raw:
            active_curves.append(
                {"concentration_nm": float(c["concentration_nm"]), "time_s": np.asarray(c["time_s"], dtype=float), "response": np.asarray(c["response"], dtype=float)}
            )

    max_time = max(float(np.max(c["time_s"])) for c in active_curves)
    if dissociation_start_s <= association_start_s:
        raise ValueError(
            f"dissociation_start_s ({dissociation_start_s}) must exceed association_start_s ({association_start_s})."
        )
    if max_time <= dissociation_start_s:
        raise ValueError(f"Sensorgram ends at {max_time} s before dissociation_start_s ({dissociation_start_s} s).")

    fit_slices: list[tuple[float, np.ndarray, np.ndarray]] = []
    for c in active_curves:
        mask = c["time_s"] >= association_start_s
        if np.sum(mask) < 5:
            continue
        fit_slices.append((c["concentration_nm"] * 1e-9, c["time_s"][mask], c["response"][mask]))
    if len(fit_slices) < 2:
        raise ValueError("Fewer than 2 curves contain sufficient points after association_start_s.")

    # --- 1. Baseline 1:1 Langmuir global fit ---
    def _residuals_vec(vec: np.ndarray) -> np.ndarray:
        k_on_v = 10.0 ** float(vec[0])
        k_off_v = 10.0 ** float(vec[1])
        r_max_v = float(vec[2])
        return np.concatenate(
            [
                y_arr - simulate_langmuir_1to1(t_arr, c_m, k_on_v, k_off_v, r_max_v, association_start_s, dissociation_start_s)
                for c_m, t_arr, y_arr in fit_slices
            ]
        )

    def _lmfit_residuals(params: lmfit.Parameters) -> np.ndarray:
        return _residuals_vec(
            np.array([params["log10_kon"].value, params["log10_koff"].value, params["rmax"].value], dtype=float)
        )

    lkon0, lkoff0, rmax0 = _estimate_initial_params(active_curves, association_start_s, dissociation_start_s)
    seeds = [
        (lkon0, lkoff0, rmax0),
        (min(7.5, lkon0 + 0.8), max(-5.5, lkoff0 - 0.8), rmax0 * 1.1),
        (max(3.0, lkon0 - 0.8), min(-1.0, lkoff0 + 0.8), max(1e-2, rmax0 * 0.85)),
    ]

    best_res: lmfit.minimizer.MinimizerResult | None = None
    for s_kon, s_koff, s_rmax in seeds:
        params = lmfit.Parameters()
        params.add("log10_kon", value=float(np.clip(s_kon, 1.5, 8.5)), min=1.0, max=9.0)
        params.add("log10_koff", value=float(np.clip(s_koff, -6.5, 0.5)), min=-7.0, max=1.0)
        params.add("rmax", value=max(1e-3, float(s_rmax)), min=1e-4, max=1e5)
        res = _lmfit_minimize_safe(_lmfit_residuals, params, method="least_squares")
        if best_res is None or res.chisqr < best_res.chisqr:
            best_res = res

    if best_res is None:
        raise RuntimeError("SPR global 1:1 Langmuir optimizer failed to converge on all initial seeds.")
    p_opt = best_res.params
    lkon = float(p_opt["log10_kon"].value)
    lkoff = float(p_opt["log10_koff"].value)
    rmax = float(p_opt["rmax"].value)
    if (1.05 < lkon < 8.95) and (-6.95 < lkoff < 0.95) and (rmax > 5e-4):
        try:
            polish = _lmfit_minimize_safe(_lmfit_residuals, p_opt.copy(), method="leastsq")
            if polish.chisqr <= best_res.chisqr * 1.0001:
                best_res = polish
                p_opt = best_res.params
                lkon = float(p_opt["log10_kon"].value)
                lkoff = float(p_opt["log10_koff"].value)
                rmax = float(p_opt["rmax"].value)
        except Exception:
            pass

    k_on_1to1 = 10.0**lkon
    k_off_1to1 = 10.0**lkoff
    kd_m_1to1 = k_off_1to1 / k_on_1to1
    kd_nm_1to1 = kd_m_1to1 * 1e9
    log10_kd = lkoff - lkon

    y_all = np.concatenate([y for _, _, y in fit_slices])
    resid_all = _residuals_vec(np.array([lkon, lkoff, rmax], dtype=float))
    n_points = int(len(y_all))
    dof_1to1 = max(1, n_points - 3)
    ss_res_1to1 = float(np.sum(resid_all**2))
    ss_tot = float(np.sum((y_all - np.mean(y_all)) ** 2))
    r_sq_1to1 = float(1.0 - ss_res_1to1 / ss_tot) if ss_tot > 1e-12 else 0.0
    red_chi2_1to1 = ss_res_1to1 / dof_1to1
    rmsd_1to1 = math.sqrt(ss_res_1to1 / max(1, n_points))

    covar = best_res.covar
    if covar is None or covar.shape != (3, 3) or not np.all(np.isfinite(covar)) or np.any(np.diag(covar) < 0.0):
        covar = _numerical_covariance(_residuals_vec, np.array([lkon, lkoff, rmax], dtype=float), red_chi2_1to1)

    t_crit = float(stats.t.ppf(0.975, dof_1to1))
    boundary_hits_1to1: list[str] = []
    kon_at_bound = (lkon <= 1.005) or (lkon >= 8.995)
    koff_at_bound = (lkoff <= -6.995) or (lkoff >= 0.995)
    rmax_at_bound = (rmax <= 2e-4) or (rmax >= 99990.0)
    if kon_at_bound:
        boundary_hits_1to1.append("log10_kon")
    if koff_at_bound:
        boundary_hits_1to1.append("log10_koff")
    if rmax_at_bound:
        boundary_hits_1to1.append("rmax")

    kon_ci: list[float | None] = [None, None]
    koff_ci: list[float | None] = [None, None]
    kd_nm_ci: list[float | None] = [None, None]
    rmax_ci: list[float | None] = [None, None]
    cov_available = False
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
        cov_available = True

    ic_1to1 = _compute_info_criteria_raw(ss_res_1to1, n_points, 3)
    model_1to1: dict[str, Any] = {
        "model_id": "langmuir_1to1",
        "display_name": "1:1 Langmuir",
        "dof": dof_1to1,
        "n_params": 3,
        "aic": round(ic_1to1["aic"], 3),
        "aicc": round(ic_1to1["aicc"], 3),
        "bic": round(ic_1to1["bic"], 3),
        "_aicc_raw": ic_1to1["aicc"],
        "r_squared": round(r_sq_1to1, 6),
        "chi_squared": round(ss_res_1to1, 6),
        "reduced_chi_squared": round(red_chi2_1to1, 6),
        "rmsd": round(rmsd_1to1, 5),
        "converged": bool(best_res.success),
        "boundary_hits": boundary_hits_1to1,
        "parameters": {
            "k_on_m_inv_s_inv": k_on_1to1,
            "k_on_ci95": kon_ci,
            "k_off_s_inv": k_off_1to1,
            "k_off_ci95": koff_ci,
            "kd_m": kd_m_1to1,
            "kd_nm": kd_nm_1to1,
            "kd_nm_ci95": kd_nm_ci,
            "rmax": rmax,
            "rmax_ci95": rmax_ci,
        },
        "_eval_curve": lambda t_arr, c_m: simulate_langmuir_1to1(
            t_arr, c_m, k_on_1to1, k_off_1to1, rmax, association_start_s, dissociation_start_s
        ),
    }

    # --- 2. Evaluate Advanced Candidates (always run all 3 so AICc table stays complete across manual switches!) ---
    candidate_models: dict[str, dict[str, Any]] = {"langmuir_1to1": model_1to1}
    try:
        candidate_models["mass_transport_limited"] = _fit_mtl_model(
            fit_slices, y_all, ss_tot, lkon, lkoff, rmax, association_start_s, dissociation_start_s
        )
    except Exception as exc:
        if model_selection == "mtl":
            raise RuntimeError(f"Explicit MTL model fit failed: {exc}") from exc

    try:
        candidate_models["two_state_conformational"] = _fit_two_state_model(
            fit_slices, y_all, ss_tot, lkon, lkoff, rmax, association_start_s, dissociation_start_s
        )
    except Exception as exc:
        if model_selection == "two_state":
            raise RuntimeError(f"Explicit Two-State model fit failed: {exc}") from exc

    # Full-precision ΔAICc, Akaike weights, and residual RMSD improvement relative to 1:1 Langmuir
    min_aicc_raw = min(float(m["_aicc_raw"]) for m in candidate_models.values())
    raw_weights = {mid: math.exp(-0.5 * min(700.0, float(m["_aicc_raw"]) - min_aicc_raw)) for mid, m in candidate_models.items()}
    sum_w = sum(raw_weights.values()) or 1.0
    for mid, m in candidate_models.items():
        m["delta_aicc"] = round(float(m["_aicc_raw"]) - min_aicc_raw, 3)
        m["akaike_weight"] = round(raw_weights[mid] / sum_w, 4)
        m["residual_reduction_pct"] = round(100.0 * (rmsd_1to1 - m["rmsd"]) / max(rmsd_1to1, 1e-12), 2)

    # Parsimonious AICc recommendation requiring interior optimum (`boundary_hits == []`) and physical non-degeneracy
    recommended_model = "langmuir_1to1"
    recommendation_reason = "1:1 Langmuir is preferred by parsimony (no complex model achieves ΔAICc >= 10, >= 5% RMSD reduction, and interior optimum)."
    best_complex_id: str | None = None
    best_complex_aicc_raw = float(model_1to1["_aicc_raw"])

    for cid in ("mass_transport_limited", "two_state_conformational"):
        cm = candidate_models.get(cid)
        if cm is None:
            continue
        gain_aicc = float(model_1to1["_aicc_raw"]) - float(cm["_aicc_raw"])
        rmsd_red = cm["residual_reduction_pct"]
        if gain_aicc < 10.0 or rmsd_red < 5.0:
            continue
        if cid == "mass_transport_limited":
            da_v = float(cm["parameters"].get("damkohler_number", 0.0))
            if da_v < 0.15 or cm.get("_da_low_bound") or any(b != "log10_da" for b in cm["boundary_hits"]):
                continue
        if cid == "two_state_conformational":
            if cm["boundary_hits"]:
                continue
            ab_frac = float(cm["parameters"].get("ab_star_equilibrium_fraction", 0.0))
            kd1_v = float(cm["parameters"]["k_off_s_inv"])
            kd2_v = float(cm["parameters"]["k_d2_s_inv"])
            if ab_frac < 0.05 or ab_frac > 0.995 or abs(math.log10(max(kd1_v, 1e-12) / max(kd2_v, 1e-12))) < 0.35:
                continue
        if float(cm["_aicc_raw"]) < best_complex_aicc_raw:
            best_complex_aicc_raw = float(cm["_aicc_raw"])
            best_complex_id = cid

    if best_complex_id is not None:
        recommended_model = best_complex_id
        cm = candidate_models[best_complex_id]
        recommendation_reason = (
            f"{cm['display_name']} strongly outperforms 1:1 Langmuir "
            f"(ΔAICc = {float(model_1to1['_aicc_raw']) - float(cm['_aicc_raw']):.1f}, RMSD reduced by {cm['residual_reduction_pct']:.1f}%)."
        )

    mode_to_id = {
        "1to1": "langmuir_1to1",
        "mtl": "mass_transport_limited",
        "two_state": "two_state_conformational",
        "auto": recommended_model,
    }
    selected_id = mode_to_id[model_selection]
    active_model = candidate_models[selected_id]
    active_eval = active_model["_eval_curve"]
    active_params = dict(active_model["parameters"])
    active_boundary_hits = list(active_model["boundary_hits"])

    k_on = float(active_params["k_on_m_inv_s_inv"])
    k_off = float(active_params["k_off_s_inv"])
    kd_nm = float(active_params["kd_nm"])
    rmax_active = float(active_params["rmax"])
    r_squared = float(active_model["r_squared"])
    ss_res = float(active_model["chi_squared"])
    red_chi2 = float(active_model["reduced_chi_squared"])
    rmsd = float(active_model["rmsd"])
    dof = int(active_model["dof"])

    # --- 3. Per-Curve Traces, Residuals & Dissociation Diagnostics ---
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
        y_fit = active_eval(t, c_m)
        res_c = y - y_fit

        diss_mask = t > dissociation_start_s
        curve_decay_pct: float | None = None
        if np.sum(diss_mask) >= 4:
            yd = y[diss_mask]
            r_start = float(np.median(yd[: min(3, len(yd))]))
            r_end = float(np.median(yd[-min(5, len(yd)) :]))
            if r_start >= max(0.35 * top_peak, 3.0 * rmsd, 1e-3):
                curve_decay_pct = 100.0 * (r_start - r_end) / r_start
                diss_decays.append((float(c["concentration_nm"]), curve_decay_pct))
                if r_end > r_start + max(2.5 * rmsd, 0.02 * r_start):
                    upward_diss_flags += 1

        pre_mask = t < association_start_s
        if np.sum(pre_mask) >= 4:
            slope_pre, _ = np.polyfit(t[pre_mask], y[pre_mask], 1)
            pre_span = float(np.max(t[pre_mask]) - np.min(t[pre_mask]))
            pre_baseline_drifts.append(abs(float(slope_pre)) * pre_span)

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

    # --- 4. Industrial QC Alarm Engine (Model-Coherent Censoring!) ---
    qc_alarms: list[dict[str, Any]] = []

    decay_vals = [d for _, d in diss_decays]
    top_conc_decay_pct = max(diss_decays, key=lambda pair: pair[0])[1] if diss_decays else 0.0
    observed_decay_pct = float(np.median(decay_vals)) if decay_vals else 0.0
    min_observed_decay_pct = float(min(decay_vals)) if decay_vals else 0.0
    top_curve_obj = max(active_curves, key=lambda c: c["concentration_nm"])
    top_c_m = float(top_curve_obj["concentration_nm"]) * 1e-9
    top_t_end = float(np.max(top_curve_obj["time_s"]))
    y_mod_top = active_eval(np.array([dissociation_start_s, top_t_end], dtype=float), top_c_m)
    model_decay_pct = (
        100.0 * (float(y_mod_top[0]) - float(y_mod_top[1])) / max(float(y_mod_top[0]), 1e-9)
        if float(y_mod_top[0]) > 1e-9
        else 100.0 * (1.0 - math.exp(-min(700.0, k_off * max(top_t_end - dissociation_start_s, 0.0))))
    )

    k_off_identifiable = True
    k_off_eff_upper_bound = (-math.log(0.95) / diss_window_s) if diss_window_s > 0 else None

    # Model-coherent conservative upper bounds when dissociation < 5%!
    if selected_id == "mass_transport_limited":
        da_c = float(active_params.get("damkohler_number", 0.0))
        # Rebinding slows observed dissociation by up to (1 + Da) -> intrinsic k_off <= k_off_eff * (1 + Da)
        k_off_upper_bound = (k_off_eff_upper_bound * (1.0 + da_c)) if k_off_eff_upper_bound is not None else None
        kd_nm_upper_bound = ((k_off_upper_bound / k_on) * 1e9) if (k_off_upper_bound and k_on > 0) else None
        char_diss_rate = k_off / (1.0 + da_c)
    elif selected_id == "two_state_conformational":
        # Slow dissociation eigenvalue governs long-time decay; bound k_off_eff & apparent K_D conservatively
        k_off_upper_bound = k_off_eff_upper_bound
        kd_nm_upper_bound = ((k_off_eff_upper_bound / k_on) * 1e9) if (k_off_eff_upper_bound and k_on > 0) else None
        char_diss_rate = float(active_model.get("_slow_diss_eig", k_off))
    else:
        k_off_upper_bound = k_off_eff_upper_bound
        kd_nm_upper_bound = ((k_off_upper_bound / k_on) * 1e9) if (k_off_upper_bound and k_on > 0) else None
        char_diss_rate = k_off

    active_converged = bool(active_model.get("converged", True))
    upward_diss_detected = (
        upward_diss_flags > 0
        or (bool(diss_decays) and (top_conc_decay_pct < -2.0 or observed_decay_pct < -2.0))
    )

    if (not diss_decays) or (top_conc_decay_pct < 5.0) or (model_decay_pct < 5.0):
        k_off_identifiable = False
        # Suppress unreliable dissociation & affinity CIs across BOTH active_params AND all model_comparison entries!
        for target_p in (active_params, *[m["parameters"] for m in candidate_models.values()]):
            target_p["k_off_ci95"] = [None, None]
            target_p["kd_nm_ci95"] = [None, None]
            if "k_a2_ci95" in target_p:
                target_p["k_a2_ci95"] = [None, None]
            if "k_d2_ci95" in target_p:
                target_p["k_d2_ci95"] = [None, None]
            if "k_t_ci95" in target_p:
                target_p["k_t_ci95"] = [None, None]

        needed_s = -math.log(0.95) / max(char_diss_rate, 1e-7)
        if not active_converged:
            flat_msg = (
                f"Dissociation decay fails the >=5% rule (top curve {top_conc_decay_pct:.2f}%) "
                "and the global kinetic optimizer did not converge. "
                "Off-rate and K_D are unidentifiable with no valid upper bound."
            )
        elif upward_diss_detected:
            flat_msg = (
                f"Non-physical upward dissociation drift detected (top curve decay {top_conc_decay_pct:.2f}%). "
                "Off-rate and K_D are unidentifiable with no valid upper bound; "
                "correct buffer/reference drift before reporting kinetic affinity."
            )
        elif k_off_upper_bound is not None and kd_nm_upper_bound is not None:
            bound_label = (
                f"k_off_eff <= {k_off_eff_upper_bound:.2e} s^-1 (intrinsic k_off <= {k_off_upper_bound:.2e} s^-1 incl. 1+Da rebinding, K_D <= {kd_nm_upper_bound:.3g} nM)"
                if selected_id == "mass_transport_limited" and k_off_eff_upper_bound is not None
                else (
                    f"k_off_eff <= {k_off_eff_upper_bound:.2e} s^-1 (apparent K_D <= {kd_nm_upper_bound:.3g} nM)"
                    if selected_id == "two_state_conformational" and k_off_eff_upper_bound is not None
                    else f"k_off <= {k_off_upper_bound:.2e} s^-1 (K_D <= {kd_nm_upper_bound:.3g} nM)"
                )
            )
            flat_msg = (
                f"Dissociation decay fails the >=5% rule (top curve {top_conc_decay_pct:.2f}%). "
                f"Off-rate cannot be uniquely determined; report only censored upper bound {bound_label} "
                f"and extend dissociation phase (estimated ~{min(needed_s, 36000):.0f} s needed)."
            )
        else:
            flat_msg = (
                f"Dissociation decay fails the >=5% rule (top curve {top_conc_decay_pct:.2f}%). "
                "Off-rate and K_D are unidentifiable with no valid upper bound."
            )
        qc_alarms.append(
            {
                "code": "FLAT_DISSOCIATION_KOFF_UNIDENTIFIABLE",
                "severity": "FAIL",
                "metric": f"top={top_conc_decay_pct:.2f}% / med={observed_decay_pct:.2f}% observed ({model_decay_pct:.2f}% fitted) over {diss_window_s:.0f} s",
                "threshold": ">= 5.0% dissociation decay on top qualifying curve",
                "message": flat_msg,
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

    if selected_id == "mass_transport_limited":
        da_val = float(active_params.get("damkohler_number", 0.0))
        aicc_diff = float(model_1to1["_aicc_raw"]) - float(active_model["_aicc_raw"])
        lead_msg = (
            f"AICc selects Mass-Transport-Limited (MTL) model over 1:1 Langmuir (Da={da_val:.2f})."
            if recommended_model == "mass_transport_limited"
            else f"Manually selected MTL model (AICc favors {candidate_models[recommended_model]['display_name']}, ΔAICc={aicc_diff:.1f})."
        )
        qc_alarms.append(
            {
                "code": "MASS_TRANSPORT_LIMITATION",
                "severity": "WARN" if (da_val >= 1.0 or recommended_model != "mass_transport_limited") else "PASS",
                "metric": f"Da={da_val:.2f}, k_t={active_params['k_t_unit_m_inv_s_inv']:.2e} {response_unit}·M⁻¹s⁻¹, ΔAICc={aicc_diff:.1f}",
                "threshold": "Da < 1.0 (kinetically controlled regime)",
                "message": f"{lead_msg} Lower ligand immobilization density or increase flow rate to reduce transport artifacts.",
            }
        )
    elif selected_id == "two_state_conformational":
        aicc_diff = float(model_1to1["_aicc_raw"]) - float(active_model["_aicc_raw"])
        lead_msg = (
            "AICc favors a Two-State Conformational Change mechanism (A + B <-> AB <-> AB*)."
            if recommended_model == "two_state_conformational"
            else f"Manually selected Two-State model (AICc favors {candidate_models[recommended_model]['display_name']}, ΔAICc={aicc_diff:.1f})."
        )
        qc_alarms.append(
            {
                "code": "CONFORMATIONAL_TWO_STATE_DETECTED",
                "severity": "WARN",
                "metric": f"AB* frac={active_params['ab_star_equilibrium_fraction'] * 100:.0f}%, ΔAICc={aicc_diff:.1f}",
                "threshold": "Validate via linked-reaction contact-time control",
                "message": f"{lead_msg} Verify with varying association injection durations to confirm conformational stabilization vs heterogeneity.",
            }
        )

    if active_boundary_hits and k_off_identifiable:
        qc_alarms.append(
            {
                "code": "BOUNDARY_HIT",
                "severity": "WARN",
                "metric": f"Active bounds: {', '.join(active_boundary_hits)}",
                "threshold": "Strictly interior optimum",
                "message": (
                    f"Optimizer hit hard parameter bound(s) ({', '.join(active_boundary_hits)}); symmetric covariance CIs "
                    "are suppressed for bound-constrained parameters."
                ),
            }
        )

    # Local Rmax dispersion under the ACTIVE selected model!
    local_rmax_diag = _compute_local_rmax_diagnostic(
        active_curves, selected_id, active_params, lkon, lkoff, association_start_s, dissociation_start_s
    )
    spread_opt = local_rmax_diag.get("spread_ratio")
    if not local_rmax_diag.get("evaluated", False) or spread_opt is None:
        qc_alarms.append(
            {
                "code": "LOCAL_RMAX_UNEVALUABLE",
                "severity": "WARN",
                "metric": f"{local_rmax_diag['valid_count']} converged qualifying curves ({selected_id})",
                "threshold": ">= 2 converged curves with >= 15% global peak signal",
                "message": "Per-concentration local Rmax diagnostic could not be evaluated across >=2 converged curves; inspect titration saturation or regeneration.",
            }
        )
    elif float(spread_opt) > 1.25:
        spread = float(spread_opt)
        sev = "FAIL" if spread > 1.50 else "WARN"
        qc_alarms.append(
            {
                "code": "LOCAL_RMAX_DISPERSION",
                "severity": sev,
                "metric": f"{spread:.2f}x spread across {local_rmax_diag['valid_count']} curves ({selected_id})",
                "threshold": "<= 1.25x",
                "message": (
                    f"Independent per-concentration local Rmax varies by {spread:.2f}x (>1.25x threshold). "
                    "Indicates incomplete regeneration, analyte aggregation, or non-ideal surface heterogeneity."
                ),
            }
        )
    else:
        spread = float(spread_opt)
        qc_alarms.append(
            {
                "code": "LOCAL_RMAX_CONSISTENT",
                "severity": "PASS",
                "metric": f"{spread:.2f}x spread ({selected_id})",
                "threshold": "<= 1.25x",
                "message": "Local Rmax values are consistent across concentrations (<=1.25x), supporting global stoichiometry.",
            }
        )

    overload_limit = (
        float(rmax_overload_threshold)
        if rmax_overload_threshold is not None
        else (2.5 if response_unit.lower() == "nm" else 150.0)
    )
    if theoretical_rmax is not None and theoretical_rmax > 0:
        overload_limit = min(overload_limit, theoretical_rmax * 1.15)
    if rmax_active > overload_limit:
        qc_alarms.append(
            {
                "code": "SURFACE_OVERLOAD",
                "severity": "WARN",
                "metric": f"Rmax = {rmax_active:.1f} {response_unit}",
                "threshold": f"<= {overload_limit:.1f} {response_unit}",
                "message": (
                    f"Fitted Rmax ({rmax_active:.1f} {response_unit}) exceeds recommended kinetic surface capacity "
                    f"({overload_limit:.1f} {response_unit}). Lower immobilization density to prevent transport bias."
                ),
            }
        )
    else:
        qc_alarms.append(
            {
                "code": "SURFACE_CAPACITY_OK",
                "severity": "PASS",
                "metric": f"Rmax = {rmax_active:.1f} {response_unit}",
                "threshold": f"<= {overload_limit:.1f} {response_unit}",
                "message": "Immobilization density / Rmax is within recommended kinetic operating limits.",
            }
        )

    max_pre_drift = max(pre_baseline_drifts) if pre_baseline_drifts else 0.0
    max_autocorr = max(lag1_autocorrs) if lag1_autocorrs else 0.0
    drift_triggered = (
        upward_diss_flags > 0
        or max_pre_drift > max(2.0, 0.05 * rmax_active)
        or (max_autocorr > 0.80 and rmsd > 0.03 * rmax_active)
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
                    "Apply double-referencing (0 nM blank subtraction) or check buffer mismatch."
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

    rel_rmsd_pct = 100.0 * rmsd / max(rmax_active, 1e-9)
    if r_squared < 0.95 or rel_rmsd_pct > 5.0:
        qc_alarms.append(
            {
                "code": "FIT_QUALITY",
                "severity": "FAIL" if r_squared < 0.90 else "WARN",
                "metric": f"R^2={r_squared:.4f}, RMSD={rmsd:.3f} {response_unit} ({rel_rmsd_pct:.1f}% Rmax)",
                "threshold": "R^2 >= 0.95 & RMSD <= 5% Rmax",
                "message": "Global residuals exceed target tolerance; inspect model comparison or regeneration loss.",
            }
        )

    cens_obs = list(censored_observations or [])
    if cens_obs:
        n_right_c = sum(1 for o in cens_obs if o.get("direction") == "right")
        n_left_c = sum(1 for o in cens_obs if o.get("direction") == "left")
        qc_alarms.append(
            {
                "code": "CENSORED_OBSERVATIONS_PRESENT",
                "severity": "FAIL" if n_right_c > 0 else "WARN",
                "metric": f"{len(cens_obs)} censored point(s) (right={n_right_c}, left={n_left_c})",
                "threshold": "0 censored/saturated sensorgram points",
                "message": (
                    f"{len(cens_obs)} censored/saturated sensorgram observation(s) were detected during ingestion; "
                    "kinetic rates and Rmax may be biased if peak signal was clipped."
                ),
            }
        )

    severities = {a["severity"] for a in qc_alarms}
    overall_qc = "FAIL" if "FAIL" in severities else ("WARN" if "WARN" in severities else "PASS")

    if not active_converged or upward_diss_detected:
        k_off_identifiable = False
        for target_p in (active_params, *[m["parameters"] for m in candidate_models.values()]):
            target_p["k_off_ci95"] = [None, None]
            target_p["kd_nm_ci95"] = [None, None]

    k_off_status: Literal["resolved", "below_limit", "drift", "no_convergence", "unreported"]
    if not active_converged:
        k_off_status = "no_convergence"
    elif upward_diss_detected:
        k_off_status = "drift"
    elif not k_off_identifiable:
        k_off_status = "below_limit"
    elif math.isfinite(k_off) and k_off > 0.0:
        # Mild pre-association baseline drift WARN with >=5% resolved dissociation stays in qc_alarms; k_off is resolved!
        k_off_status = "resolved"
    else:
        k_off_status = "unreported"

    censor_reason: str | None = None
    if not active_converged:
        censor_reason = "kinetic_fit_no_convergence"
    elif k_off_status == "drift":
        censor_reason = "upward_dissociation_baseline_drift"
    elif k_off_status == "below_limit":
        censor_reason = "k_off_below_5pct_dissociation_limit"

    emit_upper_bound = k_off_status == "below_limit"

    serializable_models = {
        mid: {k: v for k, v in m.items() if not k.startswith("_")}
        for mid, m in candidate_models.items()
    }

    active_params.update(
        {
            "converged": active_converged,
            "k_off_identifiable": k_off_identifiable,
            "k_off_status": k_off_status,
            "kd_method": "kinetic",
            "censor_reason": censor_reason,
            "k_off_eff_upper_bound_s_inv": k_off_eff_upper_bound if emit_upper_bound else None,
            "k_off_upper_bound_s_inv": k_off_upper_bound if emit_upper_bound else None,
            "kd_nm_upper_bound": kd_nm_upper_bound if emit_upper_bound else None,
            "covariance_available": cov_available if selected_id == "langmuir_1to1" else (active_params["k_on_ci95"][0] is not None),
        }
    )

    return {
        "assay_type": "spr_bli_kinetics",
        "model": f"{active_model['display_name']} (shared Rmax)",
        "selected_model": selected_id,
        "recommended_model": recommended_model,
        "kd_method": "kinetic",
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
        "parameters": active_params,
        "goodness_of_fit": {
            "r_squared": round(r_squared, 6),
            "chi_squared": round(ss_res, 6),
            "reduced_chi_squared": round(red_chi2, 6),
            "rmsd": round(rmsd, 5),
            "rel_rmsd_pct_rmax": round(rel_rmsd_pct, 3),
            "aicc": active_model["aicc"],
            "bic": active_model["bic"],
        },
        "model_comparison": {
            "criterion": "AICc / BIC (parsimony gate: ΔAICc >= 10, RMSD reduction >= 5%, interior optimum)",
            "recommended_model": recommended_model,
            "selected_model": selected_id,
            "recommendation_reason": recommendation_reason,
            "models": serializable_models,
        },
        "diagnostics": {
            "observed_dissociation_decay_pct": round(observed_decay_pct, 3),
            "top_curve_dissociation_decay_pct": round(top_conc_decay_pct, 3),
            "model_dissociation_decay_pct": round(model_decay_pct, 3),
            "local_rmax": local_rmax_diag,
            "max_lag1_residual_autocorr": round(max_autocorr, 4),
            "censored_observations_count": len(cens_obs),
        },
        "qc_status": overall_qc,
        "qc_alarms": qc_alarms,
        "curves": curve_outputs,
    }
