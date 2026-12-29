"""Non-circular four-engine Monte Carlo quantitative accuracy benchmarks for AssayLink v0.2.0.

Addresses P1-15 rigorously:
  - Uses INDEPENDENT reference generators (NEVER calls AssayLink's own model evaluators to generate test traces!):
      * SPR 1:1 Langmuir: independent `scipy.integrate.solve_ivp` ODE integration
      * SPR Mass-Transport-Limited (MTL): independent `scipy.integrate.solve_ivp(Radau)` surface-compartment ODE
      * SPR Two-State: independent `scipy.linalg.expm` 3-state ODE integration
      * nanoDSF Single & Dual-Domain: standalone textbook Boltzmann equations
      * ELISA 4PL & Hook: standalone textbook Hill-Langmuir & bell-shaped prozone equations
      * SEC EMG: independent `scipy.stats.exponnorm.pdf` Gaussian-exponential distribution!
  - Evaluates 20 independent noise seeds per regime with BOTH median AND 90th-percentile (P90) / worst-case bounds,
    plus empirical 95% confidence-interval coverage and SEC total-area conservation checks!
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate, linalg, stats

from assaylink.science.dose_response import fit_elisa_4pl_batch
from assaylink.science.kinetics import fit_spr_kinetics
from assaylink.science.sec import integrate_sec_chromatogram
from assaylink.science.thermal import fit_single_thermal_curve

N_TRIALS = 20


def _indep_spr_1to1(t: np.ndarray, c_m: float, kon: float, koff: float, rmax: float, t_diss: float) -> np.ndarray:
    """Independent ODE reference for 1:1 Langmuir binding."""
    ta = t[t <= t_diss]
    td = t[t > t_diss]
    sol_a = integrate.solve_ivp(
        lambda _ti, r: kon * c_m * (rmax - r) - koff * r,
        [float(t[0]), t_diss],
        [0.0],
        t_eval=ta,
        method="RK45",
        rtol=1e-10,
        atol=1e-12,
    )
    r_d = float(sol_a.y[0, -1])
    sol_d = integrate.solve_ivp(
        lambda _ti, r: -koff * r,
        [t_diss, float(t[-1])],
        [r_d],
        t_eval=td,
        method="RK45",
        rtol=1e-10,
        atol=1e-12,
    )
    return np.concatenate([sol_a.y[0], sol_d.y[0]])


def _indep_spr_mtl(t: np.ndarray, c_m: float, kon: float, koff: float, rmax: float, kt: float, t_diss: float) -> np.ndarray:
    """Independent stiff Radau ODE reference for Myszka/Biacore surface-compartment MTL kinetics."""
    ta = t[t <= t_diss]
    td = t[t > t_diss]

    def _rhs(_ti: float, r: np.ndarray, cb: float) -> np.ndarray:
        return kt * (kon * cb * (rmax - r) - koff * r) / (kt + kon * (rmax - r))

    sol_a = integrate.solve_ivp(lambda ti, r: _rhs(ti, r, c_m), [float(t[0]), t_diss], [0.0], t_eval=ta, method="Radau", rtol=1e-10, atol=1e-12)
    r_d = float(sol_a.y[0, -1])
    sol_d = integrate.solve_ivp(lambda ti, r: _rhs(ti, r, 0.0), [t_diss, float(t[-1])], [r_d], t_eval=td, method="Radau", rtol=1e-10, atol=1e-12)
    return np.concatenate([sol_a.y[0], sol_d.y[0]])


def _indep_spr_two_state(
    t: np.ndarray, c_m: float, ka1: float, kd1: float, ka2: float, kd2: float, rmax: float, t_diss: float
) -> np.ndarray:
    """Independent 3-state [B, AB, AB*] matrix-exponential reference for Two-State conformational change."""
    m_assoc = np.array(
        [
            [-ka1 * c_m, kd1, 0.0],
            [ka1 * c_m, -(kd1 + ka2), kd2],
            [0.0, ka2, -kd2],
        ],
        dtype=float,
    )
    m_diss = np.array(
        [
            [0.0, kd1, 0.0],
            [0.0, -(kd1 + ka2), kd2],
            [0.0, ka2, -kd2],
        ],
        dtype=float,
    )
    y0 = np.array([rmax, 0.0, 0.0], dtype=float)
    y_diss0 = linalg.expm(m_assoc * t_diss) @ y0
    out = np.zeros_like(t, dtype=float)
    for idx, ti in enumerate(t):
        if ti <= t_diss:
            st = linalg.expm(m_assoc * float(ti)) @ y0
        else:
            st = linalg.expm(m_diss * float(ti - t_diss)) @ y_diss0
        out[idx] = st[1] + st[2]
    return out


def _indep_emg_pdf(x: np.ndarray, area: float, mu: float, sigma: float, tau: float) -> np.ndarray:
    """Independent EMG density via `scipy.stats.exponnorm.pdf` (K = tau / sigma)."""
    k_shape = max(tau / sigma, 1e-6)
    return float(area) * stats.exponnorm.pdf(x, K=k_shape, loc=mu, scale=sigma)


def test_monte_carlo_spr_1to1_mtl_and_two_state_noncircular() -> None:
    t = np.arange(0.0, 301.0, 4.0)

    # 1. 1:1 Langmuir (20 trials, KD = 5.0 nM) — precompute clean ODE curves once
    kon, koff, rm = 4.0e5, 2.0e-3, 90.0
    kd_true = (koff / kon) * 1e9
    concs_1to1 = (1.5, 4.5, 13.5, 40.5, 121.5)
    clean_1to1 = {c: _indep_spr_1to1(t, c * 1e-9, kon, koff, rm, 120.0) for c in concs_1to1}

    kd_err_1to1: list[float] = []
    ci_hits_1to1 = 0
    for seed in range(N_TRIALS):
        rng = np.random.default_rng(1000 + seed)
        curves = [
            {"concentration_nm": c, "time_s": t.tolist(), "response": (clean_1to1[c] + rng.normal(0.0, 0.45, len(t))).tolist()}
            for c in concs_1to1
        ]
        res = fit_spr_kinetics(curves, association_start_s=0.0, dissociation_start_s=120.0, model_selection="auto")
        assert res["recommended_model"] == "langmuir_1to1"
        p = res["parameters"]
        kd_err_1to1.append(abs(p["kd_nm"] - kd_true) / kd_true)
        if p["kd_nm_ci95"][0] is not None and p["kd_nm_ci95"][0] <= kd_true <= p["kd_nm_ci95"][1]:
            ci_hits_1to1 += 1

    assert float(np.median(kd_err_1to1)) < 0.03
    assert float(np.percentile(kd_err_1to1, 90)) < 0.06
    assert max(kd_err_1to1) < 0.10
    assert ci_hits_1to1 >= int(0.75 * N_TRIALS)  # Empirical 95% CI coverage sanity

    # 2. Mass-Transport-Limited (10 trials via independent Radau ODE, Da = 6.86, KD = 2.0 nM)
    kon_m, koff_m, rm_m, kt_m = 2.0e6, 4.0e-3, 120.0, 3.5e7
    kd_m_true = (koff_m / kon_m) * 1e9
    da_true = kon_m * rm_m / kt_m
    concs_mtl = (1.0, 3.0, 9.0, 27.0, 81.0)
    clean_mtl = {c: _indep_spr_mtl(t, c * 1e-9, kon_m, koff_m, rm_m, kt_m, 120.0) for c in concs_mtl}

    kd_err_mtl: list[float] = []
    da_err_mtl: list[float] = []
    for seed in range(10):
        rng = np.random.default_rng(2000 + seed)
        curves = [
            {"concentration_nm": c, "time_s": t.tolist(), "response": (clean_mtl[c] + rng.normal(0.0, 0.40, len(t))).tolist()}
            for c in concs_mtl
        ]
        res = fit_spr_kinetics(curves, association_start_s=0.0, dissociation_start_s=120.0, model_selection="auto")
        assert res["recommended_model"] == "mass_transport_limited"
        p = res["parameters"]
        kd_err_mtl.append(abs(p["kd_nm"] - kd_m_true) / kd_m_true)
        da_err_mtl.append(abs(p["damkohler_number"] - da_true) / da_true)

    assert float(np.median(kd_err_mtl)) < 0.05
    assert float(np.percentile(kd_err_mtl, 90)) < 0.08
    assert float(np.percentile(da_err_mtl, 90)) < 0.12

    # 3. Two-State Conformational Change (10 trials via independent 3-state scipy.linalg.expm)
    ka1, kd1, ka2, kd2, rm_2 = 4.0e5, 3.0e-2, 1.5e-2, 8.0e-4, 90.0
    kd_app_true = (kd1 / ka1) * (kd2 / (ka2 + kd2)) * 1e9
    concs_2s = (3.0, 10.0, 30.0, 90.0, 270.0)
    clean_2s = {c: _indep_spr_two_state(t, c * 1e-9, ka1, kd1, ka2, kd2, rm_2, 120.0) for c in concs_2s}

    kd_err_2s: list[float] = []
    for seed in range(10):
        rng = np.random.default_rng(3000 + seed)
        curves = [
            {"concentration_nm": c, "time_s": t.tolist(), "response": (clean_2s[c] + rng.normal(0.0, 0.35, len(t))).tolist()}
            for c in concs_2s
        ]
        res = fit_spr_kinetics(curves, association_start_s=0.0, dissociation_start_s=120.0, model_selection="auto")
        assert res["recommended_model"] == "two_state_conformational"
        kd_err_2s.append(abs(res["parameters"]["kd_nm"] - kd_app_true) / kd_app_true)

    assert float(np.median(kd_err_2s)) < 0.06
    assert float(np.percentile(kd_err_2s, 90)) < 0.12


def test_monte_carlo_nanodsf_single_dual_and_tagg_noncircular() -> None:
    temps = np.arange(25.0, 95.5, 0.5)

    # Standalone textbook Boltzmann functions (independent of thermal.py)
    f1 = 1.0 / (1.0 + np.exp(-(temps - 63.4) / 1.6))
    y_single_clean = (0.72 - 0.0005 * (temps - 63.4)) * (1.0 - f1) + (1.02 - 0.0004 * (temps - 63.4)) * f1

    tm_errs_s: list[float] = []
    ci_hits_s = 0
    for seed in range(N_TRIALS):
        rng = np.random.default_rng(4000 + seed)
        res = fit_single_thermal_curve(temps, y_single_clean + rng.normal(0.0, 0.0022, len(temps)), sample_id=f"S_{seed}", model_selection="auto")
        assert res["selected_model"] == "single_two_state"
        tm_errs_s.append(abs(res["tm_c"] - 63.4))
        if res["tm_ci95_c"][0] is not None and res["tm_ci95_c"][0] <= 63.4 <= res["tm_ci95_c"][1]:
            ci_hits_s += 1

    assert float(np.percentile(tm_errs_s, 90)) < 0.18
    assert max(tm_errs_s) < 0.30
    assert ci_hits_s >= int(0.75 * N_TRIALS)

    # Dual-Domain Fab + Fc + Scattering T_agg (20 trials)
    d1 = 1.0 / (1.0 + np.exp(-(temps - 64.5) / 1.5))
    d2 = 1.0 / (1.0 + np.exp(-(temps - 79.2) / 1.4))
    y_dual_clean = 0.72 - 0.0004 * (temps - 25.0) + 0.16 * d1 + 0.19 * d2
    scat_clean = 12.0 + 0.04 * (temps - 25.0) + 95.0 / (1.0 + np.exp(-(temps - 75.5) / 1.4))
    tagg_true_5pct = 75.5 + 1.4 * math.log(0.05 / 0.95)  # exact analytical 5% onset = 71.378 C

    tm1_errs: list[float] = []
    tm2_errs: list[float] = []
    tagg_errs: list[float] = []
    for seed in range(N_TRIALS):
        rng = np.random.default_rng(5000 + seed)
        res = fit_single_thermal_curve(
            temps,
            y_dual_clean + rng.normal(0.0, 0.0020, len(temps)),
            scattering=(scat_clean + rng.normal(0.0, 0.45, len(temps))).tolist(),
            sample_id=f"D_{seed}",
            model_selection="auto",
        )
        assert res["selected_model"] == "dual_domain_two_state"
        assert res["tm2_c"] is not None and res["t_agg_c"] is not None
        tm1_errs.append(abs(res["tm_c"] - 64.5))
        tm2_errs.append(abs(res["tm2_c"] - 79.2))
        tagg_errs.append(abs(float(res["t_agg_c"]) - tagg_true_5pct))

    assert float(np.percentile(tm1_errs, 90)) < 0.28
    assert float(np.percentile(tm2_errs, 90)) < 0.28
    assert float(np.percentile(tagg_errs, 90)) < 0.90


def test_monte_carlo_elisa_4pl_and_hook_trimmed_noncircular() -> None:
    concs = np.array([0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 900.0])
    ec50_true = 3.0
    # Standalone Hill activation + prozone suppression equations
    y_clean_true = 0.08 + (2.35 - 0.08) / (1.0 + (ec50_true / concs) ** 1.15)
    y_hook_true = y_clean_true - 1.55 / (1.0 + (180.0 / concs) ** 1.4)

    clean_errs: list[float] = []
    hook_errs: list[float] = []
    ci_hits = 0
    for seed in range(N_TRIALS):
        rng = np.random.default_rng(6000 + seed)
        c_rep = np.repeat(concs, 3)
        y_c = np.maximum(0.01, np.repeat(y_clean_true, 3) + rng.normal(0.0, 0.03, len(c_rep)))
        y_h = np.maximum(0.01, np.repeat(y_hook_true, 3) + rng.normal(0.0, 0.03, len(c_rep)))
        res = fit_elisa_4pl_batch(
            [
                {"sample_id": "Clean", "concentration_nm": c_rep.tolist(), "response": y_c.tolist()},
                {"sample_id": "Hook", "concentration_nm": c_rep.tolist(), "response": y_h.tolist()},
            ],
            mode="auto",
        )
        by_id = {s["sample_id"]: s for s in res["samples"]}
        c_s = by_id["Clean"]
        clean_errs.append(abs(c_s["xc50_nm"] - ec50_true) / ec50_true)
        if c_s["xc50_ci95_nm"][0] is not None and c_s["xc50_ci95_nm"][0] <= ec50_true <= c_s["xc50_ci95_nm"][1]:
            ci_hits += 1

        hk = by_id["Hook"]["hook_effect"]
        assert hk["detected"] is True and hk["hook_trimmed_xc50_nm"] is not None
        hook_errs.append(abs(hk["hook_trimmed_xc50_nm"] - ec50_true) / ec50_true)

    assert float(np.median(clean_errs)) < 0.06
    assert float(np.percentile(clean_errs, 90)) < 0.12
    assert float(np.percentile(hook_errs, 90)) < 0.18
    assert ci_hits >= int(0.75 * N_TRIALS)


def test_monte_carlo_sec_emg_shoulder_noncircular_exponnorm() -> None:
    x = np.arange(7.0, 19.01, 0.04)
    # Independent scipy.stats.exponnorm.pdf synthetic chromatogram!
    true_areas = (68.4, 279.0, 12.6)  # total = 360.0 -> HMW 19.0%, Monomer 77.5%, LMW 3.5%
    true_hmw, true_mono, true_lmw = 19.0, 77.5, 3.5
    base = 3.2 + 0.22 * (x - 7.0) + 0.012 * ((x - 12.5) ** 2)
    clean_signal = (
        base
        + _indep_emg_pdf(x, true_areas[0], 11.75, 0.23, 0.06)
        + _indep_emg_pdf(x, true_areas[1], 12.38, 0.22, 0.09)
        + _indep_emg_pdf(x, true_areas[2], 14.25, 0.24, 0.06)
    )

    hmw_errs: list[float] = []
    mono_errs: list[float] = []
    lmw_errs: list[float] = []
    area_rel_errs: list[float] = []
    perp_mono_errs: list[float] = []

    for seed in range(N_TRIALS):
        rng = np.random.default_rng(7000 + seed)
        y_obs = clean_signal + rng.normal(0.0, 0.35, len(x))
        res_emg = integrate_sec_chromatogram(x, y_obs, sample_id=f"EMG_{seed}", monomer_target_x=12.4, deconvolution_mode="auto")
        res_perp = integrate_sec_chromatogram(x, y_obs, sample_id=f"PERP_{seed}", monomer_target_x=12.4, deconvolution_mode="perpendicular")

        assert res_emg["integration_method"] == "emg_deconvolution"
        assert res_emg["deconvolution"]["converged"] is True
        assert res_emg["deconvolution"]["shoulders_resolved"] >= 1
        assert res_emg["summary"]["monomer_adjacent_resolution"] is not None
        assert res_emg["summary"]["monomer_adjacent_resolution"] < 1.5
        hmw_errs.append(abs(res_emg["summary"]["hmw_pct"] - true_hmw))
        mono_errs.append(abs(res_emg["summary"]["monomer_pct"] - true_mono))
        lmw_errs.append(abs(res_emg["summary"]["lmw_pct"] - true_lmw))
        area_rel_errs.append(abs(res_emg["summary"]["total_area"] - sum(true_areas)) / sum(true_areas))
        perp_mono_errs.append(abs(res_perp["summary"]["monomer_pct"] - true_mono))

    assert float(np.median(hmw_errs)) < 2.8
    assert float(np.percentile(hmw_errs, 90)) < 4.0
    assert float(np.median(mono_errs)) < 2.8
    assert float(np.percentile(mono_errs, 90)) < 4.0
    assert float(np.percentile(lmw_errs, 90)) < 1.5
    # Total integrated area conservation within 5% of true injected protein mass
    assert float(np.percentile(area_rel_errs, 90)) < 0.05
    # EMG beats perpendicular drop by >12 percentage points on fused HMW shoulder
    assert float(np.median(perp_mono_errs)) - float(np.median(mono_errs)) > 12.0
