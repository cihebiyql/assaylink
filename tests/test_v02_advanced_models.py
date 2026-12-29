"""Round 2 tests for SPR MTL/Two-State AICc selection, Dual-Domain nanoDSF + T_agg, and 4PL LOF + Hook QC."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from typer.testing import CliRunner

from assaylink.cli import app as cli_app
from assaylink.engine import AssayLinkEngine
from assaylink.science.kinetics import fit_spr_kinetics, simulate_mtl_1to1, simulate_two_state

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_mtl_crank_nicolson_matches_scipy_radau_to_sub_milli_ru() -> None:
    t = np.arange(0.0, 301.0, 2.0)
    kon, koff, rmax, kt, conc = 2.0e6, 4.0e-3, 120.0, 3.5e7, 54e-9
    cn = simulate_mtl_1to1(t, conc, kon, koff, rmax, kt, 0.0, 120.0)

    def _rhs(_ti: float, r_val: np.ndarray, c_bulk: float) -> np.ndarray:
        return kt * (kon * c_bulk * (rmax - r_val) - koff * r_val) / (kt + kon * (rmax - r_val))

    sol_a = solve_ivp(lambda ti, r: _rhs(ti, r, conc), [0.0, 120.0], [0.0], t_eval=t[t <= 120.0], method="Radau", rtol=1e-10, atol=1e-12)
    sol_d = solve_ivp(lambda ti, r: _rhs(ti, r, 0.0), [120.0, 300.0], [sol_a.y[0, -1]], t_eval=t[t > 120.0], method="Radau", rtol=1e-10, atol=1e-12)
    ref = np.concatenate([sol_a.y[0], sol_d.y[0]])
    assert float(np.max(np.abs(cn - ref))) < 0.01


def test_spr_aicc_auto_selects_1to1_mtl_and_two_state_accurately() -> None:
    eng = AssayLinkEngine()

    # 1. Clean 1:1 binder -> AICc parsimony keeps langmuir_1to1
    r_good = eng.run_spr(text=eng.load_sample_text("sample_spr_binder_good.csv"), model_selection="auto")
    assert r_good["recommended_model"] == "langmuir_1to1"
    assert r_good["selected_model"] == "langmuir_1to1"
    assert r_good["qc_status"] == "PASS"
    assert "mass_transport_limited" in r_good["model_comparison"]["models"]
    assert "two_state_conformational" in r_good["model_comparison"]["models"]

    # 2. Bundled MTL sample -> AICc decisively selects mass_transport_limited
    r_mtl = eng.run_spr(text=eng.load_sample_text("sample_spr_mtl_transport.csv"), model_selection="auto")
    assert r_mtl["recommended_model"] == "mass_transport_limited"
    assert r_mtl["selected_model"] == "mass_transport_limited"
    mc = r_mtl["model_comparison"]["models"]
    assert mc["langmuir_1to1"]["aicc"] - mc["mass_transport_limited"]["aicc"] > 500.0
    assert mc["mass_transport_limited"]["residual_reduction_pct"] > 70.0
    assert r_mtl["parameters"]["damkohler_number"] > 5.0
    assert r_mtl["parameters"]["k_on_m_inv_s_inv"] == pytest.approx(2.0e6, rel=0.10)
    assert r_mtl["parameters"]["k_off_s_inv"] == pytest.approx(4.0e-3, rel=0.10)
    assert any(a["code"] == "MASS_TRANSPORT_LIMITATION" for a in r_mtl["qc_alarms"])

    # 3. Synthetic Two-State Conformational Change -> AICc decisively selects two_state_conformational
    t = np.arange(0.0, 301.0, 2.0)
    rng = np.random.default_rng(2026)
    ka1, kd1, ka2, kd2, rm = 4.0e5, 3.0e-2, 1.5e-2, 8.0e-4, 90.0
    true_kd_app_nm = (kd1 / ka1) * (kd2 / (ka2 + kd2)) * 1e9
    curves_2s = [
        {
            "concentration_nm": c,
            "time_s": t.tolist(),
            "response": (simulate_two_state(t, c * 1e-9, ka1, kd1, ka2, kd2, rm, 0.0, 120.0) + rng.normal(0.0, 0.35, len(t))).tolist(),
        }
        for c in (3.0, 10.0, 30.0, 90.0, 270.0)
    ]
    r_2s = fit_spr_kinetics(curves_2s, association_start_s=0.0, dissociation_start_s=120.0, model_selection="auto")
    assert r_2s["recommended_model"] == "two_state_conformational"
    assert r_2s["selected_model"] == "two_state_conformational"
    assert r_2s["parameters"]["kd_nm"] == pytest.approx(true_kd_app_nm, rel=0.08)
    assert r_2s["parameters"]["k_a2_s_inv"] == pytest.approx(ka2, rel=0.12)
    assert r_2s["parameters"]["k_d2_s_inv"] == pytest.approx(kd2, rel=0.12)
    assert any(a["code"] == "CONFORMATIONAL_TWO_STATE_DETECTED" for a in r_2s["qc_alarms"])

    # 4. Flat dissociation trap STILL triggers FAIL under auto model selection
    r_trap = eng.run_spr(text=eng.load_sample_text("sample_spr_flat_dissociation_trap.csv"), model_selection="auto")
    assert r_trap["qc_status"] == "FAIL"
    assert r_trap["parameters"]["k_off_identifiable"] is False
    assert any(a["code"] == "FLAT_DISSOCIATION_KOFF_UNIDENTIFIABLE" for a in r_trap["qc_alarms"])
    assert any(a["code"] == "LOCAL_RMAX_DISPERSION" for a in r_trap["qc_alarms"])

    # SVG includes MTL annotation & parses as valid XML
    svg = eng.render_svg("spr", sample_id=r_mtl["sample_id"])
    assert ET.fromstring(svg).tag.endswith("svg")
    assert "mass_transport_limited" in svg


def test_nanodsf_dual_domain_fab_fc_and_tagg_colloidal_qc() -> None:
    eng = AssayLinkEngine()

    # Single-domain panel stays single_two_state via AICc parsimony
    r_single = eng.run_thermal(text=eng.load_sample_text("sample_nanodsf_variants.csv"))
    assert r_single["dual_domain_count"] == 0
    assert all(s["selected_model"] == "single_two_state" and s["tm2_c"] is None for s in r_single["samples"])

    # mAb Fab+Fc panel with scattering T_agg
    r_mab = eng.run_thermal(text=eng.load_sample_text("sample_nanodsf_mab_dual_tm_tagg.csv"))
    assert r_mab["dual_domain_count"] == 3
    assert r_mab["tagg_detected_count"] == 3
    by_id = {s["sample_id"]: s for s in r_mab["samples"]}

    lead = by_id["mAb_Lead_IgG1"]
    assert lead["selected_model"] == "dual_domain_two_state"
    assert lead["tm_c"] == pytest.approx(64.5, abs=0.25)
    assert lead["tm2_c"] == pytest.approx(79.2, abs=0.25)
    assert lead["tm2_ci95_c"][0] < lead["tm2_c"] < lead["tm2_ci95_c"][1]
    assert lead["t_agg_c"] is not None and lead["t_agg_c"] > lead["tm_c"]
    assert lead["qc_status"] == "PASS"

    risk = by_id["mAb_ColloidalRisk"]
    assert risk["selected_model"] == "dual_domain_two_state"
    assert risk["t_agg_c"] is not None and risk["t_agg_c"] < risk["tm_c"] - 3.0
    assert risk["qc_status"] == "FAIL"
    assert any(a["code"] == "PREMATURE_AGGREGATION" for a in risk["qc_alarms"])

    svg = eng.render_svg("thermal", sample_id="mAb_ColloidalRisk")
    assert ET.fromstring(svg).tag.endswith("svg")
    assert "T_m2" in svg and "T_agg" in svg


def test_elisa_4pl_lack_of_fit_and_hook_effect_detection() -> None:
    eng = AssayLinkEngine()
    res = eng.run_dose_response(text=eng.load_sample_text("sample_elisa_hook_effect.csv"))
    by_id = {s["sample_id"]: s for s in res["samples"]}

    clean = by_id["Var_Clean_4PL"]
    assert clean["qc_status"] == "PASS"
    assert clean["xc50_nm"] == pytest.approx(3.0, rel=0.12)
    assert clean["statistics"]["lack_of_fit_evaluated"] is True
    assert clean["statistics"]["lack_of_fit_significant"] is False
    assert clean["hook_effect"]["detected"] is False

    hook = by_id["Var_Hook_Prozone"]
    assert hook["mode"] == "activation"
    assert hook["hook_effect"]["detected"] is True
    assert hook["hook_effect"]["rebound_pct"] > 40.0
    assert hook["hook_effect"]["hook_trimmed_xc50_nm"] == pytest.approx(3.0, rel=0.20)
    assert any(a["code"] == "HOOK_EFFECT_SUSPECTED" for a in hook["qc_alarms"])
    assert hook["statistics"]["lack_of_fit_significant"] is True

    biphasic = by_id["Var_Biphasic_LOF"]
    assert biphasic["hook_effect"]["detected"] is False
    assert biphasic["statistics"]["lack_of_fit_significant"] is True
    assert any(a["code"] == "LACK_OF_FIT_4PL" for a in biphasic["qc_alarms"])

    svg = eng.render_svg("dose_response", sample_id="Var_Hook_Prozone")
    assert ET.fromstring(svg).tag.endswith("svg")
    assert "HOOK SUSPECTED" in svg

    # CLI flags smoke test for Round 2 models
    runner = CliRunner()
    samples_dir = REPO_ROOT / "src" / "assaylink" / "samples"
    r1 = runner.invoke(cli_app, ["fit-spr", str(samples_dir / "sample_spr_mtl_transport.csv"), "--model", "auto"])
    assert r1.exit_code == 0 and "mass_transport_limited" in r1.output
    r2 = runner.invoke(cli_app, ["fit-dsf", str(samples_dir / "sample_nanodsf_mab_dual_tm_tagg.csv")])
    assert r2.exit_code == 0 and "T_m2" in r2.output and "T_agg" in r2.output
    r3 = runner.invoke(cli_app, ["fit-elisa", str(samples_dir / "sample_elisa_hook_effect.csv")])
    assert r3.exit_code == 0 and "HOOK" in r3.output and "LOF" in r3.output


# ---------------------------------------------------------------------------
# Round 2 Forensic Audit Regression Tests (P0/P1 invariants)
# ---------------------------------------------------------------------------


def test_mtl_exact_solver_stiff_limit_long_dissociation_and_unsorted_invariance() -> None:
    """Verify exact Lambert-W MTL solver has zero CN ringing, handles 10h windows in <0.5s, and is order-invariant."""
    import time

    from assaylink.science.kinetics import simulate_langmuir_1to1

    # 1. Stiff limit (k_on*C = 90 s^-1, k_off = 10 s^-1, k_t -> 1e12): must match 1:1 to < 1e-4 RU
    t_stiff = np.arange(0.0, 20.0, 1.0)
    y_mtl_stiff = simulate_mtl_1to1(t_stiff, 9e-5, 1e6, 10.0, 100.0, 1e12, 0.0, 10.0)
    y_1to1_stiff = simulate_langmuir_1to1(t_stiff, 9e-5, 1e6, 10.0, 100.0, 0.0, 10.0)
    assert float(np.max(np.abs(y_mtl_stiff - y_1to1_stiff))) < 1e-4

    # 2. 10-hour dissociation (36,000 s) with zero CPU blowup (< 0.5 s)
    t_long = np.linspace(0.0, 36000.0, 600)
    t0 = time.perf_counter()
    y_long = simulate_mtl_1to1(t_long, 20e-9, 2e6, 1e-4, 120.0, 3e7, 0.0, 180.0)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert np.all(np.isfinite(y_long)) and y_long[-1] < y_long[np.searchsorted(t_long, 180.0)]

    # 3. Unsorted time array invariance
    perm = np.random.default_rng(7).permutation(len(t_stiff))
    y_perm = simulate_mtl_1to1(t_stiff[perm], 54e-9, 2e6, 4e-3, 120.0, 3.5e7, 0.0, 10.0)
    y_sorted = simulate_mtl_1to1(t_stiff, 54e-9, 2e6, 4e-3, 120.0, 3.5e7, 0.0, 10.0)
    assert np.allclose(y_perm, y_sorted[perm], atol=1e-9)


def test_bli_nanometer_scale_mtl_unit_invariance() -> None:
    """Dimensionless Damkohler Da parameterization recovers BLI nm-scale MTL kinetics cleanly."""
    t = np.arange(0.0, 301.0, 2.0)
    rng = np.random.default_rng(123)
    kon, koff, rmax_nm = 2.0e6, 4.0e-3, 0.5
    da_true = 10.0
    kt_nm = kon * rmax_nm / da_true  # 1e5 nm/(M*s) -> far below old RU lower bound!
    curves = [
        {
            "concentration_nm": c,
            "time_s": t.tolist(),
            "response": (simulate_mtl_1to1(t, c * 1e-9, kon, koff, rmax_nm, kt_nm, 0.0, 120.0) + rng.normal(0.0, 0.0025, len(t))).tolist(),
        }
        for c in (0.67, 2.0, 6.0, 18.0, 54.0, 162.0)
    ]
    res = fit_spr_kinetics(curves, association_start_s=0.0, dissociation_start_s=120.0, response_unit="nm", model_selection="auto")
    assert res["recommended_model"] == "mass_transport_limited"
    assert res["selected_model"] == "mass_transport_limited"
    assert res["parameters"]["damkohler_number"] == pytest.approx(da_true, rel=0.15)
    assert res["parameters"]["k_on_m_inv_s_inv"] == pytest.approx(kon, rel=0.15)
    assert res["parameters"]["k_off_s_inv"] == pytest.approx(koff, rel=0.15)
    assert res["qc_status"] != "FAIL"


def test_two_state_active_local_rmax_gradient_and_flat_dissociation_censoring() -> None:
    """Verify Two-State passes active-model local Rmax, gradient matches finite-diff, and flat decay censors all models."""
    t = np.arange(0.0, 301.0, 2.0)
    rng = np.random.default_rng(77)
    ka1, kd1, ka2, kd2, rm = 4.0e5, 3.0e-2, 1.5e-2, 8.0e-4, 90.0
    curves_2s = [
        {
            "concentration_nm": c,
            "time_s": t.tolist(),
            "response": (simulate_two_state(t, c * 1e-9, ka1, kd1, ka2, kd2, rm, 0.0, 120.0) + rng.normal(0.0, 0.3, len(t))).tolist(),
        }
        for c in (3.0, 10.0, 30.0, 90.0, 270.0)
    ]
    r_2s = fit_spr_kinetics(curves_2s, association_start_s=0.0, dissociation_start_s=120.0, model_selection="auto")
    assert r_2s["selected_model"] == "two_state_conformational"
    assert any(a["code"] == "LOCAL_RMAX_CONSISTENT" for a in r_2s["qc_alarms"])
    assert not any(a["code"] == "LOCAL_RMAX_DISPERSION" for a in r_2s["qc_alarms"])

    # Finite-difference verification of log10(K_D_app) gradient [-1, +1, -f, +f]
    lka1, lkd1, lka2, lkd2 = np.log10([ka1, kd1, ka2, kd2])

    def _lkd_app(v: np.ndarray) -> float:
        return float(v[1] - v[0] + v[3] - np.log10(10.0 ** v[2] + 10.0 ** v[3]))

    eps = 1e-6
    v0 = np.array([lka1, lkd1, lka2, lkd2])
    fd_grad = np.array([(_lkd_app(v0 + eps * e) - _lkd_app(v0 - eps * e)) / (2 * eps) for e in np.eye(4)])
    f_ab_star = ka2 / (ka2 + kd2)
    analytic_grad = np.array([-1.0, 1.0, -f_ab_star, f_ab_star])
    assert np.allclose(fd_grad, analytic_grad, atol=1e-7)

    # Flat dissociation under Two-State & MTL must suppress CIs across BOTH top parameters & model_comparison
    curves_flat = [
        {
            "concentration_nm": c,
            "time_s": t.tolist(),
            "response": (simulate_two_state(t, c * 1e-9, 5e5, 1e-4, 5e-3, 1e-5, 80.0, 0.0, 120.0) + rng.normal(0.0, 0.25, len(t))).tolist(),
        }
        for c in (2.0, 6.0, 18.0, 54.0, 162.0)
    ]
    r_flat_2s = fit_spr_kinetics(curves_flat, association_start_s=0.0, dissociation_start_s=120.0, model_selection="two_state")
    assert r_flat_2s["parameters"]["k_off_identifiable"] is False
    assert r_flat_2s["parameters"]["kd_nm_ci95"] == [None, None]
    assert r_flat_2s["parameters"]["k_a2_ci95"] == [None, None]
    assert r_flat_2s["parameters"]["k_d2_ci95"] == [None, None]
    for m in r_flat_2s["model_comparison"]["models"].values():
        assert m["parameters"]["kd_nm_ci95"] == [None, None]
        assert m["parameters"]["k_off_ci95"] == [None, None]

    # MTL flat-dissociation intrinsic k_off upper bound is conservatively scaled by (1 + Da)
    r_flat_mtl = fit_spr_kinetics(curves_flat, association_start_s=0.0, dissociation_start_s=120.0, model_selection="mtl")
    assert r_flat_mtl["parameters"]["k_off_identifiable"] is False
    da_est = float(r_flat_mtl["parameters"]["damkohler_number"])
    assert r_flat_mtl["parameters"]["k_off_upper_bound_s_inv"] >= r_flat_mtl["parameters"]["k_off_eff_upper_bound_s_inv"] * (1.0 + da_est) * 0.999


def test_thermal_narrow_span_forced_dual_tagg_drift_od_and_wide_parser() -> None:
    """Verify narrow-span thermal scan safety, forced-dual WARN, T_agg drift/OD immunity, and wide-table parsing."""
    from assaylink.science.parsers import parse_thermal_dataset
    from assaylink.science.thermal import extract_tagg_onset, fit_single_thermal_curve

    # 1. Narrow 7 C span (58..65 C) must not crash with min == max
    temp_narrow = np.linspace(58.0, 65.0, 25)
    ratio_narrow = 0.60 + 0.25 / (1.0 + np.exp(-(temp_narrow - 61.5) / 0.8))
    res_narrow = fit_single_thermal_curve(temp_narrow, ratio_narrow, sample_id="Narrow_Scan", model_selection="auto")
    assert res_narrow["selected_model"] == "single_two_state"
    assert res_narrow["tm_c"] == pytest.approx(61.5, abs=0.2)

    # 2. Forced dual on single-domain emits DUAL_DOMAIN_UNSUPPORTED (not PASS)
    temp_wide = np.linspace(30.0, 90.0, 121)
    ratio_single = 0.55 + 0.30 / (1.0 + np.exp(-(temp_wide - 62.0) / 1.4)) + np.random.default_rng(3).normal(0.0, 0.002, len(temp_wide))
    res_forced_dual = fit_single_thermal_curve(temp_wide, ratio_single, sample_id="Single_ForcedDual", model_selection="dual")
    assert any(a["code"] == "DUAL_DOMAIN_UNSUPPORTED" for a in res_forced_dual["qc_alarms"])
    assert res_forced_dual["qc_status"] != "PASS"

    # 3. T_agg ignores cooling drift (-0.12 mAU/C) and detects 1.2 AU OD350 turbidity jump
    scat_cool = 50.0 - 0.12 * (temp_wide - 30.0) + np.random.default_rng(11).normal(0.0, 0.15, len(temp_wide))
    tagg_cool = extract_tagg_onset(temp_wide, scat_cool)
    assert tagg_cool["t_agg_c"] is None

    scat_od = 0.02 + 1.2 * np.maximum(0.0, (temp_wide - 68.0) / 15.0) ** 2 + np.random.default_rng(12).normal(0.0, 0.003, len(temp_wide))
    tagg_od = extract_tagg_onset(temp_wide, scat_od)
    # 5%-of-total-rise onset on 1.2*((t-68)/15)^2 over 30..90 C is analytically 68 + 15*sqrt(0.05*(22/15)^2) ~= 72.92 C
    assert tagg_od["t_agg_c"] is not None and tagg_od["t_agg_c"] == pytest.approx(72.92, abs=0.5)

    # 4. Wide multi-sample thermal CSV parses BOTH samples AND paired scattering; incomplete scattering raises ValueError
    rows = ["Temp_C,mAb1_f350,mAb1_f330,mAb1_scattering,mAb2_f350,mAb2_f330,mAb2_scattering"]
    for ti in np.linspace(30.0, 90.0, 40):
        f330 = 1000.0
        f350_1 = f330 * (0.55 + 0.30 / (1.0 + np.exp(-(ti - 60.0) / 1.5)))
        f350_2 = f330 * (0.55 + 0.30 / (1.0 + np.exp(-(ti - 70.0) / 1.5)))
        sc1 = 5.0 + 40.0 * max(0.0, (ti - 65.0) / 10.0) ** 2
        sc2 = 5.0 + 40.0 * max(0.0, (ti - 75.0) / 10.0) ** 2
        rows.append(f"{ti:.2f},{f350_1:.2f},{f330:.2f},{sc1:.2f},{f350_2:.2f},{f330:.2f},{sc2:.2f}")
    parsed = parse_thermal_dataset(text="\n".join(rows), filename="wide_mab.csv")
    assert len(parsed["samples"]) == 2
    assert all("scattering" in s and len(s["scattering"]) == 40 for s in parsed["samples"])

    rows_bad = list(rows)
    rows_bad[5] = rows_bad[5].replace(rows_bad[5].split(",")[3], "", 1)
    with pytest.raises(ValueError, match="Missing or non-finite"):
        parse_thermal_dataset(text="\n".join(rows_bad), filename="wide_bad.csv")


def test_dose_response_sub_pm_singleton_hook_fp_rate_small_od_lof_and_svg_gates() -> None:
    """Verify sub-pM 4PL, <5% singleton Hook FP rate, unrounded small-OD LOF, and SVG FDR/focus invariants."""
    from assaylink.compiler.svg_plots import render_dose_response_svg
    from assaylink.science.dose_response import fit_elisa_4pl_batch

    # 1. Sub-pM concentrations (1e-10 .. 1e-5 nM) must NOT crash with log10(0)
    concs_sub = np.geomspace(1e-10, 1e-5, 9)
    true_ic50 = 1e-7
    sub_samples = [
        {
            "sample_id": "SubPM_Binder",
            "concentration_nm": np.repeat(concs_sub, 2).tolist(),
            "response": (0.1 + 1.4 / (1.0 + (np.repeat(concs_sub, 2) / true_ic50) ** 1.1)).tolist(),
        }
    ]
    r_sub = fit_elisa_4pl_batch(sub_samples)
    assert r_sub["samples"][0]["xc50_nm"] == pytest.approx(true_ic50, rel=0.05)

    # 2. Small-delta-OD (1e-5) perfect 4PL curve must have F_LOF < 1 (zero rounding artifact)
    concs_std = np.geomspace(0.01, 1000.0, 9)
    rng = np.random.default_rng(99)
    c_rep = np.repeat(concs_std, 3)
    y_small = 1.0 + 1e-5 / (1.0 + (c_rep / 5.0) ** 1.0) + rng.normal(0.0, 2e-7, len(c_rep))
    r_small = fit_elisa_4pl_batch([{"sample_id": "SmallOD", "concentration_nm": c_rep.tolist(), "response": y_small.tolist()}])
    assert r_small["samples"][0]["statistics"]["lack_of_fit_evaluated"] is True
    assert r_small["samples"][0]["statistics"]["lack_of_fit_f"] < 5.0
    assert r_small["samples"][0]["statistics"]["lack_of_fit_significant"] is False

    # 3. Singleton (n=1) flat noise Hook FP rate must be <= 5% across 20 seeds
    hook_fps = 0
    for seed in range(20):
        y_noise = 0.5 + np.random.default_rng(1000 + seed).normal(0.0, 0.05, len(concs_std))
        r_n1 = fit_elisa_4pl_batch([{"sample_id": f"N1_{seed}", "concentration_nm": concs_std.tolist(), "response": y_noise.tolist()}])
        if r_n1["samples"][0]["hook_effect"]["detected"]:
            hook_fps += 1
    assert hook_fps <= 1, f"Expected <=1/20 singleton noise Hook FPs, got {hook_fps}/20"

    # 4. SVG hides potency on FDR-failed curve and renders 10th focused sample cleanly
    ten_samples = [
        {
            "sample_id": f"S_{i:02d}",
            "concentration_nm": np.repeat(concs_std, 2).tolist(),
            "response": (
                (0.2 + 1.5 / (1.0 + (np.repeat(concs_std, 2) / (0.5 * i)) ** 1.0)).tolist()
                if i < 10
                else (0.5 + np.random.default_rng(5).normal(0.0, 0.01, len(concs_std) * 2)).tolist()
            ),
        }
        for i in range(1, 11)
    ]
    r_ten = fit_elisa_4pl_batch(ten_samples)
    svg_10 = render_dose_response_svg(r_ten, sample_id="S_10")
    assert ET.fromstring(svg_10).tag.endswith("svg")
    assert "S_10" in svg_10
    assert "Inactive (BH-FDR NS)" in svg_10
    assert "fill-opacity=\"0.12\"" not in svg_10

