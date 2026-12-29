"""Rigorous scientific verification tests for AssayLink's four clean-room SciPy/lmfit fitting engines."""

from __future__ import annotations

import io
import json
import math

import numpy as np
import openpyxl
import pytest

from assaylink.engine import AssayLinkEngine
from assaylink.science.dose_response import benjamini_hochberg_fdr, evaluate_4pl, fit_elisa_4pl_batch
from assaylink.science.kinetics import fit_spr_kinetics, simulate_langmuir_1to1
from assaylink.science.parsers import parse_spr_dataset
from assaylink.science.sec import fit_sec_batch
from assaylink.science.thermal import evaluate_boltzmann_two_state, fit_nanodsf_batch


def test_spr_good_binder_exact_parameter_recovery() -> None:
    eng = AssayLinkEngine()
    res = eng.run_spr(text=eng.load_sample_text("sample_spr_binder_good.csv"))
    p = res["parameters"]
    g = res["goodness_of_fit"]

    assert res["qc_status"] == "PASS"
    assert res["blank_subtracted"] is True
    assert p["k_off_identifiable"] is True
    # Ground truth: kon=4.5e5, koff=2.2e-3, KD=4.889 nM, Rmax=85.0 RU
    assert p["k_on_m_inv_s_inv"] == pytest.approx(4.5e5, rel=0.05)
    assert p["k_off_s_inv"] == pytest.approx(2.2e-3, rel=0.05)
    assert p["kd_nm"] == pytest.approx(4.889, rel=0.05)
    assert p["rmax"] == pytest.approx(85.0, rel=0.03)
    assert g["r_squared"] > 0.998
    # 95% CIs are well-formed and bracket true values (within reasonable finite-sample coverage)
    assert p["kd_nm_ci95"][0] < p["kd_nm"] < p["kd_nm_ci95"][1]
    assert p["k_on_ci95"][0] < p["k_on_m_inv_s_inv"] < p["k_on_ci95"][1]
    assert p["k_off_ci95"][0] < p["k_off_s_inv"] < p["k_off_ci95"][1]
    assert res["diagnostics"]["local_rmax"]["spread_ratio"] <= 1.25


def test_spr_flat_dissociation_trap_and_local_rmax_qc_interception() -> None:
    eng = AssayLinkEngine()
    res = eng.run_spr(text=eng.load_sample_text("sample_spr_flat_dissociation_trap.csv"))
    alarm_codes = {a["code"]: a["severity"] for a in res["qc_alarms"]}

    assert res["qc_status"] == "FAIL"
    assert res["parameters"]["k_off_identifiable"] is False
    assert res["parameters"]["k_off_upper_bound_s_inv"] is not None
    assert res["diagnostics"]["observed_dissociation_decay_pct"] < 5.0
    assert alarm_codes.get("FLAT_DISSOCIATION_KOFF_UNIDENTIFIABLE") == "FAIL"
    assert "LOCAL_RMAX_DISPERSION" in alarm_codes
    assert res["diagnostics"]["local_rmax"]["spread_ratio"] > 1.25


def test_spr_surface_overload_and_upward_drift_alarms() -> None:
    t = np.arange(-10.0, 260.0, 2.0)
    curves = []
    for c_nm in (5.0, 15.0, 45.0, 135.0):
        # Overload Rmax = 260 RU (>150 RU) + upward drift in dissociation!
        y = simulate_langmuir_1to1(t, c_nm * 1e-9, 3.0e5, 3.0e-3, 260.0, 0.0, 100.0)
        y = np.where(t > 100.0, y + 0.35 * (t - 100.0), y)
        curves.append({"concentration_nm": c_nm, "time_s": t.tolist(), "response": y.tolist()})

    res = fit_spr_kinetics(curves, association_start_s=0.0, dissociation_start_s=100.0, response_unit="RU")
    codes = {a["code"] for a in res["qc_alarms"] if a["severity"] != "PASS"}
    assert "SURFACE_OVERLOAD" in codes
    assert "BASELINE_DRIFT" in codes


def test_spr_wide_xlsx_and_allotrope_asm_json_ingestion() -> None:
    t = np.arange(0.0, 240.0, 4.0)
    # 1. XLSX wide-format workbook
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["time_s", "10 nM", "30 nM", "90 nM"])
    for ti in t:
        y10 = float(simulate_langmuir_1to1(np.array([ti]), 10e-9, 4e5, 3e-3, 70.0, 0.0, 100.0)[0])
        y30 = float(simulate_langmuir_1to1(np.array([ti]), 30e-9, 4e5, 3e-3, 70.0, 0.0, 100.0)[0])
        y90 = float(simulate_langmuir_1to1(np.array([ti]), 90e-9, 4e5, 3e-3, 70.0, 0.0, 100.0)[0])
        ws.append([float(ti), y10, y30, y90])
    bio = io.BytesIO()
    wb.save(bio)
    parsed_xlsx = parse_spr_dataset(raw_bytes=bio.getvalue(), filename="spr_export.xlsx", dissociation_start_s=100.0)
    assert parsed_xlsx["source_format"] == "xlsx"
    fit_xlsx = fit_spr_kinetics(parsed_xlsx["curves"], dissociation_start_s=100.0)
    assert fit_xlsx["parameters"]["kd_nm"] == pytest.approx(7.5, rel=0.05)

    # 2. Allotrope Simple Model (ASM) JSON document
    asm_doc = {
        "$asm.manifest": "http://purl.allotrope.org/manifests/binding-affinity/REC/2024/09/binding-affinity.manifest",
        "sample identifier": "ASM_Binder_X",
        "dissociation start time": {"value": 100.0, "unit": "s"},
        "measurement aggregate document": {
            "measurement document": [
                {
                    "analyte concentration": {"value": c_nm, "unit": "nM"},
                    "sensorgram data cube": {
                        "data": {
                            "dimensions": [t.tolist()],
                            "measures": [
                                simulate_langmuir_1to1(t, c_nm * 1e-9, 5e5, 2.5e-3, 90.0, 0.0, 100.0).tolist()
                            ],
                        }
                    },
                }
                for c_nm in (5.0, 20.0, 80.0)
            ]
        },
    }
    parsed_asm = parse_spr_dataset(text=json.dumps(asm_doc), filename="spr_asm.json")
    assert parsed_asm["source_format"] == "asm_json"
    fit_asm = fit_spr_kinetics(parsed_asm["curves"], dissociation_start_s=parsed_asm["dissociation_start_s"])
    assert fit_asm["parameters"]["kd_nm"] == pytest.approx(5.0, rel=0.03)


def test_nanodsf_thermal_recovery_and_multidomain_detection() -> None:
    eng = AssayLinkEngine()
    res = eng.run_thermal(text=eng.load_sample_text("sample_nanodsf_variants.csv"))
    by_id = {s["sample_id"]: s for s in res["samples"]}

    assert by_id["WT_Binder"]["tm_c"] == pytest.approx(62.5, abs=0.2)
    assert by_id["Var_A1_Thermostab"]["tm_c"] == pytest.approx(74.2, abs=0.2)
    assert by_id["Var_B2_CorePack"]["tm_c"] == pytest.approx(69.8, abs=0.2)
    assert by_id["Var_C3_Destab"]["tm_c"] == pytest.approx(51.4, abs=0.2)
    assert by_id["Var_A1_Thermostab"]["delta_tm_c"] == pytest.approx(11.7, abs=0.3)
    assert by_id["Var_A1_Thermostab"]["t_onset_c"] < by_id["Var_A1_Thermostab"]["tm_c"]
    assert all(s["goodness_of_fit"]["r_squared"] > 0.99 for s in res["samples"])
    assert all(s["qc_status"] == "PASS" for s in res["samples"])

    # Synthetic bimodal two-domain unfolding trace:
    # - Forced single-state warns MULTIDOMAIN_TRANSITION
    # - Auto AICc resolves DUAL_DOMAIN_RESOLVED with Tm1~52°C and Tm2~74°C
    temps = np.arange(25.0, 95.5, 0.5)
    y_bimodal = (
        0.5 * evaluate_boltzmann_two_state(temps, 52.0, 1.5, 0.70, 0.0, 0.95, 0.0)
        + 0.5 * evaluate_boltzmann_two_state(temps, 74.0, 1.5, 0.70, 0.0, 0.95, 0.0)
    )
    bi_single = fit_nanodsf_batch(
        [{"sample_id": "IgG_DualDomain", "temperature_c": temps.tolist(), "ratio": y_bimodal.tolist()}],
        model_selection="single",
    )
    assert "MULTIDOMAIN_TRANSITION" in {a["code"] for a in bi_single["samples"][0]["qc_alarms"]}

    bi_auto = fit_nanodsf_batch(
        [{"sample_id": "IgG_DualDomain", "temperature_c": temps.tolist(), "ratio": y_bimodal.tolist()}],
        model_selection="auto",
    )
    assert bi_auto["samples"][0]["selected_model"] == "dual_domain_two_state"
    assert bi_auto["samples"][0]["tm_c"] == pytest.approx(52.0, abs=0.25)
    assert bi_auto["samples"][0]["tm2_c"] == pytest.approx(74.0, abs=0.25)
    assert "DUAL_DOMAIN_RESOLVED" in {a["code"] for a in bi_auto["samples"][0]["qc_alarms"]}


def test_elisa_4pl_and_benjamini_hochberg_fdr() -> None:
    eng = AssayLinkEngine()
    res = eng.run_dose_response(text=eng.load_sample_text("sample_elisa_4pl_plate.csv"))
    by_id = {s["sample_id"]: s for s in res["samples"]}

    assert by_id["Var_A1_Thermostab"]["xc50_nm"] == pytest.approx(2.8, rel=0.15)
    assert by_id["Var_B2_CorePack"]["xc50_nm"] == pytest.approx(11.4, rel=0.15)
    assert by_id["WT_Binder"]["xc50_nm"] == pytest.approx(38.0, rel=0.15)
    assert by_id["Var_C3_Destab"]["xc50_nm"] == pytest.approx(165.0, rel=0.20)

    # Steep Hill artifact flagged
    steep_codes = {a["code"] for a in by_id["Var_E5_SteepAgg"]["qc_alarms"]}
    assert "STEEP_HILL_SLOPE" in steep_codes
    assert by_id["Var_E5_SteepAgg"]["qc_status"] == "WARN"

    # Inactive negative control rejected by BH-FDR
    neg = by_id["NegCtrl_Scramble"]
    assert neg["statistics"]["fdr_pass"] is False
    assert neg["qc_status"] == "FAIL"
    assert any(a["code"] == "FDR_NOT_SIGNIFICANT" for a in neg["qc_alarms"])

    # Activation EC50 synthetic test
    concs = np.array([0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0])
    y_act = evaluate_4pl(np.log10(concs), math.log10(8.5), 1.2, 5.0, 95.0, mode="activation")
    act_res = fit_elisa_4pl_batch(
        [{"sample_id": "Agonist_1", "concentration_nm": concs.tolist(), "response": y_act.tolist()}],
        mode="activation",
    )
    assert act_res["samples"][0]["metric_name"] == "EC50"
    assert act_res["samples"][0]["xc50_nm"] == pytest.approx(8.5, rel=0.02)

    # Exact BH-FDR calculation test
    q = benjamini_hochberg_fdr([0.001, 0.01, 0.04, 0.50])
    assert q[0] == pytest.approx(0.004)
    assert q[1] == pytest.approx(0.02)
    assert q[2] == pytest.approx(0.053333, rel=1e-3)
    assert q[3] == pytest.approx(0.50)


def test_sec_hplc_purity_and_aggregation_qc() -> None:
    eng = AssayLinkEngine()
    res = eng.run_sec(text=eng.load_sample_text("sample_sec_monomer_batch.csv"), void_volume_x=8.3)
    by_id = {s["sample_id"]: s for s in res["samples"]}

    good = by_id["Var_A1_Thermostab"]
    assert good["qc_status"] == "PASS"
    assert good["summary"]["monomer_pct"] > 95.5
    assert good["summary"]["hmw_pct"] < 3.5
    assert good["summary"]["hmw_pct"] + good["summary"]["monomer_pct"] + good["summary"]["lmw_pct"] == pytest.approx(100.0, abs=0.05)

    agg = by_id["Var_C3_Destab"]
    assert agg["qc_status"] == "FAIL"
    assert agg["summary"]["monomer_pct"] < 80.0
    assert agg["summary"]["hmw_pct"] > 18.0
    agg_codes = {a["code"] for a in agg["qc_alarms"]}
    assert {"LOW_MONOMER_PURITY", "HIGH_AGGREGATION", "VOID_VOLUME_AGGREGATE"}.issubset(agg_codes)

    # Direct batch call smoke
    single = fit_sec_batch([{"sample_id": "CleanPeak", "x": good["trace"]["x"], "signal": good["trace"]["raw_signal"]}])
    assert single["n_samples"] == 1
