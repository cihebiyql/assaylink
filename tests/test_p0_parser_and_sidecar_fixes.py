"""Regression & reproduction tests for AssayLink P0 parser vulnerabilities and FigMOL sidecar fields.

Covers:
  - P0-1: Censored observations (`>4.000`, `<0.01`, `OVER`, `SAT`, `UNDER`, `LOD`, `LLOQ`),
          explicit row-drop accounting (`n_rows_read`, `n_rows_dropped`, `dropped_reasons`),
          locale/grouped comma rejection (`1,234`, `33,3`), and 4PL asymptote-censoring suppression.
  - P0-2: Unified `_infer_conc_unit` covering `pM`/`nM`/`uM`/`µM`/`μM`/`mM`/`M` across SPR & ELISA,
          specifically fixing `conc_mM` 10^6x mis-scaling as `nM`.
  - P0-3: Strict `_parse_conc_from_header` rejecting `33,3 nM`, `1 000 nM`, and multi-conc headers,
          supporting `.5 nM` -> `0.5 nM`, and excluding lowercase wavelength `nm` (`F350nm`, `Ratio_350nm/330nm`).
  - Sidecar alignment: FigMOL `k_off_status` (5-state), `kd_method` (4-state), `kd_nm_upper_bound`,
          `censor_reason`, and replicate preservation (`kd_nm_replicates`, `kd_nm_range`, `replicate_n`).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from assaylink.bridge.handoff import (
    FigMolWetlabOverlayModel,
    build_figmol_triage_sidecar,
    build_figmol_wetlab_overlay,
    parse_seqclone_plate_map,
)
from assaylink.engine import AssayLinkEngine
from assaylink.science.dose_response import evaluate_4pl, fit_elisa_4pl_batch
from assaylink.science.kinetics import fit_spr_kinetics, simulate_langmuir_1to1
from assaylink.science.parsers import (
    _parse_conc_from_header,
    parse_dose_response_dataset,
    parse_sec_dataset,
    parse_spr_dataset,
    parse_thermal_dataset,
)

# ---------------------------------------------------------------------------
# P0-1: Censored values, non-numeric drops & locale comma rejection
# ---------------------------------------------------------------------------


def test_p0_1_elisa_saturated_high_dose_plate_never_silently_passes() -> None:
    """12-point plate with top 4 wells saturated (`>4.000`/`OVER`/`SAT`) must NOT silently drop & PASS."""
    concs = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    true_y = evaluate_4pl(np.log10(concs), math.log10(30.0), 1.0, 0.05, 100.0, mode="activation")
    # Optical saturation compression before clipping (>4.000/OVER/SAT) — pre-fix gave DOSE_RESPONSE_OK / PASS at 1.17 nM!
    det_y = 4.0 * true_y / (4.0 + true_y)

    lines = ["sample_id,concentration_nm,od450"]
    sat_tokens = [">4.000", "≥4.000", "OVER", "SAT"]
    for idx, (c, y) in enumerate(zip(concs, det_y, strict=True)):
        if idx >= 8:
            lines.append(f"SatBinder,{c},{sat_tokens[idx - 8]}")
        else:
            lines.append(f"SatBinder,{c},{y:.4f}")
    csv_txt = "\n".join(lines) + "\n"

    parsed = parse_dose_response_dataset(text=csv_txt)
    assert parsed["n_rows_read"] == 12
    assert parsed["n_rows_dropped"] == 4
    assert parsed["dropped_reasons"].get("censored_right") == 4
    assert len(parsed["censored_observations"]) == 4

    cens_by_raw = {c["raw"]: c for c in parsed["censored_observations"]}
    assert cens_by_raw[">4.000"]["direction"] == "right"
    assert cens_by_raw[">4.000"]["bound"] == pytest.approx(4.0)
    assert cens_by_raw["≥4.000"]["direction"] == "right"
    assert cens_by_raw["≥4.000"]["bound"] == pytest.approx(4.0)
    assert cens_by_raw["OVER"]["direction"] == "right"
    assert cens_by_raw["OVER"]["bound"] is None
    assert cens_by_raw["SAT"]["direction"] == "right"

    eng = AssayLinkEngine()
    res = eng.run_dose_response(text=csv_txt, mode="activation")
    assert res["ingestion"]["n_rows_read"] == 12
    assert res["ingestion"]["n_rows_dropped"] == 4
    s = res["samples"][0]
    codes = {a["code"] for a in s["qc_alarms"]}

    # Must NEVER report DOSE_RESPONSE_OK / PASS or silently publish a 25x biased low EC50!
    assert s["qc_status"] == "FAIL"
    assert "DOSE_RESPONSE_OK" not in codes
    assert "CENSORED_OBSERVATIONS_PRESENT" in codes
    assert "CENSORED_ASYMPTOTE_UNIDENTIFIABLE" in codes
    assert s["xc50_identifiable"] is False
    assert s["xc50_nm"] is None
    assert s["xc50_ci95_nm"] == [None, None]
    assert s["xc50_nm_lower_bound"] is not None and s["xc50_nm_lower_bound"] > 0.0

    # SVG and offline dossier must render censored 4PL safely without crashing
    import xml.etree.ElementTree as ET

    svg_txt = eng.render_svg("dose_response")
    assert ET.fromstring(svg_txt).tag.endswith("svg")
    assert "censored" in svg_txt.lower()
    dossier = eng.build_biophysical_dossier_in_memory()
    assert dossier["audit_json"]["modalities"]["elisa_4pl"]["xc50_nm"] is None

    # Downstream bridge overlay & sidecar must also suppress xc50_nm and carry censor_reason
    overlay = build_figmol_wetlab_overlay(dose_response_fit=res)
    rec = overlay["constructs"][0]
    assert rec["xc50_nm"] is None
    assert rec["censor_reason"] is not None
    sidecar = build_figmol_triage_sidecar(overlay)
    assert sidecar["assays"][0]["ec50_nm"] is None
    assert sidecar["assays"][0]["censor_reason"] is not None


def test_p0_1_left_censored_tokens_and_parser_accounting_across_modalities() -> None:
    """Verify `<0.01`, `≤0.02`, `UNDER`, `LOD`, `LLOQ` are recognized and accounted across all parsers."""
    concs = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    true_y = evaluate_4pl(np.log10(concs), math.log10(5.0), 1.1, 0.005, 2.5, mode="activation")
    left_tokens = ["<0.01", "≤0.01", "UNDER", "LOD", "LLOQ"]
    lines = ["sample_id,concentration_nm,od450"]
    for idx, (c, y) in enumerate(zip(concs, true_y, strict=True)):
        if idx < 2:
            lines.append(f"LowCens,{c},{left_tokens[idx]}")
        else:
            lines.append(f"LowCens,{c},{y:.4f}")
    # Also add a replicate at low dose with UNDER/LOD/LLOQ
    for tok in left_tokens[2:]:
        lines.append(f"LowCens,0.01,{tok}")
    csv_txt = "\n".join(lines) + "\n"

    parsed = parse_dose_response_dataset(text=csv_txt)
    assert parsed["n_rows_read"] == 13
    assert parsed["n_rows_dropped"] == 5
    assert parsed["dropped_reasons"].get("censored_left") == 5
    assert len(parsed["censored_observations"]) == 5
    assert all(c["direction"] == "left" for c in parsed["censored_observations"])

    fit = fit_elisa_4pl_batch(parsed["samples"], mode="activation")
    s = fit["samples"][0]
    assert s["qc_status"] != "PASS"
    assert any(a["code"] == "CENSORED_OBSERVATIONS_PRESENT" for a in s["qc_alarms"])

    # Clean SPR / thermal / SEC datasets expose explicit zero-drop accounting
    spr_rows = ["time_s,concentration_nm,response_ru"]
    for c_nm in (10.0, 30.0):
        for ti in range(0, 200, 10):
            spr_rows.append(f"{ti},{c_nm},{c_nm * 0.5}")
    p_spr = parse_spr_dataset(text="\n".join(spr_rows) + "\n")
    assert p_spr["n_rows_read"] == 40
    assert p_spr["n_rows_dropped"] == 0
    assert p_spr["dropped_reasons"] == {}
    assert p_spr["censored_observations"] == []

    th_rows = ["temp_c,ratio"] + [f"{30 + i},{0.6 + 0.01 * i}" for i in range(15)]
    p_th = parse_thermal_dataset(text="\n".join(th_rows) + "\n")
    assert p_th["n_rows_read"] == 15 and p_th["n_rows_dropped"] == 0

    sec_rows = ["volume_ml,uv280"] + [f"{8.0 + 0.2 * i},{10.0 + i}" for i in range(20)]
    p_sec = parse_sec_dataset(text="\n".join(sec_rows) + "\n")
    assert p_sec["n_rows_read"] == 20 and p_sec["n_rows_dropped"] == 0


@pytest.mark.parametrize("bad_val", ['"1,234"', '"33,3"', '"1 000"'])
def test_p0_1_locale_comma_and_grouped_numbers_rejected_not_dropped(bad_val: str) -> None:
    """Comma decimals (`33,3`) and thousands separators (`1,234`, `1 000`) MUST raise ValueError, never drop."""
    elisa_csv = (
        "sample_id,concentration_nm,od450\n"
        f"V1,{bad_val},1.50\n"
        "V1,1,0.2\nV1,3,0.4\nV1,10,0.8\nV1,30,1.2\nV1,100,1.6\n"
    )
    with pytest.raises(ValueError, match="comma|locale|grouped"):
        parse_dose_response_dataset(text=elisa_csv)

    elisa_resp_csv = (
        "sample_id,concentration_nm,od450\n"
        f"V1,100,{bad_val}\n"
        "V1,1,0.2\nV1,3,0.4\nV1,10,0.8\nV1,30,1.2\nV1,300,1.6\n"
    )
    with pytest.raises(ValueError, match="comma|locale|grouped"):
        parse_dose_response_dataset(text=elisa_resp_csv)

    spr_csv = f"time_s,concentration_nm,response_ru\n0,10,{bad_val}\n10,10,5.0\n"
    with pytest.raises(ValueError, match="comma|locale|grouped"):
        parse_spr_dataset(text=spr_csv)

    th_csv = f"temp_c,ratio\n30,{bad_val}\n31,0.6\n"
    with pytest.raises(ValueError, match="comma|locale|grouped"):
        parse_thermal_dataset(text=th_csv)

    sec_csv = f"volume_ml,uv280\n8.0,{bad_val}\n8.2,10.0\n"
    with pytest.raises(ValueError, match="comma|locale|grouped"):
        parse_sec_dataset(text=sec_csv)


# ---------------------------------------------------------------------------
# P0-2: Unified `_infer_conc_unit` and `conc_mM` round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("col_name", "raw_val", "expected_nm"),
    [
        ("conc_pM", 500.0, 0.5),
        ("conc_nM", 25.0, 25.0),
        ("conc_uM", 2.0, 2_000.0),
        ("conc_µM", 2.0, 2_000.0),
        ("conc_μM", 2.0, 2_000.0),
        ("conc_mM", 1.0, 1_000_000.0),
        ("concentration_mM", 0.5, 500_000.0),
        ("conc (mM)", 2.5, 2_500_000.0),
        ("conc_M", 1e-6, 1_000.0),
        ("concentration", 10.0, 10.0),
    ],
)
def test_p0_2_conc_unit_roundtrip_spr_and_elisa(col_name: str, raw_val: float, expected_nm: float) -> None:
    """`conc_mM` and all molar unit variants must convert accurately to nM in both SPR and ELISA."""
    from assaylink.science.parsers import _infer_conc_unit

    # SPR long format
    spr_lines = [f"time_s,{col_name},response_ru"]
    for t in range(0, 100, 10):
        spr_lines.append(f"{t},{raw_val},{float(t)}")
    parsed_spr = parse_spr_dataset(text="\n".join(spr_lines) + "\n")
    assert parsed_spr["curves"][0]["concentration_nm"] == pytest.approx(expected_nm, rel=1e-9)

    # ELISA long format
    elisa_lines = [
        f"sample_id,{col_name},od450",
        f"V1,{raw_val},1.2",
        f"V1,{raw_val * 2},1.5",
        f"V1,{raw_val * 4},1.8",
        f"V1,{raw_val * 8},2.0",
        f"V1,{raw_val * 16},2.1",
    ]
    parsed_elisa = parse_dose_response_dataset(text="\n".join(elisa_lines) + "\n")
    assert parsed_elisa["samples"][0]["concentration_nm"][0] == pytest.approx(expected_nm, rel=1e-9)
    assert _infer_conc_unit(col_name) in ("pM", "nM", "uM", "mM", "M")


# ---------------------------------------------------------------------------
# P0-3: Concentration header regex anchoring, case-sensitivity & ambiguity
# ---------------------------------------------------------------------------


def test_p0_3_conc_header_parsing_edge_cases() -> None:
    """Reject comma/space-grouped headers & multi-conc headers; support `.5 nM`; ignore lowercase wavelength `nm`."""
    # Valid headers
    assert _parse_conc_from_header(".5 nM") == pytest.approx(0.5)
    assert _parse_conc_from_header("0.5 nM") == pytest.approx(0.5)
    assert _parse_conc_from_header("33.3 nM") == pytest.approx(33.3)
    assert _parse_conc_from_header("100 NM") == pytest.approx(100.0)
    assert _parse_conc_from_header("2 uM") == pytest.approx(2_000.0)
    assert _parse_conc_from_header("2 µM") == pytest.approx(2_000.0)
    assert _parse_conc_from_header("2 μM") == pytest.approx(2_000.0)
    assert _parse_conc_from_header("2 UM") == pytest.approx(2_000.0)
    assert _parse_conc_from_header("1 mM") == pytest.approx(1_000_000.0)
    assert _parse_conc_from_header("1 MM") == pytest.approx(1_000_000.0)
    assert _parse_conc_from_header("500 pM") == pytest.approx(0.5)
    assert _parse_conc_from_header("500 PM") == pytest.approx(0.5)
    assert _parse_conc_from_header("1e-6 M") == pytest.approx(1_000.0)

    # Lowercase wavelength `nm` MUST NOT be mistaken for nanomolar `nM`
    assert _parse_conc_from_header("F350nm") is None
    assert _parse_conc_from_header("Ratio_350nm/330nm") is None
    assert _parse_conc_from_header("UV280nm") is None
    assert _parse_conc_from_header("10 mm") is None

    # Malformed decimal-comma and space-thousands headers MUST raise ValueError (never truncate to 3.0 or 0.0!)
    with pytest.raises(ValueError):
        _parse_conc_from_header("33,3 nM")
    with pytest.raises(ValueError):
        _parse_conc_from_header("1 000 nM")
    with pytest.raises(ValueError):
        _parse_conc_from_header("1,000 nM")

    # Multiple candidate concentrations in a single header MUST raise ValueError
    with pytest.raises(ValueError):
        _parse_conc_from_header("10 nM / 30 nM")
    with pytest.raises(ValueError):
        _parse_conc_from_header("10nM_100nM")

    # End-to-end wide SPR parsing: `.5 nM` works, `F350nm` ignored, `33,3 nM` / `1 000 nM` rejected!
    wide_ok = "time_s,.5 nM,10 nM,F350nm\n" + "\n".join(f"{t},{0.2 * t},{t},{1000.0}" for t in range(0, 60, 10))
    parsed_wide = parse_spr_dataset(text=wide_ok)
    assert [c["concentration_nm"] for c in parsed_wide["curves"]] == [pytest.approx(0.5), pytest.approx(10.0)]

    wide_bad_comma = "time_s;10 nM;33,3 nM\n" + "\n".join(f"{t};1.0;2.0" for t in range(0, 60, 10))
    with pytest.raises(ValueError, match="Malformed concentration header"):
        parse_spr_dataset(text=wide_bad_comma)

    wide_bad_space = "time_s,10 nM,1 000 nM\n" + "\n".join(f"{t},1.0,2.0" for t in range(0, 60, 10))
    with pytest.raises(ValueError, match="Malformed concentration header"):
        parse_spr_dataset(text=wide_bad_space)


# ---------------------------------------------------------------------------
# Companion Item: FigMOL sidecar field alignment (B4 reviewer ruling)
# ---------------------------------------------------------------------------


def test_figmol_sidecar_k_off_status_kd_method_censor_reason_and_replicates() -> None:
    """Verify exact 5-state `k_off_status`, 4-state `kd_method`, `censor_reason`, and replicate preservation."""
    eng = AssayLinkEngine()
    good_spr = eng.run_spr(text=eng.load_sample_text("sample_spr_binder_good.csv"))
    flat_spr = eng.run_spr(text=eng.load_sample_text("sample_spr_flat_dissociation_trap.csv"))

    # Upward dissociation drift sensorgram -> k_off_status == "drift"
    t = np.arange(-10.0, 260.0, 2.0)
    drift_curves = []
    for c_nm in (5.0, 15.0, 45.0, 135.0):
        y = simulate_langmuir_1to1(t, c_nm * 1e-9, 3.0e5, 3.0e-3, 80.0, 0.0, 100.0)
        y = np.where(t > 100.0, y + 0.35 * (t - 100.0), y)
        drift_curves.append({"concentration_nm": c_nm, "time_s": t.tolist(), "response": y.tolist()})
    drift_spr = fit_spr_kinetics(drift_curves, association_start_s=0.0, dissociation_start_s=100.0, sample_id="DriftVar")

    # Unconverged mock fit -> k_off_status == "no_convergence"
    noconv_spr = {
        "sample_id": "NoConvVar",
        "selected_model": "langmuir_1to1",
        "parameters": {
            "converged": False,
            "k_off_identifiable": False,
            "kd_nm": None,
            "kd_nm_upper_bound": None,
            "k_on_m_inv_s_inv": None,
            "k_off_s_inv": None,
        },
        "qc_status": "FAIL",
        "qc_alarms": [{"code": "FIT_QUALITY", "severity": "FAIL"}],
    }

    # Replicate SPR runs for the same construct (`RepVar`) -> preserve individual values + range + replicate_n
    rep_spr_1 = {
        "sample_id": "RepVar",
        "selected_model": "langmuir_1to1",
        "parameters": {
            "kd_nm": 4.0,
            "kd_nm_ci95": [3.5, 4.5],
            "k_on_m_inv_s_inv": 5.0e5,
            "k_off_s_inv": 2.0e-3,
            "k_off_identifiable": True,
            "k_off_status": "resolved",
            "kd_method": "kinetic",
        },
        "qc_status": "PASS",
        "qc_alarms": [],
    }
    rep_spr_2 = {
        "sample_id": "RepVar",
        "selected_model": "langmuir_1to1",
        "parameters": {
            "kd_nm": 6.0,
            "kd_nm_ci95": [5.2, 6.8],
            "k_on_m_inv_s_inv": 4.0e5,
            "k_off_s_inv": 2.4e-3,
            "k_off_identifiable": True,
            "k_off_status": "resolved",
            "kd_method": "kinetic",
        },
        "qc_status": "PASS",
        "qc_alarms": [],
    }

    pm = parse_seqclone_plate_map(
        {
            "schema": "seqclone_plate_map_v1",
            "plate_format": 96,
            "plate_name": "B4_Sidecar_Plate",
            "wells": {
                "A1": {"construct_id": good_spr["sample_id"]},
                "A2": {"construct_id": flat_spr["sample_id"]},
                "A3": {"construct_id": "DriftVar"},
                "A4": {"construct_id": "NoConvVar"},
                "A5": {"construct_id": "UnmeasuredVar"},
                "A6": {"construct_id": "RepVar"},
            },
        }
    )

    overlay = build_figmol_wetlab_overlay(
        plate_map=pm,
        kinetics_fits=[good_spr, flat_spr, drift_spr, noconv_spr, rep_spr_1, rep_spr_2],
    )
    # Strict Pydantic schema validation
    FigMolWetlabOverlayModel.model_validate(overlay)

    sidecar = build_figmol_triage_sidecar(overlay)
    by_id = {a["candidate_id"]: a for a in sidecar["assays"]}

    # 1. Resolved
    a_good = by_id[good_spr["sample_id"]]
    assert a_good["k_off_status"] == "resolved"
    assert a_good["kd_method"] == "kinetic"
    assert a_good["kd_nm"] is not None
    assert a_good["kd_nm_upper_bound"] is None
    assert a_good["censor_reason"] is None
    assert a_good["replicate_n"] == 1

    # 2. Below limit (flat dissociation <5% decay)
    a_flat = by_id[flat_spr["sample_id"]]
    assert a_flat["k_off_status"] == "below_limit"
    assert a_flat["kd_method"] == "kinetic"
    assert a_flat["kd_nm"] is None
    assert a_flat["kd_nm_upper_bound"] is not None and a_flat["kd_nm_upper_bound"] > 0
    assert a_flat["censor_reason"] is not None and len(a_flat["censor_reason"]) > 0

    # 3. Drift (upward dissociation)
    a_drift = by_id["DriftVar"]
    assert a_drift["k_off_status"] == "drift"
    assert a_drift["kd_method"] == "kinetic"

    # 4. No convergence
    a_noconv = by_id["NoConvVar"]
    assert a_noconv["k_off_status"] == "no_convergence"
    assert a_noconv["kd_method"] == "kinetic"
    assert a_noconv["kd_nm"] is None

    # 5. Unreported (unmeasured construct)
    a_unm = by_id["UnmeasuredVar"]
    assert a_unm["k_off_status"] == "unreported"
    assert a_unm["kd_method"] == "unreported"
    assert a_unm["kd_nm"] is None
    assert a_unm["censor_reason"] is None
    assert a_unm["replicate_n"] is None

    # 6. Replicate preservation
    a_rep = by_id["RepVar"]
    assert a_rep["k_off_status"] == "resolved"
    assert a_rep["kd_method"] == "kinetic"
    assert a_rep["replicate_n"] == 2
    assert a_rep["kd_nm_replicates"] == [4.0, 6.0]
    assert a_rep["kd_nm_range"] == [4.0, 6.0]
    assert 4.0 < a_rep["kd_nm"] < 6.0

    # 7. Explicit steady_state & equilibrium kd_method mapping preserved without inventing fields
    ss_ov = build_figmol_wetlab_overlay(
        kinetics_fits=[
            {
                "sample_id": "SteadyVar",
                "selected_model": "steady_state_affinity",
                "parameters": {"kd_nm": 12.5, "k_off_identifiable": True, "k_off_status": "unreported"},
                "qc_status": "PASS",
                "qc_alarms": [],
            },
            {
                "sample_id": "EqVar",
                "kd_method": "equilibrium",
                "parameters": {"kd_nm": 25.0, "k_off_identifiable": True, "k_off_status": "unreported"},
                "qc_status": "PASS",
                "qc_alarms": [],
            },
        ]
    )
    ss_sc = {a["candidate_id"]: a for a in build_figmol_triage_sidecar(ss_ov)["assays"]}
    assert ss_sc["SteadyVar"]["kd_method"] == "steady_state"
    assert ss_sc["EqVar"]["kd_method"] == "equilibrium"


# ---------------------------------------------------------------------------
# Independent Carbon Review Regression Tests (3 Blocking + 5 Boundary Fixes)
# ---------------------------------------------------------------------------


def test_review_1_auto_mode_polarity_flat_baseline_over_and_all_saturated_sample() -> None:
    """Blocking #1: `mode='auto'` must not misclassify high-dose right-censoring as inhibition or Inactive, nor drop all-sat samples."""
    eng = AssayLinkEngine()

    # 1a. Slight negative baseline drift at low doses + high-dose >4.000/OVER/SAT under default mode="auto"
    steep_csv = "\n".join(
        [
            "sample_id,conc_nM,od450",
            "SteepSat,0.001,0.082",
            "SteepSat,0.003,0.079",
            "SteepSat,0.01,0.075",
            "SteepSat,0.03,0.068",
            "SteepSat,0.1,0.062",
            "SteepSat,0.3,0.058",
            "SteepSat,1.0,>4.000",
            "SteepSat,3.0,≥4.0",
            "SteepSat,10.0,OVER",
            "SteepSat,30.0,SAT",
        ]
    )
    res_steep = eng.run_dose_response(text=steep_csv, mode="auto")
    s_steep = res_steep["samples"][0]
    assert s_steep["mode"] == "activation"
    assert s_steep["xc50_identifiable"] is False
    assert s_steep["xc50_nm"] is None
    assert s_steep["qc_status"] == "FAIL"
    assert any(a["code"] == "CENSORED_ASYMPTOTE_UNIDENTIFIABLE" for a in s_steep["qc_alarms"])

    # 1b. Flat low-dose baseline + high-dose OVER/SAT must NOT be labeled Inactive (BH-FDR NS)
    flat_over_csv = "\n".join(
        [
            "sample_id,conc_nM,od450",
            "FlatOver,0.001,0.051",
            "FlatOver,0.003,0.049",
            "FlatOver,0.01,0.052",
            "FlatOver,0.03,0.048",
            "FlatOver,0.1,0.050",
            "FlatOver,0.3,0.053",
            "FlatOver,1.0,>4.000",
            "FlatOver,3.0,>4.000",
            "FlatOver,10.0,OVER",
            "FlatOver,30.0,SAT",
        ]
    )
    res_flat = eng.run_dose_response(text=flat_over_csv, mode="auto")
    s_flat = res_flat["samples"][0]
    flat_codes = {a["code"] for a in s_flat["qc_alarms"]}
    assert s_flat["mode"] == "activation"
    assert s_flat["xc50_identifiable"] is False
    assert s_flat["xc50_nm"] is None
    assert s_flat["qc_status"] == "FAIL"
    assert "FDR_NOT_SIGNIFICANT" not in flat_codes
    assert "CENSORED_ASYMPTOTE_UNIDENTIFIABLE" in flat_codes

    import xml.etree.ElementTree as ET

    svg_flat = eng.render_svg("dose_response")
    assert ET.fromstring(svg_flat).tag.endswith("svg")
    assert "Inactive (BH-FDR NS)" not in svg_flat
    assert "censored" in svg_flat.lower()

    dossier_flat = eng.build_biophysical_dossier_in_memory()
    assert "Inactive (NS)" not in dossier_flat["html"]

    # 1c. All-saturated sample on multi-variant plate must NOT silently turn into UNMEASURED in overlay
    multi_csv = "\n".join(
        [
            "sample_id,well,conc_nM,od450",
            "Normal_A1,A1,0.1,0.05",
            "Normal_A1,A1,0.3,0.12",
            "Normal_A1,A1,1.0,0.40",
            "Normal_A1,A1,3.0,1.00",
            "Normal_A1,A1,10.0,1.60",
            "Normal_A1,A1,30.0,1.90",
            "Normal_A1,A1,100.0,1.98",
            "AllSat_A2,A2,0.1,>4.000",
            "AllSat_A2,A2,1.0,>4.000",
            "AllSat_A2,A2,10.0,OVER",
            "AllSat_A2,A2,100.0,SAT",
        ]
    )
    pm = parse_seqclone_plate_map(
        {
            "schema": "seqclone_plate_map_v1",
            "plate_format": 96,
            "wells": {
                "A1": {"construct_id": "Normal_A1"},
                "A2": {"construct_id": "AllSat_A2"},
            },
        }
    )
    res_multi = eng.run_dose_response(text=multi_csv, mode="auto")
    assert len(res_multi["samples"]) == 2
    ov_multi = build_figmol_wetlab_overlay(plate_map=pm, dose_response_fit=res_multi)
    by_id = {c["construct_id"]: c for c in ov_multi["constructs"]}
    assert by_id["AllSat_A2"]["overall_qc"] == "FAIL"
    assert by_id["AllSat_A2"]["censor_reason"] is not None
    assert any("CENSORED" in al for al in by_id["AllSat_A2"]["qc_alarms"])
    # SVG rendering with an all-saturated sample on the plate must also succeed cleanly
    svg_all_sat = eng.render_svg("dose_response", sample_id="AllSat_A2")
    assert ET.fromstring(svg_all_sat).tag.endswith("svg")


def test_review_2_xlsx_wide_table_no_ghost_columns_inflating_drops() -> None:
    """Blocking #2: Wide-format `.xlsx` must trim trailing empty columns instead of padding to 512 ghost columns."""
    import io

    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["conc_nM", "VarA", "VarB"])
    for idx, c in enumerate(np.geomspace(0.01, 100.0, 14)):
        va = "N/A" if idx == 0 else round(0.1 + 1.5 / (1.0 + (c / 2.0) ** -1.0), 4)
        vb = "N/A" if idx == 1 else round(0.1 + 1.5 / (1.0 + (c / 5.0) ** -1.0), 4)
        ws.append([float(c), va, vb])
    bio = io.BytesIO()
    wb.save(bio)

    parsed = parse_dose_response_dataset(raw_bytes=bio.getvalue(), filename="plate.xlsx")
    assert parsed["n_rows_read"] == 14
    assert parsed["n_rows_dropped"] == 2
    assert parsed["dropped_reasons"] == {"missing_or_na": 2}


def test_review_3_handoff_preserves_femtomolar_affinities_without_log_zero_crash() -> None:
    """Blocking #3: `< 5e-5 nM` affinities must NOT be truncated to 0.0 or crash geometric mean `math.log(0.0)`."""
    rep1 = {
        "sample_id": "FmBinder",
        "selected_model": "langmuir_1to1",
        "qc_status": "PASS",
        "qc_alarms": [],
        "parameters": {
            "kd_nm": 4e-5,
            "k_on_m_inv_s_inv": 5e7,
            "k_off_s_inv": 2e-6,
            "k_off_identifiable": True,
        },
    }
    rep2 = {
        "sample_id": "FmBinder",
        "selected_model": "langmuir_1to1",
        "qc_status": "PASS",
        "qc_alarms": [],
        "parameters": {
            "kd_nm": 3e-5,
            "k_on_m_inv_s_inv": 5e7,
            "k_off_s_inv": 1.5e-6,
            "k_off_identifiable": True,
        },
    }
    cens_fm = {
        "sample_id": "FmCens",
        "selected_model": "langmuir_1to1",
        "qc_status": "FAIL",
        "qc_alarms": [{"code": "FLAT_DISSOCIATION_KOFF_UNIDENTIFIABLE", "severity": "FAIL"}],
        "parameters": {
            "kd_nm": None,
            "kd_nm_upper_bound": 2.5e-5,
            "k_on_m_inv_s_inv": 5e7,
            "k_off_s_inv": None,
            "k_off_identifiable": False,
        },
    }
    elisa_fm = {
        "samples": [
            {
                "sample_id": "FmElisa",
                "well": None,
                "metric_name": "EC50",
                "xc50_nm": 1.2e-6,
                "xc50_ci95_nm": [1.0e-6, 1.5e-6],
                "xc50_identifiable": True,
                "hill_slope": 1.0,
                "statistics": {"q_value_bh": 1e-5, "fdr_pass": True, "lack_of_fit_p": None},
                "hook_effect": {"detected": False},
                "qc_status": "PASS",
                "qc_alarms": [],
            }
        ]
    }
    ov = build_figmol_wetlab_overlay(kinetics_fits=[rep1, rep2, cens_fm], dose_response_fit=elisa_fm)
    by_id = {c["construct_id"]: c for c in ov["constructs"]}
    assert by_id["FmBinder"]["kd_nm"] == pytest.approx(math.sqrt(4e-5 * 3e-5), rel=1e-4)
    assert by_id["FmBinder"]["kd_nm_replicates"] == [pytest.approx(4e-5), pytest.approx(3e-5)]
    assert by_id["FmBinder"]["kd_nm_range"] == [pytest.approx(3e-5), pytest.approx(4e-5)]
    assert by_id["FmCens"]["kd_nm_upper_bound"] == pytest.approx(2.5e-5, rel=1e-4)
    assert by_id["FmElisa"]["xc50_nm"] == pytest.approx(1.2e-6, rel=1e-4)


def test_review_4_compound_operator_keyword_censored_tokens() -> None:
    """Finding #4: Compound censored tokens like `< LLOQ (0.05)` and `> ULOQ (4.0)` must be recognized as censored."""
    from assaylink.science.parsers import _parse_cell_value

    k_lo, v_lo, c_lo, r_lo = _parse_cell_value("< LLOQ (0.05)", field_name="od450", row_index=1)
    assert k_lo == "censored" and v_lo is None and r_lo == "censored_left"
    assert c_lo is not None and c_lo["direction"] == "left" and c_lo["bound"] == pytest.approx(0.05)

    k_hi, v_hi, c_hi, r_hi = _parse_cell_value("> ULOQ (4.0)", field_name="od450", row_index=2)
    assert k_hi == "censored" and v_hi is None and r_hi == "censored_right"
    assert c_hi is not None and c_hi["direction"] == "right" and c_hi["bound"] == pytest.approx(4.0)

    k_nosp, _, c_nosp, _ = _parse_cell_value("<LLOQ(0.02)", field_name="od450", row_index=3)
    assert k_nosp == "censored" and c_nosp is not None and c_nosp["bound"] == pytest.approx(0.02)


def test_review_5_column_name_collision_and_isolated_m_unit() -> None:
    """Finding #5: `analyte_conc_mM`/`compound_conc_uM` must not collide with `sample_col`; `Compound_M_conc` is not Molar."""
    from assaylink.science.parsers import _infer_conc_unit

    # SPR without explicit sample_id column using `analyte_conc_mM`
    spr_rows = ["time_s,analyte_conc_mM,response_ru"]
    for c in (0.001, 0.005):
        for ti in range(0, 100, 10):
            spr_rows.append(f"{ti},{c},{ti * c * 100}")
    p_spr = parse_spr_dataset(text="\n".join(spr_rows) + "\n")
    assert len(p_spr["curves"]) == 2
    assert p_spr["curves"][0]["concentration_nm"] == pytest.approx(1_000.0)
    assert p_spr["curves"][1]["concentration_nm"] == pytest.approx(5_000.0)

    # ELISA without explicit sample_id column using `compound_conc_uM`
    elisa_rows = ["compound_conc_uM,od450"] + [f"{c},{0.1 + i * 0.2}" for i, c in enumerate((0.01, 0.03, 0.1, 0.3, 1.0, 3.0))]
    p_el = parse_dose_response_dataset(text="\n".join(elisa_rows) + "\n")
    assert len(p_el["samples"]) == 1
    assert p_el["samples"][0]["concentration_nm"][0] == pytest.approx(10.0)

    # Isolated `M` inside name (not unit position) must NOT infer Molar (1e9 nM)
    assert _infer_conc_unit("Compound_M_conc") == "nM"
    assert _infer_conc_unit("M_sample_conc") == "nM"
    assert _infer_conc_unit("conc_M") == "M"
    assert _infer_conc_unit("conc (M)") == "M"
    assert _infer_conc_unit("concentration_m") == "M"


def test_review_6_engine_multi_spr_replicates_and_unidentifiable_no_leak() -> None:
    """Finding #6: Repeated `eng.run_spr` on same sample_id retains replicates; unidentifiable fits never leak `kd_nm_replicates`."""
    eng = AssayLinkEngine()
    good_csv = eng.load_sample_text("sample_spr_binder_good.csv")
    r1 = eng.run_spr(text=good_csv, sample_id="SameLead")
    r2 = eng.run_spr(text=good_csv, sample_id="SameLead")
    assert r1["sample_id"] == r2["sample_id"] == "SameLead"

    ov = eng.build_overlay()
    sc = build_figmol_triage_sidecar(ov)
    rec = next(a for a in sc["assays"] if a["candidate_id"] == "SameLead")
    assert rec["replicate_n"] == 2
    assert rec["kd_nm_replicates"] is not None and len(rec["kd_nm_replicates"]) == 2
    assert rec["kd_nm_range"] is not None and len(rec["kd_nm_range"]) == 2

    # Refitting the latest run must NOT inflate replicate_n to 3
    eng.refit_spr(model_selection="1to1", sample_id="SameLead")
    ov_after_refit = eng.build_overlay()
    rec_after = next(c for c in ov_after_refit["constructs"] if c["construct_id"] == "SameLead")
    assert rec_after["replicate_n"] == 2

    # Pure unidentifiable fit must NEVER leak bogus point estimates into `kd_nm_replicates` or `kd_nm_range`
    ov_leak = build_figmol_wetlab_overlay(
        kinetics_fits=[
            {
                "sample_id": "PureCens",
                "selected_model": "langmuir_1to1",
                "qc_status": "FAIL",
                "qc_alarms": [{"code": "FLAT_DISSOCIATION_KOFF_UNIDENTIFIABLE", "severity": "FAIL"}],
                "parameters": {
                    "kd_nm": 0.1,
                    "kd_nm_replicates": [0.1, 0.2],
                    "kd_nm_upper_bound": 0.3,
                    "k_on_m_inv_s_inv": 1e5,
                    "k_off_s_inv": None,
                    "k_off_identifiable": False,
                },
            },
        ]
    )
    c_pure = ov_leak["constructs"][0]
    assert c_pure["kd_nm"] is None
    assert c_pure["kd_nm_replicates"] is None
    assert c_pure["kd_nm_range"] is None
    assert c_pure["replicate_n"] == 1
    assert c_pure["kd_nm_upper_bound"] == pytest.approx(0.3)


def test_review_7_header_and_cell_edge_cases() -> None:
    """Finding #7: Reject `,5 nM`, `1..5 nM`, `1.234.567`; allow legitimate prefixed headers `Rep 2 50 nM`, `Cycle 1 33.3 nM`."""
    from assaylink.science.parsers import _parse_cell_value

    with pytest.raises(ValueError, match="Malformed concentration header"):
        _parse_conc_from_header(",5 nM")
    with pytest.raises(ValueError, match="Malformed concentration header"):
        _parse_conc_from_header("1..5 nM")
    with pytest.raises(ValueError, match="Malformed locale/grouped"):
        _parse_cell_value("1.234.567", field_name="od450", row_index=1)

    assert _parse_conc_from_header("Rep 2 50 nM") == pytest.approx(50.0)
    assert _parse_conc_from_header("Cycle 1 33.3 nM") == pytest.approx(33.3)


def test_review_8_refit_methods_preserve_ingestion_summary() -> None:
    """Finding #8: `refit_thermal`, `refit_dose_response`, and `refit_sec` must all attach `ingestion` summary."""
    eng = AssayLinkEngine()
    eng.run_thermal(text=eng.load_sample_text("sample_nanodsf_variants.csv"))
    r_th = eng.refit_thermal(model_selection="single")
    assert "ingestion" in r_th and r_th["ingestion"]["n_rows_read"] > 0

    eng.run_dose_response(text=eng.load_sample_text("sample_elisa_4pl_plate.csv"))
    r_el = eng.refit_dose_response(mode="inhibition")
    assert "ingestion" in r_el and r_el["ingestion"]["n_rows_read"] > 0

    eng.run_sec(text=eng.load_sample_text("sample_sec_monomer_batch.csv"), void_volume_x=8.3)
    r_sec = eng.refit_sec(baseline_mode="linear")
    assert "ingestion" in r_sec and r_sec["ingestion"]["n_rows_read"] > 0


# ---------------------------------------------------------------------------
# Final Carbon Re-Audit Regression Tests (81ab02d closing items)
# ---------------------------------------------------------------------------


def test_reaudit_1_fdr_evaluable_false_exports_none_not_false_in_overlay() -> None:
    """When ELISA `fdr_evaluable=False` (all-sat or flat+OVER), handoff must export `fdr_pass=None` and `fdr_q_value=None`."""
    pm = parse_seqclone_plate_map(
        {
            "schema": "seqclone_plate_map_v1",
            "plate_format": 96,
            "wells": {
                "A1": {"construct_id": "FlatOver_A1"},
                "A2": {"construct_id": "AllSat_A2"},
            },
        }
    )
    eng = AssayLinkEngine()
    elisa_csv = "\n".join(
        [
            "sample_id,well,conc_nM,od450",
            "FlatOver_A1,A1,0.001,0.051",
            "FlatOver_A1,A1,0.003,0.049",
            "FlatOver_A1,A1,0.01,0.052",
            "FlatOver_A1,A1,0.03,0.048",
            "FlatOver_A1,A1,0.1,0.050",
            "FlatOver_A1,A1,0.3,0.053",
            "FlatOver_A1,A1,1.0,>4.000",
            "FlatOver_A1,A1,10.0,OVER",
            "AllSat_A2,A2,0.1,>4.000",
            "AllSat_A2,A2,1.0,OVER",
            "AllSat_A2,A2,10.0,SAT",
        ]
    )
    elisa_res = eng.run_dose_response(text=elisa_csv, mode="auto")
    spr_valid = {
        "sample_id": "AllSat_A2",
        "well": "A2",
        "selected_model": "langmuir_1to1",
        "qc_status": "PASS",
        "qc_alarms": [],
        "parameters": {"kd_nm": 2.5, "k_on_m_inv_s_inv": 4e5, "k_off_s_inv": 1e-3, "k_off_identifiable": True},
    }
    ov = build_figmol_wetlab_overlay(plate_map=pm, kinetics_fits=[spr_valid], dose_response_fit=elisa_res)
    FigMolWetlabOverlayModel.model_validate(ov)
    by_id = {c["construct_id"]: c for c in ov["constructs"]}

    for cid in ("FlatOver_A1", "AllSat_A2"):
        rec = by_id[cid]
        assert rec["fdr_pass"] is None, f"{cid} must export fdr_pass=None when fdr_evaluable=False"
        assert rec["fdr_q_value"] is None, f"{cid} must export fdr_q_value=None when fdr_evaluable=False"
        assert rec["xc50_nm"] is None
        assert rec["censor_reason"] is not None

    # Valid SPR kd_nm on the same construct must remain intact
    assert by_id["AllSat_A2"]["kd_nm"] == pytest.approx(2.5)


def test_reaudit_2_sub_femtomolar_4pl_censored_bound_not_truncated_to_zero() -> None:
    """Sub-femtomolar (`< 5e-7 nM`) 4PL censored bounds must use significant digits, never truncating to 0.0."""
    # Concentrations in pM: 1e-6 .. 3e-2 pM => 1e-9 .. 3e-5 nM; highest uncensored is 3e-7 nM (< 5e-7 nM!)
    concs_pm = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    lines = ["sample_id,conc_pM,od450"]
    for idx, cp in enumerate(concs_pm):
        if idx >= 6:
            lines.append(f"SubFm,{cp},>4.000")
        else:
            lines.append(f"SubFm,{cp},{0.05 + idx * 0.12:.4f}")
    res = AssayLinkEngine().run_dose_response(text="\n".join(lines) + "\n", mode="auto")
    s = res["samples"][0]
    assert s["xc50_identifiable"] is False
    assert s["xc50_nm"] is None
    assert s["xc50_nm_lower_bound"] is not None
    assert s["xc50_nm_lower_bound"] > 0.0
    assert s["xc50_nm_lower_bound"] == pytest.approx(3e-7, rel=0.05)


# ---------------------------------------------------------------------------
# Protein-Design Reviewer Blocking Regression Tests (746d0cc -> next)
# ---------------------------------------------------------------------------


def test_reviewer_1_4pl_censored_bound_direction_hook_and_unresolved_bottom() -> None:
    """Reviewer #1: Never emit inverted bounds when half-height is uncrossed, bottom is unresolved, or hook rebounds."""
    # 1a. Inhibition true IC50=250 nM, 0.1-1 nM right-censored, 3-100 nM never drops below half_min -> MUST NOT claim <= 100!
    concs_inh = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    true_inh = evaluate_4pl(np.log10(concs_inh), math.log10(250.0), 1.0, 0.05, 5.5, mode="inhibition")
    lines_inh = ["sample_id,conc_nM,od450"]
    for idx, (c, y) in enumerate(zip(concs_inh, true_inh, strict=True)):
        lines_inh.append(f"Inh250,{c},{'>4.000' if idx < 2 else f'{y:.4f}'}")
    r_inh = AssayLinkEngine().run_dose_response(text="\n".join(lines_inh) + "\n", mode="inhibition")["samples"][0]
    assert r_inh["xc50_identifiable"] is False
    assert r_inh["xc50_nm"] is None
    assert r_inh["xc50_nm_upper_bound"] is None  # MUST NOT report inverted <= 100 nM when true IC50=250 nM!

    # 1b. Activation true EC50=0.001 nM, tested 1-1000 nM: 1-30 nM already > half_min, 100-1000 nM >4.0 -> MUST NOT claim >= 1!
    concs_act = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
    lines_act = ["sample_id,conc_nM,od450"]
    for idx, c in enumerate(concs_act):
        if idx >= 5:
            lines_act.append(f"ActLow,{c},>4.000")
        else:
            lines_act.append(f"ActLow,{c},{3.5 + 0.08 * idx:.4f}")
    r_act = AssayLinkEngine().run_dose_response(text="\n".join(lines_act) + "\n", mode="activation")["samples"][0]
    assert r_act["xc50_identifiable"] is False
    assert r_act["xc50_nm"] is None
    assert r_act["xc50_nm_lower_bound"] is None  # MUST NOT report inverted >= 1 nM when true EC50=0.001 nM!

    # 1c. Activation with resolved bottom + high-dose Hook rebound + right-censoring at peak:
    # must grab FIRST ascending crossing (~2 nM), NEVER post-hook rebound (~300 nM)!
    hook_cens_csv = "\n".join(
        [
            "sample_id,conc_nM,od450",
            "HookSat,0.01,0.05",
            "HookSat,0.03,0.06",
            "HookSat,0.1,0.12",
            "HookSat,0.3,0.40",
            "HookSat,1.0,1.20",
            "HookSat,3.0,2.80",
            "HookSat,10.0,>4.000",
            "HookSat,30.0,>4.000",
            "HookSat,100.0,2.50",
            "HookSat,300.0,1.10",
        ]
    )
    r_hk = AssayLinkEngine().run_dose_response(text=hook_cens_csv, mode="activation")["samples"][0]
    assert r_hk["xc50_identifiable"] is False
    assert r_hk["xc50_nm"] is None
    assert r_hk["xc50_nm_lower_bound"] is not None
    assert 1.0 <= r_hk["xc50_nm_lower_bound"] <= 3.0


def test_reviewer_2_interior_upper_plateau_right_censoring_suppresses_point_estimate() -> None:
    """Reviewer #2: Sub-maximal right-censoring (e.g. peak saturated while top dose hook-drops) must set xc50_identifiable=False."""
    csv_txt = "\n".join(
        [
            "sample_id,conc_nM,od450",
            "PeakSat,0.01,0.05",
            "PeakSat,0.03,0.06",
            "PeakSat,0.1,0.14",
            "PeakSat,0.3,0.55",
            "PeakSat,1.0,1.60",
            "PeakSat,3.0,3.10",
            "PeakSat,10.0,>4.000",
            "PeakSat,30.0,OVER",
            "PeakSat,100.0,3.40",
        ]
    )
    r = AssayLinkEngine().run_dose_response(text=csv_txt, mode="auto")["samples"][0]
    assert r["mode"] == "activation"
    assert r["xc50_identifiable"] is False
    assert r["xc50_nm"] is None
    assert r["xc50_ci95_nm"] == [None, None]
    assert r["qc_status"] == "FAIL"
    assert any(a["code"] == "CENSORED_ASYMPTOTE_UNIDENTIFIABLE" for a in r["qc_alarms"])


def test_reviewer_3_n_ge_5_right_censored_excluded_from_bh_fdr_denominator() -> None:
    """Reviewer #3: Right-censored curve with >=5 numeric points must set fdr_evaluable=False BEFORE BH-FDR."""
    # Construct a 2-sample plate: CleanMod has borderline p (~0.02-0.04) and CensCurve has 8 numeric + 4 >4.000 wells.
    # If CensCurve enters BH-FDR denominator (m=2), CleanMod's q_value_bh would double vs single-curve p_value!
    concs = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    y_sat = evaluate_4pl(np.log10(concs), math.log10(30.0), 1.0, 0.05, 100.0, mode="activation")
    y_det = 4.0 * y_sat / (4.0 + y_sat)
    cens_sample = {
        "sample_id": "Cens8Num",
        "concentration_nm": concs[:8],
        "response": [float(v) for v in y_det[:8]],
        "censored_observations": [
            {"row_index": i + 1, "sample_id": "Cens8Num", "well": None, "column": "od450", "x": concs[i], "raw": ">4.000", "direction": "right", "operator": ">", "bound": 4.0}
            for i in range(8, 12)
        ],
    }
    clean_concs = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    clean_resp = [0.10, 0.15, 0.30, 0.60, 0.90, 1.05, 1.10]
    clean_sample = {"sample_id": "CleanSolo", "concentration_nm": clean_concs, "response": clean_resp}

    solo = fit_elisa_4pl_batch([clean_sample], mode="activation")["samples"][0]
    joint = fit_elisa_4pl_batch([clean_sample, cens_sample], mode="activation")
    by_id = {s["sample_id"]: s for s in joint["samples"]}

    assert by_id["Cens8Num"]["statistics"]["fdr_evaluable"] is False
    assert by_id["Cens8Num"]["statistics"]["fdr_pass"] is False
    # CleanSolo's BH q-value MUST equal its solo p-value (m=1, unpolluted by Cens8Num!)
    assert by_id["CleanSolo"]["statistics"]["q_value_bh"] == pytest.approx(solo["statistics"]["p_value"], rel=1e-9)

    ov = build_figmol_wetlab_overlay(dose_response_fit=joint)
    ov_by_id = {c["construct_id"]: c for c in ov["constructs"]}
    assert ov_by_id["Cens8Num"]["fdr_pass"] is None
    assert ov_by_id["Cens8Num"]["fdr_q_value"] is None


def test_reviewer_4_drift_noconv_no_upper_bound_and_steady_state_immune_to_koff() -> None:
    """Reviewer #4: `drift`/`no_convergence` must NOT emit `kd_nm_upper_bound`; `steady_state`/`equilibrium` keep `kd_nm`."""
    # 4a. Upward dissociation drift sensorgram -> k_off_status="drift", kd_nm_upper_bound=None!
    t = np.arange(-10.0, 260.0, 2.0)
    drift_curves = []
    for c_nm in (5.0, 15.0, 45.0, 135.0):
        y = simulate_langmuir_1to1(t, c_nm * 1e-9, 3.0e5, 3.0e-3, 80.0, 0.0, 100.0)
        y = np.where(t > 100.0, y + 0.35 * (t - 100.0), y)
        drift_curves.append({"concentration_nm": c_nm, "time_s": t.tolist(), "response": y.tolist()})
    drift_fit = fit_spr_kinetics(drift_curves, association_start_s=0.0, dissociation_start_s=100.0, sample_id="DriftNoUB")
    assert drift_fit["parameters"]["k_off_status"] == "drift"
    assert drift_fit["parameters"]["kd_nm_upper_bound"] is None
    assert drift_fit["parameters"]["k_off_upper_bound_s_inv"] is None

    # 4b. Unconverged fit with bogus upper bound -> handoff suppresses kd_nm_upper_bound to None
    noconv_fit = {
        "sample_id": "NoConvNoUB",
        "selected_model": "langmuir_1to1",
        "qc_status": "FAIL",
        "qc_alarms": [{"code": "FIT_QUALITY", "severity": "FAIL"}],
        "parameters": {
            "converged": False,
            "k_off_identifiable": False,
            "kd_nm": None,
            "kd_nm_upper_bound": 0.5,
            "k_on_m_inv_s_inv": 1e5,
            "k_off_s_inv": None,
        },
    }

    # 4c. steady_state & equilibrium fits with k_off_identifiable=False MUST preserve valid kd_nm!
    ss_fit = {
        "sample_id": "SteadyValid",
        "selected_model": "steady_state_affinity",
        "kd_method": "steady_state",
        "qc_status": "PASS",
        "qc_alarms": [],
        "parameters": {
            "kd_nm": 18.5,
            "k_off_identifiable": False,
            "k_off_status": "unreported",
        },
    }
    eq_fit = {
        "sample_id": "EquilValid",
        "kd_method": "equilibrium",
        "qc_status": "PASS",
        "qc_alarms": [],
        "parameters": {
            "kd_nm": 42.0,
            "k_off_identifiable": False,
            "k_off_status": "below_limit",
        },
    }
    ov = build_figmol_wetlab_overlay(kinetics_fits=[drift_fit, noconv_fit, ss_fit, eq_fit])
    by_id = {c["construct_id"]: c for c in ov["constructs"]}

    assert by_id["DriftNoUB"]["k_off_status"] == "drift"
    assert by_id["DriftNoUB"]["kd_nm"] is None
    assert by_id["DriftNoUB"]["kd_nm_upper_bound"] is None

    assert by_id["NoConvNoUB"]["k_off_status"] == "no_convergence"
    assert by_id["NoConvNoUB"]["kd_nm"] is None
    assert by_id["NoConvNoUB"]["kd_nm_upper_bound"] is None

    assert by_id["SteadyValid"]["kd_method"] == "steady_state"
    assert by_id["SteadyValid"]["kd_nm"] == pytest.approx(18.5)
    assert by_id["SteadyValid"]["kd_nm_replicates"] == [pytest.approx(18.5)]

    assert by_id["EquilValid"]["kd_method"] == "equilibrium"
    assert by_id["EquilValid"]["kd_nm"] == pytest.approx(42.0)


def test_reviewer_5_drift_warn_semantics_mixed_replicates_and_heterogeneous_methods() -> None:
    """Reviewer #5: Mild drift WARN stays resolved; mixed valid+censored preserves valid obs without anti-conservative bound; cross-method never pools."""
    # 5a. Mild pre-association baseline drift WARN with >=5% resolved dissociation -> k_off_status == "resolved", BASELINE_DRIFT stays in alarms!
    t = np.arange(-20.0, 260.0, 2.0)
    mild_drift_curves = []
    for c_nm in (2.0, 6.0, 18.0, 54.0):
        y = simulate_langmuir_1to1(t, c_nm * 1e-9, 4.0e5, 3.0e-3, 80.0, 0.0, 100.0)
        # Add >5% Rmax linear drift strictly in pre-association window (t < 0), clean association & dissociation!
        y = np.where(t < 0.0, y + 0.4 * (t + 20.0), y)
        mild_drift_curves.append({"concentration_nm": c_nm, "time_s": t.tolist(), "response": y.tolist()})
    r_mild = fit_spr_kinetics(mild_drift_curves, association_start_s=0.0, dissociation_start_s=100.0, sample_id="MildDrift")
    assert any(a["code"] == "BASELINE_DRIFT" and a["severity"] == "WARN" for a in r_mild["qc_alarms"])
    assert r_mild["parameters"]["k_off_identifiable"] is True
    assert r_mild["parameters"]["k_off_status"] == "resolved"

    # 5b. Mixed 15 nM valid + <= 5 nM below_limit -> MUST preserve 15 nM in kd_nm_replicates and NOT emit anti-conservative <= 5 nM!
    mix_valid = {
        "sample_id": "MixBound",
        "selected_model": "langmuir_1to1",
        "qc_status": "PASS",
        "qc_alarms": [],
        "parameters": {"kd_nm": 15.0, "k_on_m_inv_s_inv": 2e5, "k_off_s_inv": 3e-3, "k_off_identifiable": True, "k_off_status": "resolved", "kd_method": "kinetic"},
    }
    mix_cens = {
        "sample_id": "MixBound",
        "selected_model": "langmuir_1to1",
        "qc_status": "FAIL",
        "qc_alarms": [{"code": "FLAT_DISSOCIATION_KOFF_UNIDENTIFIABLE", "severity": "FAIL"}],
        "parameters": {"kd_nm": None, "kd_nm_upper_bound": 5.0, "k_on_m_inv_s_inv": 2e5, "k_off_s_inv": None, "k_off_identifiable": False, "k_off_status": "below_limit", "kd_method": "kinetic"},
    }

    # 5c. Mixed 15 nM valid + 1 no_convergence -> converged 15 nM NOT wiped out!
    mix_nc_ok = {
        "sample_id": "MixNoConv",
        "selected_model": "langmuir_1to1",
        "qc_status": "PASS",
        "qc_alarms": [],
        "parameters": {"kd_nm": 15.0, "k_on_m_inv_s_inv": 2e5, "k_off_s_inv": 3e-3, "k_off_identifiable": True, "k_off_status": "resolved", "kd_method": "kinetic"},
    }
    mix_nc_fail = {
        "sample_id": "MixNoConv",
        "selected_model": "langmuir_1to1",
        "qc_status": "FAIL",
        "qc_alarms": [{"code": "FIT_QUALITY", "severity": "FAIL"}],
        "parameters": {"converged": False, "kd_nm": None, "k_off_identifiable": False, "k_off_status": "no_convergence", "kd_method": "kinetic"},
    }

    # 5d. Heterogeneous methods (`kinetic` 5 nM + `steady_state` 20 nM) -> MUST NOT silently pool & label as `kinetic`!
    het_kin = {
        "sample_id": "HetMethod",
        "selected_model": "langmuir_1to1",
        "kd_method": "kinetic",
        "qc_status": "PASS",
        "qc_alarms": [],
        "parameters": {"kd_nm": 5.0, "k_on_m_inv_s_inv": 4e5, "k_off_s_inv": 2e-3, "k_off_identifiable": True, "k_off_status": "resolved"},
    }
    het_ss = {
        "sample_id": "HetMethod",
        "selected_model": "steady_state_affinity",
        "kd_method": "steady_state",
        "qc_status": "PASS",
        "qc_alarms": [],
        "parameters": {"kd_nm": 20.0, "k_off_identifiable": False, "k_off_status": "unreported"},
    }

    ov = build_figmol_wetlab_overlay(kinetics_fits=[mix_valid, mix_cens, mix_nc_ok, mix_nc_fail, het_kin, het_ss])
    FigMolWetlabOverlayModel.model_validate(ov)
    by_id = {c["construct_id"]: c for c in ov["constructs"]}

    # Check 5b
    c_mb = by_id["MixBound"]
    assert c_mb["kd_nm_replicates"] == [pytest.approx(15.0)]
    assert c_mb["kd_nm_upper_bound"] is None  # NEVER report anti-conservative <= 5.0 nM!
    assert c_mb["replicate_n"] == 2
    assert c_mb["censor_reason"] is not None

    # Check 5c
    c_nc = by_id["MixNoConv"]
    assert c_nc["kd_nm"] == pytest.approx(15.0)
    assert c_nc["kd_nm_replicates"] == [pytest.approx(15.0)]
    assert c_nc["replicate_n"] == 2
    assert c_nc["kd_nm_upper_bound"] is None
    assert c_nc["spr_qc"] == "FAIL"

    # Check 5d
    c_het = by_id["HetMethod"]
    assert c_het["kd_nm"] is None  # MUST NOT silently average kinetic 5 nM + steady_state 20 nM!
    assert c_het["kd_method"] == "unreported"
    assert "SPR:HETEROGENEOUS_KD_METHODS" in c_het["qc_alarms"]
    assert c_het["kd_by_method"] is not None
    assert c_het["kd_by_method"]["kinetic"]["kd_nm"] == pytest.approx(5.0)
    assert c_het["kd_by_method"]["steady_state"]["kd_nm"] == pytest.approx(20.0)


def test_reviewer_precision_sub_femtomolar_spr_long_parser_not_zeroed() -> None:
    """Minor precision check: long-format SPR conc < 5e-10 nM must not be rounded to 0.0 nM blank."""
    rows = ["time_s,conc_pM,response_ru"]
    for t in range(0, 100, 10):
        rows.append(f"{t},1e-7,{t * 0.5}")  # 1e-7 pM = 1e-10 nM (< 5e-10 nM -> old round(..., 9) turned it to 0.0!)
    parsed = parse_spr_dataset(text="\n".join(rows) + "\n")
    assert parsed["curves"][0]["concentration_nm"] == pytest.approx(1e-10, rel=1e-9)


# ---------------------------------------------------------------------------
# Re-audit #2 (94d7c26): 3 downstream contract & edge-case fixes
# ---------------------------------------------------------------------------


def _make_upward_drift_spr_curves() -> list[dict[str, object]]:
    t_arr = np.linspace(0.0, 300.0, 61)
    curves: list[dict[str, object]] = []
    for c_nm in [5.0, 20.0, 80.0]:
        y = simulate_langmuir_1to1(t_arr, c_nm * 1e-9, 2e5, 1e-5, 80.0, 0.0, 100.0)
        y_drift = np.where(t_arr > 100.0, y + 0.08 * (t_arr - 100.0), y)
        curves.append({"concentration_nm": c_nm, "time_s": t_arr.tolist(), "response": y_drift.tolist()})
    return curves


def test_reaudit2_1_cli_fit_spr_drift_no_typeerror(tmp_path) -> None:
    """1. `assaylink fit-spr` on drift/no_convergence (`kd_nm_upper_bound=None`) must NOT crash with TypeError."""
    from typer.testing import CliRunner

    from assaylink.cli import app as cli_app

    curves = _make_upward_drift_spr_curves()
    t_vals = curves[0]["time_s"]
    assert isinstance(t_vals, list)
    header = "time_s," + ",".join(f"{c['concentration_nm']} nM" for c in curves)
    lines = [header]
    for idx, t in enumerate(t_vals):
        vals = [f"{curves[j]['response'][idx]:.4f}" for j in range(len(curves))]  # type: ignore[index]
        lines.append(f"{t:.2f}," + ",".join(vals))
    csv_path = tmp_path / "drift_spr.csv"
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(cli_app, ["fit-spr", str(csv_path), "--assoc-start", "0", "--diss-start", "100"])
    assert res.exit_code == 0, f"CLI crashed: {res.exception!r}\n{res.output}"
    assert res.exception is None
    assert "unidentifiable" in res.output.lower()
    assert "<= none" not in res.output.lower()


def test_reaudit2_2_drift_no_fake_upper_bound_in_alarm_svg_dossier() -> None:
    """2. Under drift/no_convergence, alarm text/SVG/dossier must NOT fabricate `K_D <=` or render `<= N/A` / `≤ —`."""
    import xml.etree.ElementTree as ET

    from assaylink.compiler.dossier import build_biophysical_dossier
    from assaylink.compiler.svg_plots import render_kinetics_svg

    drift_fit = fit_spr_kinetics(
        _make_upward_drift_spr_curves(),  # type: ignore[arg-type]
        association_start_s=0.0,
        dissociation_start_s=100.0,
        sample_id="DriftProbe",
        model_selection="1to1",
    )
    assert drift_fit["parameters"]["k_off_status"] == "drift"
    assert drift_fit["parameters"]["kd_nm_upper_bound"] is None
    assert drift_fit["parameters"]["k_off_upper_bound_s_inv"] is None

    # 2a. Alarm messages MUST NOT contain a fabricated `K_D <=` or `k_off <=` upper bound!
    for al in drift_fit["qc_alarms"]:
        msg = str(al.get("message") or "")
        assert "K_D <=" not in msg, f"Fabricated K_D upper bound in drift alarm: {msg}"
        assert "k_off <=" not in msg, f"Fabricated k_off upper bound in drift alarm: {msg}"
        assert "k_off_eff <=" not in msg, f"Fabricated k_off_eff upper bound in drift alarm: {msg}"

    # 2b. SVG must parse as valid XML and show Unidentifiable without `<= N/A`
    svg = render_kinetics_svg(drift_fit)
    ET.fromstring(svg)
    assert "&lt;= N/A" not in svg
    assert "<= N/A" not in svg
    assert "Unidentifiable" in svg

    # 2c. Dossier HTML & audit JSON must show Unidentifiable without `≤ —`
    dossier = build_biophysical_dossier(kinetics_fits={"DriftProbe": drift_fit}, sample_id="DriftProbe")
    assert "≤ —" not in dossier["html"]
    assert "Unidentifiable" in dossier["html"]
    assert dossier["audit_json"]["modalities"]["spr_bli"]["k_off_status"] == "drift"

    # 2d. no_convergence state with None upper bounds also renders cleanly in SVG & dossier
    nc_fit = dict(drift_fit)
    nc_fit["parameters"] = {
        **drift_fit["parameters"],
        "converged": False,
        "k_off_identifiable": False,
        "k_off_status": "no_convergence",
        "kd_nm_upper_bound": None,
        "k_off_upper_bound_s_inv": None,
    }
    svg_nc = render_kinetics_svg(nc_fit)
    ET.fromstring(svg_nc)
    assert "&lt;= N/A" not in svg_nc
    assert "Unidentifiable (no_convergence)" in svg_nc
    dossier_nc = build_biophysical_dossier(kinetics_fits={"DriftProbe": nc_fit}, sample_id="DriftProbe")
    assert "≤ —" not in dossier_nc["html"]
    assert "Unidentifiable (no_convergence)" in dossier_nc["html"]


def test_reaudit2_3_steady_state_plus_unreported_never_pooled() -> None:
    """3. `steady_state`/`equilibrium` + `unreported` MUST NOT be pooled or relabeled as `steady_state`."""
    ss_fit = {
        "sample_id": "SSPlusUnrep",
        "selected_model": "steady_state_affinity",
        "kd_method": "steady_state",
        "qc_status": "PASS",
        "qc_alarms": [],
        "parameters": {"kd_nm": 20.0, "k_off_identifiable": False, "k_off_status": "unreported"},
    }
    unrep_cens_fit = {
        "sample_id": "SSPlusUnrep",
        "kd_method": "unreported",
        "qc_status": "FAIL",
        "qc_alarms": [{"code": "FLAT_DISSOCIATION_KOFF_UNIDENTIFIABLE", "severity": "FAIL"}],
        "parameters": {
            "kd_nm": 5.0,
            "kd_nm_upper_bound": 8.0,
            "k_off_identifiable": False,
            "k_off_status": "below_limit",
            "kd_method": "unreported",
        },
    }

    eq_fit = {
        "sample_id": "EqPlusUnrep",
        "selected_model": "equilibrium_binding",
        "kd_method": "equilibrium",
        "qc_status": "PASS",
        "qc_alarms": [],
        "parameters": {"kd_nm": 15.0, "k_off_identifiable": False, "k_off_status": "unreported"},
    }
    unrep_ok_fit = {
        "sample_id": "EqPlusUnrep",
        "kd_method": "unreported",
        "qc_status": "PASS",
        "qc_alarms": [],
        "parameters": {"kd_nm": 12.0, "k_off_identifiable": True, "k_off_status": "resolved", "kd_method": "unreported"},
    }

    ov = build_figmol_wetlab_overlay(kinetics_fits=[ss_fit, unrep_cens_fit, eq_fit, unrep_ok_fit])
    FigMolWetlabOverlayModel.model_validate(ov)
    by_id = {c["construct_id"]: c for c in ov["constructs"]}

    c_ss = by_id["SSPlusUnrep"]
    assert c_ss["kd_nm"] is None
    assert c_ss["kd_method"] == "unreported"
    assert "SPR:HETEROGENEOUS_KD_METHODS" in c_ss["qc_alarms"]
    assert c_ss["kd_by_method"] is not None
    assert c_ss["kd_by_method"]["steady_state"]["kd_nm"] == pytest.approx(20.0)
    # `unreported` fit with k_off_identifiable=False MUST stay k_off-gated!
    assert c_ss["kd_by_method"]["unreported"]["kd_nm"] is None
    assert c_ss["kd_by_method"]["unreported"]["kd_nm_upper_bound"] == pytest.approx(8.0)

    c_eq = by_id["EqPlusUnrep"]
    assert c_eq["kd_nm"] is None
    assert c_eq["kd_method"] == "unreported"
    assert "SPR:HETEROGENEOUS_KD_METHODS" in c_eq["qc_alarms"]
    assert c_eq["kd_by_method"] is not None
    assert c_eq["kd_by_method"]["equilibrium"]["kd_nm"] == pytest.approx(15.0)
    assert c_eq["kd_by_method"]["unreported"]["kd_nm"] == pytest.approx(12.0)
