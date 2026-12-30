"""Release v0.2.0 scientific robustness regression tests.

Covers:
  1. Dossier missing/empty `qc_status` -> `"UNMEASURED"` (never `"PASS"`) & `_severity_merge`.
  2. Strict Kabat/IMGT compound mutation parser in `handoff.py` (`T30S/T31A`, `D100aY`, malformed skips + warnings).
  3. Singular/indefinite `lmfit` covariance rejection (zero `RuntimeWarning`, zero NaN/fabricated `top_ci`).
  4. Extrapolated 4PL `xc50_identifiable=False` and scan-boundary-pinned thermal `tm_identifiable=False`.
"""

from __future__ import annotations

import logging
import math
import warnings

import numpy as np
import pytest

from assaylink.bridge.handoff import FigMolWetlabOverlayModel, build_figmol_wetlab_overlay, parse_seqclone_plate_map
from assaylink.compiler.dossier import build_biophysical_dossier
from assaylink.engine import AssayLinkEngine
from assaylink.science.dose_response import evaluate_4pl, fit_elisa_4pl_batch, fit_single_4pl
from assaylink.science.thermal import evaluate_boltzmann_two_state, fit_single_thermal_curve


def test_dossier_missing_or_empty_qc_status_never_defaults_to_pass() -> None:
    """Missing, None, empty, or unknown `qc_status` must yield `UNMEASURED`, never `PASS`."""
    eng = AssayLinkEngine()
    spr = eng.run_spr(text=eng.load_sample_text("sample_spr_binder_good.csv"))
    dsf = eng.run_thermal(text=eng.load_sample_text("sample_nanodsf_variants.csv"))
    elisa = eng.run_dose_response(text=eng.load_sample_text("sample_elisa_4pl_plate.csv"))
    sec = eng.run_sec(text=eng.load_sample_text("sample_sec_monomer_batch.csv"), void_volume_x=8.3)

    target_id = spr["sample_id"]
    spr_missing = {k: v for k, v in spr.items() if k != "qc_status"}
    d1 = build_biophysical_dossier(kinetics_fits={target_id: spr_missing}, sample_id=target_id)
    assert d1["overall_qc"] == "UNMEASURED"
    assert d1["audit_json"]["overall_qc"] == "UNMEASURED"
    assert d1["audit_json"]["modalities"]["spr_bli"]["qc_status"] == "UNMEASURED"

    # Empty strings / None across all 4 modalities must stay UNMEASURED
    spr_empty = {**spr, "qc_status": ""}
    dsf_empty = {
        **dsf,
        "samples": [
            ({**s, "qc_status": None} if s["sample_id"] == target_id else s) for s in dsf["samples"]
        ],
    }
    elisa_empty = {
        **elisa,
        "samples": [
            ({**s, "qc_status": "   "} if s["sample_id"] == target_id else s) for s in elisa["samples"]
        ],
    }
    sec_empty = {
        **sec,
        "samples": [
            ({k: v for k, v in s.items() if k != "qc_status"} if s["sample_id"] == target_id else s)
            for s in sec["samples"]
        ],
    }
    d_all_empty = build_biophysical_dossier(
        kinetics_fits={target_id: spr_empty},
        thermal_fit=dsf_empty,
        dose_response_fit=elisa_empty,
        sec_fit=sec_empty,
        sample_id=target_id,
    )
    assert d_all_empty["overall_qc"] == "UNMEASURED"
    for mod in ("spr_bli", "nanodsf_thermal", "elisa_4pl", "sec_hplc"):
        assert d_all_empty["audit_json"]["modalities"][mod]["qc_status"] == "UNMEASURED"

    # Merging with a real WARN/FAIL escalates cleanly via _severity_merge
    dsf_warn = {
        **dsf,
        "samples": [({**s, "qc_status": "WARN"} if s["sample_id"] == target_id else s) for s in dsf["samples"]],
    }
    d_warn = build_biophysical_dossier(
        kinetics_fits={target_id: spr_missing},
        thermal_fit=dsf_warn,
        sample_id=target_id,
    )
    assert d_warn["overall_qc"] == "WARN"


def test_residue_mutation_parser_compound_kabat_insertion_and_malformed_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Compound mutations split cleanly, Kabat insertion codes preserved, malformed tokens skipped with structured warnings."""
    pm = parse_seqclone_plate_map(
        {
            "schema": "seqclone_plate_map_v1",
            "plate_format": 96,
            "plate_name": "MutParse_Plate",
            "wells": {
                "A1": {
                    "construct_id": "Var_Compound_Kabat",
                    "chain_id": "H",
                    "mutations": [
                        "T30S/T31A",
                        "H:D100aY+S100b*",
                        "L:Y32F,L:G91A",
                    ],
                },
                "A2": {
                    "construct_id": "Var_Malformed",
                    "chain_id": "B",
                    "mutations": [
                        "B:A33V",
                        "invalid_123_garbage",
                        "del100",
                        ":S54W",
                        "T30S/",
                    ],
                },
            },
        }
    )

    with caplog.at_level(logging.WARNING, logger="assaylink.bridge.handoff"):
        overlay = build_figmol_wetlab_overlay(plate_map=pm)

    FigMolWetlabOverlayModel.model_validate(overlay)

    # 1. Compound & Kabat/IMGT insertion parsing (zero bogus 3031 residue numbers!)
    c1_ov = [r for r in overlay["residue_overlays"] if r["construct_id"] == "Var_Compound_Kabat"]
    parsed_tuples = [
        (r["chain"], r["residue_seq"], r["insertion_code"], r["wt_aa"], r["mut_aa"], r["mutation"])
        for r in c1_ov
    ]
    assert parsed_tuples == [
        ("H", 30, None, "T", "S", "T30S"),
        ("H", 31, None, "T", "A", "T31A"),
        ("H", 100, "a", "D", "Y", "D100aY"),
        ("H", 100, "b", "S", "*", "S100b*"),
        ("L", 32, None, "Y", "F", "Y32F"),
        ("L", 91, None, "G", "A", "G91A"),
    ]
    assert all(r["residue_seq"] != 3031 for r in overlay["residue_overlays"])

    # 2. Malformed tokens skipped cleanly; valid tokens on the same construct retained; structured warnings recorded
    c2_ov = [r for r in overlay["residue_overlays"] if r["construct_id"] == "Var_Malformed"]
    assert len(c2_ov) == 2
    assert [(r["chain"], r["residue_seq"], r["mutation"]) for r in c2_ov] == [
        ("B", 33, "A33V"),
        ("B", 30, "T30S"),
    ]
    mal_warns = overlay["mutation_warnings"]
    assert len(mal_warns) == 4
    assert {w["token"] for w in mal_warns} == {"invalid_123_garbage", "del100", ":S54W", ""}
    by_id = {c["construct_id"]: c for c in overlay["constructs"]}
    assert "BRIDGE:MALFORMED_MUTATION" in by_id["Var_Malformed"]["qc_alarms"]
    assert "BRIDGE:MALFORMED_MUTATION" not in by_id["Var_Compound_Kabat"]["qc_alarms"]
    assert any("Skipping malformed mutation token" in rec.message for rec in caplog.records)


def test_lmfit_singular_covariance_zero_warnings_and_no_fabricated_ci() -> None:
    """Singular/indefinite lmfit covariance must emit zero RuntimeWarnings and suppress all CIs cleanly."""
    concs = np.geomspace(0.01, 1000.0, 9)
    y_noise = 0.5 + np.random.default_rng(1002).normal(0.0, 0.05, len(concs))
    eng = AssayLinkEngine()
    hook_txt = eng.load_sample_text("sample_elisa_hook_effect.csv")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        r_noise = fit_single_4pl(concs, y_noise, sample_id="N1_2", mode="auto")
        r_wrong_pol = eng.run_dose_response(text=hook_txt, mode="inhibition")

    sqrt_warns = [w for w in caught if "invalid value encountered in sqrt" in str(w.message)]
    assert sqrt_warns == [], f"Unexpected lmfit sqrt warnings: {[str(w.message) for w in sqrt_warns]}"

    # White noise has zero NaN/Inf in exported CIs
    for ci_key in ("xc50_ci95_nm", "hill_ci95", "bottom_ci95", "top_ci95"):
        for v in r_noise[ci_key]:
            assert v is None or math.isfinite(float(v))

    # Wrong-polarity Var_Hook_Prozone had negative diagonal covar (~ -4e13); top_ci95 MUST be suppressed to [None, None]!
    hook_inh = next(s for s in r_wrong_pol["samples"] if s["sample_id"] == "Var_Hook_Prozone")
    assert hook_inh["qc_status"] == "FAIL"
    assert hook_inh["xc50_ci95_nm"] == [None, None]
    assert hook_inh["hill_ci95"] == [None, None]
    assert hook_inh["bottom_ci95"] == [None, None]
    assert hook_inh["top_ci95"] == [None, None]


def test_extrapolated_4pl_xc50_and_boundary_pinned_thermal_tm_marked_unidentifiable() -> None:
    """Uncensored extrapolated EC50 outside tested range & scan-pinned T_m must set identifiable=False and suppress downstream."""
    # 1. Partial activation curve with true EC50 = 2000 nM tested only up to 100 nM
    concs = np.array([0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
    y_partial = evaluate_4pl(np.log10(concs), math.log10(2000.0), 1.0, 0.05, 2.5, mode="activation")
    c_rep = np.repeat(concs, 2)
    rng = np.random.default_rng(77)
    y_rep = np.repeat(y_partial, 2) + rng.normal(0.0, 0.002, len(c_rep))

    batch_4pl = fit_elisa_4pl_batch(
        [{"sample_id": "WeakExtrap", "concentration_nm": c_rep.tolist(), "response": y_rep.tolist()}],
        mode="activation",
    )
    s_ext = batch_4pl["samples"][0]
    assert s_ext["xc50_identifiable"] is False
    assert s_ext["xc50_extrapolated"] is True
    assert s_ext["xc50_nm"] is None
    assert s_ext["xc50_ci95_nm"] == [None, None]
    assert s_ext["xc50_nm_lower_bound"] == pytest.approx(100.0, rel=1e-4)
    assert s_ext["qc_status"] == "FAIL"
    assert any(a["code"] == "XC50_EXTRAPOLATED_UNIDENTIFIABLE" for a in s_ext["qc_alarms"])

    # 2. Thermal curve with true T_m = 82 C scanned only over [25, 65] C -> pinned at upper scan bound (~64 C)
    temps = np.arange(25.0, 65.5, 0.5)
    y_hyper = evaluate_boltzmann_two_state(temps, 82.0, 2.0, 0.65, 0.0, 1.05, 0.0)
    r_th = fit_single_thermal_curve(temps, y_hyper, sample_id="HyperStable", model_selection="single")
    assert r_th["tm_identifiable"] is False
    assert r_th["tm_ci95_c"] == [None, None]
    assert r_th["t_onset_ci95_c"] == [None, None]
    assert r_th["qc_status"] == "FAIL"
    assert any(a["code"] == "TM_EXTRAPOLATED_UNIDENTIFIABLE" for a in r_th["qc_alarms"])

    # 3. Handoff overlay & dossier suppress extrapolated point estimates downstream
    ov = build_figmol_wetlab_overlay(
        dose_response_fit=batch_4pl,
        thermal_fit={"samples": [{**r_th, "delta_tm_c": 0.0}]},
    )
    by_id = {c["construct_id"]: c for c in ov["constructs"]}
    assert by_id["WeakExtrap"]["xc50_nm"] is None
    assert by_id["HyperStable"]["tm_c"] is None

    dos = build_biophysical_dossier(
        thermal_fit={"samples": [{**r_th, "delta_tm_c": 0.0}]},
        sample_id="HyperStable",
    )
    assert dos["audit_json"]["modalities"]["nanodsf_thermal"]["tm_identifiable"] is False
    assert dos["audit_json"]["modalities"]["nanodsf_thermal"]["tm_c"] is None
    assert "Unidentifiable" in dos["html"]
