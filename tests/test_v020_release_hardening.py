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
import xml.etree.ElementTree as ET

import lmfit
import numpy as np
import pytest

from assaylink.bridge.handoff import FigMolWetlabOverlayModel, build_figmol_wetlab_overlay, parse_seqclone_plate_map
from assaylink.compiler.dossier import build_biophysical_dossier
from assaylink.compiler.svg_plots import render_thermal_svg
from assaylink.engine import AssayLinkEngine
from assaylink.science.dose_response import (
    _sanitize_lmfit_covariance,
    evaluate_4pl,
    fit_elisa_4pl_batch,
    fit_single_4pl,
)
from assaylink.science.thermal import (
    evaluate_boltzmann_dual_domain,
    evaluate_boltzmann_two_state,
    fit_nanodsf_batch,
    fit_single_thermal_curve,
)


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

    assert caught == [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in caught]}"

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


def test_dual_domain_tm2_bound_pinned_fails_and_suppresses_downstream() -> None:
    """Blocker 1: Dual-domain curve with interior Tm1=52 C and boundary-pinned Tm2 (~92 C in [25, 85] C) fails & suppresses tm2_c."""
    temps = np.arange(25.0, 85.5, 0.5)
    y_dual_pin = evaluate_boltzmann_dual_domain(temps, 52.0, 40.0, 1.5, 2.0, 0.68, 0.0, 0.18, 0.22, 0.0)
    r_dual = fit_single_thermal_curve(temps, y_dual_pin, sample_id="DualPinTm2", model_selection="dual")

    assert r_dual["selected_model"] == "dual_domain_two_state"
    assert r_dual["tm_identifiable"] is True
    assert r_dual["tm2_identifiable"] is False
    assert r_dual["tm2_ci95_c"] == [None, None]
    assert r_dual["qc_status"] == "FAIL"
    assert any(a["code"] == "TM_EXTRAPOLATED_UNIDENTIFIABLE" and a["severity"] == "FAIL" for a in r_dual["qc_alarms"])

    # Handoff & dossier must suppress boundary-pinned tm2_c to None while preserving interior tm_c
    batch = {"samples": [{**r_dual, "delta_tm_c": 0.0}]}
    ov = build_figmol_wetlab_overlay(thermal_fit=batch)
    c_rec = ov["constructs"][0]
    assert c_rec["tm_c"] == pytest.approx(52.0, abs=0.5)
    assert c_rec["tm2_c"] is None

    dos = build_biophysical_dossier(thermal_fit=batch, sample_id="DualPinTm2")
    th_aud = dos["audit_json"]["modalities"]["nanodsf_thermal"]
    assert th_aud["tm_identifiable"] is True
    assert th_aud["tm2_identifiable"] is False
    assert th_aud["tm_c"] == pytest.approx(52.0, abs=0.5)
    assert th_aud["tm2_c"] is None
    assert th_aud["tm2_ci95_c"] == [None, None]

    # render_thermal_svg must omit boundary-pinned T_m2 marker & subtitle while rendering T_m1 cleanly
    svg = render_thermal_svg(batch, sample_id="DualPinTm2")
    assert ET.fromstring(svg).tag.endswith("svg")
    assert "T_m1" in svg
    assert "T_m2" not in svg


def test_nanodsf_batch_unidentifiable_delta_tm_none_and_dossier_zero_leak() -> None:
    """Blockers 1 & 2: Unidentifiable sample or WT reference yields delta_tm_c=None; dossier suppresses all derived thermal fields."""
    temps = np.arange(25.0, 85.5, 0.5)
    y_wt = evaluate_boltzmann_two_state(temps, 60.0, 1.5, 0.65, 0.0, 1.00, 0.0)
    y_pin_min = evaluate_boltzmann_two_state(temps, 12.0, 2.0, 0.65, 0.0, 1.00, 0.0)
    y_pin_max = evaluate_boltzmann_two_state(temps, 96.0, 2.0, 0.65, 0.0, 1.00, 0.0)
    scat = 10.0 + 80.0 / (1.0 + np.exp(-(temps - 72.0) / 1.5))

    batch = fit_nanodsf_batch(
        [
            {"sample_id": "WT_Ref", "temperature_c": temps.tolist(), "ratio": y_wt.tolist()},
            {"sample_id": "PinMin", "temperature_c": temps.tolist(), "ratio": y_pin_min.tolist()},
            {"sample_id": "PinMax", "temperature_c": temps.tolist(), "ratio": y_pin_max.tolist(), "scattering": scat.tolist()},
        ],
        reference_sample_id="WT_Ref",
        model_selection="single",
    )
    by_id = {s["sample_id"]: s for s in batch["samples"]}
    assert by_id["WT_Ref"]["tm_identifiable"] is True
    assert by_id["WT_Ref"]["delta_tm_c"] == pytest.approx(0.0)
    assert by_id["PinMin"]["tm_identifiable"] is False
    assert by_id["PinMin"]["delta_tm_c"] is None
    assert by_id["PinMax"]["tm_identifiable"] is False
    assert by_id["PinMax"]["delta_tm_c"] is None
    assert by_id["PinMax"]["colloidal_stability_margin_c"] is None

    # Dossier for PinMax must suppress tm_c, t_onset_c, delta_tm_c, colloidal_stability_margin_c & leak no T_onset in HTML KPI
    dos = build_biophysical_dossier(thermal_fit=batch, sample_id="PinMax")
    th_aud = dos["audit_json"]["modalities"]["nanodsf_thermal"]
    assert th_aud["tm_identifiable"] is False
    assert th_aud["tm_c"] is None
    assert th_aud["tm_ci95_c"] == [None, None]
    assert th_aud["t_onset_c"] is None
    assert th_aud["delta_tm_c"] is None
    assert th_aud["colloidal_stability_margin_c"] is None
    assert th_aud["t_agg_c"] is not None
    assert "T_onset" not in dos["html"].split('<section class="card">')[0]

    # When reference itself is unidentifiable, ALL batch delta_tm_c must be None (never subtract boundary artifact!)
    batch_bad_ref = fit_nanodsf_batch(
        [
            {"sample_id": "WT_Pinned", "temperature_c": temps.tolist(), "ratio": y_pin_max.tolist()},
            {"sample_id": "GoodMut", "temperature_c": temps.tolist(), "ratio": y_wt.tolist()},
        ],
        reference_sample_id="WT_Pinned",
        model_selection="single",
    )
    assert batch_bad_ref["reference_tm_c"] is None
    assert all(s["delta_tm_c"] is None for s in batch_bad_ref["samples"])


def test_render_thermal_svg_handles_none_and_unidentifiable_without_typeerror() -> None:
    """Blocker 3: render_thermal_svg & dossier must never crash on None fields and must hide unidentifiable Tm markers."""
    temps = np.arange(25.0, 85.5, 1.0)
    y_wt = evaluate_boltzmann_two_state(temps, 60.0, 1.5, 0.65, 0.0, 1.00, 0.0)
    base_fit = fit_single_thermal_curve(temps, y_wt, sample_id="NullFields", model_selection="single")

    # 1. Explicit None fields (tm_c=None, t_onset_c=None, tm2_c=None, delta_tm_c=None) -> zero TypeError
    null_sample = {
        **base_fit,
        "tm_identifiable": False,
        "tm_c": None,
        "tm_ci95_c": [None, None],
        "tm2_c": None,
        "t_onset_c": None,
        "delta_tm_c": None,
    }
    svg_null = render_thermal_svg({"samples": [null_sample]}, sample_id="NullFields")
    assert ET.fromstring(svg_null).tag.endswith("svg")
    assert "Unidentifiable" in svg_null
    assert "T_onset" not in svg_null

    dos_null = build_biophysical_dossier(thermal_fit={"samples": [null_sample]}, sample_id="NullFields")
    assert "<!DOCTYPE html>" in dos_null["html"]
    assert "Unidentifiable" in dos_null["html"]

    # 2. Numeric boundary artifact (tm_c=84.0, t_onset_c=78.1) with tm_identifiable=False -> hides markers & renders Unidentifiable
    unident_sample = {
        **base_fit,
        "sample_id": "Pinned84",
        "tm_identifiable": False,
        "tm_c": 84.0,
        "t_onset_c": 78.1,
        "delta_tm_c": None,
    }
    svg_unident = render_thermal_svg({"samples": [unident_sample]}, sample_id="Pinned84")
    assert ET.fromstring(svg_unident).tag.endswith("svg")
    assert "Unidentifiable" in svg_unident
    assert "84.0" not in svg_unident
    assert "78.1" not in svg_unident


def test_constant_signal_4pl_emits_zero_constant_input_warnings() -> None:
    """Cleanup: Constant-signal 4PL input (y == 1.0) must not emit scipy.stats.ConstantInputWarning."""
    concs = np.geomspace(0.01, 1000.0, 9)
    y_const = np.ones_like(concs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = fit_elisa_4pl_batch(
            [{"sample_id": "FlatConst", "concentration_nm": concs.tolist(), "response": y_const.tolist()}],
            mode="auto",
        )
    const_warns = [w for w in caught if "ConstantInputWarning" in w.category.__name__ or "constant" in str(w.message).lower()]
    assert const_warns == [], f"Unexpected constant-input warnings: {[(w.category.__name__, str(w.message)) for w in const_warns]}"
    assert res["samples"][0]["qc_status"] == "FAIL"
    assert res["samples"][0]["hook_effect"]["detected"] is False


def _make_fake_lmfit_result(
    names: list[str],
    cov: np.ndarray,
    *,
    errorbars: bool = True,
) -> lmfit.minimizer.MinimizerResult:
    res = lmfit.minimizer.MinimizerResult()
    params = lmfit.Parameters()
    for i, nm in enumerate(names):
        params.add(nm, value=1.0)
        params[nm].stderr = float(math.sqrt(max(0.0, float(cov[i, i]))))
        params[nm].correl = {other: 0.5 for other in names if other != nm}
    res.params = params
    res.covar = cov.copy()
    res.errorbars = errorbars
    return res


def test_sanitize_lmfit_covariance_scale_invariant_pd_and_positive_diagonal_singularity() -> None:
    """Scale-invariant correlation PD check rejects positive-diagonal singular/indefinite matrices while preserving multi-scale SPR covariance."""
    # 1. Positive-diagonal collinear rank-deficient covariance (Windows 3.12/3.13 BLAS failure mode)
    cov_collinear = np.array([[4.3e13, -4.3e13], [-4.3e13, 4.3e13]], dtype=float)
    r_col = _make_fake_lmfit_result(["bottom", "span"], cov_collinear)
    assert _sanitize_lmfit_covariance(r_col) is True
    assert r_col.covar is None
    assert r_col.errorbars is False
    assert all(p.stderr is None and p.correl is None for p in r_col.params.values())

    # 2. Cauchy-Schwarz violation (|corr| > 1.0) with positive diagonals
    cov_cs = np.array([[1.0, 1.05], [1.05, 1.0]], dtype=float)
    r_cs = _make_fake_lmfit_result(["a", "b"], cov_cs)
    assert _sanitize_lmfit_covariance(r_cs) is True
    assert r_cs.covar is None
    assert all(p.stderr is None for p in r_cs.params.values())

    # 3. Zero-diagonal singular covariance (triggers lmfit scalar divide warning)
    cov_zero = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=float)
    r_zero = _make_fake_lmfit_result(["a", "b"], cov_zero)
    assert _sanitize_lmfit_covariance(r_zero) is True
    assert r_zero.covar is None
    assert all(p.stderr is None for p in r_zero.params.values())

    # 4. Indefinite 3x3 with all-positive diagonals and |corr| <= 1
    cov_indef = np.array(
        [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]],
        dtype=float,
    )
    r_indef = _make_fake_lmfit_result(["p1", "p2", "p3"], cov_indef)
    assert _sanitize_lmfit_covariance(r_indef) is True
    assert r_indef.covar is None
    assert all(p.stderr is None for p in r_indef.params.values())

    # 5. Well-posed multi-scale SPR covariance spanning 18 orders of magnitude in variance (var(k_on)=1e8, var(k_off)=1e-10, corr=0.4)
    off_diag = 0.4 * math.sqrt(1e8 * 1e-10)
    cov_spr = np.array([[1e8, off_diag], [off_diag, 1e-10]], dtype=float)
    r_spr = _make_fake_lmfit_result(["k_on", "k_off"], cov_spr)
    assert _sanitize_lmfit_covariance(r_spr) is False
    assert r_spr.covar is not None
    assert r_spr.errorbars is True
    assert r_spr.params["k_on"].stderr == pytest.approx(1e4)
    assert r_spr.params["k_off"].stderr == pytest.approx(1e-5)

    # 6. Asymmetric matrices must be rejected BEFORE symmetrization (never cancelled to I or PSD)
    for asym_cov in (
        np.array([[1.0, 100.0], [-100.0, 1.0]], dtype=float),
        np.array([[1.0, 0.9], [-0.1, 1.0]], dtype=float),
    ):
        r_asym = _make_fake_lmfit_result(["a", "b"], asym_cov)
        assert _sanitize_lmfit_covariance(r_asym) is True
        assert r_asym.covar is None
        assert r_asym.errorbars is False
        assert all(p.stderr is None and p.correl is None for p in r_asym.params.values())

    # 7. Near-float64-max diagonal must not overflow or emit RuntimeWarning
    cov_huge = np.array([[1e308, 0.0], [0.0, 1e308]], dtype=float)
    r_huge = _make_fake_lmfit_result(["a", "b"], cov_huge)
    with warnings.catch_warnings(record=True) as huge_warns:
        warnings.simplefilter("always", RuntimeWarning)
        deg_huge = _sanitize_lmfit_covariance(r_huge)
    assert huge_warns == [], f"Unexpected RuntimeWarnings on 1e308 diag: {[str(w.message) for w in huge_warns]}"
    assert deg_huge is False
    assert r_huge.covar is not None
