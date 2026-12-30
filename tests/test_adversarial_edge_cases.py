"""Adversarial scientific, security, compliance & interoperability regression tests (closing scientific audit P1 gaps)."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from assaylink.bridge.handoff import build_figmol_wetlab_overlay, parse_seqclone_plate_map
from assaylink.mcp_server.server import _dispatch_input_kwargs, build_mcp_server
from assaylink.science.dose_response import evaluate_4pl, fit_single_4pl
from assaylink.science.kinetics import fit_spr_kinetics, simulate_langmuir_1to1
from assaylink.science.parsers import (
    parse_dose_response_dataset,
    parse_sec_dataset,
    parse_spr_dataset,
    parse_thermal_dataset,
)
from assaylink.science.sec import integrate_sec_chromatogram
from assaylink.science.thermal import fit_nanodsf_batch
from assaylink.security import sanitize_csv_cell, validate_xlsx_zip_safety
from assaylink.server.app import MAX_JSON_BODY_BYTES, create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "packaging") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "packaging"))
import collect_third_party_notices as compliance  # noqa: E402


def test_json_nan_inf_mismatched_and_duplicate_inputs_rejected() -> None:
    # Mismatched array lengths in SPR JSON
    bad_len = json.dumps({"curves": [{"concentration_nm": 10.0, "time_s": [0, 1, 2, 3, 4], "response": [0, 1, 2]}]})
    with pytest.raises(ValueError, match="mismatch"):
        parse_spr_dataset(text=bad_len)

    # NaN in SPR JSON
    bad_nan = json.dumps({"curves": [{"concentration_nm": 10.0, "time_s": [0, 1, 2, 3, 4], "response": [0, float("nan"), 2, 3, 4]}]})
    with pytest.raises(ValueError, match="non-finite"):
        parse_spr_dataset(text=bad_nan)

    # Duplicate time coordinate in SPR JSON
    bad_dup = json.dumps({"curves": [{"concentration_nm": 10.0, "time_s": [0, 1, 1, 3, 4], "response": [0, 1, 2, 3, 4]}]})
    with pytest.raises(ValueError, match="duplicate"):
        parse_spr_dataset(text=bad_dup)

    # Thermal negative F330 rejected
    bad_f330 = "sample_id,temp_c,f350,f330\nS1,30,100,-5\n"
    with pytest.raises(ValueError, match="Invalid fluorescence"):
        parse_thermal_dataset(text=bad_f330)

    # 4PL non-positive concentration in JSON rejected
    bad_4pl = json.dumps({"samples": [{"sample_id": "V1", "concentration_nm": [0, 1, 2, 3, 4], "response": [1, 2, 3, 4, 5]}]})
    with pytest.raises(ValueError, match="strictly positive"):
        parse_dose_response_dataset(text=bad_4pl)

    # SEC duplicate x in JSON rejected
    bad_sec = json.dumps({"samples": [{"sample_id": "S1", "x": [1.0] * 15, "signal": [5.0] * 15}]})
    with pytest.raises(ValueError, match="duplicate"):
        parse_sec_dataset(text=bad_sec)


def test_spr_mixed_sample_ids_rejected_unless_filtered() -> None:
    rows = ["sample_id,time_s,concentration_nm,response_ru"]
    for sid in ("SampleA", "SampleB"):
        for c in (10.0, 30.0):
            for t in range(0, 200, 10):
                rows.append(f"{sid},{t},{c},{c * 0.5}")
    csv_txt = "\n".join(rows) + "\n"
    with pytest.raises(ValueError, match="multiple distinct sample_ids"):
        parse_spr_dataset(text=csv_txt)

    parsed = parse_spr_dataset(text=csv_txt, sample_id_filter="SampleA")
    assert parsed["sample_id"] == "SampleA"


def test_spr_two_sided_conc_coverage_and_flat_single_curve() -> None:
    t = np.arange(0.0, 300.0, 2.0)
    # True KD = 10 nM (kon=2e5, koff=2e-3). Series starts at 8 nM = 0.8x KD (> 0.5x KD -> must WARN!)
    curves = [
        {"concentration_nm": c, "time_s": t.tolist(), "response": simulate_langmuir_1to1(t, c * 1e-9, 2e5, 2e-3, 80.0, 0.0, 120.0).tolist()}
        for c in (8.0, 16.0, 32.0, 64.0)
    ]
    res = fit_spr_kinetics(curves, association_start_s=0.0, dissociation_start_s=120.0)
    codes = {a["code"] for a in res["qc_alarms"]}
    assert "CONC_RANGE_COVERAGE" in codes

    # Single flat qualifying curve mixed with decaying curves -> still fails 5% dissociation gate!
    mixed = [dict(c) for c in curves]
    flat_y = np.where(t <= 120.0, simulate_langmuir_1to1(t, 128e-9, 2e5, 2e-3, 80.0, 0.0, 120.0), 75.0)
    mixed.append({"concentration_nm": 128.0, "time_s": t.tolist(), "response": flat_y.tolist()})
    res_m = fit_spr_kinetics(mixed, association_start_s=0.0, dissociation_start_s=120.0)
    assert res_m["parameters"]["k_off_identifiable"] is False
    assert res_m["parameters"]["k_off_ci95"] == [None, None]
    assert res_m["parameters"]["kd_nm_ci95"] == [None, None]


def test_thermal_unknown_reference_raises_and_4pl_consistency() -> None:
    temps = np.arange(25.0, 95.0, 1.0)
    y = 0.7 + 0.3 / (1.0 + np.exp(-(temps - 60.0) / 1.8))
    with pytest.raises(ValueError, match="reference_sample_id"):
        fit_nanodsf_batch([{"sample_id": "WT", "temperature_c": temps.tolist(), "ratio": y.tolist()}], reference_sample_id="TYPO_WT")

    # 4PL internal consistency: fitted points MUST match evaluate_4pl(returned params)
    c = np.array([0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0])
    resp = np.array([0.1, 0.12, 0.25, 0.8, 1.6, 2.2, 2.4, 2.45])
    fit = fit_single_4pl(c, resp, mode="activation")
    re_eval = evaluate_4pl(
        np.log10(c),
        fit["log10_xc50_nm"],
        fit["hill_slope_magnitude"],
        fit["bottom"],
        fit["top"],
        mode="activation",
    )
    assert np.allclose(fit["points"]["fitted"], re_eval, atol=1e-3)


def test_sec_strict_salt_cutoff_extreme_scale_and_boundary_peak() -> None:
    x = np.arange(6.0, 22.0, 0.1)
    y = 1e6 + 5e6 * np.exp(-0.5 * ((x - 14.0) / 0.4) ** 2)
    res_ext = integrate_sec_chromatogram(x, y, sample_id="ExtremeScale")
    assert res_ext["summary"]["monomer_pct"] > 99.0

    # Invalid salt_cutoff_x leaving <10 points must raise ValueError instead of silently re-including salt front
    with pytest.raises(ValueError, match="salt_cutoff_x"):
        integrate_sec_chromatogram(x, y, salt_cutoff_x=6.3)

    # Boundary-truncated peak touching left edge (x=6.0)
    y_edge = 5.0 + 120.0 * np.exp(-0.5 * ((x - 6.05) / 0.4) ** 2) + 300.0 * np.exp(-0.5 * ((x - 14.0) / 0.4) ** 2)
    res_edge = integrate_sec_chromatogram(x, y_edge, sample_id="EdgePeak")
    assert any(a["code"] == "BOUNDARY_TRUNCATED_PEAK" for a in res_edge["qc_alarms"])

    # Salt front clamping: post-cutoff buffer spike MUST NOT be integrated into peak area!
    y_salt = 5.0 + 300.0 * np.exp(-0.5 * ((x - 14.0) / 0.5) ** 2) + 450.0 * np.exp(-0.5 * ((x - 18.8) / 0.4) ** 2)
    res_clamped = integrate_sec_chromatogram(x, y_salt, sample_id="SaltClamped", salt_cutoff_x=17.0)
    assert res_clamped["summary"]["monomer_pct"] > 99.0
    assert all(p["end_x"] <= 17.05 for p in res_clamped["peaks"])

    # Fronting / unresolved HMW shoulder triggers PEAK_FRONTING warning!
    y_front = 5.0 + 300.0 * np.exp(-0.5 * ((x - 14.4) / 0.35) ** 2) + 120.0 * np.exp(-0.5 * ((x - 13.75) / 0.35) ** 2)
    res_front = integrate_sec_chromatogram(x, y_front, sample_id="HmwShoulder")
    assert any(a["code"] == "PEAK_FRONTING" for a in res_front["qc_alarms"])


def test_http_plate_map_blocks_local_paths_and_session_reset_clears_demo(tmp_path: Path) -> None:
    tok = "audit-sec-token"
    app = create_app(session_token=tok)
    client = TestClient(app)
    hdr = {"X-AssayLink-Token": tok, "X-AssayLink-Session": "clean-tab"}

    # P0-2: /api/bridge/plate-map MUST reject arbitrary filesystem paths (inline JSON only!)
    secret_json = tmp_path / "private_plate.json"
    secret_json.write_text(
        json.dumps({"schema": "seqclone_plate_map_v1", "plate_format": 96, "wells": {"A1": {"construct_id": "Secret"}}}),
        encoding="utf-8",
    )
    r_bad = client.post("/api/bridge/plate-map", json={"payload": str(secret_json)}, headers=hdr)
    assert r_bad.status_code == 400
    assert "inline json" in r_bad.text.lower()

    # Security headers present on responses (CSP + nosniff + DENY)
    h = client.get("/api/health")
    assert h.json() == {"ok": True}
    assert "content-security-policy" in h.headers
    assert h.headers["x-content-type-options"] == "nosniff"

    # P1-6: Demo data auto-cleared on real user fit, AND explicit /api/session/reset works
    spr_csv = client.get("/api/sample/sample_spr_binder_good.csv", headers=hdr).text
    r_demo = client.post("/api/spr/fit", json={"text": spr_csv, "sample_id": "DemoOnly", "is_demo": True}, headers=hdr)
    assert r_demo.status_code == 200
    assert client.get("/api/catalog", headers=hdr).json()["loaded"]["is_demo_session"] is True

    # Real user upload automatically clears demo state so no demo/real contamination occurs
    r_real = client.post("/api/spr/fit", json={"text": spr_csv, "sample_id": "UserReal", "is_demo": False}, headers=hdr)
    assert r_real.status_code == 200
    cat = client.get("/api/catalog", headers=hdr).json()["loaded"]
    assert cat["kinetics_count"] == 1
    assert cat["is_demo_session"] is False

    r_rst = client.post("/api/session/reset", headers=hdr)
    assert r_rst.status_code == 200
    assert r_rst.json()["loaded"]["kinetics_count"] == 0


def test_calibration_never_pools_kd_and_ic50() -> None:
    pm = parse_seqclone_plate_map(
        {
            "schema": "seqclone_plate_map_v1",
            "plate_format": 96,
            "wells": {
                "A1": {"construct_id": "C1", "predicted_kd_nm": 5.0},
                "A2": {"construct_id": "C2", "predicted_kd_nm": 20.0},
            },
        }
    )
    # C1 has SPR K_D only, C2 has 4PL IC50 only -> MUST NOT pool into n=2 correlation!
    overlay = build_figmol_wetlab_overlay(
        plate_map=pm,
        kinetics_fits=[
            {
                "sample_id": "C1",
                "parameters": {"kd_nm": 5.0, "k_off_identifiable": True, "k_on_m_inv_s_inv": 1e5, "k_off_s_inv": 5e-4},
                "qc_status": "PASS",
                "qc_alarms": [],
            }
        ],
        dose_response_fit={
            "samples": [
                {
                    "sample_id": "C2",
                    "well": "A2",
                    "metric_name": "IC50",
                    "xc50_nm": 20.0,
                    "xc50_ci95_nm": [18.0, 22.0],
                    "hill_slope": -1.0,
                    "statistics": {"q_value_bh": 0.001, "fdr_pass": True},
                    "qc_status": "PASS",
                    "qc_alarms": [],
                }
            ]
        },
        calibration_metric="auto",
    )
    assert overlay["calibration"]["n_paired"] == 1
    assert overlay["calibration"]["pearson_r"] is None


def test_session_id_64_char_prefix_isolation_and_chunked_413() -> None:
    tok = "audit-token-123"
    app = create_app(session_token=tok)
    client = TestClient(app)

    sid1 = "A" * 64 + "1"
    sid2 = "A" * 64 + "2"
    spr_csv = client.get("/api/sample/sample_spr_binder_good.csv", headers={"X-AssayLink-Token": tok}).text
    r1 = client.post("/api/spr/fit", json={"text": spr_csv}, headers={"X-AssayLink-Token": tok, "X-AssayLink-Session": sid1})
    assert r1.status_code == 200
    # Session 2 sharing first 64 chars MUST NOT see session 1's loaded SPR kinetics
    cat2 = client.get("/api/catalog", headers={"X-AssayLink-Token": tok, "X-AssayLink-Session": sid2}).json()
    assert cat2["loaded"]["kinetics_count"] == 0

    # Oversized chunked/streamed body without Content-Length must return HTTP 413
    def _big_stream():
        chunk = b"x" * (2 * 1024 * 1024)
        for _ in range((MAX_JSON_BODY_BYTES // len(chunk)) + 2):
            yield chunk

    r413 = client.post(
        "/api/spr/fit",
        content=_big_stream(),
        headers={"X-AssayLink-Token": tok, "Content-Type": "application/json"},
    )
    assert r413.status_code == 413


def test_xlsx_zip_bomb_macro_and_unicode_csv_formula_guards() -> None:
    # 1. ZIP bomb with extreme compression ratio (>100x on >64KB entry)
    bio_bomb = io.BytesIO()
    with zipfile.ZipFile(bio_bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/sharedStrings.xml", b"A" * (5 * 1024 * 1024))
    with pytest.raises(ValueError, match="ZIP bomb"):
        validate_xlsx_zip_safety(bio_bomb.getvalue())

    # 2. Macro-bearing vbaProject.bin inside .xlsx
    bio_macro = io.BytesIO()
    with zipfile.ZipFile(bio_macro, "w") as zf:
        zf.writestr("xl/vbaProject.bin", b"fake-macro")
    with pytest.raises(ValueError, match="Macro-bearing"):
        validate_xlsx_zip_safety(bio_macro.getvalue())

    # 3. Unicode leading whitespace CSV formula injection
    assert sanitize_csv_cell("\u00a0=CMD|' /C calc'!A0").startswith("'")
    assert sanitize_csv_cell("\t=1+1").startswith("'")
    assert sanitize_csv_cell("-4.56") == "-4.56"


def test_mcp_workspace_jail_and_comma_filename_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "secret_outside.csv"
    outside.write_text("time_s,concentration_nm,response_ru\n0,10,0\n", encoding="utf-8")

    # Long filename (>80 chars) WITH a comma inside allowed workspace MUST be treated as file path, not inline CSV!
    long_comma_name = ws / ("experiment_batch_2026_12_26_plate01_analyte_series_with,comma_in_filename_long_pad.csv")
    long_comma_name.write_text("time_s,concentration_nm,response_ru\n0,10,0\n", encoding="utf-8")

    monkeypatch.setenv("ASSAYLINK_ALLOWED_ROOTS", str(ws))
    kw = _dispatch_input_kwargs(str(long_comma_name), ws)
    assert "text" in kw and kw["filename"] == long_comma_name.name

    # Outside file rejected by default MCP server jail
    mcp = build_mcp_server()
    with pytest.raises(PermissionError, match="escapes allowed workspace root"):
        mcp._tool_manager._tools["fit_spr_kinetics"].fn(data_or_path=str(outside))


def test_strict_plate_map_384_well_and_well_first_bridge_join() -> None:
    # Bad schema rejected
    with pytest.raises(ValueError, match="schema"):
        parse_seqclone_plate_map({"schema": "wrong_v0", "plate_format": 96, "wells": {"A1": {"construct_id": "X"}}})
    # Invalid plate format rejected
    with pytest.raises(ValueError, match="plate_format"):
        parse_seqclone_plate_map({"schema": "seqclone_plate_map_v1", "plate_format": 48, "wells": {"A1": {"construct_id": "X"}}})
    # Out-of-bounds well I1 on 96-well plate rejected
    with pytest.raises(ValueError, match="out of bounds"):
        parse_seqclone_plate_map({"schema": "seqclone_plate_map_v1", "plate_format": 96, "wells": {"I1": {"construct_id": "X"}}})
    # Normalized duplicate a1 / A1 rejected
    with pytest.raises(ValueError, match="Duplicate"):
        parse_seqclone_plate_map(
            {"schema": "seqclone_plate_map_v1", "plate_format": 96, "wells": {"a1": {"construct_id": "X"}, "A1": {"construct_id": "Y"}}}
        )

    # Valid 384-well plate map with well-first join even when assay sample_id differs from construct_id!
    pm384 = parse_seqclone_plate_map(
        {
            "schema": "seqclone_plate_map_v1",
            "plate_format": 384,
            "plate_name": "Plate384_Test",
            "wells": {"P24": {"construct_id": "Lead_Binder_384", "predicted_tm_c": 70.0}},
        }
    )
    assert pm384["plate_format"] == 384
    overlay = build_figmol_wetlab_overlay(
        plate_map=pm384,
        thermal_fit={
            "samples": [
                {
                    "sample_id": "Capillary_99",
                    "well": "P24",
                    "tm_c": 71.2,
                    "tm_ci95_c": [71.0, 71.4],
                    "t_onset_c": 63.0,
                    "delta_tm_c": 0.0,
                    "qc_status": "PASS",
                    "qc_alarms": [],
                }
            ]
        },
    )
    assert overlay["construct_count"] == 1
    assert overlay["constructs"][0]["construct_id"] == "Lead_Binder_384"
    assert overlay["constructs"][0]["tm_c"] == 71.2


def test_compliance_malformed_spdx_and_dynamic_import_ast(tmp_path: Path) -> None:
    pol = compliance.load_policy(REPO_ROOT / "packaging" / "license_ci_policy.json")
    for malformed in ("(MIT", "MIT OR", "MIT AND", "MIT MIT", ")MIT("):
        tier, _ = compliance.evaluate_spdx_expression(malformed, pol)
        assert tier not in ("green", "yellow"), f"Malformed SPDX `{malformed}` must never pass as green/yellow, got {tier}"

    fake_src = tmp_path / "src"
    fake_src.mkdir()
    (fake_src / "sneaky.py").write_text("mod = __import__('anabel')\n", encoding="utf-8")
    rep = compliance.AuditReport()
    compliance.audit_source_tree(fake_src, rep, policy=pol)
    assert any(v.code == "BLOCKED-IMPORT" for v in rep.violations)
