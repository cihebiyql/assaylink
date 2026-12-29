"""Round 3 tests: SEC EMG deconvolution physics & USP QC, strict Biophysical Dossier identity/CSP/XSS, and real MCP protocol/dirty/concurrency defense."""

from __future__ import annotations

import asyncio
import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy import integrate, stats
from typer.testing import CliRunner

from assaylink.cli import app as cli_app
from assaylink.compiler.dossier import build_biophysical_dossier
from assaylink.compiler.svg_plots import render_dose_response_svg, render_sec_svg, render_thermal_svg
from assaylink.engine import AssayLinkEngine, SessionResetConflictError
from assaylink.mcp_server.server import build_mcp_server
from assaylink.science.sec import evaluate_emg_peak, integrate_sec_chromatogram
from assaylink.server.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "src" / "assaylink" / "samples"


def test_emg_integral_extreme_ratios_nonuniform_x_postsalt_asls_and_usp_rs_truth() -> None:
    # 1. Exact area normalization verified against scipy.integrate.quad
    for area, mu, sigma, tau in (
        (125.0, 12.0, 0.25, 0.08),
        (50.0, 10.0, 0.20, 1e-5),
        (200.0, 14.0, 0.15, 1.20),
        (80.0, 11.5, 0.22, -0.10),
    ):
        val, _ = integrate.quad(
            lambda xi, _a=area, _m=mu, _s=sigma, _t=tau: float(evaluate_emg_peak(np.array([xi]), _a, _m, _s, _t)[0]),
            mu - 20.0,
            mu + 40.0,
        )
        assert val == pytest.approx(area, rel=1e-4)

    # 2. Extreme sigma/tau ratio must NEVER overflow to NaN/Inf
    xg = np.linspace(0.0, 30.0, 300)
    for tau_ext in (1e-6, 1e-3, 10.0, 100.0):
        yv = evaluate_emg_peak(xg, 100.0, 12.0, 0.2, tau_ext)
        assert np.all(np.isfinite(yv)) and np.all(yv >= 0.0)

    # 3. Independent analytical ground truth for USP R_s on two Gaussian peaks (FWHM = 2*sqrt(2*ln2)*sigma)
    x = np.arange(6.0, 20.01, 0.05)
    sig1, sig2 = 0.35, 0.45
    mu1, mu2 = 10.2, 12.0
    fwhm1_true = 2.0 * np.sqrt(2.0 * np.log(2.0)) * sig1
    fwhm2_true = 2.0 * np.sqrt(2.0 * np.log(2.0)) * sig2
    rs_true = 1.18 * (mu2 - mu1) / (fwhm1_true + fwhm2_true)
    y_gauss2 = 4.0 + 0.3 * (x - 6.0) + 45.0 * stats.norm.pdf(x, mu1, sig1) + 300.0 * stats.norm.pdf(x, mu2, sig2)

    r_asls = integrate_sec_chromatogram(x, y_gauss2, sample_id="BroadCol", monomer_target_x=12.0, baseline_mode="asls")
    r_lin = integrate_sec_chromatogram(x, y_gauss2, sample_id="BroadCol", monomer_target_x=12.0, baseline_mode="linear")
    assert r_asls["baseline_mode"] == "asls" and r_lin["baseline_mode"] == "linear"
    assert r_asls["summary"]["monomer_theoretical_plates"] < 1000.0
    assert any(a["code"] == "LOW_COLUMN_EFFICIENCY" for a in r_asls["qc_alarms"])
    assert r_asls["summary"]["monomer_adjacent_resolution"] == pytest.approx(rs_true, rel=0.05)

    # 4. P1-1: Huge post-salt buffer spike (>5000 mAU) beyond salt_cutoff_x MUST NOT pull AsLS baseline or inflate drift!
    y_salt_spike = y_gauss2 + np.where(x > 16.5, 5000.0 * np.exp(-0.5 * ((x - 18.2) / 0.3) ** 2), 0.0)
    r_clean = integrate_sec_chromatogram(x, y_gauss2, salt_cutoff_x=16.0, monomer_target_x=12.0)
    r_spiked = integrate_sec_chromatogram(x, y_salt_spike, salt_cutoff_x=16.0, monomer_target_x=12.0)
    assert r_spiked["summary"]["monomer_pct"] == pytest.approx(r_clean["summary"]["monomer_pct"], abs=0.1)
    assert r_spiked["summary"]["baseline_drift"] == pytest.approx(r_clean["summary"]["baseline_drift"], abs=0.2)

    # 5. P1-2: Physical-grid-invariant AsLS across coarse (n=85) vs dense (n=350) grids
    x_coarse = np.linspace(6.0, 20.0, 85)
    x_dense = np.linspace(6.0, 20.0, 350)
    y_c = 4.0 + 0.25 * (x_coarse - 6.0) + 300.0 * stats.exponnorm.pdf(x_coarse, 0.3, 12.5, 0.25) + 40.0 * stats.norm.pdf(x_coarse, 10.5, 0.25)
    y_d = 4.0 + 0.25 * (x_dense - 6.0) + 300.0 * stats.exponnorm.pdf(x_dense, 0.3, 12.5, 0.25) + 40.0 * stats.norm.pdf(x_dense, 10.5, 0.25)
    rc = integrate_sec_chromatogram(x_coarse, y_c, monomer_target_x=12.5)
    rd = integrate_sec_chromatogram(x_dense, y_d, monomer_target_x=12.5)
    assert abs(rc["summary"]["monomer_pct"] - rd["summary"]["monomer_pct"]) < 1.5

    # 6. P1-3: Non-uniform x spacing (dense around peak, coarse in baseline) resolves cleanly
    x_nonunif = np.unique(np.concatenate([np.linspace(6.0, 10.5, 25), np.linspace(10.5, 14.0, 120), np.linspace(14.0, 20.0, 25)]))
    y_nonunif = 3.0 + 280.0 * stats.exponnorm.pdf(x_nonunif, 0.35, 12.3, 0.22) + 60.0 * stats.norm.pdf(x_nonunif, 11.65, 0.22)
    r_nu = integrate_sec_chromatogram(x_nonunif, y_nonunif, monomer_target_x=12.35)
    assert r_nu["summary"]["hmw_pct"] > 12.0 and r_nu["summary"]["monomer_pct"] < 88.0

    # 7. P0-2: Without monomer_target_x, huge HMW aggregate (600) at x=10 + smaller monomer (300) at x=12 triggers MONOMER_IDENTITY_UNVERIFIED!
    y_agg_dom = 2.0 + 600.0 * stats.norm.pdf(x, 10.0, 0.28) + 300.0 * stats.norm.pdf(x, 12.4, 0.25)
    r_ambig = integrate_sec_chromatogram(x, y_agg_dom)
    assert any(a["code"] == "MONOMER_IDENTITY_UNVERIFIED" for a in r_ambig["qc_alarms"])
    # Supplying void_volume_x=10.0 automatically rejects the V_0 aggregate and assigns x=12.4 as monomer (33.3% monomer, FAIL)!
    r_void_aware = integrate_sec_chromatogram(x, y_agg_dom, void_volume_x=10.0)
    assert r_void_aware["summary"]["monomer_pct"] == pytest.approx(33.3, abs=2.0)
    assert r_void_aware["qc_status"] == "FAIL"

    # 8. P1-7: Non-finite monomer_target_x / void_volume_x rejected
    with pytest.raises(ValueError, match="finite"):
        integrate_sec_chromatogram(x, y_gauss2, monomer_target_x=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        integrate_sec_chromatogram(x, y_gauss2, void_volume_x=float("inf"))


def test_strict_dossier_identity_csp_xss_svg_guards_and_refit_persistence(tmp_path: Path) -> None:
    # 1. P0-1: Strict molecule identity alignment — NEVER cross-contaminate unrelated molecules across modalities!
    eng = AssayLinkEngine(workspace_dir=tmp_path)
    evil_id = 'Lead</script><script>alert("xss")</script>'
    eng.run_spr(text=eng.load_sample_text("sample_spr_mtl_transport.csv"), sample_id=evil_id)
    eng.run_thermal(text=eng.load_sample_text("sample_nanodsf_mab_dual_tm_tagg.csv"))  # different IDs (mAb_*)!
    eng.run_dose_response(text=eng.load_sample_text("sample_elisa_hook_effect.csv"))  # different IDs (Var_*)!
    eng.run_sec(text=eng.load_sample_text("sample_sec_emg_shoulder.csv"))  # different IDs (mAb_*)!

    dossier = eng.build_biophysical_dossier_in_memory(
        sample_id=evil_id,
        title="Dossier <img src=x onerror=alert(1)>",
    )
    html_str = dossier["html"]
    assert html_str.startswith("<!DOCTYPE html>")
    # P2: Standalone offline CSP present
    assert "Content-Security-Policy" in html_str and "script-src 'none'" in html_str
    # Raw executable XSS payloads MUST NOT appear unescaped anywhere!
    assert "<script>alert(" not in html_str
    assert "<img src=x onerror=" not in html_str
    stripped_ns = html_str.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped_ns and "https://" not in stripped_ns

    m = re.search(r'<script type="application/json" id="assaylink-dossier-audit">\s*(.*?)\s*</script>', html_str, re.S)
    assert m is not None
    parsed_audit = json.loads(m.group(1))
    assert parsed_audit["schema"] == "assaylink.biophysical_dossier.v1"
    assert parsed_audit["molecule_id"] == evil_id
    # STRICT non-contamination: ONLY spr_bli matches `evil_id`; unrelated DSF/ELISA/SEC MUST be listed as unmeasured!
    assert parsed_audit["modalities_present"] == ["spr_bli"]
    assert set(parsed_audit["modalities_unmeasured"]) == {"nanodsf_thermal", "elisa_4pl", "sec_hplc"}

    # Unknown explicit sample_id MUST raise ValueError (never substitute samples[0]!)
    with pytest.raises(ValueError, match="No loaded assay modality matches"):
        eng.build_biophysical_dossier_in_memory(sample_id="NONEXISTENT_TYPO_ID")

    # P0-1: Standalone SVG renderers MUST also reject unknown explicit sample_id!
    with pytest.raises(ValueError, match="not found"):
        render_thermal_svg(eng.thermal_fit or {}, sample_id="TYPO_DSF")
    with pytest.raises(ValueError, match="not found"):
        render_dose_response_svg(eng.dose_response_fit or {}, sample_id="TYPO_ELISA")
    with pytest.raises(ValueError, match="not found"):
        render_sec_svg(eng.sec_fit or {}, sample_id="TYPO_SEC")

    # P1-12: Malformed SEC component `y_fit` length safely falls back to single-trace SVG instead of crashing with IndexError!
    assert eng.sec_fit is not None
    corrupt_sec = json.loads(json.dumps(eng.sec_fit))
    corrupt_sec["samples"][1]["trace"]["components"][0]["y_fit"] = [1.0, 2.0]  # truncated!
    fallback_svg = render_sec_svg(corrupt_sec, sample_id="mAb_HMW_Shoulder_Deconv")
    assert ET.fromstring(fallback_svg).tag.endswith("svg")

    # Multi-modality common-ID implicit alignment on shared campaign molecule (`Var_A1_Thermostab`)
    eng_shared = AssayLinkEngine(workspace_dir=tmp_path)
    eng_shared.load_plate_map(eng_shared.load_sample_text("sample_seqclone_plate_map.json"), allow_path=False)
    eng_shared.run_spr(text=eng_shared.load_sample_text("sample_spr_binder_good.csv"))
    eng_shared.run_thermal(text=eng_shared.load_sample_text("sample_nanodsf_variants.csv"))
    eng_shared.run_dose_response(text=eng_shared.load_sample_text("sample_elisa_4pl_plate.csv"))
    eng_shared.run_sec(text=eng_shared.load_sample_text("sample_sec_monomer_batch.csv"), void_volume_x=8.3)
    d_shared = eng_shared.build_biophysical_dossier_in_memory()
    assert d_shared["molecule_id"] == "Var_A1_Thermostab"
    assert set(d_shared["audit_json"]["modalities_present"]) == {
        "spr_bli",
        "nanodsf_thermal",
        "elisa_4pl",
        "sec_hplc",
        "dry_wet_calibration",
    }

    # 2. HTTP security (403 on new endpoints, disallowed upload extension, refit_sec threshold persistence & clear)
    tok = "r3-dossier-token"
    app = create_app(session_token=tok)
    client = TestClient(app)
    hdr = {"X-AssayLink-Token": tok, "X-AssayLink-Session": "dossier-tab"}

    # Missing/wrong token on new endpoints MUST return 403
    assert client.post("/api/sec/refit", json={"deconvolution_mode": "emg"}).status_code == 403
    assert client.post("/api/dossier/build", json={}).status_code == 403

    # P2: Disallowed arbitrary extension `.exe` rejected on /api/upload
    bad_up = client.post(
        "/api/upload",
        data={"modality": "sec"},
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
        headers=hdr,
    )
    assert bad_up.status_code == 400 and "Unsupported upload extension" in bad_up.text

    # P1-8 & P1-9: Upload SEC with monomer_target_x + refit persists x-overrides across subsequent refits
    sec_bytes = (SAMPLES_DIR / "sample_sec_emg_shoulder.csv").read_bytes()
    r_up = client.post(
        "/api/upload",
        data={"modality": "sec", "deconvolution_mode": "emg", "baseline_mode": "asls", "monomer_target_x": "12.4"},
        files={"file": ("emg.csv", sec_bytes, "text/csv")},
        headers=hdr,
    )
    assert r_up.status_code == 200
    assert r_up.json()["samples"][1]["summary"]["monomer_assignment_basis"] == "target_x"

    r_ref1 = client.post("/api/sec/refit", json={"salt_cutoff_x": 16.5}, headers=hdr)
    assert r_ref1.status_code == 200
    # Next refit only changes baseline_mode -> salt_cutoff_x=16.5 and monomer_target_x=12.4 MUST stay persisted!
    r_ref2 = client.post("/api/sec/refit", json={"baseline_mode": "linear"}, headers=hdr)
    assert r_ref2.status_code == 200
    assert r_ref2.json()["samples"][1]["summary"]["monomer_assignment_basis"] == "target_x"
    assert all(pk["end_x"] <= 16.55 for pk in r_ref2.json()["samples"][1]["peaks"])
    # Explicit clear flag clears monomer_target_x back to heuristic
    r_ref3 = client.post("/api/sec/refit", json={"clear_monomer_target": True}, headers=hdr)
    assert r_ref3.status_code == 200
    assert r_ref3.json()["samples"][1]["summary"]["monomer_assignment_basis"] != "target_x"

    r_dos = client.post("/api/dossier/build", json={"sample_id": "mAb_HMW_Shoulder_Deconv"}, headers=hdr)
    assert r_dos.status_code == 200 and r_dos.json()["molecule_id"] == "mAb_HMW_Shoulder_Deconv"

    # CLI `fit-sec` & `dossier-export`
    runner = CliRunner()
    r_cli_sec = runner.invoke(
        cli_app,
        ["fit-sec", str(SAMPLES_DIR / "sample_sec_emg_shoulder.csv"), "--mode", "emg", "--baseline", "asls"],
    )
    assert r_cli_sec.exit_code == 0 and "emg_deconvolution" in r_cli_sec.output and "R_s" in r_cli_sec.output

    dos_dir = tmp_path / "cli_dossier"
    r_cli_dos = runner.invoke(
        cli_app,
        [
            "dossier-export",
            "--plate-map",
            str(SAMPLES_DIR / "sample_seqclone_plate_map.json"),
            "--spr",
            str(SAMPLES_DIR / "sample_spr_binder_good.csv"),
            "--dsf",
            str(SAMPLES_DIR / "sample_nanodsf_variants.csv"),
            "--elisa",
            str(SAMPLES_DIR / "sample_elisa_4pl_plate.csv"),
            "--sec",
            str(SAMPLES_DIR / "sample_sec_monomer_batch.csv"),
            "--sample-id",
            "Var_A1_Thermostab",
            "--out-dir",
            str(dos_dir),
            "--stem",
            "var_a1",
        ],
    )
    assert r_cli_dos.exit_code == 0
    assert (dos_dir / "var_a1_biophysical_dossier.html").is_file()
    assert (dos_dir / "var_a1_dossier_audit.json").is_file()

    with pytest.raises(ValueError, match="no assay fits"):
        build_biophysical_dossier()


def test_mcp_real_protocol_all_9_tools_dirty_inputs_and_shared_engine_concurrency(tmp_path: Path) -> None:
    ws = tmp_path / "mcp_ws"
    ws.mkdir()
    eng = AssayLinkEngine(workspace_dir=ws)
    mcp = build_mcp_server(eng)

    # 1. Exercise REAL MCP server dispatch (`list_tools` + `call_tool` with schema validation & JSON serialization!)
    async def _run_mcp_protocol() -> None:
        listed = await mcp.list_tools()
        assert len(listed) == 9
        names = {t.name for t in listed}
        assert "export_biophysical_dossier" in names

        def _parse_res(raw_call: object) -> dict[str, object]:
            # mcp>=1.26 returns CallToolResult(content=[TextContent(...)], structured_content=...)
            if getattr(raw_call, "is_error", False):
                raise RuntimeError(f"MCP tool returned error: {raw_call}")
            content = getattr(raw_call, "content", None)
            if content is not None:
                return json.loads(content[0].text)
            if isinstance(raw_call, tuple) and len(raw_call) == 2 and isinstance(raw_call[1], dict):
                return raw_call[1]
            blocks = raw_call[0] if isinstance(raw_call, tuple) else raw_call
            text = blocks[0].text  # type: ignore[index, union-attr]
            return json.loads(text)

        cat = _parse_res(await mcp.call_tool("list_assay_samples", {}))
        assert "sample_sec_emg_shoulder.csv" in cat["samples"]  # type: ignore[operator]

        # P2: BOM-prefixed inline JSON works seamlessly!
        pm_txt = "\ufeff" + (SAMPLES_DIR / "sample_seqclone_plate_map.json").read_text(encoding="utf-8")
        pm = _parse_res(await mcp.call_tool("import_seqclone_plate_map", {"plate_map_json_or_path": pm_txt}))
        assert pm["well_count"] >= 6  # type: ignore[operator]

        spr = _parse_res(await mcp.call_tool("fit_spr_kinetics", {"data_or_path": str(SAMPLES_DIR / "sample_spr_binder_good.csv")}))
        assert spr["qc_status"] == "PASS"

        dsf = _parse_res(await mcp.call_tool("fit_nanodsf_thermal", {"data_or_path": str(SAMPLES_DIR / "sample_nanodsf_variants.csv")}))
        assert dsf["n_samples"] == 4

        elisa = _parse_res(await mcp.call_tool("fit_elisa_4pl", {"data_or_path": str(SAMPLES_DIR / "sample_elisa_4pl_plate.csv")}))
        assert elisa["n_samples"] == 6

        sec = _parse_res(
            await mcp.call_tool(
                "integrate_sec_chromatogram",
                {"data_or_path": str(SAMPLES_DIR / "sample_sec_monomer_batch.csv"), "void_volume_x": 8.3, "deconvolution_mode": "auto"},
            )
        )
        assert sec["n_samples"] == 3

        ov = _parse_res(await mcp.call_tool("export_figmol_wetlab_overlay", {"out_dir": str(ws / "bridge"), "stem": "proto"}))
        assert Path(str(ov["wetlab_overlay_json"])).is_file() and Path(str(ov["figmol_sidecar_json"])).is_file()

        svg_r = _parse_res(
            await mcp.call_tool(
                "export_assay_svg",
                {"modality": "sec", "out_dir": str(ws / "svgs"), "stem": "sec_proto", "sample_id": "Var_A1_Thermostab"},
            )
        )
        assert Path(str(svg_r["svg_path"])).is_file()

        dos_r = _parse_res(
            await mcp.call_tool(
                "export_biophysical_dossier",
                {"out_dir": str(ws / "dossier"), "stem": "var_a1_proto", "sample_id": "Var_A1_Thermostab"},
            )
        )
        assert Path(str(dos_r["dossier_html"])).is_file() and Path(str(dos_r["dossier_audit_json"])).is_file()
        assert set(dos_r["modalities_present"]) == {  # type: ignore[arg-type]
            "spr_bli",
            "nanodsf_thermal",
            "elisa_4pl",
            "sec_hplc",
            "dry_wet_calibration",
        }

    asyncio.run(_run_mcp_protocol())

    # 2. Dirty-input & path security defense
    tools = mcp._tool_manager._tools
    bad_utf8 = ws / "corrupt_utf8.csv"
    bad_utf8.write_bytes(b"\xff\xfe\x80\x81\x00invalid-bytes")
    with pytest.raises((UnicodeDecodeError, ValueError)):
        tools["fit_spr_kinetics"].fn(data_or_path=str(bad_utf8))

    empty_f = ws / "empty.csv"
    empty_f.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        tools["fit_nanodsf_thermal"].fn(data_or_path=str(empty_f))

    with pytest.raises(ValueError):
        tools["fit_elisa_4pl"].fn(data_or_path="sample_id,concentration_nm,response\nV1,-5,1.0\nV1,1,0.5\nV1,10,0.2\nV1,100,0.1\nV1,1000,0.05\n")
    with pytest.raises(ValueError):
        tools["integrate_sec_chromatogram"].fn(data_or_path="volume_ml,uv280\n" + "\n".join(f"{i * 0.5},nan" for i in range(20)))
    with pytest.raises(PermissionError):
        tools["export_biophysical_dossier"].fn(out_dir=str(tmp_path / "escaped_outside"))
    with pytest.raises(ValueError, match="FORMAT-NO-REVERSE-ENG"):
        tools["fit_spr_kinetics"].fn(data_or_path=str(ws / "instrument_raw.blr"))
    with pytest.raises(PermissionError):
        tools["fit_spr_kinetics"].fn(data_or_path=r"\\evil-server\share\data.csv")

    # 3. P1-10 & P1-15: Shared-engine concurrent hammer + mid-fit session reset conflict test!
    shared_eng = AssayLinkEngine(workspace_dir=ws)
    shared_mcp = build_mcp_server(shared_eng)
    sec_txt = (SAMPLES_DIR / "sample_sec_monomer_batch.csv").read_text(encoding="utf-8")

    # Deterministic mid-fit reset conflict: wrap parse_sec_dataset or trigger reset on generation check
    def _hammer(i: int) -> str:
        try:
            if i % 3 == 0:
                shared_eng.reset()
                return "reset"
            r = shared_mcp._tool_manager._tools["integrate_sec_chromatogram"].fn(data_or_path=sec_txt, deconvolution_mode="perpendicular")
            return f"ok:{r['n_samples']}"
        except SessionResetConflictError:
            return "conflict_guarded"

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(_hammer, range(12)))
    assert all(o in ("reset", "ok:3", "conflict_guarded") for o in outcomes)

    # P2: Catalog snapshot isolation (mutating returned dict does not mutate SAMPLE_CATALOG)
    snap = shared_eng.catalog_info()
    snap["samples"]["injected"] = {"assay": "evil"}
    assert "injected" not in shared_eng.catalog_info()["samples"]


def test_claude_final_signoff_p0_p1_regressions() -> None:
    """Lock in every P0/P1 finding from Final Claude Sign-Off (Slices A & B)."""
    from assaylink.compiler.svg_plots import render_kinetics_svg
    from assaylink.science.dose_response import fit_elisa_4pl_batch
    from assaylink.science.thermal import fit_single_thermal_curve

    # 1. Slice A P0-1: Melt-then-aggregate post-melt decline MUST NOT fabricate a second domain T_m!
    temps = np.arange(25.0, 95.5, 0.5)
    y_melt_agg = (
        0.70
        + 0.35 / (1.0 + np.exp(-(temps - 60.0) / 1.5))
        - 0.28 / (1.0 + np.exp(-(temps - 76.0) / 1.5))
        + np.random.default_rng(42).normal(0.0, 0.002, len(temps))
    )
    r_ma = fit_single_thermal_curve(temps, y_melt_agg, sample_id="MeltThenAgg", model_selection="auto")
    assert r_ma["selected_model"] == "single_two_state"
    assert r_ma["tm2_c"] is None

    # 2. Slice A P1-1: Early-onset scattering (T_agg ~ 38 C inside first 25% of 25-95 C ramp) MUST fire PREMATURE_AGGREGATION FAIL!
    y_norm_melt = 0.70 + 0.30 / (1.0 + np.exp(-(temps - 65.0) / 1.5)) + np.random.default_rng(43).normal(0.0, 0.0015, len(temps))
    scat_early = 10.0 + 120.0 / (1.0 + np.exp(-(temps - 42.0) / 1.5)) + np.random.default_rng(44).normal(0.0, 0.3, len(temps))
    r_early = fit_single_thermal_curve(temps, y_norm_melt, scattering=scat_early.tolist(), sample_id="EarlyAgg38C")
    assert r_early["t_agg_c"] is not None and r_early["t_agg_c"] < 46.0
    assert r_early["qc_status"] == "FAIL"
    assert any(a["code"] == "PREMATURE_AGGREGATION" for a in r_early["qc_alarms"])

    # 3. Slice A P1-2: Bit-identical 3-decimal quantized ELISA replicates MUST report lack_of_fit_evaluated=False (never F_LOF=1e6!)
    concs = np.array([0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0])
    y_quant = np.round(0.10 + 1.80 / (1.0 + (concs / 4.0) ** 1.2) + 0.08 * np.sin(np.arange(len(concs))), 3)
    r_quant = fit_elisa_4pl_batch(
        [{"sample_id": "Quantized", "concentration_nm": np.repeat(concs, 2).tolist(), "response": np.repeat(y_quant, 2).tolist()}]
    )
    st_q = r_quant["samples"][0]["statistics"]
    assert st_q["lack_of_fit_evaluated"] is False
    assert st_q["lack_of_fit_f"] is None

    # 4. Slice A P1-3: Calibrated monomer eluting near void_volume_x MUST NOT trigger false VOID_VOLUME_AGGREGATE
    x_sec = np.arange(6.0, 18.01, 0.05)
    y_mono_near_v0 = 2.0 + 350.0 * stats.norm.pdf(x_sec, 8.6, 0.25)
    r_v0 = integrate_sec_chromatogram(x_sec, y_mono_near_v0, sample_id="ShortColMono", monomer_target_x=8.6, void_volume_x=8.3)
    assert not any(a["code"] == "VOID_VOLUME_AGGREGATE" for a in r_v0["qc_alarms"])

    # 5. Slice B P0-1, P0-2, P1-1, P1-4, P1-5: Missing sample_id, None KPI scalars, alarm missing threshold, None decay & monomer_retention_x
    with pytest.raises(ValueError, match="no assay fits with valid sample_id"):
        build_biophysical_dossier(sec_fit={"samples": [{"sample_id": ""}]})

    eng = AssayLinkEngine()
    spr_fit = eng.run_spr(text=eng.load_sample_text("sample_spr_binder_good.csv"))
    spr_mut = json.loads(json.dumps(spr_fit))
    spr_mut["goodness_of_fit"]["r_squared"] = None
    spr_mut["diagnostics"]["top_curve_dissociation_decay_pct"] = None
    spr_mut["qc_alarms"].append({"code": "CUSTOM_INFO", "severity": "WARN", "message": "No threshold field"})
    assert ET.fromstring(render_kinetics_svg(spr_mut)).tag.endswith("svg")

    sec_fit = eng.run_sec(text=eng.load_sample_text("sample_sec_emg_shoulder.csv"))
    sec_mut = json.loads(json.dumps(sec_fit))
    sec_mut["samples"][1]["sample_id"] = spr_mut["sample_id"]
    sec_mut["samples"][1]["summary"]["monomer_retention_x"] = None
    sec_mut["samples"][1]["summary"]["monomer_pct"] = None
    sec_mut["samples"][1]["trace"]["components"][0]["y_fit"][0] = None
    assert ET.fromstring(render_sec_svg(sec_mut, sample_id=spr_mut["sample_id"])).tag.endswith("svg")

    dos_null = build_biophysical_dossier(
        kinetics_fits={spr_mut["sample_id"]: spr_mut},
        last_kinetics_id=spr_mut["sample_id"],
        sec_fit=sec_mut,
        sample_id=spr_mut["sample_id"],
    )
    assert "<!DOCTYPE html>" in dos_null["html"] and "—" in dos_null["html"]

