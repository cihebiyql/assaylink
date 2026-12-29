"""Security, legal compliance gate, FastAPI server, Typer CLI & 9-tool MCP tests for AssayLink."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from assaylink.cli import app as cli_app
from assaylink.engine import AssayLinkEngine
from assaylink.mcp_server.server import build_mcp_server
from assaylink.security import (
    check_legal_instrument_extension,
    ensure_online,
    is_offline_mode,
    validate_safe_path,
)
from assaylink.server.app import create_app

# Import compliance audit directly from packaging/
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "packaging") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "packaging"))
import collect_third_party_notices as compliance  # noqa: E402


def test_reject_proprietary_encrypted_instrument_binaries() -> None:
    for bad in ("run01.blr", "chromatogram.res", "biacore.bfr", "macros.xlsm"):
        with pytest.raises(ValueError, match="FORMAT-NO-REVERSE-ENG"):
            check_legal_instrument_extension(bad)


def test_path_security_and_offline_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Block UNC / null bytes / hidden dotfiles / workspace escape
    with pytest.raises(PermissionError):
        validate_safe_path(r"\\evil-host\share\spr.csv")
    with pytest.raises(ValueError):
        validate_safe_path("abc\x00.csv")
    dotfile = tmp_path / ".env"
    dotfile.write_text("SECRET=1", encoding="utf-8")
    with pytest.raises(PermissionError):
        validate_safe_path(dotfile)
    outside = tmp_path / "outside.csv"
    outside.write_text("a,b\n1,2\n", encoding="utf-8")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    with pytest.raises(PermissionError):
        validate_safe_path(outside, base_dir=workspace)

    # Offline sandbox
    monkeypatch.setenv("ASSAYLINK_OFFLINE", "1")
    assert is_offline_mode() is True
    with pytest.raises(PermissionError, match="--offline"):
        ensure_online("external_fetch")


def test_license_ci_gate_rejects_gpl_nc_and_binary_decoders(tmp_path: Path) -> None:
    # Live repository must pass Python & source audit
    report, _, _ = compliance.run_full_compliance_audit(root=REPO_ROOT, skip_npm=True)
    assert report.ok, f"Unexpected compliance violations: {[v.format() for v in report.violations]}"

    # Negative check: forbidden packages (MoltenProt, DSFworld, Anabel, py50, PyCORN, drc, dr4pl, EVILFIT)
    for forbidden in ("MoltenProt", "DSFworld", "Anabel", "py50", "PyCORN", "drc", "dr4pl", "EVILFIT"):
        neg_rep, _, _ = compliance.run_full_compliance_audit(
            root=REPO_ROOT,
            skip_npm=True,
            skip_source=True,
            synthetic_dists=[{"name": forbidden, "version": "1.0.0", "license": "MIT"}],
            synthetic_requirements=[f"{forbidden}>=1.0"],
        )
        assert not neg_rep.ok, f"Expected blocked package {forbidden} to fail compliance gate"

    # Negative check: dev-only GPL tool MUST STILL FAIL compliance (never exempted!)
    dev_gpl_rep, _, _ = compliance.run_full_compliance_audit(
        root=REPO_ROOT,
        skip_npm=True,
        skip_source=True,
        synthetic_dists=[{"name": "pytest", "version": "9.0.0", "license": "GPL-3.0-only"}],
        synthetic_requirements=["numpy>=1.26.0"],
    )
    assert not dev_gpl_rep.ok, "GPL license must NEVER be exempted even on dev-only tools"

    # Negative check: reverse-engineering function name in source fails FORMAT-NO-REVERSE-ENG
    fake_src = tmp_path / "src"
    fake_src.mkdir()
    (fake_src / "evil.py").write_text("def parse_blr_container(data):\n    return data\n", encoding="utf-8")
    src_rep = compliance.AuditReport()
    compliance.audit_source_tree(fake_src, src_rep, policy=compliance.load_policy(REPO_ROOT / "packaging" / "license_ci_policy.json"))
    assert any(v.code == "FORMAT-NO-REVERSE-ENG" for v in src_rep.violations)


def test_fastapi_server_token_auth_session_isolation_and_endpoints() -> None:
    token = "test-secret-token-2026"
    app = create_app(session_token=token)
    client = TestClient(app)

    # Health open without token
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["ok"] is True

    # Missing/wrong token rejected with 403
    assert client.get("/api/catalog").status_code == 403
    assert client.get("/api/catalog", headers={"X-AssayLink-Token": "wrong"}).status_code == 403

    hdr_a = {"X-AssayLink-Token": token, "X-AssayLink-Session": "tab-A"}
    hdr_b = {"X-AssayLink-Token": token, "X-AssayLink-Session": "tab-B"}

    cat = client.get("/api/catalog", headers=hdr_a)
    assert cat.status_code == 200
    assert "sample_spr_binder_good.csv" in cat.json()["samples"]

    spr_csv = client.get("/api/sample/sample_spr_binder_good.csv", headers=hdr_a).text
    r_spr = client.post("/api/spr/fit", json={"text": spr_csv}, headers=hdr_a)
    assert r_spr.status_code == 200
    assert r_spr.json()["qc_status"] == "PASS"

    # Tab B must remain isolated (no SPR fit loaded)
    cat_b = client.get("/api/catalog", headers=hdr_b).json()
    assert cat_b["loaded"]["kinetics_count"] == 0

    # Proprietary binary upload rejected with 400
    up_bad = client.post(
        "/api/upload",
        data={"modality": "spr"},
        files={"file": ("secret.blr", b"\x00\x01\x02", "application/octet-stream")},
        headers=hdr_a,
    )
    assert up_bad.status_code == 400
    assert "FORMAT-NO-REVERSE-ENG" in up_bad.text

    # SVG export works on Tab A
    svg_r = client.post("/api/export/svg", json={"modality": "spr"}, headers=hdr_a)
    assert svg_r.status_code == 200
    assert "<svg" in svg_r.json()["svg"]

    # Round 2 refit endpoints & upload model_selection + demo_cleared synchronization
    mtl_csv = client.get("/api/sample/sample_spr_mtl_transport.csv", headers=hdr_a).text
    r_demo = client.post("/api/spr/fit", json={"text": mtl_csv, "is_demo": True}, headers=hdr_a)
    assert r_demo.status_code == 200
    assert r_demo.json()["selected_model"] == "mass_transport_limited"

    r_refit_1to1 = client.post(
        "/api/spr/refit",
        json={"model_selection": "1to1", "sample_id": r_demo.json()["sample_id"]},
        headers=hdr_a,
    )
    assert r_refit_1to1.status_code == 200
    assert r_refit_1to1.json()["selected_model"] == "langmuir_1to1"
    assert "mass_transport_limited" in r_refit_1to1.json()["model_comparison"]["models"]

    # User upload clears synthetic demo session and respects model_selection Form field
    up_dsf = client.post(
        "/api/upload",
        data={"modality": "thermal", "model_selection": "single"},
        files={
            "file": (
                "mab.csv",
                client.get("/api/sample/sample_nanodsf_mab_dual_tm_tagg.csv", headers=hdr_a).text.encode("utf-8"),
                "text/csv",
            )
        },
        headers=hdr_a,
    )
    assert up_dsf.status_code == 200
    up_dsf_json = up_dsf.json()
    assert up_dsf_json["demo_cleared"] is True
    assert all(s["selected_model"] == "single_two_state" for s in up_dsf_json["samples"])
    r_dsf_refit = client.post("/api/thermal/refit", json={"model_selection": "auto"}, headers=hdr_a)
    assert r_dsf_refit.status_code == 200
    assert r_dsf_refit.json()["dual_domain_count"] == 3

    up_elisa = client.post(
        "/api/upload",
        data={"modality": "dose_response", "mode": "activation"},
        files={
            "file": (
                "hook.csv",
                client.get("/api/sample/sample_elisa_hook_effect.csv", headers=hdr_a).text.encode("utf-8"),
                "text/csv",
            )
        },
        headers=hdr_a,
    )
    assert up_elisa.status_code == 200
    r_el_refit = client.post("/api/dose-response/refit", json={"mode": "inhibition"}, headers=hdr_a)
    assert r_el_refit.status_code == 200
    assert all(s["mode"] == "inhibition" for s in r_el_refit.json()["samples"])


def test_cli_and_mcp_end_to_end(tmp_path: Path) -> None:
    runner = CliRunner()
    samples_dir = REPO_ROOT / "src" / "assaylink" / "samples"

    r_ver = runner.invoke(cli_app, ["version"])
    assert r_ver.exit_code == 0
    assert "0.2.0" in r_ver.output

    spr_svg = tmp_path / "spr.svg"
    r_spr = runner.invoke(cli_app, ["fit-spr", str(samples_dir / "sample_spr_binder_good.csv"), "--svg", str(spr_svg)])
    assert r_spr.exit_code == 0
    assert spr_svg.is_file()

    bridge_dir = tmp_path / "bridge"
    r_br = runner.invoke(
        cli_app,
        [
            "bridge-export",
            "--plate-map",
            str(samples_dir / "sample_seqclone_plate_map.json"),
            "--spr",
            str(samples_dir / "sample_spr_binder_good.csv"),
            "--dsf",
            str(samples_dir / "sample_nanodsf_variants.csv"),
            "--elisa",
            str(samples_dir / "sample_elisa_4pl_plate.csv"),
            "--sec",
            str(samples_dir / "sample_sec_monomer_batch.csv"),
            "--out-dir",
            str(bridge_dir),
        ],
    )
    assert r_br.exit_code == 0
    assert (bridge_dir / "assaylink_wetlab_overlay.json").is_file()

    # CLI censored K_D output on flat dissociation trap & inactive 4PL output
    r_trap = runner.invoke(cli_app, ["fit-spr", str(samples_dir / "sample_spr_flat_dissociation_trap.csv")])
    assert r_trap.exit_code == 0
    assert "censored" in r_trap.output.lower()
    r_el = runner.invoke(cli_app, ["fit-elisa", str(samples_dir / "sample_elisa_4pl_plate.csv")])
    assert r_el.exit_code == 0
    assert "inactive" in r_el.output.lower()

    # Verify 9 MCP tools registered (explicitly jailed to tmp_path)
    mcp = build_mcp_server(AssayLinkEngine(workspace_dir=tmp_path))
    tools = mcp._tool_manager.list_tools()
    tool_names = {t.name for t in tools}
    assert tool_names == {
        "list_assay_samples",
        "fit_spr_kinetics",
        "fit_nanodsf_thermal",
        "fit_elisa_4pl",
        "integrate_sec_chromatogram",
        "import_seqclone_plate_map",
        "export_figmol_wetlab_overlay",
        "export_assay_svg",
        "export_biophysical_dossier",
    }
    # Smoke-call MCP tools directly via tool_manager
    out_overlay = tmp_path / "mcp_out"
    res_pm = mcp._tool_manager._tools["import_seqclone_plate_map"].fn(
        plate_map_json_or_path=str(samples_dir / "sample_seqclone_plate_map.json")
    )
    assert res_pm["well_count"] >= 6
    res_spr = mcp._tool_manager._tools["fit_spr_kinetics"].fn(
        data_or_path=str(samples_dir / "sample_spr_flat_dissociation_trap.csv")
    )
    assert res_spr["qc_status"] == "FAIL"
    res_exp = mcp._tool_manager._tools["export_figmol_wetlab_overlay"].fn(out_dir=str(out_overlay))
    assert Path(res_exp["wetlab_overlay_json"]).is_file()
    assert json.loads(Path(res_exp["wetlab_overlay_json"]).read_text(encoding="utf-8"))["schema"] == "assaylink.figmol_wetlab_overlay.v1"
