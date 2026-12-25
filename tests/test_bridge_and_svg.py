"""Tests for SeqClone->AssayLink->FigMOL dry-wet closed-loop bridge, vector SVG validity & CSV safety."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

from assaylink.bridge.handoff import parse_seqclone_plate_map, render_summary_csv
from assaylink.engine import AssayLinkEngine


def test_full_dry_wet_bridge_and_figmol_overlay_export(tmp_path: Path) -> None:
    eng = AssayLinkEngine()
    # Import SeqClone plate map (also test wrapped `assaylink_plate_map` envelope from SeqClone build_plate_order)
    raw_map = json.loads(eng.load_sample_text("sample_seqclone_plate_map.json"))
    wrapped = {"vendor": "twist", "assaylink_plate_map": raw_map}
    pm = parse_seqclone_plate_map(wrapped)
    assert pm["schema"] == "seqclone_plate_map_v1"
    assert "A1" in pm["wells"]

    eng.load_plate_map(raw_map)
    eng.run_spr(text=eng.load_sample_text("sample_spr_binder_good.csv"))
    eng.run_spr(text=eng.load_sample_text("sample_spr_flat_dissociation_trap.csv"))
    eng.run_thermal(text=eng.load_sample_text("sample_nanodsf_variants.csv"))
    eng.run_dose_response(text=eng.load_sample_text("sample_elisa_4pl_plate.csv"))
    eng.run_sec(text=eng.load_sample_text("sample_sec_monomer_batch.csv"), void_volume_x=8.3)

    exported = eng.export_bridge_files(output_dir=tmp_path, stem="campaign01")
    overlay_file = Path(exported["wetlab_overlay_json"])
    csv_file = Path(exported["summary_csv"])
    svg_file = Path(exported["calibration_scatter_svg"])
    methods_file = Path(exported["methods_txt"])

    assert overlay_file.is_file()
    assert csv_file.is_file()
    assert svg_file.is_file()
    assert methods_file.is_file()

    overlay = json.loads(overlay_file.read_text(encoding="utf-8"))
    assert overlay["schema"] == "assaylink.figmol_wetlab_overlay.v1"
    assert overlay["construct_count"] >= 6
    assert overlay["calibration"]["n_paired"] >= 4
    assert overlay["calibration"]["pearson_r"] > 0.90
    assert overlay["calibration"]["spearman_rho"] > 0.85
    assert len(overlay["residue_overlays"]) >= 4

    # Validate SVG XML well-formedness for all 5 modalities + XSS escaping
    for mod in ("spr", "thermal", "dose_response", "sec", "calibration"):
        svg_txt = eng.render_svg(mod, title='Test <script>alert("xss")</script> & Plot')
        root = ET.fromstring(svg_txt)
        assert root.tag.endswith("svg")
        assert "<script>" not in svg_txt

    methods_txt = methods_file.read_text(encoding="utf-8")
    assert "AssayLink" in methods_txt
    assert "1:1 Langmuir" in methods_txt
    assert "Benjamini-Hochberg" in methods_txt


def test_csv_formula_injection_neutralization_preserves_negative_floats() -> None:
    evil_overlay = {
        "constructs": [
            {
                "well": "=A1",
                "construct_id": "@SUM(1+1)*cmd|' /C calc'!A0",
                "overall_qc": "WARN",
                "kd_nm": 4.89,
                "k_on_m_inv_s_inv": 4.5e5,
                "k_off_s_inv": 2.2e-3,
                "k_off_identifiable": True,
                "tm_c": 51.4,
                "t_onset_c": 41.2,
                "delta_tm_c": -11.1,
                "xc50_metric": "IC50",
                "xc50_nm": 12.0,
                "hill_slope": -1.15,
                "fdr_q_value": 0.001,
                "fdr_pass": True,
                "monomer_pct": 97.4,
                "hmw_pct": 1.8,
                "lmw_pct": 0.8,
                "predicted_kd_nm": 5.0,
                "predicted_tm_c": 53.0,
                "qc_alarms": ["+EVIL_ALARM"],
            }
        ]
    }
    csv_text = render_summary_csv(evil_overlay)
    lines = csv_text.strip().splitlines()
    assert len(lines) == 2
    row = lines[1]
    assert "'=A1" in row
    assert "'@SUM" in row
    assert "'+EVIL_ALARM" in row
    # Negative floats MUST NOT be prefixed with apostrophe
    assert ",-11.1," in row
    assert ",-1.15," in row
