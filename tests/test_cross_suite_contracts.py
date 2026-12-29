"""Read-only cross-suite contract tests verifying SeqClone (v1 & v2) -> AssayLink -> FigMOL overlay integrity.

Strictly read-only with respect to sister repositories (never writes outside `tmp_path`).
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from assaylink.bridge.handoff import (
    FigMolWetlabOverlayModel,
    parse_seqclone_plate_map,
    render_summary_csv,
)
from assaylink.engine import AssayLinkEngine

SEQCLONE_SRC = Path(__file__).resolve().parents[2] / "seqclone" / "src"


def test_seqclone_v2_multiplate_and_round2_figmol_overlay_contract(tmp_path: Path) -> None:
    """Verify AssayLink cleanly ingests SeqClone's `seqclone_plate_map_v2` multi-plate & single-plate contracts."""
    # Construct canonical v2 payload (matching seqclone.science.vendor_order.build_plate_order)
    v2_payload = {
        "schema": "seqclone_plate_map_v2",
        "plate_format": 96,
        "fill_order": "row",
        "plate_name": "Campaign_R2",
        "num_plates": 2,
        "vector_name": "pET-28a(+)",
        "wells": {
            "Campaign_R2_P01:A1": {
                "plate": "Campaign_R2_P01",
                "well": "A1",
                "construct_id": "Var_MTL_HighKon",
                "raw_id": "Var_MTL_HighKon",
                "protein_sequence": "EVQLVESGGGLVQPGGSLRLSCAAS",
                "cds_bp": 357,
                "order_fragment_bp": 412,
                "vector_name": "pET-28a(+)",
                "host": "e_coli",
                "cai_score": 0.89,
                "gc_pct": 52.4,
                "orf_verified": True,
                "complexity_tier": "STANDARD",
                "predicted_kd_nm": 2.2,
                "mutations": ["B:Y52W"],
            },
            "Campaign_R2_P01:A2": {
                "plate": "Campaign_R2_P01",
                "well": "A2",
                "construct_id": "mAb_Lead_IgG1",
                "protein_sequence": "EVQLVESGGGLVQPGGSLRLSCAAS",
                "cds_bp": 690,
                "vector_name": "pcDNA3.4",
                "host": "cho",
                "orf_verified": True,
                "complexity_tier": "STANDARD",
                "predicted_tm_c": 65.0,
                "mutations": ["B:A33V"],
            },
            "Campaign_R2_P02:A1": {
                "plate": "Campaign_R2_P02",
                "well": "A1",
                "construct_id": "Var_Hook_Prozone",
                "protein_sequence": "EVQLVESGGGLVQPGGSLRLSCAAS",
                "cds_bp": 360,
                "vector_name": "pET-28a(+)",
                "host": "e_coli",
                "orf_verified": True,
                "complexity_tier": "COMPLEX",
            },
        },
    }

    parsed = parse_seqclone_plate_map(v2_payload)
    assert parsed["schema"] == "seqclone_plate_map_v2"
    assert len(parsed["wells"]) == 3
    assert "Campaign_R2_P01:A1" in parsed["wells"]
    assert "Campaign_R2_P02:A1" in parsed["wells"]

    eng = AssayLinkEngine()
    eng.load_plate_map(v2_payload)
    eng.run_spr(text=eng.load_sample_text("sample_spr_mtl_transport.csv"), model_selection="auto")
    eng.run_thermal(text=eng.load_sample_text("sample_nanodsf_mab_dual_tm_tagg.csv"))
    eng.run_dose_response(text=eng.load_sample_text("sample_elisa_hook_effect.csv"))
    eng.run_sec(text=eng.load_sample_text("sample_sec_monomer_batch.csv"), void_volume_x=8.3)

    exported = eng.export_bridge_files(output_dir=tmp_path, stem="r2_contract")
    overlay_dict = json.loads(Path(exported["wetlab_overlay_json"]).read_text(encoding="utf-8"))
    # Strict Pydantic model round-trip validation (extra="forbid"!)
    model = FigMolWetlabOverlayModel.model_validate(overlay_dict)
    assert model.schema_id == "assaylink.figmol_wetlab_overlay.v1"

    by_id = {c["construct_id"]: c for c in overlay_dict["constructs"]}
    assert by_id["Var_MTL_HighKon"]["spr_recommended_model"] == "mass_transport_limited"
    assert by_id["Var_MTL_HighKon"]["spr_damkohler_number"] > 5.0
    assert by_id["Var_MTL_HighKon"]["orf_verified"] is True
    assert by_id["mAb_Lead_IgG1"]["tm2_c"] is not None
    assert by_id["mAb_Lead_IgG1"]["t_agg_c"] is not None
    assert by_id["Var_Hook_Prozone"]["hook_effect_detected"] is True
    assert by_id["Var_Hook_Prozone"]["lack_of_fit_p"] is not None

    # Validate FigMOL drop-in `assay_link.json` sidecar matches batch_triage.py schema
    sidecar_path = Path(exported["figmol_sidecar_json"])
    assert sidecar_path.is_file() and sidecar_path.name == "assay_link.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["schema"] == "assaylink.figmol_sidecar.v1"
    sc_by_id = {a["candidate_id"]: a for a in sidecar["assays"]}
    assert sc_by_id["Var_MTL_HighKon"]["spr_model"] == "mass_transport_limited"
    assert sc_by_id["mAb_Lead_IgG1"]["tm_c"] is not None and sc_by_id["mAb_Lead_IgG1"]["tm2_c"] is not None

    # Validate SVG, safe CSV, and updated Round 2 methods.txt
    svg_txt = Path(exported["calibration_scatter_svg"]).read_text(encoding="utf-8")
    assert ET.fromstring(svg_txt).tag.endswith("svg")
    csv_txt = render_summary_csv(overlay_dict)
    assert "plate,well," in csv_txt
    assert "spr_recommended_model" in csv_txt and "spr_damkohler_number" in csv_txt
    assert "tm2_c" in csv_txt and "t_agg_c" in csv_txt and "hook_effect_detected" in csv_txt
    methods_txt = Path(exported["methods_txt"]).read_text(encoding="utf-8")
    assert "Mass-Transport-Limited" in methods_txt and "Lambert-W" in methods_txt
    assert "T_agg" in methods_txt and "Lack-of-Fit" in methods_txt and "seqclone_plate_map_v2" in methods_txt


def test_multiplate_shared_well_a1_does_not_corrupt_plate1_and_rejects_bad_types() -> None:
    """P0 regression: Plate 2 A1 assay result MUST attach to Plate 2 construct, never overwrite Plate 1 A1!"""
    import pytest

    from assaylink.bridge.handoff import build_figmol_wetlab_overlay

    v2_two_plates = {
        "schema": "seqclone_plate_map_v2",
        "plate_format": 96,
        "plate_name": "DualPlate",
        "wells": {
            "P01:A1": {"plate": "P01", "well": "A1", "construct_id": "Plate1_Var"},
            "P02:A1": {"plate": "P02", "well": "A1", "construct_id": "Plate2_Var"},
        },
    }
    parsed = parse_seqclone_plate_map(v2_two_plates)
    assert parsed["num_plates"] == 2

    elisa_mock = {
        "samples": [
            {
                "sample_id": "Plate2_Var",
                "well": "A1",
                "metric_name": "IC50",
                "xc50_nm": 4.2,
                "xc50_ci95_nm": [3.5, 5.0],
                "hill_slope": -1.1,
                "statistics": {"q_value_bh": 0.001, "fdr_pass": True, "lack_of_fit_p": 0.4},
                "hook_effect": {"detected": False},
                "qc_status": "PASS",
                "qc_alarms": [],
            }
        ]
    }
    overlay = build_figmol_wetlab_overlay(plate_map=parsed, dose_response_fit=elisa_mock)
    by_id = {c["construct_id"]: c for c in overlay["constructs"]}
    assert by_id["Plate1_Var"]["xc50_nm"] is None
    assert by_id["Plate2_Var"]["xc50_nm"] == pytest.approx(4.2, abs=1e-4)
    assert by_id["Plate2_Var"]["plate"] == "P02"

    # Reject bool-for-number and SAME-PLATE duplicate construct_id, while supporting multi-plate replicates & float/str cds_bp!
    with pytest.raises(ValueError, match="Duplicate construct_id"):
        parse_seqclone_plate_map(
            {
                "schema": "seqclone_plate_map_v2",
                "plate_format": 96,
                "wells": {
                    "P01:A1": {"plate": "P01", "well": "A1", "construct_id": "SameID"},
                    "P01:A2": {"plate": "P01", "well": "A2", "construct_id": "SameID"},
                },
            }
        )
    # Cross-plate positive-control replicates (e.g. WT_Ctrl on P01:A1 & P02:A1) + float/string cds_bp preserved cleanly!
    rep_parsed = parse_seqclone_plate_map(
        {
            "schema": "seqclone_plate_map_v2",
            "plate_format": 96,
            "wells": {
                "P01:A1": {"plate": "P01", "well": "A1", "construct_id": "WT_Ctrl", "cds_bp": 1206.0},
                "P02:A1": {"plate": "P02", "well": "A1", "construct_id": "WT_Ctrl", "cds_bp": "360"},
            },
        }
    )
    assert rep_parsed["wells"]["P01:A1"]["cds_bp"] == 1206
    assert rep_parsed["wells"]["P02:A1"]["cds_bp"] == 360
    rep_ov = build_figmol_wetlab_overlay(plate_map=rep_parsed)
    assert rep_ov["construct_count"] == 2
    assert {c["plate"] for c in rep_ov["constructs"]} == {"P01", "P02"}
    with pytest.raises(ValueError, match="Boolean value"):
        parse_seqclone_plate_map(
            {
                "schema": "seqclone_plate_map_v1",
                "plate_format": 96,
                "wells": {"A1": {"well": "A1", "construct_id": "BoolTrap", "predicted_kd_nm": True}},
            }
        )


def test_live_readonly_seqclone_plate_map_interoperability() -> None:
    """When sibling `seqclone` repo is present locally, verify live read-only `build_plate_order` -> AssayLink ingestion."""
    if not (SEQCLONE_SRC / "seqclone" / "science" / "vendor_order.py").is_file():
        return

    added = False
    if str(SEQCLONE_SRC) not in sys.path:
        sys.path.insert(0, str(SEQCLONE_SRC))
        added = True
    try:
        from seqclone.science.vendor_order import build_plate_order  # type: ignore[import-not-found]

        # Generate a live 100-construct 2-plate SeqClone order in memory (strictly read-only, zero disk writes!)
        base_dna = ("ATGGCCCTGCTGCTGACCGCCGCCTTTGGCAGCCAGGTGGTGCTGAAAGGCGATACCGGCAAAGTGGTGGTG" * 5)[:360]
        constructs = [
            {
                "id": f"Binder_{i:03d}",
                "order_fragment_dna": base_dna,
                "cds_dna": base_dna,
                "protein_sequence": "MALLLTAAFGSQVVLKGDTGKV",
                "orf_verified": True,
            }
            for i in range(1, 101)
        ]
        order = build_plate_order(constructs, plate_format=96, vendor="twist", plate_name="LiveSC", strict=True)
        parsed = parse_seqclone_plate_map(order)
        assert parsed["schema"] in ("seqclone_plate_map_v1", "seqclone_plate_map_v2")
        assert len(parsed["wells"]) == 100
        assert parsed["plate_format"] == 96
    finally:
        if added and str(SEQCLONE_SRC) in sys.path:
            sys.path.remove(str(SEQCLONE_SRC))
