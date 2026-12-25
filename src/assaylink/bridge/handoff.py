"""Dry-Wet Closed-Loop Bridge connecting SeqClone 96/384-well plates to FigMOL 3D Wet-Lab Overlays.

Interoperability & Schema Contract:
  - Strictly validates `seqclone_plate_map_v1` JSON (`plate_format in {96, 384}`, valid well coordinates,
    duplicate collision rejection, required construct_id).
  - Performs well-first, construct-ID-second joins across ALL four modalities (SPR/BLI, nanoDSF, 4PL ELISA, SEC).
  - Suppresses unidentifiable SPR `kd_nm` point estimates and exports censored `kd_nm_upper_bound` cleanly.
  - Validates the outgoing `assaylink.figmol_wetlab_overlay.v1` payload via a strict Pydantic model before export.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator
from scipy import stats

from assaylink._version import __version__
from assaylink.compiler.svg_plots import render_calibration_svg
from assaylink.security import safe_child_path, sanitize_csv_cell, validate_safe_path, validate_safe_stem

_WELL_RE = re.compile(r"^([A-P])(0?[1-9]|1[0-9]|2[0-4])$")


class FigMolCalibrationPairModel(BaseModel):
    construct_id: str
    well: str | None = None
    measured_source: Literal["kd", "xc50", "tm"]
    predicted: float
    measured: float
    qc_status: str

    @field_validator("predicted", "measured")
    @classmethod
    def _must_be_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError(f"Calibration value must be finite (got {v}).")
        return v


class FigMolCalibrationModel(BaseModel):
    metric: str
    metric_label: str
    n_paired: int = Field(ge=0)
    pearson_r: float | None = None
    spearman_rho: float | None = None
    rmse: float | None = None
    mae: float | None = None
    pairs: list[FigMolCalibrationPairModel]


class FigMolConstructRecordModel(BaseModel):
    construct_id: str = Field(min_length=1)
    well: str | None = None
    protein_sequence: str = ""
    cds_bp: int | None = None
    complexity_tier: str | None = None
    predicted_kd_nm: float | None = None
    predicted_ic50_nm: float | None = None
    predicted_tm_c: float | None = None
    boltz2_affinity_pred: float | None = None
    iptm: float | None = None
    vina_kcal_mol: float | None = None
    mutations: list[str] = Field(default_factory=list)
    chain_id: str = "B"
    kd_nm: float | None = None
    kd_nm_ci95: list[float | None] | None = None
    kd_nm_upper_bound: float | None = None
    k_on_m_inv_s_inv: float | None = None
    k_off_s_inv: float | None = None
    k_off_identifiable: bool = True
    spr_qc: str | None = None
    tm_c: float | None = None
    tm_ci95_c: list[float | None] | None = None
    t_onset_c: float | None = None
    delta_tm_c: float | None = None
    thermal_qc: str | None = None
    xc50_nm: float | None = None
    xc50_ci95_nm: list[float | None] | None = None
    xc50_metric: str | None = None
    hill_slope: float | None = None
    fdr_q_value: float | None = None
    fdr_pass: bool | None = None
    elisa_qc: str | None = None
    monomer_pct: float | None = None
    hmw_pct: float | None = None
    lmw_pct: float | None = None
    sec_qc: str | None = None
    qc_alarms: list[str] = Field(default_factory=list)
    overall_qc: Literal["PASS", "WARN", "FAIL", "UNMEASURED"]

    model_config = {"extra": "forbid"}


class FigMolWetlabOverlayModel(BaseModel):
    schema_id: Literal["assaylink.figmol_wetlab_overlay.v1"] = Field(alias="schema")
    assaylink_version: str
    created_at: str
    plate_name: str
    plate_format: Literal[96, 384]
    target_structure: str | None = None
    construct_count: int = Field(ge=0)
    qc_counts: dict[Literal["PASS", "WARN", "FAIL", "UNMEASURED"], int]
    calibration: FigMolCalibrationModel
    figmol_color_scale: dict[str, str]
    residue_overlays: list[dict[str, Any]]
    constructs: list[FigMolConstructRecordModel]

    model_config = {"populate_by_name": True}


def _normalize_and_validate_well(raw_well: str, plate_format: int) -> str:
    """Validate well coordinate against 96-well (A1..H12) or 384-well (A1..P24) grid."""
    s = str(raw_well).strip().upper()
    m = _WELL_RE.match(s)
    if not m:
        raise ValueError(f"Invalid well coordinate `{raw_well}`; expected A1..H12 (96) or A1..P24 (384).")
    row_ch = m.group(1)
    col_num = int(m.group(2))
    max_row = "H" if plate_format == 96 else "P"
    max_col = 12 if plate_format == 96 else 24
    if row_ch > max_row or col_num < 1 or col_num > max_col:
        raise ValueError(
            f"Well `{raw_well}` is out of bounds for {plate_format}-well plate (A1..{max_row}{max_col})."
        )
    return f"{row_ch}{col_num}"


def parse_seqclone_plate_map(
    payload: str | dict[str, Any] | Path,
    *,
    base_dir: Path | None = None,
    allow_path: bool = False,
) -> dict[str, Any]:
    """Strictly parse and validate a SeqClone `seqclone_plate_map_v1` JSON file, text, or dict."""
    data: dict[str, Any]
    if isinstance(payload, Path):
        if not allow_path:
            raise ValueError("Plate map file paths are only accepted via CLI/MCP; submit inline JSON over HTTP API.")
        safe_p = validate_safe_path(payload, must_exist=True, allowed_suffixes={".json"}, base_dir=base_dir)
        data = json.loads(safe_p.read_text(encoding="utf-8-sig"))
    elif isinstance(payload, str):
        stripped = payload.lstrip()
        if stripped.startswith("{"):
            data = json.loads(stripped)
        else:
            if not allow_path:
                raise ValueError(
                    "Plate map payload must be inline JSON (`{...}`); filesystem paths are rejected on HTTP API."
                )
            safe_p = validate_safe_path(payload, must_exist=True, allowed_suffixes={".json"}, base_dir=base_dir)
            data = json.loads(safe_p.read_text(encoding="utf-8-sig"))
    elif isinstance(payload, dict):
        data = payload
    else:
        raise ValueError("Unsupported plate map input type.")

    if "assaylink_plate_map" in data and isinstance(data["assaylink_plate_map"], dict):
        data = data["assaylink_plate_map"]

    schema_val = str(data.get("schema") or "").strip()
    if schema_val != "seqclone_plate_map_v1":
        raise ValueError(
            f"Unsupported or missing plate map schema `{schema_val}`; expected `seqclone_plate_map_v1`."
        )

    raw_pf = data.get("plate_format")
    if raw_pf not in (96, 384):
        raise ValueError(f"Unsupported plate_format `{raw_pf}`; only 96 or 384 well formats are supported.")
    plate_format = int(raw_pf)

    wells_raw = data.get("wells")
    if not isinstance(wells_raw, dict) or not wells_raw:
        raise ValueError("Plate map JSON must contain a non-empty `wells` dictionary.")

    normalized_wells: dict[str, dict[str, Any]] = {}
    for well_id, entry in wells_raw.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Well entry `{well_id}` must be a JSON object.")
        norm_well = _normalize_and_validate_well(well_id, plate_format)
        if norm_well in normalized_wells:
            raise ValueError(f"Duplicate normalized well coordinate `{norm_well}` in plate map.")
        cid = str(entry.get("construct_id") or entry.get("id") or "").strip()
        if not cid:
            raise ValueError(f"Well `{norm_well}` is missing required `construct_id`.")

        def _opt_finite(key: str, _entry: dict[str, Any] = entry, _well: str = norm_well) -> float | None:
            val = _entry.get(key)
            if val is None or val == "":
                return None
            f = float(val)
            if not math.isfinite(f):
                raise ValueError(f"Non-finite `{key}` value on well `{_well}`: {val!r}")
            return f

        normalized_wells[norm_well] = {
            "well": norm_well,
            "construct_id": cid,
            "protein_sequence": str(entry.get("protein_sequence") or ""),
            "cds_bp": entry.get("cds_bp"),
            "complexity_tier": entry.get("complexity_tier"),
            "predicted_kd_nm": _opt_finite("predicted_kd_nm"),
            "predicted_ic50_nm": _opt_finite("predicted_ic50_nm"),
            "predicted_tm_c": _opt_finite("predicted_tm_c"),
            "boltz2_affinity_pred": _opt_finite("boltz2_affinity_pred"),
            "iptm": _opt_finite("iptm"),
            "vina_kcal_mol": _opt_finite("vina_kcal_mol"),
            "mutations": list(entry.get("mutations") or []),
            "chain_id": str(entry.get("chain_id") or "B"),
        }

    return {
        "schema": "seqclone_plate_map_v1",
        "plate_format": plate_format,
        "plate_name": str(data.get("plate_name") or "Plate_01"),
        "target_structure": data.get("target_structure"),
        "wells": normalized_wells,
    }


def _severity_merge(statuses: list[str]) -> Literal["PASS", "WARN", "FAIL", "UNMEASURED"]:
    clean = [s for s in statuses if s in ("PASS", "WARN", "FAIL")]
    if not clean:
        return "UNMEASURED"
    if "FAIL" in clean:
        return "FAIL"
    if "WARN" in clean:
        return "WARN"
    return "PASS"


def _compute_calibration(constructs: list[dict[str, Any]], metric: str = "auto") -> dict[str, Any]:
    """Compute Predicted vs Measured calibration strictly within a single physical modality (never pool K_D & IC50!)."""

    def _pred_affinity_log(c: dict[str, Any], prefer_ic50: bool = False) -> float | None:
        pred_nm = (
            (c.get("predicted_ic50_nm") or c.get("predicted_kd_nm"))
            if prefer_ic50
            else (c.get("predicted_kd_nm") or c.get("predicted_ic50_nm"))
        )
        if pred_nm is not None and float(pred_nm) > 0:
            return 9.0 - math.log10(float(pred_nm))
        if c.get("boltz2_affinity_pred") is not None:
            return 6.0 - float(c["boltz2_affinity_pred"])
        return None

    def _collect_kd() -> list[dict[str, Any]]:
        out = []
        for c in constructs:
            pred_log = _pred_affinity_log(c, prefer_ic50=False)
            meas_nm = c.get("kd_nm") if c.get("k_off_identifiable", True) else None
            if meas_nm is not None and float(meas_nm) > 0 and pred_log is not None:
                out.append(
                    {
                        "construct_id": c["construct_id"],
                        "well": c.get("well"),
                        "measured_source": "kd",
                        "predicted": round(pred_log, 4),
                        "measured": round(9.0 - math.log10(float(meas_nm)), 4),
                        "qc_status": c["overall_qc"],
                    }
                )
        return out

    def _collect_xc50() -> list[dict[str, Any]]:
        out = []
        for c in constructs:
            pred_log = _pred_affinity_log(c, prefer_ic50=True)
            meas_nm = c.get("xc50_nm") if c.get("fdr_pass", True) else None
            if meas_nm is not None and float(meas_nm) > 0 and pred_log is not None:
                out.append(
                    {
                        "construct_id": c["construct_id"],
                        "well": c.get("well"),
                        "measured_source": "xc50",
                        "predicted": round(pred_log, 4),
                        "measured": round(9.0 - math.log10(float(meas_nm)), 4),
                        "qc_status": c["overall_qc"],
                    }
                )
        return out

    def _collect_tm() -> list[dict[str, Any]]:
        out = []
        for c in constructs:
            if c.get("predicted_tm_c") is not None and c.get("tm_c") is not None:
                out.append(
                    {
                        "construct_id": c["construct_id"],
                        "well": c.get("well"),
                        "measured_source": "tm",
                        "predicted": round(float(c["predicted_tm_c"]), 3),
                        "measured": round(float(c["tm_c"]), 3),
                        "qc_status": c["overall_qc"],
                    }
                )
        return out

    chosen_metric = metric
    if chosen_metric == "tm":
        pairs = _collect_tm()
        chosen_label = "T_m (°C)"
    elif chosen_metric == "kd":
        pairs = _collect_kd()
        chosen_label = "pK_D (-log10 M, SPR/BLI)"
    elif chosen_metric == "xc50":
        pairs = _collect_xc50()
        chosen_label = "pIC_50 / pEC_50 (-log10 M, 4PL)"
    else:
        # `auto` or legacy `potency`: pick the single purest physical series with most paired points (never mix K_D + IC50!)
        kd_p = _collect_kd()
        xc_p = _collect_xc50()
        tm_p = _collect_tm()
        if chosen_metric == "potency":
            if len(xc_p) >= len(kd_p) and len(xc_p) >= 2:
                pairs, chosen_metric, chosen_label = xc_p, "xc50", "pIC_50 / pEC_50 (-log10 M, 4PL)"
            elif kd_p:
                pairs, chosen_metric, chosen_label = kd_p, "kd", "pK_D (-log10 M, SPR/BLI)"
            else:
                pairs, chosen_metric, chosen_label = xc_p, "xc50", "pIC_50 / pEC_50 (-log10 M, 4PL)"
        else:
            candidates = [
                ("xc50", "pIC_50 / pEC_50 (-log10 M, 4PL)", xc_p),
                ("kd", "pK_D (-log10 M, SPR/BLI)", kd_p),
                ("tm", "T_m (°C)", tm_p),
            ]
            chosen_metric, chosen_label, pairs = max(candidates, key=lambda item: len(item[2]))

    pearson_r = spearman_rho = rmse = mae = None
    if len(pairs) >= 2:
        x = np.array([p["predicted"] for p in pairs], dtype=float)
        y = np.array([p["measured"] for p in pairs], dtype=float)
        rmse = float(np.sqrt(np.mean((y - x) ** 2)))
        mae = float(np.mean(np.abs(y - x)))
        if float(np.std(x)) > 1e-12 and float(np.std(y)) > 1e-12:
            r_val = float(stats.pearsonr(x, y).statistic)
            rho_val = float(stats.spearmanr(x, y).statistic)
            pearson_r = round(r_val, 4) if np.isfinite(r_val) else None
            spearman_rho = round(rho_val, 4) if np.isfinite(rho_val) else None

    return {
        "metric": chosen_metric,
        "metric_label": chosen_label,
        "n_paired": len(pairs),
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "rmse": round(rmse, 4) if rmse is not None else None,
        "mae": round(mae, 4) if mae is not None else None,
        "pairs": pairs,
    }


def _extract_residue_overlays(constructs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    wt_cand = next((c for c in constructs if "wt" in c["construct_id"].lower()), None)
    wt_tm = wt_cand.get("tm_c") if wt_cand else None
    wt_pkd = (
        (9.0 - math.log10(float(wt_cand["kd_nm"])))
        if (wt_cand and wt_cand.get("kd_nm") and wt_cand.get("k_off_identifiable", True) and float(wt_cand["kd_nm"]) > 0)
        else None
    )
    wt_pic50 = (
        (9.0 - math.log10(float(wt_cand["xc50_nm"])))
        if (wt_cand and wt_cand.get("xc50_nm") and wt_cand.get("fdr_pass", True) and float(wt_cand["xc50_nm"]) > 0)
        else None
    )

    overlays: list[dict[str, Any]] = []
    for c in constructs:
        muts = c.get("mutations") or []
        if not isinstance(muts, list) or not muts:
            continue
        cur_pkd = (
            (9.0 - math.log10(float(c["kd_nm"])))
            if (c.get("kd_nm") and c.get("k_off_identifiable", True) and float(c["kd_nm"]) > 0)
            else None
        )
        cur_pic50 = (
            (9.0 - math.log10(float(c["xc50_nm"])))
            if (c.get("xc50_nm") and c.get("fdr_pass", True) and float(c["xc50_nm"]) > 0)
            else None
        )
        delta_pkd = round(cur_pkd - wt_pkd, 3) if (cur_pkd is not None and wt_pkd is not None) else None
        delta_pic50 = round(cur_pic50 - wt_pic50, 3) if (cur_pic50 is not None and wt_pic50 is not None) else None
        delta_tm = round(float(c["tm_c"]) - float(wt_tm), 3) if (c.get("tm_c") is not None and wt_tm is not None) else None
        for mut in muts:
            text = str(mut).strip()
            chain = str(c.get("chain_id") or "B")
            if ":" in text:
                chain, text = text.split(":", 1)
            digits = "".join(ch for ch in text if ch.isdigit())
            if not digits:
                continue
            overlays.append(
                {
                    "chain": chain.strip(),
                    "residue_seq": int(digits),
                    "mutation": text,
                    "construct_id": c["construct_id"],
                    "well": c.get("well"),
                    "delta_pkd": delta_pkd,
                    "delta_pic50": delta_pic50,
                    "delta_tm_c": delta_tm,
                    "monomer_pct": c.get("monomer_pct"),
                    "qc_status": c["overall_qc"],
                }
            )
    return overlays


def _blank_construct(cid: str, well: str | None) -> dict[str, Any]:
    return {
        "construct_id": cid,
        "well": well,
        "protein_sequence": "",
        "cds_bp": None,
        "complexity_tier": None,
        "predicted_kd_nm": None,
        "predicted_ic50_nm": None,
        "predicted_tm_c": None,
        "boltz2_affinity_pred": None,
        "iptm": None,
        "vina_kcal_mol": None,
        "mutations": [],
        "chain_id": "B",
        "kd_nm": None,
        "kd_nm_ci95": None,
        "kd_nm_upper_bound": None,
        "k_on_m_inv_s_inv": None,
        "k_off_s_inv": None,
        "k_off_identifiable": True,
        "spr_qc": None,
        "tm_c": None,
        "tm_ci95_c": None,
        "t_onset_c": None,
        "delta_tm_c": None,
        "thermal_qc": None,
        "xc50_nm": None,
        "xc50_ci95_nm": None,
        "xc50_metric": None,
        "hill_slope": None,
        "fdr_q_value": None,
        "fdr_pass": None,
        "elisa_qc": None,
        "monomer_pct": None,
        "hmw_pct": None,
        "lmw_pct": None,
        "sec_qc": None,
        "qc_alarms": [],
        "overall_qc": "UNMEASURED",
    }


def build_figmol_wetlab_overlay(
    *,
    plate_map: dict[str, Any] | None = None,
    kinetics_fits: list[dict[str, Any]] | None = None,
    thermal_fit: dict[str, Any] | None = None,
    dose_response_fit: dict[str, Any] | None = None,
    sec_fit: dict[str, Any] | None = None,
    calibration_metric: str = "auto",
) -> dict[str, Any]:
    """Join SeqClone plate coordinates with fitted wet-lab assays and validate via FigMolWetlabOverlayModel."""
    by_construct: dict[str, dict[str, Any]] = {}
    well_to_cid: dict[str, str] = {}
    plate_fmt = 96

    if plate_map:
        plate_fmt = 384 if int(plate_map.get("plate_format") or 96) == 384 else 96
        for well_id, w in (plate_map.get("wells") or {}).items():
            norm_w = str(well_id).strip().upper()
            cid = str(w["construct_id"])
            well_to_cid[norm_w] = cid
            rec = _blank_construct(cid, norm_w)
            rec.update(
                {
                    "protein_sequence": w.get("protein_sequence", ""),
                    "cds_bp": w.get("cds_bp"),
                    "complexity_tier": w.get("complexity_tier"),
                    "predicted_kd_nm": w.get("predicted_kd_nm"),
                    "predicted_ic50_nm": w.get("predicted_ic50_nm"),
                    "predicted_tm_c": w.get("predicted_tm_c"),
                    "boltz2_affinity_pred": w.get("boltz2_affinity_pred"),
                    "iptm": w.get("iptm"),
                    "vina_kcal_mol": w.get("vina_kcal_mol"),
                    "mutations": list(w.get("mutations") or []),
                    "chain_id": str(w.get("chain_id") or "B"),
                }
            )
            by_construct[cid] = rec

    def _resolve_record(sample_id: str, well: str | None = None) -> dict[str, Any]:
        """Well-first, exact construct_id second, case-insensitive third join."""
        sid = str(sample_id).strip()
        w_norm = str(well).strip().upper() if well else None
        if w_norm and w_norm in well_to_cid:
            return by_construct[well_to_cid[w_norm]]
        if sid in by_construct:
            return by_construct[sid]
        # Also allow sample_id itself to be a well coordinate (e.g. "A1")
        if sid.upper() in well_to_cid:
            return by_construct[well_to_cid[sid.upper()]]
        low = sid.lower()
        for existing_id, rec in by_construct.items():
            if existing_id.lower() == low:
                return rec
        rec = _blank_construct(sid, w_norm)
        by_construct[sid] = rec
        if w_norm:
            well_to_cid[w_norm] = sid
        return rec

    for kf in kinetics_fits or []:
        rec = _resolve_record(str(kf.get("sample_id") or "SPR_Sample"), well=kf.get("well"))
        p = kf.get("parameters") or {}
        ident = bool(p.get("k_off_identifiable", True))
        rec["k_off_identifiable"] = ident
        if ident and p.get("kd_nm") is not None:
            rec["kd_nm"] = round(float(p["kd_nm"]), 4)
            rec["kd_nm_ci95"] = p.get("kd_nm_ci95")
            rec["kd_nm_upper_bound"] = None
            rec["k_off_s_inv"] = p.get("k_off_s_inv")
        else:
            rec["kd_nm"] = None
            rec["kd_nm_ci95"] = None
            rec["kd_nm_upper_bound"] = (
                round(float(p["kd_nm_upper_bound"]), 4) if p.get("kd_nm_upper_bound") is not None else None
            )
            rec["k_off_s_inv"] = None
        rec["k_on_m_inv_s_inv"] = p.get("k_on_m_inv_s_inv")
        rec["spr_qc"] = kf.get("qc_status")
        for al in kf.get("qc_alarms") or []:
            if al.get("severity") in ("WARN", "FAIL"):
                rec["qc_alarms"].append(f"SPR:{al['code']}")

    if thermal_fit:
        for s in thermal_fit.get("samples") or []:
            rec = _resolve_record(s["sample_id"], well=s.get("well"))
            rec["tm_c"] = s["tm_c"]
            rec["tm_ci95_c"] = s["tm_ci95_c"]
            rec["t_onset_c"] = s["t_onset_c"]
            rec["delta_tm_c"] = s.get("delta_tm_c")
            rec["thermal_qc"] = s["qc_status"]
            for al in s.get("qc_alarms") or []:
                if al.get("severity") in ("WARN", "FAIL"):
                    rec["qc_alarms"].append(f"DSF:{al['code']}")

    if dose_response_fit:
        for s in dose_response_fit.get("samples") or []:
            rec = _resolve_record(s["sample_id"], well=s.get("well"))
            fdr_ok = bool(s["statistics"]["fdr_pass"])
            rec["xc50_nm"] = round(float(s["xc50_nm"]), 4) if fdr_ok else None
            rec["xc50_ci95_nm"] = s["xc50_ci95_nm"] if fdr_ok else None
            rec["xc50_metric"] = s["metric_name"]
            rec["hill_slope"] = s["hill_slope"] if fdr_ok else None
            rec["fdr_q_value"] = s["statistics"]["q_value_bh"]
            rec["fdr_pass"] = fdr_ok
            rec["elisa_qc"] = s["qc_status"]
            for al in s.get("qc_alarms") or []:
                if al.get("severity") in ("WARN", "FAIL"):
                    rec["qc_alarms"].append(f"4PL:{al['code']}")

    if sec_fit:
        for s in sec_fit.get("samples") or []:
            rec = _resolve_record(s["sample_id"], well=s.get("well"))
            sm = s["summary"]
            rec["monomer_pct"] = sm["monomer_pct"]
            rec["hmw_pct"] = sm["hmw_pct"]
            rec["lmw_pct"] = sm["lmw_pct"]
            rec["sec_qc"] = s["qc_status"]
            for al in s.get("qc_alarms") or []:
                if al.get("severity") in ("WARN", "FAIL"):
                    rec["qc_alarms"].append(f"SEC:{al['code']}")

    constructs = list(by_construct.values())
    for c in constructs:
        c["overall_qc"] = _severity_merge(
            [s for s in (c["spr_qc"], c["thermal_qc"], c["elisa_qc"], c["sec_qc"]) if s is not None]
        )

    calibration = _compute_calibration(constructs, metric=calibration_metric)
    residue_overlays = _extract_residue_overlays(constructs)

    raw_overlay = {
        "schema": "assaylink.figmol_wetlab_overlay.v1",
        "assaylink_version": __version__,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "plate_name": plate_map.get("plate_name") if plate_map else "Unplated_Assay_Batch",
        "plate_format": plate_fmt,
        "target_structure": plate_map.get("target_structure") if plate_map else None,
        "construct_count": len(constructs),
        "qc_counts": {
            "PASS": sum(1 for c in constructs if c["overall_qc"] == "PASS"),
            "WARN": sum(1 for c in constructs if c["overall_qc"] == "WARN"),
            "FAIL": sum(1 for c in constructs if c["overall_qc"] == "FAIL"),
            "UNMEASURED": sum(1 for c in constructs if c["overall_qc"] == "UNMEASURED"),
        },
        "calibration": calibration,
        "figmol_color_scale": {
            "primary_metric": calibration["metric"],
            "palette": "viridis_teal_diverging",
            "pass_color": "#059669",
            "warn_color": "#D97706",
            "fail_color": "#DC2626",
        },
        "residue_overlays": residue_overlays,
        "constructs": constructs,
    }
    # Strictly validate outgoing contract before returning or writing!
    validated = FigMolWetlabOverlayModel.model_validate(raw_overlay)
    return validated.model_dump(by_alias=True)


def render_summary_csv(overlay: dict[str, Any]) -> str:
    """Export formula-injection-safe CSV summary table covering all four assay modalities and QC flags."""
    cols = [
        "well",
        "construct_id",
        "overall_qc",
        "kd_nm",
        "kd_nm_upper_bound",
        "k_on_m_inv_s_inv",
        "k_off_s_inv",
        "k_off_identifiable",
        "tm_c",
        "t_onset_c",
        "delta_tm_c",
        "xc50_metric",
        "xc50_nm",
        "hill_slope",
        "fdr_q_value",
        "fdr_pass",
        "monomer_pct",
        "hmw_pct",
        "lmw_pct",
        "predicted_kd_nm",
        "predicted_tm_c",
        "qc_alarms",
    ]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(cols)
    for c in overlay.get("constructs") or []:
        row = []
        for col in cols:
            val = c.get(col)
            if col == "qc_alarms":
                val = "; ".join(val or [])
            row.append(sanitize_csv_cell(val))
        writer.writerow(row)
    return buf.getvalue()


def render_methods_txt(overlay: dict[str, Any]) -> str:
    """Generate a reproducible academic Methods paragraph disclosing clean-room SciPy/lmfit algorithms & QC rules."""
    cal = overlay.get("calibration") or {}
    r_txt = (
        f"Pearson r = {cal['pearson_r']:.3f}, Spearman ρ = {cal['spearman_rho']:.3f}, RMSE = {cal['rmse']:.3f}"
        if cal.get("pearson_r") is not None
        else "calibration statistics computed where paired predictions were supplied"
    )
    return (
        f"Biophysical Data Analysis and Dry-Wet Calibration (AssayLink v{__version__})\n"
        "=======================================================================\n"
        f"Generated: {overlay.get('created_at')}\n"
        f"Plate / Batch: {overlay.get('plate_name')} ({overlay.get('construct_count')} constructs)\n\n"
        "Methods:\n"
        f"All wet-lab biophysical characterization curves were processed locally using AssayLink v{__version__} "
        "(MIT License; clean-room SciPy and lmfit implementation with zero GPL or proprietary binary dependencies). "
        "Open tabular instrument exports (CSV/TSV/XLSX) and Allotrope Simple Model (ASM) JSON datasets were ingested directly.\n\n"
        "1. SPR / BLI Kinetics: Multi-concentration sensorgrams were fitted globally to an exact 1:1 Langmuir "
        "association-dissociation model with a shared R_max parameter via nonlinear least squares in log10(k_on), "
        "log10(k_off), and R_max space (lmfit trust-region reflective followed by Levenberg-Marquardt polishing). "
        "95% confidence intervals were derived from the parameter covariance matrix and Student-t distribution, "
        "propagating Cov(log10 k_on, log10 k_off) into K_D = k_off / k_on (suppressed whenever parameters hit bounds "
        "or fail identifiability). Automated kinetic QC enforced the 5% dissociation-decay rule across qualifying "
        "curves (reporting only censored upper bounds on k_off and K_D when decay < 5%), variable-projection "
        "local-R_max dispersion (<= 1.25x), surface overload thresholds, two-sided K_D concentration bracketing "
        "(min <= 0.5x K_D and max >= 2x K_D), and baseline drift checks.\n\n"
        "2. nanoDSF / DSF Thermal Stability: Dual-wavelength fluorescence ratios (F350/F330) were smoothed with a "
        "Savitzky-Golay filter to extract model-free dR/dT melting peaks and fitted to a sloping-baseline two-state "
        "Boltzmann unfolding model to obtain T_m, T_onset (1% unfolded fraction), and 95% confidence intervals.\n\n"
        "3. ELISA / Cell-Viability Dose-Response: Titration curves were fitted to a 4-parameter logistic (4PL) "
        "model parameterized with non-negative span (top = bottom + span) in log10 concentration space to yield "
        "IC50/EC50, Hill slope, and Top/Bottom asymptotes with 95% CIs. Curve significance against a flat null model "
        "was evaluated via nested F-test with multi-variant Benjamini-Hochberg FDR correction (q < 0.05).\n\n"
        "4. SEC-HPLC Purity: UV280 chromatograms underwent Asymmetric Least Squares (AsLS) baseline correction, "
        "automated peak detection, and valley-to-valley perpendicular-drop trapezoidal integration (clamped at "
        "salt_cutoff_x) to quantify HMW aggregate, Monomer, and LMW fragment area percentages (normalized to "
        "detected peaks sum, with detected_area_fraction monitored against total chromatogram area >=98%), "
        "alongside USP tailing and fronting/unresolved-shoulder QC.\n\n"
        f"5. Dry-Wet Closed Loop: Plated construct metadata from SeqClone (`seqclone_plate_map_v1`) were joined "
        f"(well-first) with experimental measurements ({r_txt}) and validated against `assaylink.figmol_wetlab_overlay.v1` "
        "for FigMOL 3D structural mapping.\n"
    )


def export_bridge_bundle(
    *,
    output_dir: str | Path,
    overlay: dict[str, Any],
    stem: str = "assaylink",
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Write validated `wetlab_overlay.json`, `calibration_scatter.svg`, `assaylink_summary.csv`, and `methods.txt`."""
    validated = FigMolWetlabOverlayModel.model_validate(overlay).model_dump(by_alias=True)
    out_dir = validate_safe_path(output_dir, allow_dir=True, base_dir=base_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = validate_safe_stem(stem, fallback="assaylink")

    overlay_path = safe_child_path(out_dir, f"{safe_stem}_wetlab_overlay.json")
    csv_path = safe_child_path(out_dir, f"{safe_stem}_summary.csv")
    svg_path = safe_child_path(out_dir, f"{safe_stem}_calibration_scatter.svg")
    methods_path = safe_child_path(out_dir, f"{safe_stem}_methods.txt")

    overlay_path.write_text(json.dumps(validated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    csv_path.write_text(render_summary_csv(validated), encoding="utf-8", newline="\n")
    svg_path.write_text(render_calibration_svg(validated), encoding="utf-8", newline="\n")
    methods_path.write_text(render_methods_txt(validated), encoding="utf-8", newline="\n")

    return {
        "output_dir": str(out_dir),
        "wetlab_overlay_json": str(overlay_path),
        "summary_csv": str(csv_path),
        "calibration_scatter_svg": str(svg_path),
        "methods_txt": str(methods_path),
        "construct_count": validated["construct_count"],
        "qc_counts": validated["qc_counts"],
    }
