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
import logging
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

_logger = logging.getLogger(__name__)
_WELL_RE = re.compile(r"^([A-P])(0?[1-9]|1[0-9]|2[0-4])$")
_MUTATION_SPLIT_RE = re.compile(r"[/,+]+")
_MUTATION_TOKEN_RE = re.compile(r"^(?P<wt>[A-Z])(?P<pos>\d+)(?P<ins>[a-z]?)(?P<mut>[A-Z*])$")


class FigMolCalibrationPairModel(BaseModel):
    construct_id: str
    plate: str | None = None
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
    plate: str | None = None
    protein_sequence: str = ""
    cds_bp: int | None = None
    complexity_tier: str | None = None
    vector_name: str | None = None
    host: str | None = None
    cai_score: float | None = None
    gc_pct: float | None = None
    orf_verified: bool | None = None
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
    kd_nm_replicates: list[float] | None = None
    kd_nm_range: list[float] | None = None
    replicate_n: int | None = None
    k_on_m_inv_s_inv: float | None = None
    k_off_s_inv: float | None = None
    k_off_identifiable: bool = True
    k_off_status: Literal["resolved", "below_limit", "drift", "no_convergence", "unreported"] = "unreported"
    kd_method: Literal["kinetic", "steady_state", "equilibrium", "unreported"] = "unreported"
    kd_by_method: dict[str, dict[str, Any]] | None = None
    censor_reason: str | None = None
    spr_recommended_model: str | None = None
    spr_damkohler_number: float | None = None
    spr_qc: str | None = None
    tm_c: float | None = None
    tm_ci95_c: list[float | None] | None = None
    tm2_c: float | None = None
    t_onset_c: float | None = None
    t_agg_c: float | None = None
    delta_tm_c: float | None = None
    thermal_qc: str | None = None
    xc50_nm: float | None = None
    xc50_ci95_nm: list[float | None] | None = None
    xc50_metric: str | None = None
    hill_slope: float | None = None
    fdr_q_value: float | None = None
    fdr_pass: bool | None = None
    lack_of_fit_p: float | None = None
    hook_effect_detected: bool | None = None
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
    mutation_warnings: list[dict[str, str]] = Field(default_factory=list)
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
    if schema_val not in ("seqclone_plate_map_v1", "seqclone_plate_map_v2"):
        raise ValueError(
            f"Unsupported or missing plate map schema `{schema_val}`; expected `seqclone_plate_map_v1` or `seqclone_plate_map_v2`."
        )

    raw_pf = data.get("plate_format")
    if raw_pf not in (96, 384):
        raise ValueError(f"Unsupported plate_format `{raw_pf}`; only 96 or 384 well formats are supported.")
    plate_format = int(raw_pf)

    wells_raw = data.get("wells")
    if not isinstance(wells_raw, dict) or not wells_raw:
        raise ValueError("Plate map JSON must contain a non-empty `wells` dictionary.")

    default_plate_name = str(data.get("plate_name") or "Plate_01")
    normalized_wells: dict[str, dict[str, Any]] = {}
    seen_ci_keys: set[str] = set()
    seen_construct_ids: dict[str, str] = {}
    distinct_plates: set[str] = set()

    for raw_key, entry in wells_raw.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Well entry `{raw_key}` must be a JSON object.")
        key_str = str(raw_key).strip()
        if ":" in key_str:
            plate_part, well_part = key_str.rsplit(":", 1)
            norm_well = _normalize_and_validate_well(well_part, plate_format)
            plate_label = str(entry.get("plate") or plate_part.strip() or default_plate_name)
            norm_key = f"{plate_label}:{norm_well}"
        else:
            norm_well = _normalize_and_validate_well(key_str, plate_format)
            plate_label = str(entry.get("plate") or default_plate_name)
            norm_key = norm_well

        ci_key = f"{plate_label.upper()}:{norm_well}"
        if ci_key in seen_ci_keys or norm_key in normalized_wells:
            raise ValueError(f"Duplicate normalized well coordinate `{norm_key}` in plate map.")
        seen_ci_keys.add(ci_key)
        distinct_plates.add(plate_label)

        cid = str(entry.get("construct_id") or entry.get("id") or "").strip()
        if not cid:
            raise ValueError(f"Well `{norm_key}` is missing required `construct_id`.")
        # Scope construct_id uniqueness per plate so multi-plate v2 replicate controls (e.g. WT on P01 & P02) work cleanly
        plate_cid_key = f"{plate_label.upper()}::{cid.lower()}"
        if plate_cid_key in seen_construct_ids:
            raise ValueError(
                f"Duplicate construct_id `{cid}` on plate `{plate_label}` across wells `{seen_construct_ids[plate_cid_key]}` and `{norm_key}`."
            )
        seen_construct_ids[plate_cid_key] = norm_key

        def _opt_finite(key: str, _entry: dict[str, Any] = entry, _well: str = norm_key) -> float | None:
            val = _entry.get(key)
            if val is None or val == "":
                return None
            if isinstance(val, bool):
                raise ValueError(f"Boolean value is not valid for numeric field `{key}` on well `{_well}`.")
            f = float(val)
            if not math.isfinite(f):
                raise ValueError(f"Non-finite `{key}` value on well `{_well}`: {val!r}")
            return f

        raw_cds = entry.get("cds_bp")
        if isinstance(raw_cds, bool):
            raise ValueError(f"Boolean value is not valid for `cds_bp` on well `{norm_key}`.")
        if raw_cds is None or raw_cds == "":
            cds_bp_val: int | None = None
        else:
            f_cds = float(raw_cds)
            if not math.isfinite(f_cds) or f_cds < 0:
                raise ValueError(f"Invalid `cds_bp` value on well `{norm_key}`: {raw_cds!r}")
            cds_bp_val = int(round(f_cds))

        raw_orf = entry.get("orf_verified")
        normalized_wells[norm_key] = {
            "well": norm_well,
            "plate": plate_label,
            "construct_id": cid,
            "protein_sequence": str(entry.get("protein_sequence") or ""),
            "cds_bp": cds_bp_val,
            "complexity_tier": entry.get("complexity_tier"),
            "vector_name": entry.get("vector_name") or data.get("vector_name"),
            "host": entry.get("host"),
            "cai_score": _opt_finite("cai_score"),
            "gc_pct": _opt_finite("gc_pct"),
            "orf_verified": raw_orf if isinstance(raw_orf, bool) else None,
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
        "schema": schema_val,
        "plate_format": plate_format,
        "plate_name": default_plate_name,
        "num_plates": len(distinct_plates),
        "plate_names": sorted(distinct_plates),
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


def _kd_usable_for_downstream(c: dict[str, Any]) -> bool:
    """Return True if construct `kd_nm` is a valid point estimate (steady_state/equilibrium immune to k_off censoring)."""
    val = c.get("kd_nm")
    if val is None or not math.isfinite(float(val)) or float(val) <= 0.0:
        return False
    if c.get("kd_method") in ("steady_state", "equilibrium"):
        return True
    return bool(c.get("k_off_identifiable", True)) and c.get("k_off_status") not in ("below_limit", "drift", "no_convergence")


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
            meas_nm = c.get("kd_nm") if _kd_usable_for_downstream(c) else None
            if meas_nm is not None and float(meas_nm) > 0 and pred_log is not None:
                out.append(
                    {
                        "construct_id": c["construct_id"],
                        "plate": c.get("plate"),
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
                        "plate": c.get("plate"),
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
                        "plate": c.get("plate"),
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


def _extract_residue_overlays(
    constructs: list[dict[str, Any]],
    warnings_out: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    wt_cand = next((c for c in constructs if "wt" in c["construct_id"].lower()), None)
    wt_tm = wt_cand.get("tm_c") if wt_cand else None
    wt_pkd = (
        (9.0 - math.log10(float(wt_cand["kd_nm"])))
        if (wt_cand and _kd_usable_for_downstream(wt_cand))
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
            if _kd_usable_for_downstream(c)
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
        default_chain = str(c.get("chain_id") or "B").strip() or "B"

        def _record_malformed(raw_entry: str, token: str, reason: str, _c: dict[str, Any] = c) -> None:
            _logger.warning(
                "Skipping malformed mutation token %r (from %r) on construct %r: %s",
                token,
                raw_entry,
                _c["construct_id"],
                reason,
            )
            if warnings_out is not None:
                warnings_out.append(
                    {
                        "construct_id": str(_c["construct_id"]),
                        "raw_mutation": raw_entry,
                        "token": token,
                        "reason": reason,
                    }
                )
            alarms = _c.get("qc_alarms")
            if isinstance(alarms, list) and "BRIDGE:MALFORMED_MUTATION" not in alarms:
                alarms.append("BRIDGE:MALFORMED_MUTATION")

        for mut in muts:
            raw_entry = str(mut).strip()
            if not raw_entry:
                continue
            active_chain = default_chain
            for raw_part in _MUTATION_SPLIT_RE.split(raw_entry):
                part = raw_part.strip()
                if not part:
                    _record_malformed(raw_entry, raw_part, "empty_compound_mutation_token")
                    continue
                tok_chain = active_chain
                tok_body = part
                if ":" in part:
                    ch_part, tok_body = part.split(":", 1)
                    ch_part = ch_part.strip()
                    tok_body = tok_body.strip()
                    if not ch_part:
                        _record_malformed(raw_entry, part, "empty_chain_prefix")
                        continue
                    tok_chain = ch_part
                    active_chain = tok_chain
                m = _MUTATION_TOKEN_RE.match(tok_body)
                if m is None:
                    _record_malformed(raw_entry, part, "malformed_mutation_token")
                    continue
                ins_code = m.group("ins") or None
                overlays.append(
                    {
                        "chain": tok_chain,
                        "residue_seq": int(m.group("pos")),
                        "insertion_code": ins_code,
                        "wt_aa": m.group("wt"),
                        "mut_aa": m.group("mut"),
                        "mutation": tok_body,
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
        "plate": None,
        "protein_sequence": "",
        "cds_bp": None,
        "complexity_tier": None,
        "vector_name": None,
        "host": None,
        "cai_score": None,
        "gc_pct": None,
        "orf_verified": None,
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
        "kd_nm_replicates": None,
        "kd_nm_range": None,
        "replicate_n": None,
        "k_on_m_inv_s_inv": None,
        "k_off_s_inv": None,
        "k_off_identifiable": True,
        "k_off_status": "unreported",
        "kd_method": "unreported",
        "kd_by_method": None,
        "censor_reason": None,
        "spr_recommended_model": None,
        "spr_damkohler_number": None,
        "spr_qc": None,
        "tm_c": None,
        "tm_ci95_c": None,
        "tm2_c": None,
        "t_onset_c": None,
        "t_agg_c": None,
        "delta_tm_c": None,
        "thermal_qc": None,
        "xc50_nm": None,
        "xc50_ci95_nm": None,
        "xc50_metric": None,
        "hill_slope": None,
        "fdr_q_value": None,
        "fdr_pass": None,
        "lack_of_fit_p": None,
        "hook_effect_detected": None,
        "elisa_qc": None,
        "monomer_pct": None,
        "hmw_pct": None,
        "lmw_pct": None,
        "sec_qc": None,
        "qc_alarms": [],
        "overall_qc": "UNMEASURED",
    }


_VALID_KOFF_STATUSES = ("resolved", "below_limit", "drift", "no_convergence", "unreported")
_VALID_KD_METHODS = ("kinetic", "steady_state", "equilibrium", "unreported")
_KOFF_STATUS_PRIORITY: dict[str, int] = {
    "no_convergence": 4,
    "drift": 3,
    "below_limit": 2,
    "resolved": 1,
    "unreported": 0,
}


def _round_sig(val: float, sig: int = 6) -> float:
    """Round a finite float to `sig` significant digits without truncating sub-pM / femtomolar values to 0.0."""
    f = float(val)
    if f == 0.0 or not math.isfinite(f):
        return f
    return float(f"{f:.{sig}g}")


def _round_sig_ci(ci: Any, sig: int = 6) -> list[float | None] | None:
    if not isinstance(ci, list):
        return None
    out: list[float | None] = []
    for item in ci:
        if item is None:
            out.append(None)
        else:
            f = float(item)
            out.append(_round_sig(f, sig=sig) if math.isfinite(f) else None)
    return out


def _resolve_k_off_status(
    kf: dict[str, Any],
) -> Literal["resolved", "below_limit", "drift", "no_convergence", "unreported"]:
    """Map an SPR/BLI kinetics result truthfully onto the 5-state FigMOL `k_off_status` enum.

    `drift` is reserved strictly for drift-induced unidentifiable off-rate; mild baseline-drift WARN
    with resolved dissociation stays in `qc_alarms` while `k_off_status` remains `resolved`.
    """
    p = kf.get("parameters") or {}
    explicit = p.get("k_off_status") or kf.get("k_off_status")
    if explicit in _VALID_KOFF_STATUSES:
        return explicit

    alarms = kf.get("qc_alarms") or []
    drift_fail = any(al.get("code") == "BASELINE_DRIFT" and al.get("severity") == "FAIL" for al in alarms)
    drift_warn = any(al.get("code") == "BASELINE_DRIFT" and al.get("severity") == "WARN" for al in alarms)
    flat_fail = any(al.get("code") == "FLAT_DISSOCIATION_KOFF_UNIDENTIFIABLE" for al in alarms)
    converged = p.get("converged", True)
    ident = bool(p.get("k_off_identifiable", True))

    if converged is False:
        return "no_convergence"
    if drift_fail or (drift_warn and not ident and not flat_fail):
        return "drift"
    if flat_fail or not ident:
        return "below_limit"
    raw_koff = p.get("k_off_s_inv")
    if raw_koff is not None and math.isfinite(float(raw_koff)) and float(raw_koff) > 0.0:
        return "resolved"
    raw_kd = p.get("kd_nm")
    if raw_kd is not None and math.isfinite(float(raw_kd)) and float(raw_kd) > 0.0 and ident:
        return "resolved"
    return "unreported"


def _resolve_kd_method(
    kf: dict[str, Any],
) -> Literal["kinetic", "steady_state", "equilibrium", "unreported"]:
    """Map an SPR/BLI kinetics result truthfully onto the 4-state FigMOL `kd_method` enum."""
    p = kf.get("parameters") or {}
    explicit = p.get("kd_method") or kf.get("kd_method")
    if explicit in _VALID_KD_METHODS:
        return explicit

    model_id = str(kf.get("selected_model") or kf.get("recommended_model") or "").lower()
    if "steady" in model_id:
        return "steady_state"
    if "equil" in model_id:
        return "equilibrium"
    has_kinetic_evidence = bool(
        model_id
        or kf.get("assay_type") == "spr_bli_kinetics"
        or any(p.get(k) is not None for k in ("kd_nm", "kd_nm_upper_bound", "k_on_m_inv_s_inv", "k_off_s_inv"))
    )
    return "kinetic" if has_kinetic_evidence else "unreported"


def _resolve_spr_censor_reason(kf: dict[str, Any], k_off_status: str, ident: bool) -> str | None:
    p = kf.get("parameters") or {}
    explicit = p.get("censor_reason") or kf.get("censor_reason")
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    if k_off_status == "no_convergence":
        return "kinetic_fit_no_convergence"
    if not ident:
        if k_off_status == "drift":
            return "upward_dissociation_baseline_drift"
        return "k_off_below_5pct_dissociation_limit"
    return None


def _summarize_single_method_kinetics(
    kfs: list[dict[str, Any]],
    method: Literal["kinetic", "steady_state", "equilibrium", "unreported"],
) -> dict[str, Any]:
    """Aggregate replicates sharing one `kd_method`, preserving valid observations and avoiding anti-conservative bounds."""
    is_kinetic_method = method in ("kinetic", "unreported")
    valid_kd_vals: list[float] = []
    below_limit_bounds: list[float] = []
    kon_vals: list[float] = []
    koff_vals: list[float] = []
    statuses_koff: list[Literal["resolved", "below_limit", "drift", "no_convergence", "unreported"]] = []
    censor_reasons: list[str] = []
    extra_alarms: list[str] = []
    n_below_limit = 0
    n_drift = 0
    n_noconv = 0
    last_valid_ci: list[float | None] | None = None

    for kf in kfs:
        p = kf.get("parameters") or {}
        k_status = _resolve_k_off_status(kf)
        statuses_koff.append(k_status)
        converged = (p.get("converged", True) is not False) and (k_status != "no_convergence")

        if is_kinetic_method:
            koff_ok = bool(p.get("k_off_identifiable", True)) and k_status not in ("below_limit", "drift", "no_convergence")
            kd_usable = converged and koff_ok
        else:
            # steady_state / equilibrium K_D is independent of k_off identifiability!
            kd_usable = converged

        if not converged:
            n_noconv += 1
            if "SPR:REPLICATE_NO_CONVERGENCE" not in extra_alarms:
                extra_alarms.append("SPR:REPLICATE_NO_CONVERGENCE")
        elif is_kinetic_method and k_status == "below_limit":
            n_below_limit += 1
            if p.get("kd_nm_upper_bound") is not None and math.isfinite(float(p["kd_nm_upper_bound"])) and float(p["kd_nm_upper_bound"]) > 0.0:
                below_limit_bounds.append(float(p["kd_nm_upper_bound"]))
        elif is_kinetic_method and k_status == "drift":
            n_drift += 1

        if kd_usable:
            extra_reps = p.get("kd_nm_replicates")
            if isinstance(extra_reps, list):
                for rv in extra_reps:
                    if rv is not None and math.isfinite(float(rv)) and float(rv) > 0.0:
                        valid_kd_vals.append(float(rv))
            elif p.get("kd_nm") is not None and math.isfinite(float(p["kd_nm"])) and float(p["kd_nm"]) > 0.0:
                valid_kd_vals.append(float(p["kd_nm"]))
                last_valid_ci = _round_sig_ci(p.get("kd_nm_ci95"))

        if p.get("k_on_m_inv_s_inv") is not None and math.isfinite(float(p["k_on_m_inv_s_inv"])) and float(p["k_on_m_inv_s_inv"]) > 0.0:
            kon_vals.append(float(p["k_on_m_inv_s_inv"]))
        if kd_usable and p.get("k_off_s_inv") is not None and math.isfinite(float(p["k_off_s_inv"])) and float(p["k_off_s_inv"]) > 0.0:
            koff_vals.append(float(p["k_off_s_inv"]))

        cr = _resolve_spr_censor_reason(kf, k_status, kd_usable)
        if cr and cr not in censor_reasons:
            censor_reasons.append(cr)

    has_valid = len(valid_kd_vals) > 0
    has_censor_or_drift = (n_below_limit > 0) or (n_drift > 0)
    rounded_reps = [_round_sig(v) for v in valid_kd_vals] if has_valid else None
    kd_range = [min(rounded_reps), max(rounded_reps)] if (rounded_reps and len(rounded_reps) >= 2) else None
    geom_kd = (
        rounded_reps[0]
        if (rounded_reps and len(rounded_reps) == 1)
        else (_round_sig(math.exp(sum(math.log(v) for v in valid_kd_vals) / len(valid_kd_vals))) if has_valid else None)
    )

    if has_valid and not has_censor_or_drift:
        # All valid (or valid + technical no_convergence: preserve converged observation, flag noconv!)
        kd_out = geom_kd
        kd_ci_out = last_valid_ci if (len(valid_kd_vals) == 1 and n_noconv == 0) else None
        kd_ub_out = None
        k_off_ident_out = True if is_kinetic_method else all(bool((kf.get("parameters") or {}).get("k_off_identifiable", False)) for kf in kfs)
        koff_status_out: Literal["resolved", "below_limit", "drift", "no_convergence", "unreported"] = (
            "resolved" if is_kinetic_method else max(statuses_koff, key=lambda st: _KOFF_STATUS_PRIORITY[st])
        )
        koff_out = (
            _round_sig(math.exp(sum(math.log(v) for v in koff_vals) / len(koff_vals)))
            if koff_vals
            else None
        )
    elif has_valid and has_censor_or_drift:
        # Mixed valid + below_limit/drift: NEVER drop valid observations into None, NEVER fabricate anti-conservative bound!
        kd_out = None
        kd_ci_out = None
        kd_ub_out = None
        k_off_ident_out = False
        koff_status_out = max(statuses_koff, key=lambda st: _KOFF_STATUS_PRIORITY[st])
        koff_out = None
        if "mixed_resolved_and_censored_replicates" not in censor_reasons:
            censor_reasons.insert(0, "mixed_resolved_and_censored_replicates")
        if "SPR:MIXED_CENSORED_REPLICATES" not in extra_alarms:
            extra_alarms.append("SPR:MIXED_CENSORED_REPLICATES")
    else:
        # Zero valid observations: emit kd_nm_upper_bound ONLY when k_off_status == "below_limit" (never drift/no_convergence!)
        kd_out = None
        kd_ci_out = None
        k_off_ident_out = False
        koff_status_out = max(statuses_koff, key=lambda st: _KOFF_STATUS_PRIORITY[st])
        kd_ub_out = _round_sig(max(below_limit_bounds)) if (koff_status_out == "below_limit" and below_limit_bounds) else None
        koff_out = None

    kon_out = (
        _round_sig(math.exp(sum(math.log(v) for v in kon_vals) / len(kon_vals)))
        if kon_vals
        else None
    )
    rep_n = max(len(kfs), len(valid_kd_vals)) if (has_valid and not has_censor_or_drift and n_noconv == 0) else len(kfs)

    return {
        "kd_nm": kd_out,
        "kd_nm_ci95": kd_ci_out,
        "kd_nm_upper_bound": kd_ub_out,
        "kd_nm_replicates": rounded_reps,
        "kd_nm_range": kd_range,
        "replicate_n": rep_n,
        "k_on_m_inv_s_inv": kon_out,
        "k_off_s_inv": koff_out,
        "k_off_identifiable": k_off_ident_out,
        "k_off_status": koff_status_out,
        "kd_method": method,
        "censor_reason": "; ".join(censor_reasons) if censor_reasons else None,
        "extra_alarms": extra_alarms,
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
    by_record_key: dict[str, dict[str, Any]] = {}
    cid_to_record_keys: dict[str, list[str]] = {}
    qualified_well_to_rec_key: dict[str, str] = {}
    bare_well_candidates: dict[str, list[str]] = {}
    plate_fmt = 96

    if plate_map:
        plate_fmt = 384 if int(plate_map.get("plate_format") or 96) == 384 else 96
        for well_key, w in (plate_map.get("wells") or {}).items():
            norm_w = str(w.get("well") or well_key).strip().upper()
            plate_lbl = str(w.get("plate") or plate_map.get("plate_name") or "Plate_01").strip()
            cid = str(w["construct_id"])
            rec_key = f"{plate_lbl.upper()}:{norm_w}"
            qualified_well_to_rec_key[rec_key] = rec_key
            wk_up = str(well_key).strip().upper()
            if ":" in wk_up:
                qualified_well_to_rec_key[wk_up] = rec_key
            bare_well_candidates.setdefault(norm_w, []).append(rec_key)
            cid_to_record_keys.setdefault(cid.lower(), []).append(rec_key)
            rec = _blank_construct(cid, norm_w)
            rec.update(
                {
                    "plate": plate_lbl,
                    "protein_sequence": w.get("protein_sequence", ""),
                    "cds_bp": w.get("cds_bp"),
                    "complexity_tier": w.get("complexity_tier"),
                    "vector_name": w.get("vector_name"),
                    "host": w.get("host"),
                    "cai_score": w.get("cai_score"),
                    "gc_pct": w.get("gc_pct"),
                    "orf_verified": w.get("orf_verified"),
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
            by_record_key[rec_key] = rec

    unambiguous_bare_well_to_rec_key: dict[str, str] = {
        w: rkeys[0] for w, rkeys in bare_well_candidates.items() if len(rkeys) == 1
    }

    def _resolve_record(sample_id: str, well: str | None = None, plate: str | None = None) -> dict[str, Any]:
        """Collision-free resolution: qualified Plate:Well -> unique construct_id -> unambiguous bare well."""
        sid = str(sample_id).strip()
        w_norm = str(well).strip().upper() if well else None
        p_norm = str(plate).strip().upper() if plate else None

        if w_norm and ":" in w_norm and w_norm in qualified_well_to_rec_key:
            return by_record_key[qualified_well_to_rec_key[w_norm]]
        if p_norm and w_norm and f"{p_norm}:{w_norm}" in qualified_well_to_rec_key:
            return by_record_key[qualified_well_to_rec_key[f"{p_norm}:{w_norm}"]]

        low = sid.lower()
        matching_keys = cid_to_record_keys.get(low) or []
        if len(matching_keys) == 1:
            return by_record_key[matching_keys[0]]
        if len(matching_keys) > 1 and w_norm:
            # Disambiguate multi-plate replicate construct_id using its well if only one matches
            by_w = [rk for rk in matching_keys if by_record_key[rk].get("well") == w_norm]
            if len(by_w) == 1:
                return by_record_key[by_w[0]]

        if w_norm and w_norm in unambiguous_bare_well_to_rec_key:
            return by_record_key[unambiguous_bare_well_to_rec_key[w_norm]]
        if sid.upper() in unambiguous_bare_well_to_rec_key:
            return by_record_key[unambiguous_bare_well_to_rec_key[sid.upper()]]

        bare_w = w_norm.rsplit(":", 1)[-1] if (w_norm and ":" in w_norm) else w_norm
        unplated_key = f"UNPLATED::{sid.lower()}"
        if unplated_key in by_record_key:
            return by_record_key[unplated_key]
        rec = _blank_construct(sid, bare_w)
        if plate:
            rec["plate"] = str(plate)
        by_record_key[unplated_key] = rec
        cid_to_record_keys.setdefault(low, []).append(unplated_key)
        return rec

    spr_grouped: dict[int, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for kf in kinetics_fits or []:
        rec = _resolve_record(str(kf.get("sample_id") or "SPR_Sample"), well=kf.get("well"))
        entry = spr_grouped.setdefault(id(rec), (rec, []))
        entry[1].append(kf)

    for rec, kfs in spr_grouped.values():
        spr_qcs: list[str] = []
        methods_grouped: dict[Literal["kinetic", "steady_state", "equilibrium", "unreported"], list[dict[str, Any]]] = {}
        for kf in kfs:
            m = _resolve_kd_method(kf)
            methods_grouped.setdefault(m, []).append(kf)
            if kf.get("qc_status") in ("PASS", "WARN", "FAIL"):
                spr_qcs.append(str(kf["qc_status"]))
            for al in kf.get("qc_alarms") or []:
                if al.get("severity") in ("WARN", "FAIL"):
                    tag = f"SPR:{al['code']}"
                    if tag not in rec["qc_alarms"]:
                        rec["qc_alarms"].append(tag)

        last_kf = kfs[-1]
        last_p = last_kf.get("parameters") or {}

        if len(methods_grouped) == 1:
            single_method: Literal["kinetic", "steady_state", "equilibrium", "unreported"] = next(
                iter(methods_grouped.keys())
            )
            agg = _summarize_single_method_kinetics(kfs, single_method)
            rec["kd_nm"] = agg["kd_nm"]
            rec["kd_nm_ci95"] = agg["kd_nm_ci95"]
            rec["kd_nm_upper_bound"] = agg["kd_nm_upper_bound"]
            rec["kd_nm_replicates"] = agg["kd_nm_replicates"]
            rec["kd_nm_range"] = agg["kd_nm_range"]
            rec["replicate_n"] = agg["replicate_n"]
            rec["k_on_m_inv_s_inv"] = agg["k_on_m_inv_s_inv"]
            rec["k_off_s_inv"] = agg["k_off_s_inv"]
            rec["k_off_identifiable"] = agg["k_off_identifiable"]
            rec["k_off_status"] = agg["k_off_status"]
            rec["kd_method"] = agg["kd_method"]
            rec["kd_by_method"] = None
            rec["censor_reason"] = agg["censor_reason"]
            for tag in agg["extra_alarms"]:
                if tag not in rec["qc_alarms"]:
                    rec["qc_alarms"].append(tag)
        else:
            # Heterogeneous kd_methods (e.g. kinetic + steady_state): NEVER silently pool or relabel!
            per_method: dict[str, dict[str, Any]] = {}
            all_koff_statuses: list[Literal["resolved", "below_limit", "drift", "no_convergence", "unreported"]] = []
            for m_key, m_kfs in methods_grouped.items():
                agg_m = _summarize_single_method_kinetics(m_kfs, m_key)
                all_koff_statuses.append(agg_m["k_off_status"])
                for tag in agg_m["extra_alarms"]:
                    if tag not in rec["qc_alarms"]:
                        rec["qc_alarms"].append(tag)
                per_method[m_key] = {
                    "kd_nm": agg_m["kd_nm"],
                    "kd_nm_upper_bound": agg_m["kd_nm_upper_bound"],
                    "kd_nm_replicates": agg_m["kd_nm_replicates"],
                    "kd_nm_range": agg_m["kd_nm_range"],
                    "replicate_n": agg_m["replicate_n"],
                    "k_off_status": agg_m["k_off_status"],
                    "censor_reason": agg_m["censor_reason"],
                }
            if "SPR:HETEROGENEOUS_KD_METHODS" not in rec["qc_alarms"]:
                rec["qc_alarms"].append("SPR:HETEROGENEOUS_KD_METHODS")
            spr_qcs.append("WARN")
            rec["kd_nm"] = None
            rec["kd_nm_ci95"] = None
            rec["kd_nm_upper_bound"] = None
            rec["kd_nm_replicates"] = None
            rec["kd_nm_range"] = None
            rec["replicate_n"] = len(kfs)
            rec["k_on_m_inv_s_inv"] = None
            rec["k_off_s_inv"] = None
            rec["k_off_identifiable"] = False
            rec["k_off_status"] = max(all_koff_statuses, key=lambda st: _KOFF_STATUS_PRIORITY[st])
            rec["kd_method"] = "unreported"
            rec["kd_by_method"] = per_method
            rec["censor_reason"] = f"heterogeneous_kd_methods:{','.join(methods_grouped.keys())}"

        rec["spr_recommended_model"] = last_kf.get("recommended_model") or last_kf.get("selected_model")
        rec["spr_damkohler_number"] = last_p.get("damkohler_number")
        rec["spr_qc"] = _severity_merge(spr_qcs) if spr_qcs else last_kf.get("qc_status")

    if thermal_fit:
        for s in thermal_fit.get("samples") or []:
            rec = _resolve_record(s["sample_id"], well=s.get("well"))
            tm_ident = bool(s.get("tm_identifiable", True)) and s.get("tm_c") is not None
            tm2_ident = tm_ident and (s.get("tm2_identifiable") is not False) and s.get("tm2_c") is not None
            rec["tm_c"] = s["tm_c"] if tm_ident else None
            rec["tm_ci95_c"] = s["tm_ci95_c"] if tm_ident else None
            rec["tm2_c"] = s.get("tm2_c") if tm2_ident else None
            rec["t_onset_c"] = s.get("t_onset_c") if tm_ident else None
            rec["t_agg_c"] = s.get("t_agg_c")
            rec["delta_tm_c"] = s.get("delta_tm_c") if tm_ident else None
            rec["thermal_qc"] = s["qc_status"]
            for al in s.get("qc_alarms") or []:
                if al.get("severity") in ("WARN", "FAIL"):
                    rec["qc_alarms"].append(f"DSF:{al['code']}")

    if dose_response_fit:
        for s in dose_response_fit.get("samples") or []:
            rec = _resolve_record(s["sample_id"], well=s.get("well"))
            st = s["statistics"]
            fdr_eval = bool(st.get("fdr_evaluable", True))
            fdr_ok = bool(st["fdr_pass"]) if fdr_eval else False
            xc50_ident = bool(s.get("xc50_identifiable", True))
            xc50_raw = s.get("xc50_nm")
            can_report_xc50 = fdr_eval and fdr_ok and xc50_ident and (xc50_raw is not None)
            rec["xc50_nm"] = _round_sig(float(xc50_raw)) if can_report_xc50 else None
            rec["xc50_ci95_nm"] = s["xc50_ci95_nm"] if can_report_xc50 else None
            rec["xc50_metric"] = s["metric_name"]
            rec["hill_slope"] = s["hill_slope"] if can_report_xc50 else None
            rec["fdr_q_value"] = st["q_value_bh"] if fdr_eval else None
            rec["fdr_pass"] = fdr_ok if fdr_eval else None
            rec["lack_of_fit_p"] = st.get("lack_of_fit_p")
            rec["hook_effect_detected"] = bool((s.get("hook_effect") or {}).get("detected", False))
            rec["elisa_qc"] = s["qc_status"]
            elisa_cr = (s.get("censoring") or {}).get("censor_reason")
            if (not xc50_ident) and elisa_cr:
                if rec["censor_reason"] is None:
                    rec["censor_reason"] = str(elisa_cr)
                elif str(elisa_cr) not in str(rec["censor_reason"]):
                    rec["censor_reason"] = f"{rec['censor_reason']}; {elisa_cr}"
            for al in s.get("qc_alarms") or []:
                if al.get("severity") in ("WARN", "FAIL"):
                    tag = f"4PL:{al['code']}"
                    if tag not in rec["qc_alarms"]:
                        rec["qc_alarms"].append(tag)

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

    constructs = list(by_record_key.values())
    for c in constructs:
        c["overall_qc"] = _severity_merge(
            [s for s in (c["spr_qc"], c["thermal_qc"], c["elisa_qc"], c["sec_qc"]) if s is not None]
        )

    calibration = _compute_calibration(constructs, metric=calibration_metric)
    mutation_warnings: list[dict[str, str]] = []
    residue_overlays = _extract_residue_overlays(constructs, warnings_out=mutation_warnings)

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
        "mutation_warnings": mutation_warnings,
        "constructs": constructs,
    }
    # Strictly validate outgoing contract before returning or writing!
    validated = FigMolWetlabOverlayModel.model_validate(raw_overlay)
    return validated.model_dump(by_alias=True)


def render_summary_csv(overlay: dict[str, Any]) -> str:
    """Export formula-injection-safe CSV summary table covering all four assay modalities and QC flags."""
    cols = [
        "plate",
        "well",
        "construct_id",
        "overall_qc",
        "kd_nm",
        "kd_nm_upper_bound",
        "replicate_n",
        "k_on_m_inv_s_inv",
        "k_off_s_inv",
        "k_off_identifiable",
        "k_off_status",
        "kd_method",
        "censor_reason",
        "spr_recommended_model",
        "spr_damkohler_number",
        "tm_c",
        "tm2_c",
        "t_onset_c",
        "t_agg_c",
        "delta_tm_c",
        "xc50_metric",
        "xc50_nm",
        "hill_slope",
        "fdr_q_value",
        "fdr_pass",
        "lack_of_fit_p",
        "hook_effect_detected",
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
        "1. SPR / BLI Kinetics: Multi-concentration sensorgrams were fitted globally across three mechanistic "
        "models—exact 1:1 Langmuir, Mass-Transport-Limited (MTL; Biacore/Myszka surface-compartment ODE solved via "
        "an exact closed-form Lambert-W / log-Newton implicit scheme parameterized by dimensionless Damköhler number "
        "Da = k_on * R_max / k_t), and Two-State Conformational Change (exact 2x2 matrix exponential)—and compared via "
        "Gaussian NLLS AICc/BIC with parsimony gating (ΔAICc >= 10, >= 5% RMSD reduction, and interior optimum). "
        "95% confidence intervals were derived from covariance propagation and Student-t quantiles "
        "(suppressed at active bounds or unidentifiable regimes). Automated QC enforced the 5% dissociation rule "
        "(including model-coherent MTL (1+Da) and Two-State slow-eigenvalue censoring), active-model local-R_max "
        "dispersion (<= 1.25x), surface overload, two-sided K_D bracketing, and drift.\n\n"
        "2. nanoDSF / DSF Thermal Stability: Dual-wavelength fluorescence ratios (F350/F330) were smoothed with a "
        "Savitzky-Golay filter for model-free dR/dT peaks and compared between single-transition and dual-domain "
        "(Fab + Fc, T_m1 < T_m2) two-state Boltzmann fits via AICc/BIC, alongside optional backreflection turbidity "
        "T_agg aggregation onset detection and colloidal stability margin (T_agg - T_m1).\n\n"
        "3. ELISA / Cell-Viability Dose-Response: Titration curves were fitted to a 4-parameter logistic (4PL) "
        "model parameterized with non-negative span (top = bottom + span) in log10 concentration space to yield "
        "IC50/EC50, Hill slope, and 95% CIs. Curve significance was evaluated via nested F-test with Benjamini-Hochberg "
        "FDR (q < 0.05), complemented by replicate Lack-of-Fit vs Pure-Error F-tests and high-dose Hook Effect "
        "(non-monotonic prozone rebound) detection with automatic trimmed sensitivity refitting.\n\n"
        "4. SEC-HPLC / SEC-MALS Purity: UV280 chromatograms underwent Asymmetric Least Squares (AsLS, sampling-density "
        "invariant) or linear endpoint baseline correction, automated peak & -d²y/dx² unresolved-shoulder detection, "
        "and clean-room Exponentially Modified Gaussian (EMG, overflow-free erfcx) / Gaussian peak deconvolution "
        "(gated by AICc parsimony) with perpendicular-drop fallback to quantify HMW aggregate, Monomer, and LMW "
        "fragment area percentages alongside USP tailing factor (T_f), theoretical plates (N), and adjacent-peak "
        "resolution (R_s = 1.18 * ΔV_R / (FWHM_1 + FWHM_2)).\n\n"
        f"5. Dry-Wet Closed Loop: Plated construct metadata from SeqClone (`seqclone_plate_map_v1` / `seqclone_plate_map_v2`) "
        f"were joined collision-free with experimental measurements ({r_txt}) and validated against "
        "`assaylink.figmol_wetlab_overlay.v1` (plus FigMOL drop-in `assay_link.json` sidecar) for 3D structural mapping.\n"
    )


def build_figmol_triage_sidecar(overlay: dict[str, Any]) -> dict[str, Any]:
    """Build a zero-config drop-in `assay_link.json` sidecar auto-ingested by FigMOL Studio's `triage_folder`."""
    assays: list[dict[str, Any]] = []
    for c in overlay.get("constructs") or []:
        ic50_val = c.get("xc50_nm") if (c.get("xc50_metric") == "IC50" and c.get("fdr_pass")) else None
        ec50_val = c.get("xc50_nm") if (c.get("xc50_metric") == "EC50" and c.get("fdr_pass")) else None
        assays.append(
            {
                "candidate_id": c["construct_id"],
                "plate": c.get("plate"),
                "well": c.get("well"),
                "kd_nm": c.get("kd_nm"),
                "kd_nm_upper_bound": c.get("kd_nm_upper_bound"),
                "kd_nm_replicates": c.get("kd_nm_replicates"),
                "kd_nm_range": c.get("kd_nm_range"),
                "replicate_n": c.get("replicate_n"),
                "k_off_status": c.get("k_off_status", "unreported"),
                "kd_method": c.get("kd_method", "unreported"),
                "kd_by_method": c.get("kd_by_method"),
                "censor_reason": c.get("censor_reason"),
                "ic50_nm": ic50_val,
                "ec50_nm": ec50_val,
                "tm_c": c.get("tm_c"),
                "tm2_c": c.get("tm2_c"),
                "t_agg_c": c.get("t_agg_c"),
                "monomer_pct": c.get("monomer_pct"),
                "spr_model": c.get("spr_recommended_model"),
                "assay_status": c.get("overall_qc"),
                "assay_note": "; ".join(c.get("qc_alarms") or []),
            }
        )
    return {
        "schema": "assaylink.figmol_sidecar.v1",
        "assaylink_version": overlay.get("assaylink_version", __version__),
        "plate_name": overlay.get("plate_name"),
        "assays": assays,
    }


def export_bridge_bundle(
    *,
    output_dir: str | Path,
    overlay: dict[str, Any],
    stem: str = "assaylink",
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Write validated `wetlab_overlay.json`, FigMOL drop-in `assay_link.json`, calibration SVG, CSV & methods.txt."""
    validated = FigMolWetlabOverlayModel.model_validate(overlay).model_dump(by_alias=True)
    out_dir = validate_safe_path(output_dir, allow_dir=True, base_dir=base_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = validate_safe_stem(stem, fallback="assaylink")

    overlay_path = safe_child_path(out_dir, f"{safe_stem}_wetlab_overlay.json")
    sidecar_path = safe_child_path(out_dir, "assay_link.json")
    csv_path = safe_child_path(out_dir, f"{safe_stem}_summary.csv")
    svg_path = safe_child_path(out_dir, f"{safe_stem}_calibration_scatter.svg")
    methods_path = safe_child_path(out_dir, f"{safe_stem}_methods.txt")

    overlay_path.write_text(json.dumps(validated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    sidecar_path.write_text(
        json.dumps(build_figmol_triage_sidecar(validated), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    csv_path.write_text(render_summary_csv(validated), encoding="utf-8", newline="\n")
    svg_path.write_text(render_calibration_svg(validated), encoding="utf-8", newline="\n")
    methods_path.write_text(render_methods_txt(validated), encoding="utf-8", newline="\n")

    return {
        "output_dir": str(out_dir),
        "wetlab_overlay_json": str(overlay_path),
        "figmol_sidecar_json": str(sidecar_path),
        "summary_csv": str(csv_path),
        "calibration_scatter_svg": str(svg_path),
        "methods_txt": str(methods_path),
        "construct_count": validated["construct_count"],
        "qc_counts": validated["qc_counts"],
    }
