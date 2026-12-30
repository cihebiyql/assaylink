"""Single-file offline Biophysical Dossier (HTML5 + embedded pure-vector SVGs + JSON audit summary).

Security, identity & offline invariants:
  - STRICT molecule identity alignment (P0-1): explicit `sample_id` NEVER silently substitutes unrelated samples
    from other modalities! Unmatched modalities are explicitly recorded as `UNMEASURED` (never cross-contaminated).
    Implicit selection (when `sample_id` is None) selects a unique common molecule across loaded modalities.
  - 100% self-contained HTML5 with restrictive standalone Content-Security-Policy (`default-src 'none'; script-src 'none'`),
    zero external URLs, zero CDN fonts, zero external scripts (air-gap / --offline safe).
  - Strict `html.escape` on all dynamic text fields; OWASP RFC-8259 JSON escaping (`<`, `>`, `&`, U+2028, U+2029).
  - Strictly validates output directory & filename stem via `validate_safe_path` / `safe_child_path`.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

from assaylink._version import __version__
from assaylink.bridge.handoff import _severity_merge, render_methods_txt
from assaylink.compiler.svg_plots import (
    render_calibration_svg,
    render_dose_response_svg,
    render_kinetics_svg,
    render_sec_svg,
    render_thermal_svg,
)
from assaylink.security import safe_child_path, validate_safe_path, validate_safe_stem


def _fmt_num(val: float | None, sig: int = 3) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    if val == 0.0:
        return "0"
    if abs(val) >= 1e4 or abs(val) < 1e-2:
        return f"{val:.{max(1, sig - 1)}e}"
    return f"{val:.{sig}g}"


def _fmt_fixed(val: Any, nd: int = 2) -> str:
    if val is None or isinstance(val, bool):
        return "—"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(fv):
        return "—"
    return f"{fv:.{nd}f}"


def _norm_alarm(modality: str, al: dict[str, Any]) -> dict[str, str]:
    return {
        "modality": modality,
        "severity": str(al.get("severity") or ""),
        "code": str(al.get("code") or ""),
        "metric": str(al.get("metric") or ""),
        "threshold": str(al.get("threshold") or ""),
        "message": str(al.get("message") or ""),
    }


def _normalize_qc_status(status: Any) -> str:
    st = str(status or "").strip().upper()
    return st if st in ("PASS", "WARN", "FAIL") else "UNMEASURED"


def _badge_html(status: str) -> str:
    st = _normalize_qc_status(status)
    cls = {
        "PASS": "pill pill-pass",
        "WARN": "pill pill-warn",
        "FAIL": "pill pill-fail",
    }.get(st, "pill pill-muted")
    return f'<span class="{cls}">{escape(st)}</span>'


def _extract_unambiguous_well_for_construct(overlay: dict[str, Any] | None, target_id: str) -> str | None:
    """Resolve an unambiguous plate well for `target_id` if present in a single-plate overlay."""
    if not overlay:
        return None
    constructs = overlay.get("constructs") or []
    low = target_id.strip().lower()
    well_counts: dict[str, int] = {}
    target_well: str | None = None
    for c in constructs:
        w = str(c.get("well") or "").strip().upper()
        if w:
            well_counts[w] = well_counts.get(w, 0) + 1
        if str(c.get("construct_id") or "").strip().lower() == low and w:
            target_well = w
    if target_well and well_counts.get(target_well, 0) == 1:
        return target_well
    return None


def _match_modality_sample_strict(
    batch: dict[str, Any] | None,
    target_id: str,
    target_well: str | None = None,
) -> dict[str, Any] | None:
    """Strictly match a modality sample by exact case-insensitive ID (or unambiguous well); NEVER fall back to samples[0]."""
    if not batch:
        return None
    samples = batch.get("samples") or []
    low = target_id.strip().lower()
    for s in samples:
        if str(s.get("sample_id") or "").strip().lower() == low:
            return dict(s)
    if target_well:
        w_up = target_well.strip().upper()
        matches = [s for s in samples if str(s.get("well") or "").strip().upper() == w_up]
        if len(matches) == 1:
            return dict(matches[0])
    return None


def _match_kinetics_strict(
    kinetics_fits: dict[str, dict[str, Any]],
    target_id: str,
    target_well: str | None = None,
) -> dict[str, Any] | None:
    """Strictly match an SPR/BLI fit by exact case-insensitive ID (or unambiguous well); NEVER substitute another fit."""
    if not kinetics_fits:
        return None
    low = target_id.strip().lower()
    for sid, kf in kinetics_fits.items():
        if sid.strip().lower() == low or str(kf.get("sample_id") or "").strip().lower() == low:
            return kf
    if target_well:
        w_up = target_well.strip().upper()
        matches = [kf for kf in kinetics_fits.values() if str(kf.get("well") or "").strip().upper() == w_up]
        if len(matches) == 1:
            return matches[0]
    return None


def _resolve_implicit_molecule_id(
    kinetics_fits: dict[str, dict[str, Any]],
    last_kinetics_id: str | None,
    thermal_fit: dict[str, Any] | None,
    dose_response_fit: dict[str, Any] | None,
    sec_fit: dict[str, Any] | None,
) -> str:
    """Choose the best common molecule ID when `sample_id` is omitted, without cross-contaminating disparate batches."""
    modality_id_sets: list[list[str]] = []
    if kinetics_fits:
        ids = [str(kf.get("sample_id") or sid).strip() for sid, kf in kinetics_fits.items() if str(kf.get("sample_id") or sid).strip()]
        if last_kinetics_id and last_kinetics_id in kinetics_fits:
            last_sid = str(kinetics_fits[last_kinetics_id].get("sample_id") or last_kinetics_id).strip()
            if last_sid:
                ids = [last_sid] + [i for i in ids if i != last_sid]
        if ids:
            modality_id_sets.append(ids)
    for batch in (thermal_fit, dose_response_fit, sec_fit):
        if batch and (batch.get("samples") or []):
            ids = [str(s["sample_id"]).strip() for s in batch["samples"] if s.get("sample_id") and str(s["sample_id"]).strip()]
            if ids:
                modality_id_sets.append(ids)

    if not modality_id_sets:
        raise ValueError("Cannot build Biophysical Dossier: no assay fits with valid sample_id are loaded in current session.")

    # Count across how many distinct loaded modalities each canonical lowercase ID appears
    counts: dict[str, int] = {}
    canonical: dict[str, str] = {}
    for id_list in modality_id_sets:
        seen_in_mod: set[str] = set()
        for raw_id in id_list:
            low = raw_id.strip().lower()
            if not low or low in seen_in_mod:
                continue
            seen_in_mod.add(low)
            counts[low] = counts.get(low, 0) + 1
            canonical.setdefault(low, raw_id.strip())

    if not counts:
        raise ValueError("Cannot build Biophysical Dossier: no valid molecule identifiers found in loaded assays.")
    best_count = max(counts.values())
    # Prefer IDs appearing in the largest number of loaded modalities (order-preserving tie-break)
    for low, cnt in counts.items():
        if cnt == best_count:
            return canonical[low]
    return modality_id_sets[0][0]


def build_biophysical_dossier(
    *,
    kinetics_fits: dict[str, dict[str, Any]] | None = None,
    last_kinetics_id: str | None = None,
    thermal_fit: dict[str, Any] | None = None,
    dose_response_fit: dict[str, Any] | None = None,
    sec_fit: dict[str, Any] | None = None,
    overlay: dict[str, Any] | None = None,
    sample_id: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Assemble an offline single-file HTML Biophysical Dossier and standardized JSON audit summary."""
    kf_map = kinetics_fits or {}
    has_any_loaded = bool(
        kf_map
        or (thermal_fit and thermal_fit.get("samples"))
        or (dose_response_fit and dose_response_fit.get("samples"))
        or (sec_fit and sec_fit.get("samples"))
    )
    if not has_any_loaded:
        raise ValueError("Cannot build Biophysical Dossier: no assay fits are loaded in current session.")

    resolved_id = (
        sample_id.strip()
        if (sample_id is not None and sample_id.strip())
        else _resolve_implicit_molecule_id(kf_map, last_kinetics_id, thermal_fit, dose_response_fit, sec_fit)
    )
    target_well = _extract_unambiguous_well_for_construct(overlay, resolved_id)

    # STRICT matching: NEVER substitute unrelated molecules from other modalities!
    focus_spr = _match_kinetics_strict(kf_map, resolved_id, target_well=target_well)
    focus_dsf = _match_modality_sample_strict(thermal_fit, resolved_id, target_well=target_well)
    focus_elisa = _match_modality_sample_strict(dose_response_fit, resolved_id, target_well=target_well)
    focus_sec = _match_modality_sample_strict(sec_fit, resolved_id, target_well=target_well)

    if not any((focus_spr, focus_dsf, focus_elisa, focus_sec)):
        raise ValueError(
            f"No loaded assay modality matches sample_id `{resolved_id}`. "
            "Refusing to substitute unrelated samples from other assays."
        )

    created_at = datetime.now(UTC).isoformat(timespec="seconds")

    alarms_ledger: list[dict[str, str]] = []
    svg_panels: list[tuple[str, str, str]] = []
    modalities_audit: dict[str, Any] = {}
    unmeasured_modalities: list[str] = []
    statuses: list[str] = []

    if focus_spr:
        spr_qc = _normalize_qc_status(focus_spr.get("qc_status"))
        statuses.append(spr_qc)
        p = focus_spr["parameters"]
        g = focus_spr["goodness_of_fit"]
        modalities_audit["spr_bli"] = {
            "sample_id": focus_spr["sample_id"],
            "selected_model": focus_spr.get("selected_model"),
            "recommended_model": focus_spr.get("recommended_model"),
            "qc_status": spr_qc,
            "k_off_identifiable": bool(p.get("k_off_identifiable", True)),
            "k_off_status": p.get("k_off_status"),
            "censor_reason": p.get("censor_reason"),
            "kd_nm": p["kd_nm"] if p.get("k_off_identifiable", True) else None,
            "kd_nm_ci95": p.get("kd_nm_ci95"),
            "kd_nm_upper_bound": p.get("kd_nm_upper_bound"),
            "k_on_m_inv_s_inv": p.get("k_on_m_inv_s_inv"),
            "k_off_s_inv": p["k_off_s_inv"] if p.get("k_off_identifiable", True) else None,
            "rmax": p.get("rmax"),
            "damkohler_number": p.get("damkohler_number"),
            "r_squared": g.get("r_squared"),
            "aicc": g.get("aicc"),
        }
        for al in focus_spr.get("qc_alarms") or []:
            alarms_ledger.append(_norm_alarm("SPR/BLI", al))
        svg_panels.append(
            (
                "1. SPR / BLI Global Kinetics & Mechanistic Model Selection",
                f"{focus_spr['sample_id']} · {focus_spr.get('model')}",
                render_kinetics_svg(focus_spr),
            )
        )
    else:
        unmeasured_modalities.append("spr_bli")

    if focus_dsf and thermal_fit:
        dsf_qc = _normalize_qc_status(focus_dsf.get("qc_status"))
        statuses.append(dsf_qc)
        tm_ident = bool(focus_dsf.get("tm_identifiable", True)) and focus_dsf.get("tm_c") is not None
        raw_tm2_ident = focus_dsf.get("tm2_identifiable")
        tm2_ident = tm_ident and (raw_tm2_ident is not False) and focus_dsf.get("tm2_c") is not None
        modalities_audit["nanodsf_thermal"] = {
            "sample_id": focus_dsf["sample_id"],
            "selected_model": focus_dsf.get("selected_model"),
            "qc_status": dsf_qc,
            "tm_identifiable": tm_ident,
            "tm2_identifiable": (bool(raw_tm2_ident) if raw_tm2_ident is not None else None),
            "tm_c": focus_dsf.get("tm_c") if tm_ident else None,
            "tm_ci95_c": focus_dsf.get("tm_ci95_c") if tm_ident else [None, None],
            "tm2_c": focus_dsf.get("tm2_c") if tm2_ident else None,
            "tm2_ci95_c": (
                focus_dsf.get("tm2_ci95_c")
                if tm2_ident
                else ([None, None] if focus_dsf.get("tm2_c") is not None else None)
            ),
            "t_onset_c": focus_dsf.get("t_onset_c") if tm_ident else None,
            "t_agg_c": focus_dsf.get("t_agg_c"),
            "colloidal_stability_margin_c": focus_dsf.get("colloidal_stability_margin_c") if tm_ident else None,
            "delta_tm_c": focus_dsf.get("delta_tm_c") if tm_ident else None,
            "r_squared": (focus_dsf.get("goodness_of_fit") or {}).get("r_squared"),
        }
        for al in focus_dsf.get("qc_alarms") or []:
            alarms_ledger.append(_norm_alarm("nanoDSF", al))
        svg_panels.append(
            (
                "2. nanoDSF / DSF Thermal Unfolding & Colloidal T_agg",
                f"{focus_dsf['sample_id']} · {focus_dsf.get('selected_model')}",
                render_thermal_svg(thermal_fit, sample_id=focus_dsf["sample_id"]),
            )
        )
    else:
        unmeasured_modalities.append("nanodsf_thermal")

    if focus_elisa and dose_response_fit:
        elisa_qc = _normalize_qc_status(focus_elisa.get("qc_status"))
        statuses.append(elisa_qc)
        st = focus_elisa.get("statistics") or {}
        hk = focus_elisa.get("hook_effect") or {}
        xc50_ident = bool(focus_elisa.get("xc50_identifiable", True)) and focus_elisa.get("xc50_nm") is not None
        modalities_audit["elisa_4pl"] = {
            "sample_id": focus_elisa["sample_id"],
            "mode": focus_elisa.get("mode"),
            "metric_name": focus_elisa.get("metric_name"),
            "qc_status": elisa_qc,
            "fdr_evaluable": bool(st.get("fdr_evaluable", True)),
            "fdr_pass": bool(st.get("fdr_pass", False)),
            "q_value_bh": st.get("q_value_bh"),
            "xc50_identifiable": xc50_ident,
            "xc50_nm": focus_elisa.get("xc50_nm") if (st.get("fdr_pass") and xc50_ident) else None,
            "xc50_ci95_nm": focus_elisa.get("xc50_ci95_nm") if (st.get("fdr_pass") and xc50_ident) else [None, None],
            "xc50_nm_lower_bound": focus_elisa.get("xc50_nm_lower_bound"),
            "xc50_nm_upper_bound": focus_elisa.get("xc50_nm_upper_bound"),
            "hill_slope": focus_elisa.get("hill_slope") if (st.get("fdr_pass") and xc50_ident) else None,
            "lack_of_fit_p": st.get("lack_of_fit_p"),
            "hook_effect_detected": bool(hk.get("detected", False)),
            "hook_trimmed_xc50_nm": hk.get("hook_trimmed_xc50_nm"),
            "r_squared": (focus_elisa.get("goodness_of_fit") or {}).get("r_squared"),
        }
        for al in focus_elisa.get("qc_alarms") or []:
            alarms_ledger.append(_norm_alarm("ELISA 4PL", al))
        svg_panels.append(
            (
                "3. ELISA / Cell-Viability 4PL Dose-Response, BH-FDR & Hook QC",
                f"{focus_elisa['sample_id']} · {focus_elisa.get('metric_name')}",
                render_dose_response_svg(dose_response_fit, sample_id=focus_elisa["sample_id"]),
            )
        )
    else:
        unmeasured_modalities.append("elisa_4pl")

    if focus_sec and sec_fit:
        sec_qc = _normalize_qc_status(focus_sec.get("qc_status"))
        statuses.append(sec_qc)
        sm = focus_sec["summary"]
        dc = focus_sec.get("deconvolution") or {}
        modalities_audit["sec_hplc"] = {
            "sample_id": focus_sec["sample_id"],
            "integration_method": focus_sec.get("integration_method"),
            "baseline_mode": focus_sec.get("baseline_mode"),
            "qc_status": sec_qc,
            "monomer_pct": sm.get("monomer_pct"),
            "hmw_pct": sm.get("hmw_pct"),
            "lmw_pct": sm.get("lmw_pct"),
            "monomer_retention_x": sm.get("monomer_retention_x"),
            "monomer_tailing_factor": sm.get("monomer_tailing_factor"),
            "monomer_theoretical_plates": sm.get("monomer_theoretical_plates"),
            "monomer_adjacent_resolution": sm.get("monomer_adjacent_resolution"),
            "shoulders_resolved": sm.get("shoulders_resolved", 0),
            "deconvolution_r_squared": dc.get("r_squared"),
        }
        for al in focus_sec.get("qc_alarms") or []:
            alarms_ledger.append(_norm_alarm("SEC-HPLC", al))
        svg_panels.append(
            (
                "4. SEC-HPLC / FPLC EMG Deconvolution & Purity QC",
                f"{focus_sec['sample_id']} · {focus_sec.get('integration_method')}",
                render_sec_svg(sec_fit, sample_id=focus_sec["sample_id"]),
            )
        )
    else:
        unmeasured_modalities.append("sec_hplc")

    if overlay and (overlay.get("calibration") or {}).get("pairs"):
        # Only attach campaign calibration panel when resolved_id belongs to that plate/overlay
        overlay_ids = {str(c.get("construct_id") or "").strip().lower() for c in (overlay.get("constructs") or [])}
        if resolved_id.strip().lower() in overlay_ids:
            cal = overlay["calibration"]
            modalities_audit["dry_wet_calibration"] = {
                "plate_name": overlay.get("plate_name"),
                "metric": cal.get("metric"),
                "n_paired": cal.get("n_paired"),
                "pearson_r": cal.get("pearson_r"),
                "spearman_rho": cal.get("spearman_rho"),
                "rmse": cal.get("rmse"),
            }
            svg_panels.append(
                (
                    "5. Dry-Wet Prediction Calibration (SeqClone → AssayLink → FigMOL)",
                    f"{overlay.get('plate_name')} · {cal.get('metric_label')}",
                    render_calibration_svg(overlay),
                )
            )

    overall_qc = _severity_merge(statuses)
    methods_text = render_methods_txt(
        overlay
        if (overlay and "dry_wet_calibration" in modalities_audit)
        else {
            "created_at": created_at,
            "plate_name": f"Single-Molecule Dossier ({resolved_id})",
            "construct_count": 1,
            "calibration": {},
        }
    )

    audit_json: dict[str, Any] = {
        "schema": "assaylink.biophysical_dossier.v1",
        "assaylink_version": __version__,
        "license": "MIT (Zero GPL / Local-First)",
        "generated_at": created_at,
        "molecule_id": resolved_id,
        "overall_qc": overall_qc,
        "modalities_present": list(modalities_audit.keys()),
        "modalities_unmeasured": unmeasured_modalities,
        "modalities": modalities_audit,
        "qc_alarms": alarms_ledger,
    }

    kpi_cards: list[tuple[str, str, str]] = []
    if "spr_bli" in modalities_audit:
        sp = modalities_audit["spr_bli"]
        if sp["k_off_identifiable"]:
            kd_v = f"{_fmt_num(sp['kd_nm'])} nM"
        elif sp.get("kd_nm_upper_bound") is not None:
            kd_v = f"≤ {_fmt_num(sp['kd_nm_upper_bound'])} nM*"
        else:
            st_lbl = str(sp.get("k_off_status") or "no bound")
            kd_v = f"Unidentifiable ({st_lbl})"
        kpi_cards.append(("SPR / BLI K_D", kd_v, f"{sp.get('selected_model') or 'kinetics'} · R²={_fmt_fixed(sp.get('r_squared'), 4)}"))
    else:
        kpi_cards.append(("SPR / BLI K_D", "UNMEASURED", "No matching kinetics dataset"))

    if "nanodsf_thermal" in modalities_audit:
        th = modalities_audit["nanodsf_thermal"]
        if not th.get("tm_identifiable", True) or th.get("tm_c") is None:
            tm_v = "Unidentifiable"
            sub_t = (
                f"T_agg {_fmt_fixed(th.get('t_agg_c'), 1)}°C"
                if th.get("t_agg_c") is not None
                else "Transition outside scan window"
            )
        else:
            tm2_ok = th.get("tm2_c") is not None and (th.get("tm2_identifiable") is not False)
            tm_v = f"{_fmt_fixed(th.get('tm_c'), 2)} °C" + (f" / {_fmt_fixed(th.get('tm2_c'), 2)} °C" if tm2_ok else "")
            sub_parts: list[str] = []
            if th.get("t_onset_c") is not None:
                sub_parts.append(f"T_onset {_fmt_fixed(th.get('t_onset_c'), 1)}°C")
            if th.get("t_agg_c") is not None:
                sub_parts.append(f"T_agg {_fmt_fixed(th.get('t_agg_c'), 1)}°C")
            sub_t = " · ".join(sub_parts) if sub_parts else "nanoDSF Boltzmann fit"
        kpi_cards.append(("nanoDSF T_m", tm_v, sub_t))
    else:
        kpi_cards.append(("nanoDSF T_m", "UNMEASURED", "No matching thermal trace"))

    if "elisa_4pl" in modalities_audit:
        el = modalities_audit["elisa_4pl"]
        fdr_eval_el = bool(el.get("fdr_evaluable", True))
        if (not fdr_eval_el) or (el["fdr_pass"] and not el.get("xc50_identifiable", True)):
            pot_v = (
                f"≥ {_fmt_num(el.get('xc50_nm_lower_bound'))} nM*"
                if el.get("xc50_nm_lower_bound") is not None
                else (f"≤ {_fmt_num(el.get('xc50_nm_upper_bound'))} nM*" if el.get("xc50_nm_upper_bound") is not None else "Censored")
            )
        elif el["fdr_pass"] and el.get("xc50_nm") is not None:
            pot_v = f"{_fmt_num(el['xc50_nm'])} nM"
        else:
            pot_v = "Inactive (NS)"
        sub_e = f"{el.get('metric_name') or '4PL'} · BH q={_fmt_num(el.get('q_value_bh'), 2)}" + (" · HOOK" if el.get("hook_effect_detected") else "")
        kpi_cards.append(("4PL Potency", pot_v, sub_e))
    else:
        kpi_cards.append(("4PL Potency", "UNMEASURED", "No matching dose-response curve"))

    if "sec_hplc" in modalities_audit:
        sc = modalities_audit["sec_hplc"]
        rs_s = f" · R_s={_fmt_fixed(sc.get('monomer_adjacent_resolution'), 2)}" if sc.get("monomer_adjacent_resolution") is not None else ""
        kpi_cards.append(
            (
                "SEC Monomer",
                f"{_fmt_fixed(sc.get('monomer_pct'), 2)}%",
                f"HMW {_fmt_fixed(sc.get('hmw_pct'), 1)}% · T_f={_fmt_fixed(sc.get('monomer_tailing_factor'), 2)} · N={_fmt_fixed(sc.get('monomer_theoretical_plates'), 0)}{rs_s}",
            )
        )
    else:
        kpi_cards.append(("SEC Monomer", "UNMEASURED", "No matching chromatogram"))

    kpi_html = "\n".join(
        f'<div class="kpi"><div class="kpi-lbl">{escape(lbl)}</div>'
        f'<div class="kpi-val">{escape(val)}</div>'
        f'<div class="kpi-sub">{escape(sub)}</div></div>'
        for lbl, val, sub in kpi_cards
    )

    alarm_rows_html = "\n".join(
        f"<tr>"
        f'<td class="mono">{escape(a["modality"])}</td>'
        f"<td>{_badge_html(a['severity'])}</td>"
        f'<td class="mono strong">{escape(a["code"])}</td>'
        f'<td class="mono">{escape(a["metric"])}</td>'
        f'<td class="mono muted">{escape(a["threshold"])}</td>'
        f'<td>{escape(a["message"])}</td>'
        f"</tr>"
        for a in alarms_ledger
    )

    figures_html = "\n".join(
        f'<section class="card fig-card">'
        f'<div class="card-head"><h3>{escape(sec_title)}</h3><span class="mono muted">{escape(sec_sub)}</span></div>'
        f'<div class="svg-wrap">{svg_str}</div>'
        f"</section>"
        for sec_title, sec_sub, svg_str in svg_panels
    )

    # OWASP RFC-8259 safe JSON-in-HTML embedding: zero raw `<`, `>`, `&`, or JS line separators!
    safe_json_embed = (
        json.dumps(audit_json, indent=2, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    report_title = title or f"AssayLink Biophysical Dossier — {resolved_id}"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; script-src 'none'; base-uri 'none'; form-action 'none';" />
  <title>{escape(report_title)}</title>
  <style>
    :root {{
      --bg: #F8FAFC;
      --card: #FFFFFF;
      --ink: #0F172A;
      --muted: #475569;
      --border: #E2E8F0;
      --teal: #0F766E;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px 20px 56px;
      background: var(--bg);
      color: var(--ink);
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1080px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
    .hero {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 22px 26px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .brand {{ display: flex; align-items: center; gap: 12px; }}
    .logo {{
      width: 38px; height: 38px; border-radius: 10px;
      background: var(--teal); color: #FFFFFF;
      display: flex; align-items: center; justify-content: center;
      font-weight: 800; font-size: 14px; letter-spacing: -0.02em;
    }}
    h1 {{ margin: 0; font-size: 20px; letter-spacing: -0.01em; }}
    .meta {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; }}
    .kpi {{
      background: var(--card); border: 1px solid var(--border); border-radius: 14px;
      padding: 15px 18px;
    }}
    .kpi-lbl {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
    .kpi-val {{ font-size: 22px; font-weight: 800; margin-top: 6px; font-variant-numeric: tabular-nums; }}
    .kpi-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 4px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 16px;
      padding: 20px 22px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 14px; }}
    h2, h3 {{ margin: 0; font-size: 14px; font-weight: 700; letter-spacing: 0.01em; }}
    .svg-wrap svg {{ width: 100%; height: auto; display: block; border-radius: 8px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th {{ text-align: left; font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
    td {{ padding: 8px 10px; border-bottom: 1px solid #F1F5F9; vertical-align: top; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11.5px; }}
    .strong {{ font-weight: 700; }}
    .muted {{ color: var(--muted); }}
    .pill {{
      display: inline-block; padding: 2px 9px; border-radius: 999px;
      font-size: 10.5px; font-weight: 700; letter-spacing: 0.04em; border: 1px solid transparent;
    }}
    .pill-pass {{ background: #ECFDF5; color: #047857; border-color: #A7F3D0; }}
    .pill-warn {{ background: #FFFBEB; color: #B45309; border-color: #FDE68A; }}
    .pill-fail {{ background: #FEF2F2; color: #B91C1C; border-color: #FECACA; }}
    .pill-muted {{ background: #F1F5F9; color: #475569; border-color: #CBD5E1; }}
    pre.methods {{
      margin: 0; white-space: pre-wrap; word-break: break-word;
      background: #F8FAFC; border: 1px solid var(--border); border-radius: 10px;
      padding: 14px 16px; font-size: 11.5px; color: #1E293B;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    @media print {{
      body {{ background: #FFFFFF; padding: 0; }}
      .card, .hero, .kpi {{ box-shadow: none; break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header class="hero">
      <div class="brand">
        <div class="logo">AL</div>
        <div>
          <h1>{escape(report_title)}</h1>
          <div class="meta">AssayLink v{escape(__version__)} · Offline Single-File Biophysical Dossier · MIT / Zero GPL · Strict Molecule Alignment · Generated {escape(created_at)}</div>
        </div>
      </div>
      <div>{_badge_html(overall_qc)}</div>
    </header>

    <section class="kpi-grid">
      {kpi_html}
    </section>

    <section class="card">
      <div class="card-head">
        <h2>Consolidated Biophysical QC Audit Ledger</h2>
        <span class="mono muted">{len(alarms_ledger)} checks across {len(modalities_audit)} measured modalities</span>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Assay</th>
              <th>Status</th>
              <th>Rule Code</th>
              <th>Observed Metric</th>
              <th>Target</th>
              <th>Diagnostic</th>
            </tr>
          </thead>
          <tbody>
            {alarm_rows_html}
          </tbody>
        </table>
      </div>
    </section>

    {figures_html}

    <section class="card">
      <div class="card-head">
        <h2>Reproducible Methods &amp; Software Attribution</h2>
        <span class="mono muted">schema: assaylink.biophysical_dossier.v1</span>
      </div>
      <pre class="methods">{escape(methods_text)}</pre>
    </section>
  </div>
  <script type="application/json" id="assaylink-dossier-audit">
{safe_json_embed}
  </script>
</body>
</html>
"""

    return {
        "molecule_id": resolved_id,
        "overall_qc": overall_qc,
        "filename_stem": validate_safe_stem(resolved_id, fallback="biophysical_dossier"),
        "html": html_doc,
        "audit_json": audit_json,
    }


def export_biophysical_dossier(
    *,
    output_dir: str | Path,
    dossier: dict[str, Any],
    stem: str | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Write offline single-file HTML Biophysical Dossier and companion JSON audit summary to disk."""
    out_dir = validate_safe_path(output_dir, allow_dir=True, base_dir=base_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = validate_safe_stem(
        stem or str(dossier.get("filename_stem") or "biophysical_dossier"),
        fallback="biophysical_dossier",
    )

    html_path = safe_child_path(out_dir, f"{safe_stem}_biophysical_dossier.html")
    json_path = safe_child_path(out_dir, f"{safe_stem}_dossier_audit.json")

    html_path.write_text(str(dossier["html"]), encoding="utf-8", newline="\n")
    json_path.write_text(
        json.dumps(dossier["audit_json"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    return {
        "output_dir": str(out_dir),
        "molecule_id": dossier["molecule_id"],
        "overall_qc": dossier["overall_qc"],
        "dossier_html": str(html_path),
        "dossier_audit_json": str(json_path),
        "modalities_present": dossier["audit_json"]["modalities_present"],
        "modalities_unmeasured": dossier["audit_json"]["modalities_unmeasured"],
    }
