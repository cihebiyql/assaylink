"""Publication-grade pure editable vector SVG plotters for biophysical assays (zero matplotlib dependency).

Produces crisp Nature/Science/ACS-ready standalone SVGs with:
  - Colorblind-safe Okabe-Ito / editorial scientific palettes (hex-validated via `safe_hex_color`)
  - Fully XML-escaped text annotations (zero raw HTML/SVG injection)
  - Stacked residual diagnostic subplots for SPR/BLI, nanoDSF, and 4PL curves
  - Embedded QC traffic-light strip and fitted parameter + 95% CI summary boxes
"""

from __future__ import annotations

import math
from typing import Any
from xml.sax.saxutils import escape

from assaylink.security import safe_hex_color

# Colorblind-safe scientific palette (Okabe-Ito / Nature editorial inspired)
PALETTE = [
    "#0F766E",  # Deep Teal
    "#2563EB",  # Cobalt Blue
    "#D97706",  # Amber
    "#7C3AED",  # Violet
    "#DC2626",  # Crimson
    "#0891B2",  # Cyan
    "#4F46E5",  # Indigo
    "#65A30D",  # Olive
]

QC_COLORS = {
    "PASS": ("#059669", "#ECFDF5", "#A7F3D0"),
    "WARN": ("#D97706", "#FFFBEB", "#FDE68A"),
    "FAIL": ("#DC2626", "#FEF2F2", "#FECACA"),
}


def _fmt_sci(v: float | None, sig: int = 3) -> str:
    if v is None or not math.isfinite(v):
        return "N/A"
    if abs(v) == 0.0:
        return "0"
    if abs(v) >= 1e4 or abs(v) < 1e-2:
        return f"{v:.{sig - 1}e}"
    return f"{v:.{sig}g}"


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


def _polyline(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)


def _qc_badge_svg(x: float, y: float, status: str) -> str:
    st = status if status in QC_COLORS else "WARN"
    fg, bg, bd = QC_COLORS[st]
    return (
        f'<g transform="translate({x:.1f},{y:.1f})">'
        f'<rect width="66" height="22" rx="11" fill="{safe_hex_color(bg)}" stroke="{safe_hex_color(bd)}" stroke-width="1"/>'
        f'<circle cx="13" cy="11" r="4" fill="{safe_hex_color(fg)}"/>'
        f'<text x="23" y="15" font-size="11" font-weight="700" fill="{safe_hex_color(fg)}">{escape(st)}</text>'
        f"</g>"
    )


def render_kinetics_svg(fit: dict[str, Any], *, title: str | None = None) -> str:
    """Render publication-grade multi-concentration SPR/BLI sensorgram + global 1:1 fit + residual panel."""
    width, height = 840, 560
    ml, mr, mt = 76, 210, 62
    main_h, gap, res_h = 310, 26, 96
    pw = width - ml - mr
    res_top = mt + main_h + gap

    curves = fit.get("curves") or []
    params = fit.get("parameters") or {}
    gof = fit.get("goodness_of_fit") or {}
    unit = str(fit.get("response_unit") or "RU")
    t_diss = float(fit.get("dissociation_start_s", 120.0))
    t_assoc = float(fit.get("association_start_s", 0.0))
    qc_status = str(fit.get("qc_status") or "PASS")
    model_label = str(fit.get("model") or "1:1 Langmuir global fit")
    heading = title or f"SPR/BLI Kinetics ({fit.get('selected_model', 'langmuir_1to1')}) — {fit.get('sample_id', 'Sample')}"

    all_t = [t for c in curves for t in c.get("time_s", [])] or [0.0, 300.0]
    all_y = [y for c in curves for y in (c.get("response", []) + c.get("fitted", []))] or [0.0, 100.0]
    all_r = [r for c in curves for r in c.get("residuals", [])] or [-1.0, 1.0]

    tmin, tmax = min(all_t), max(all_t)
    raw_ymin, raw_ymax = min(all_y), max(all_y)
    yspan = max(raw_ymax - raw_ymin, 1.0)
    ymin = min(0.0, raw_ymin - 0.05 * yspan) if raw_ymax >= 0 else raw_ymin - 0.08 * yspan
    ymax = max(raw_ymax + 0.08 * yspan, ymin + 1.0)
    if abs(tmax - tmin) < 1e-6:
        tmax = tmin + 10.0
    if abs(ymax - ymin) < 1e-6:
        ymax = ymin + 10.0
    rmax_abs = max(abs(min(all_r)), abs(max(all_r)), 0.5) * 1.15

    def sx(v: float) -> float:
        return ml + (v - tmin) / (tmax - tmin) * pw

    def sy(v: float) -> float:
        return mt + main_h - (v - ymin) / (ymax - ymin) * main_h

    def sr(v: float) -> float:
        return res_top + res_h / 2.0 - (v / rmax_abs) * (res_h / 2.0)

    aicc_txt = f" · AICc = {_fmt_fixed(gof.get('aicc'), 1)}" if gof.get("aicc") is not None else ""
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#FFFFFF" rx="8"/>',
        f'<text x="{ml}" y="30" font-size="16" font-weight="700" fill="#0F172A">{escape(heading)}</text>',
        f'<text x="{ml}" y="48" font-size="11" fill="#475569">{escape(model_label)} · R² = {_fmt_fixed(gof.get("r_squared"), 4)} · RMSD = {_fmt_fixed(gof.get("rmsd"), 3)} {escape(unit)}{escape(aicc_txt)}</text>',
        _qc_badge_svg(width - 92, 16, qc_status),
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{main_h}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>',
        f'<rect x="{ml}" y="{res_top}" width="{pw}" height="{res_h}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>',
    ]

    # Grid & axis ticks
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tv = tmin + frac * (tmax - tmin)
        yv = ymin + frac * (ymax - ymin)
        px = sx(tv)
        py = sy(yv)
        lines.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + main_h}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<line x1="{px:.1f}" y1="{res_top}" x2="{px:.1f}" y2="{res_top + res_h}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{res_top + res_h + 18}" text-anchor="middle" font-size="10" fill="#475569">{tv:.0f}</text>')
        lines.append(f'<text x="{ml - 8}" y="{py + 3.5:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv:.1f}</text>')

    # Residual zero line & ticks
    lines.append(f'<line x1="{ml}" y1="{sr(0):.1f}" x2="{ml + pw}" y2="{sr(0):.1f}" stroke="#94A3B8" stroke-dasharray="4,3" stroke-width="1"/>')
    for rv in (-rmax_abs * 0.8, 0.0, rmax_abs * 0.8):
        lines.append(f'<text x="{ml - 8}" y="{sr(rv) + 3.5:.1f}" text-anchor="end" font-size="9" fill="#64748B">{rv:+.1f}</text>')

    # Association / Dissociation vertical marker
    if tmin < t_diss < tmax:
        xd = sx(t_diss)
        lines.append(f'<line x1="{xd:.1f}" y1="{mt}" x2="{xd:.1f}" y2="{mt + main_h}" stroke="#64748B" stroke-dasharray="5,4" stroke-width="1.2"/>')
        lines.append(f'<line x1="{xd:.1f}" y1="{res_top}" x2="{xd:.1f}" y2="{res_top + res_h}" stroke="#64748B" stroke-dasharray="5,4" stroke-width="1"/>')
        lines.append(f'<text x="{xd + 5:.1f}" y="{mt + 14}" font-size="10" font-weight="600" fill="#475569">Dissociation ({t_diss:.0f} s)</text>')
    if tmin < t_assoc < t_diss:
        xa = sx(t_assoc)
        lines.append(f'<line x1="{xa:.1f}" y1="{mt}" x2="{xa:.1f}" y2="{mt + main_h}" stroke="#94A3B8" stroke-dasharray="3,3" stroke-width="1"/>')

    # Draw traces (highest conc last for foreground crispness)
    for idx, c in enumerate(curves):
        col = safe_hex_color(PALETTE[idx % len(PALETTE)])
        ts = c.get("time_s", [])
        ys = c.get("response", [])
        fs = c.get("fitted", [])
        rs = c.get("residuals", [])
        step = max(1, len(ts) // 240)
        raw_pts = [(sx(ts[i]), sy(ys[i])) for i in range(0, len(ts), step)]
        fit_pts = [(sx(ts[i]), sy(fs[i])) for i in range(0, len(ts), step)]
        res_pts = [(sx(ts[i]), sr(rs[i])) for i in range(0, len(ts), step)]
        if raw_pts:
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.4" stroke-opacity="0.45" points="{_polyline(raw_pts)}"/>')
        if fit_pts:
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.1" points="{_polyline(fit_pts)}"/>')
        if res_pts:
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.2" stroke-opacity="0.75" points="{_polyline(res_pts)}"/>')

    # Axis titles
    lines.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" font-size="12" font-weight="600" fill="#1E293B">Time (s)</text>')
    lines.append(f'<text x="22" y="{mt + main_h / 2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#1E293B" transform="rotate(-90 22 {mt + main_h / 2:.1f})">Response ({escape(unit)})</text>')
    lines.append(f'<text x="22" y="{res_top + res_h / 2:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#475569" transform="rotate(-90 22 {res_top + res_h / 2:.1f})">Residuals</text>')

    # Right sidebar: Legend (capped at 8 rows to avoid colliding with parameter card) + Parameter Card
    lx = ml + pw + 18
    lines.append(f'<text x="{lx}" y="{mt + 12}" font-size="11" font-weight="700" fill="#0F172A">Concentrations</text>')
    shown_curves = list(reversed(curves))[:8]
    for idx, c in enumerate(shown_curves):
        orig_i = len(curves) - 1 - idx
        col = safe_hex_color(PALETTE[orig_i % len(PALETTE)])
        ly = mt + 28 + idx * 17
        lines.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 16}" y2="{ly}" stroke="{col}" stroke-width="2.4"/>')
        lines.append(f'<text x="{lx + 22}" y="{ly + 3.5}" font-size="10" fill="#334155">{_fmt_sci(c["concentration_nm"], 3)} nM</text>')

    card_y = mt + 36 + len(shown_curves) * 17 + 8
    card_y = min(card_y, mt + main_h - 158)
    koff_ident = bool(params.get("k_off_identifiable", True))
    koff_status = str(params.get("k_off_status") or "").strip()
    unident_lbl = f"Unidentifiable ({koff_status})" if koff_status and koff_status != "resolved" else "Unidentifiable"
    kd_ub = params.get("kd_nm_upper_bound")
    koff_ub = params.get("k_off_upper_bound_s_inv")
    if koff_ident:
        kd_str = f'{_fmt_sci(params.get("kd_nm"), 3)} nM'
    elif kd_ub is not None:
        kd_str = f'<= {_fmt_sci(kd_ub, 3)} nM (cap)'
    else:
        kd_str = unident_lbl
    if koff_ident:
        koff_str = f'{_fmt_sci(params.get("k_off_s_inv"), 3)} s⁻¹'
    elif koff_ub is not None:
        koff_str = f'<= {_fmt_sci(koff_ub, 2)} s⁻¹'
    else:
        koff_str = unident_lbl
    diag = fit.get("diagnostics") or {}
    decay_raw = diag.get("top_curve_dissociation_decay_pct")
    if decay_raw is None:
        decay_raw = diag.get("observed_dissociation_decay_pct")
    decay_str = f"{float(decay_raw):.1f}%" if (decay_raw is not None and math.isfinite(float(decay_raw))) else "—"
    extra_line = ""
    if params.get("damkohler_number") is not None:
        extra_line = f'Da = {params["damkohler_number"]:.2f} · k_t = {_fmt_sci(params.get("k_t_unit_m_inv_s_inv"), 2)}'
    elif params.get("k_a2_s_inv") is not None:
        extra_line = f'k_a2 = {_fmt_sci(params.get("k_a2_s_inv"), 2)} · k_d2 = {_fmt_sci(params.get("k_d2_s_inv"), 2)}'
    else:
        spread_v = (diag.get("local_rmax") or {}).get("spread_ratio")
        extra_line = f"Local Rmax spread: {float(spread_v):.2f}x" if spread_v is not None else "Local Rmax spread: N/A"
    lines.extend(
        [
            f'<rect x="{lx - 4}" y="{card_y}" width="184" height="154" rx="6" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>',
            f'<text x="{lx + 6}" y="{card_y + 18}" font-size="10.5" font-weight="700" fill="#0F172A">{escape(str(fit.get("selected_model") or "langmuir_1to1")[:24])}</text>',
            f'<text x="{lx + 6}" y="{card_y + 38}" font-size="10" fill="#334155">K_D: <tspan font-weight="700" fill="#0F172A">{escape(kd_str)}</tspan></text>',
            f'<text x="{lx + 6}" y="{card_y + 56}" font-size="10" fill="#334155">k_on: {_fmt_sci(params.get("k_on_m_inv_s_inv"), 3)} M⁻¹s⁻¹</text>',
            f'<text x="{lx + 6}" y="{card_y + 74}" font-size="10" fill="#334155">k_off: {escape(koff_str)}</text>',
            f'<text x="{lx + 6}" y="{card_y + 92}" font-size="10" fill="#334155">Rmax: {_fmt_sci(params.get("rmax"), 3)} {escape(unit)}</text>',
            f'<text x="{lx + 6}" y="{card_y + 112}" font-size="9.5" fill="#475569">Top Decay: {escape(decay_str)}</text>',
            f'<text x="{lx + 6}" y="{card_y + 130}" font-size="9.2" fill="#475569">{escape(extra_line)}</text>',
        ]
    )

    lines.append("</svg>")
    return "\n".join(lines)


def render_thermal_svg(batch_or_sample: dict[str, Any], *, sample_id: str | None = None, title: str | None = None) -> str:
    """Render publication-grade nanoDSF/DSF dual-panel SVG (Ratio + Boltzmann fit on top, dR/dT below)."""
    samples = batch_or_sample.get("samples") if "samples" in batch_or_sample else [batch_or_sample]
    if not samples:
        raise ValueError("No thermal samples to render.")
    if sample_id:
        match = next((s for s in samples if str(s.get("sample_id") or "") == sample_id), None)
        if match is None:
            raise ValueError(f"Thermal sample_id `{sample_id}` not found in loaded batch.")
        focus = match
    else:
        focus = samples[0]

    width, height = 840, 560
    ml, mr, mt = 76, 200, 62
    top_h, gap, bot_h = 260, 28, 138
    pw = width - ml - mr
    bot_top = mt + top_h + gap

    heading = title or f"nanoDSF Thermal Stability — {focus['sample_id']}"
    qc_status = str(focus.get("qc_status") or "PASS")

    all_t = [t for s in samples for t in s["trace"]["temperature_c"]]
    all_r = [v for s in samples for v in s["trace"]["ratio"]]
    all_d = [v for s in samples for v in s["trace"]["first_derivative"]]

    tmin, tmax = min(all_t), max(all_t)
    rmin, rmax = min(all_r), max(all_r)
    dmin, dmax = min(all_d), max(all_d)
    rpad = max(0.02, (rmax - rmin) * 0.1)
    dpad = max(1e-4, (dmax - dmin) * 0.12)
    rmin, rmax = rmin - rpad, rmax + rpad
    dmin, dmax = dmin - dpad, dmax + dpad

    def sx(v: float) -> float:
        return ml + (v - tmin) / max(tmax - tmin, 1e-6) * pw

    def sy(v: float) -> float:
        return mt + top_h - (v - rmin) / max(rmax - rmin, 1e-6) * top_h

    def sd(v: float) -> float:
        return bot_top + bot_h - (v - dmin) / max(dmax - dmin, 1e-6) * bot_h

    focus_tm_ident = bool(focus.get("tm_identifiable", True)) and focus.get("tm_c") is not None
    focus_tm2_ident = focus_tm_ident and (focus.get("tm2_identifiable") is not False) and focus.get("tm2_c") is not None
    ci = focus.get("tm_ci95_c") or [None, None]
    ci_txt = f"[{float(ci[0]):.2f}, {float(ci[1]):.2f}] °C" if (focus_tm_ident and ci[0] is not None and ci[1] is not None) else "N/A"
    tm2_sub = f" · T_m2 = {float(focus['tm2_c']):.2f} °C" if focus_tm2_ident else ""
    tagg_sub = f" · T_agg = {float(focus['t_agg_c']):.2f} °C" if focus.get("t_agg_c") is not None else ""
    r2_val = (focus.get("goodness_of_fit") or {}).get("r_squared")
    r2_txt = f"{float(r2_val):.4f}" if r2_val is not None else "N/A"
    tm_head_txt = (
        f"T_m1 = {float(focus['tm_c']):.2f} °C (95% CI {ci_txt})"
        if focus_tm_ident
        else "T_m1 = Unidentifiable"
    )

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#FFFFFF" rx="8"/>',
        f'<text x="{ml}" y="30" font-size="16" font-weight="700" fill="#0F172A">{escape(heading)}</text>',
        f'<text x="{ml}" y="48" font-size="11" fill="#475569">{escape(tm_head_txt)}{escape(tm2_sub)}{escape(tagg_sub)} · R² = {escape(r2_txt)}</text>',
        _qc_badge_svg(width - 92, 16, qc_status),
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{top_h}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>',
        f'<rect x="{ml}" y="{bot_top}" width="{pw}" height="{bot_h}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>',
    ]

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tv = tmin + frac * (tmax - tmin)
        rv = rmin + frac * (rmax - rmin)
        dv = dmin + frac * (dmax - dmin)
        px = sx(tv)
        py = sy(rv)
        pd = sd(dv)
        lines.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + top_h}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<line x1="{px:.1f}" y1="{bot_top}" x2="{px:.1f}" y2="{bot_top + bot_h}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<line x1="{ml}" y1="{pd:.1f}" x2="{ml + pw}" y2="{pd:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{bot_top + bot_h + 18}" text-anchor="middle" font-size="10" fill="#475569">{tv:.0f}</text>')
        lines.append(f'<text x="{ml - 8}" y="{py + 3.5:.1f}" text-anchor="end" font-size="10" fill="#475569">{rv:.2f}</text>')
        lines.append(f'<text x="{ml - 8}" y="{pd + 3.5:.1f}" text-anchor="end" font-size="9" fill="#64748B">{dv:.3f}</text>')

    # Always include `focus` inside plotted samples so sample #9+ is never dropped!
    plotted_samples = ([focus] + [s for s in samples if s["sample_id"] != focus["sample_id"]])[:8]
    for idx, s in enumerate(plotted_samples):
        col = safe_hex_color(PALETTE[idx % len(PALETTE)])
        tr = s["trace"]
        ts = tr["temperature_c"]
        raw_pts = [(sx(ts[i]), sy(tr["ratio"][i])) for i in range(len(ts))]
        fit_pts = [(sx(ts[i]), sy(tr["fitted"][i])) for i in range(len(ts))]
        der_pts = [(sx(ts[i]), sd(tr["first_derivative"][i])) for i in range(len(ts))]
        is_focus = s["sample_id"] == focus["sample_id"]
        op = "1.0" if is_focus else "0.55"
        sw = "2.2" if is_focus else "1.4"
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.2" stroke-opacity="0.35" points="{_polyline(raw_pts)}"/>')
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" stroke-opacity="{op}" points="{_polyline(fit_pts)}"/>')
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" stroke-opacity="{op}" points="{_polyline(der_pts)}"/>')

        if is_focus:
            s_tm_ident = bool(s.get("tm_identifiable", True)) and s.get("tm_c") is not None
            s_tm2_ident = s_tm_ident and (s.get("tm2_identifiable") is not False) and s.get("tm2_c") is not None
            if s_tm_ident:
                tm_v = float(s["tm_c"])
                if tmin <= tm_v <= tmax:
                    xtm = sx(tm_v)
                    lines.append(f'<line x1="{xtm:.1f}" y1="{mt}" x2="{xtm:.1f}" y2="{bot_top + bot_h}" stroke="{col}" stroke-dasharray="5,3" stroke-width="1.3"/>')
                    lines.append(f'<text x="{xtm + 4:.1f}" y="{mt + 14}" font-size="10" font-weight="700" fill="{col}">T_m1 {tm_v:.1f}°C</text>')
            if s_tm2_ident:
                tm2_v = float(s["tm2_c"])
                if tmin <= tm2_v <= tmax:
                    xtm2 = sx(tm2_v)
                    lines.append(f'<line x1="{xtm2:.1f}" y1="{mt}" x2="{xtm2:.1f}" y2="{bot_top + bot_h}" stroke="#7C3AED" stroke-dasharray="5,3" stroke-width="1.3"/>')
                    lines.append(f'<text x="{xtm2 + 4:.1f}" y="{mt + 28}" font-size="10" font-weight="700" fill="#7C3AED">T_m2 {tm2_v:.1f}°C</text>')
            if s.get("t_agg_c") is not None:
                tagg_v = float(s["t_agg_c"])
                if tmin <= tagg_v <= tmax:
                    xagg = sx(tagg_v)
                    agg_anchor = "start" if xagg < ml + 75 else "end"
                    agg_dx = 4.0 if agg_anchor == "start" else -4.0
                    lines.append(f'<line x1="{xagg:.1f}" y1="{mt}" x2="{xagg:.1f}" y2="{bot_top + bot_h}" stroke="#D97706" stroke-dasharray="3,2" stroke-width="1.4"/>')
                    lines.append(f'<text x="{xagg + agg_dx:.1f}" y="{mt + 42}" text-anchor="{agg_anchor}" font-size="9.5" font-weight="700" fill="#D97706">T_agg {tagg_v:.1f}°C</text>')
            if s_tm_ident and s.get("t_onset_c") is not None:
                ton_v = float(s["t_onset_c"])
                if tmin <= ton_v <= tmax:
                    xon = sx(ton_v)
                    lines.append(f'<line x1="{xon:.1f}" y1="{mt}" x2="{xon:.1f}" y2="{mt + top_h}" stroke="#64748B" stroke-dasharray="3,3" stroke-width="1"/>')
                    lines.append(f'<text x="{xon + 4:.1f}" y="{mt + top_h - 8}" font-size="9.5" fill="#475569">T_onset {ton_v:.1f}°C</text>')

    # Legend
    lx = ml + pw + 16
    lines.append(f'<text x="{lx}" y="{mt + 12}" font-size="11" font-weight="700" fill="#0F172A">Variants (T_m / ΔT_m)</text>')
    for idx, s in enumerate(plotted_samples):
        col = safe_hex_color(PALETTE[idx % len(PALETTE)])
        ly = mt + 30 + idx * 24
        s_tm_ident = bool(s.get("tm_identifiable", True)) and s.get("tm_c") is not None
        if s_tm_ident:
            dtm_raw = s.get("delta_tm_c")
            dtm_txt = f" ({float(dtm_raw):+.1f}°C)" if dtm_raw is not None else ""
            leg_lbl = f"{float(s['tm_c']):.1f}°C{dtm_txt}"
        else:
            leg_lbl = "Unidentifiable"
        lines.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 14}" y2="{ly}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 20}" y="{ly + 3.5}" font-size="10" font-weight="600" fill="#0F172A">{escape(str(s["sample_id"])[:16])}</text>')
        lines.append(f'<text x="{lx + 20}" y="{ly + 15}" font-size="9.5" fill="#475569">{escape(leg_lbl)}</text>')

    lines.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" font-size="12" font-weight="600" fill="#1E293B">Temperature (°C)</text>')
    lines.append(f'<text x="22" y="{mt + top_h / 2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#1E293B" transform="rotate(-90 22 {mt + top_h / 2:.1f})">Ratio F350 / F330</text>')
    lines.append(f'<text x="22" y="{bot_top + bot_h / 2:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#475569" transform="rotate(-90 22 {bot_top + bot_h / 2:.1f})">d(Ratio)/dT</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def render_dose_response_svg(batch_or_sample: dict[str, Any], *, sample_id: str | None = None, title: str | None = None) -> str:
    """Render publication-grade 4PL dose-response semi-log SVG with replicate error bars & BH-FDR annotations."""
    samples = batch_or_sample.get("samples") if "samples" in batch_or_sample else [batch_or_sample]
    if not samples:
        raise ValueError("No 4PL samples to render.")
    if sample_id:
        match = next((s for s in samples if str(s.get("sample_id") or "") == sample_id), None)
        if match is None:
            raise ValueError(f"Dose-response sample_id `{sample_id}` not found in loaded batch.")
        focus = match
    else:
        focus = samples[0]
    resp_label = str(batch_or_sample.get("response_label") or "Response")
    heading = title or f"4PL Dose-Response ({focus['metric_name']}) — {focus['sample_id']}"
    qc_status = str(focus.get("qc_status") or "PASS")

    width, height = 840, 560
    ml, mr, mt = 76, 210, 62
    main_h, gap, res_h = 310, 26, 96
    pw = width - ml - mr
    res_top = mt + main_h + gap

    all_lx = [v for s in samples for v in s["curve_grid"]["log10_conc_nm"]] or [-1.0, 2.0]
    all_y = [v for s in samples for v in (s["points"]["response"] + s["curve_grid"]["fitted"])] or [0.0, 1.0]
    all_r = focus["points"]["residuals"] or [-0.05, 0.05]

    xmin, xmax = min(all_lx), max(all_lx)
    ymin, ymax = min(all_y), max(all_y)
    ypad = max(0.05, (ymax - ymin) * 0.12)
    ymin, ymax = ymin - ypad, ymax + ypad
    rmax_abs = max(abs(min(all_r)), abs(max(all_r)), 0.05) * 1.2

    def sx(v: float) -> float:
        return ml + (v - xmin) / max(xmax - xmin, 1e-6) * pw

    def sy(v: float) -> float:
        return mt + main_h - (v - ymin) / max(ymax - ymin, 1e-6) * main_h

    def sr(v: float) -> float:
        return res_top + res_h / 2.0 - (v / rmax_abs) * (res_h / 2.0)

    q_val = focus["statistics"]["q_value_bh"]
    fdr_eval = bool(focus["statistics"].get("fdr_evaluable", True))
    fdr_ok = bool(focus["statistics"].get("fdr_pass", False))
    xc50_ident = bool(focus.get("xc50_identifiable", True)) and focus.get("xc50_nm") is not None
    lof_p = focus["statistics"].get("lack_of_fit_p")
    lof_txt = f" · LOF p = {_fmt_sci(lof_p, 2)}" if (fdr_ok and lof_p is not None) else ""
    hk_txt = " · HOOK SUSPECTED" if (focus.get("hook_effect") or {}).get("detected") else ""
    metric_escaped = escape(str(focus.get("metric_name") or "IC50"))
    if (not fdr_eval) or (fdr_ok and not xc50_ident):
        lb = focus.get("xc50_nm_lower_bound")
        ub = focus.get("xc50_nm_upper_bound")
        tag = "extrapolated" if (fdr_eval and focus.get("xc50_extrapolated")) else "censored"
        bound_str = (
            f"{metric_escaped} &gt;= {_fmt_sci(lb, 3)} nM ({tag})"
            if lb is not None
            else (f"{metric_escaped} &lt;= {_fmt_sci(ub, 3)} nM ({tag})" if ub is not None else "Censored asymptote")
        )
        potency_sub = bound_str
    elif fdr_ok:
        potency_sub = f'{metric_escaped} = {_fmt_sci(focus["xc50_nm"], 3)} nM · Hill = {focus["hill_slope"]:.2f}'
    else:
        potency_sub = "Inactive (BH-FDR NS)"
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#FFFFFF" rx="8"/>',
        f'<text x="{ml}" y="30" font-size="16" font-weight="700" fill="#0F172A">{escape(heading)}</text>',
        f'<text x="{ml}" y="48" font-size="11" fill="#475569">{potency_sub} · R² = {focus["goodness_of_fit"]["r_squared"]:.4f} · BH q = {_fmt_sci(q_val, 2)}{escape(lof_txt)}{escape(hk_txt)}</text>',
        _qc_badge_svg(width - 92, 16, qc_status),
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{main_h}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>',
        f'<rect x="{ml}" y="{res_top}" width="{pw}" height="{res_h}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>',
    ]

    # Log10 decade gridlines
    lo_dec = math.floor(xmin)
    hi_dec = math.ceil(xmax)
    for dec in range(lo_dec, hi_dec + 1):
        if xmin <= dec <= xmax:
            px = sx(float(dec))
            lines.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + main_h}" stroke="#E2E8F0" stroke-width="1"/>')
            lines.append(f'<line x1="{px:.1f}" y1="{res_top}" x2="{px:.1f}" y2="{res_top + res_h}" stroke="#E2E8F0" stroke-width="1"/>')
            lines.append(f'<text x="{px:.1f}" y="{res_top + res_h + 18}" text-anchor="middle" font-size="10" fill="#475569">10^{dec}</text>')

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = ymin + frac * (ymax - ymin)
        py = sy(yv)
        lines.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<text x="{ml - 8}" y="{py + 3.5:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv:.2f}</text>')

    lines.append(f'<line x1="{ml}" y1="{sr(0):.1f}" x2="{ml + pw}" y2="{sr(0):.1f}" stroke="#94A3B8" stroke-dasharray="4,3" stroke-width="1"/>')

    # Focus IC50/EC50 CI band (ONLY drawn when BH-FDR passes and point estimate is identifiable!)
    ci = focus.get("xc50_ci95_nm") or [None, None]
    if fdr_ok and xc50_ident and ci[0] is not None and ci[1] is not None and ci[0] > 0 and ci[1] > 0:
        x1 = max(ml, min(ml + pw, sx(math.log10(ci[0]))))
        x2 = max(ml, min(ml + pw, sx(math.log10(ci[1]))))
        if x2 > x1:
            lines.append(f'<rect x="{x1:.1f}" y="{mt}" width="{x2 - x1:.1f}" height="{main_h}" fill="#0F766E" fill-opacity="0.10"/>')
    if fdr_ok and xc50_ident and xmin <= focus["log10_xc50_nm"] <= xmax:
        xmid = sx(focus["log10_xc50_nm"])
        lines.append(f'<line x1="{xmid:.1f}" y1="{mt}" x2="{xmid:.1f}" y2="{mt + main_h}" stroke="#0F766E" stroke-dasharray="5,3" stroke-width="1.3"/>')

    # Always include `focus` inside plotted samples so sample #9+ is never dropped!
    plotted_4pl = ([focus] + [s for s in samples if s["sample_id"] != focus["sample_id"]])[:8]
    for idx, s in enumerate(plotted_4pl):
        col = safe_hex_color(PALETTE[idx % len(PALETTE)])
        is_focus = s["sample_id"] == focus["sample_id"]
        op = "1.0" if is_focus else "0.52"
        sw = "2.4" if is_focus else "1.4"
        gx = s["curve_grid"]["log10_conc_nm"]
        gy = s["curve_grid"]["fitted"]
        pts = [(sx(gx[i]), sy(gy[i])) for i in range(len(gx))]
        dash = ' stroke-dasharray="4,3"' if not s["statistics"]["fdr_pass"] else ""
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" stroke-opacity="{op}"{dash} points="{_polyline(pts)}"/>')

        for rep in s["replicates"]:
            rx = sx(rep["log10_conc_nm"])
            ry = sy(rep["mean"])
            if rep["sd"] > 0:
                y_hi = sy(rep["mean"] + rep["sd"])
                y_lo = sy(rep["mean"] - rep["sd"])
                lines.append(f'<line x1="{rx:.1f}" y1="{y_hi:.1f}" x2="{rx:.1f}" y2="{y_lo:.1f}" stroke="{col}" stroke-opacity="{op}" stroke-width="1.2"/>')
            lines.append(f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="{"3.8" if is_focus else "2.7"}" fill="{col}" fill-opacity="{op}" stroke="#FFFFFF" stroke-width="0.9"/>')

    # Focus residuals
    for lx_pt, rv in zip(focus["points"]["log10_conc_nm"], focus["points"]["residuals"], strict=True):
        lines.append(f'<circle cx="{sx(lx_pt):.1f}" cy="{sr(rv):.1f}" r="3.0" fill="#0F766E" fill-opacity="0.8"/>')

    # Legend
    lx = ml + pw + 16
    lines.append(f'<text x="{lx}" y="{mt + 12}" font-size="11" font-weight="700" fill="#0F172A">Variants ({metric_escaped} / FDR)</text>')
    for idx, s in enumerate(plotted_4pl):
        col = safe_hex_color(PALETTE[idx % len(PALETTE)])
        ly = mt + 30 + idx * 25
        s_ident = bool(s.get("xc50_identifiable", True)) and s.get("xc50_nm") is not None
        if not s_ident:
            tag = "CENS"
            val_txt = "Censored"
        elif s["statistics"]["fdr_pass"]:
            tag = "FDR✓"
            val_txt = f"{_fmt_sci(s['xc50_nm'], 3)} nM"
        else:
            tag = "NS"
            val_txt = "Inactive"
        lines.append(f'<circle cx="{lx + 6}" cy="{ly}" r="4" fill="{col}"/>')
        lines.append(f'<text x="{lx + 16}" y="{ly + 3.5}" font-size="10" font-weight="600" fill="#0F172A">{escape(str(s["sample_id"])[:16])}</text>')
        lines.append(f'<text x="{lx + 16}" y="{ly + 15}" font-size="9.5" fill="#475569">{escape(val_txt)} · {tag}</text>')

    lines.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" font-size="12" font-weight="600" fill="#1E293B">Concentration (nM, log₁₀ scale)</text>')
    lines.append(f'<text x="22" y="{mt + main_h / 2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#1E293B" transform="rotate(-90 22 {mt + main_h / 2:.1f})">{escape(resp_label)}</text>')
    lines.append(f'<text x="22" y="{res_top + res_h / 2:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#475569" transform="rotate(-90 22 {res_top + res_h / 2:.1f})">Residuals</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def render_sec_svg(batch_or_sample: dict[str, Any], *, sample_id: str | None = None, title: str | None = None) -> str:
    """Render publication-grade SEC-HPLC chromatogram with EMG/Gaussian deconvolved peak fills & residual strip."""
    samples = batch_or_sample.get("samples") if "samples" in batch_or_sample else [batch_or_sample]
    if not samples:
        raise ValueError("No SEC chromatograms to render.")
    if sample_id:
        match = next((s for s in samples if str(s.get("sample_id") or "") == sample_id), None)
        if match is None:
            raise ValueError(f"SEC sample_id `{sample_id}` not found in loaded batch.")
        focus = match
    else:
        focus = samples[0]

    tr = focus["trace"]
    try:
        xs = [float(v) for v in (tr.get("x") or [])]
        y_corr = [float(v) for v in (tr.get("corrected_signal") or [])]
        y_raw = [float(v) for v in (tr.get("raw_signal") or [])]
        y_base = [float(v) for v in (tr.get("baseline") or [])]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"SEC trace `{focus.get('sample_id')}` contains non-numeric coordinate values.") from exc
    if len(xs) < 2 or len(y_corr) != len(xs) or not all(math.isfinite(v) for v in xs + y_corr):
        raise ValueError(f"SEC trace `{focus.get('sample_id')}` has empty, mismatched, or non-finite coordinate arrays.")
    if len(y_raw) != len(xs):
        y_raw = list(y_corr)
    if len(y_base) != len(xs):
        y_base = [0.0] * len(xs)

    def _safe_float_list(raw_seq: Any) -> list[float] | None:
        if not isinstance(raw_seq, list) or len(raw_seq) != len(xs):
            return None
        try:
            vals = [float(v) for v in raw_seq]
        except (TypeError, ValueError):
            return None
        return vals if all(math.isfinite(v) for v in vals) else None

    y_fit = _safe_float_list(tr.get("fitted_signal")) or list(y_corr)
    residuals = _safe_float_list(tr.get("residuals")) or []
    raw_comps = tr.get("components") or []
    components: list[dict[str, Any]] = []
    for c in raw_comps:
        if not isinstance(c, dict):
            continue
        cy_safe = _safe_float_list(c.get("y_fit"))
        if cy_safe is not None:
            components.append({**c, "y_fit": cy_safe})
    deconv = focus.get("deconvolution") or {}
    has_deconv = (
        bool(components)
        and len(components) == len(raw_comps)
        and len(residuals) == len(xs)
        and deconv.get("method") in ("emg_deconvolution", "gaussian_deconvolution")
    )

    width = 840
    height = 550 if has_deconv else 480
    ml, mr, mt = 76, 200, 64
    pw = width - ml - mr
    main_h = 304 if has_deconv else (height - mt - 58)
    gap, res_h = 24, 88
    res_top = mt + main_h + gap

    summary = focus["summary"]
    x_unit = str(focus.get("x_unit") or "mL")
    y_unit = str(focus.get("y_unit") or "mAU")
    method_lbl = {
        "emg_deconvolution": "EMG Deconv",
        "gaussian_deconvolution": "Gaussian Deconv",
        "perpendicular_drop": "Perpendicular Drop",
    }.get(str(focus.get("integration_method") or "perpendicular_drop"), "SEC Integration")
    base_lbl = str(focus.get("baseline_mode") or "asls").upper()
    heading = title or f"SEC-HPLC Purity & Deconvolution — {focus['sample_id']}"
    qc_status = str(focus.get("qc_status") or "PASS")

    xmin, xmax = min(xs), max(xs)
    ymin = min(0.0, min(y_corr))
    ymax = max(max(y_corr), max(y_fit), max(y_raw) - min(y_base)) * 1.12
    if abs(xmax - xmin) < 1e-6:
        xmax = xmin + 10.0
    if abs(ymax - ymin) < 1e-6:
        ymax = ymin + 10.0
    rmax_abs = max(max((abs(r) for r in residuals), default=0.5), 0.5) * 1.25

    def sx(v: float) -> float:
        return ml + (v - xmin) / (xmax - xmin) * pw

    def sy(v: float) -> float:
        return mt + main_h - (v - ymin) / (ymax - ymin) * main_h

    def sr(v: float) -> float:
        return res_top + res_h / 2.0 - (v / rmax_abs) * (res_h / 2.0)

    species_colors = {
        "HMW": "#D97706",
        "Monomer": "#0F766E",
        "LMW": "#64748B",
    }

    rs_val = summary.get("monomer_adjacent_resolution")
    rs_str = f" · R_s = {rs_val:.2f}" if rs_val is not None else ""
    r2_val = deconv.get("r_squared")
    r2_str = f" · R² = {r2_val:.4f}" if r2_val is not None else ""

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#FFFFFF" rx="8"/>',
        f'<text x="{ml}" y="30" font-size="16" font-weight="700" fill="#0F172A">{escape(heading)}</text>',
        f'<text x="{ml}" y="48" font-size="10.8" fill="#475569">{escape(base_lbl)} + {escape(method_lbl)} · Monomer = {_fmt_fixed(summary.get("monomer_pct"), 2)}% · HMW = {_fmt_fixed(summary.get("hmw_pct"), 2)}% · LMW = {_fmt_fixed(summary.get("lmw_pct"), 2)}% · T_f = {_fmt_fixed(summary.get("monomer_tailing_factor"), 2)}{escape(rs_str)}{escape(r2_str)}</text>',
        _qc_badge_svg(width - 92, 16, qc_status),
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{main_h}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>',
    ]
    if has_deconv:
        lines.append(f'<rect x="{ml}" y="{res_top}" width="{pw}" height="{res_h}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>')

    axis_bottom = (res_top + res_h) if has_deconv else (mt + main_h)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        xv = xmin + frac * (xmax - xmin)
        yv = ymin + frac * (ymax - ymin)
        px, py = sx(xv), sy(yv)
        lines.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + main_h}" stroke="#E2E8F0" stroke-width="1"/>')
        if has_deconv:
            lines.append(f'<line x1="{px:.1f}" y1="{res_top}" x2="{px:.1f}" y2="{res_top + res_h}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{axis_bottom + 18}" text-anchor="middle" font-size="10" fill="#475569">{xv:.1f}</text>')
        lines.append(f'<text x="{ml - 8}" y="{py + 3.5:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv:.0f}</text>')

    y_zero = sy(0.0)
    step = max(1, len(xs) // 400)
    if has_deconv:
        # Render smooth deconvolved EMG/Gaussian component envelopes
        for comp in components:
            col = safe_hex_color(species_colors.get(str(comp.get("species")), "#2563EB"))
            cy = comp["y_fit"]
            poly_pts = [(sx(xs[0]), y_zero)] + [(sx(xs[i]), sy(cy[i])) for i in range(0, len(xs), step)] + [(sx(xs[-1]), y_zero)]
            curve_pts = [(sx(xs[i]), sy(cy[i])) for i in range(0, len(xs), step)]
            dash = ' stroke-dasharray="4,2"' if comp.get("is_shoulder") else ""
            lines.append(f'<polygon points="{_polyline(poly_pts)}" fill="{col}" fill-opacity="0.24" stroke="none"/>')
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.6"{dash} points="{_polyline(curve_pts)}"/>')
    else:
        for pk in focus["peaks"]:
            col = safe_hex_color(species_colors.get(pk["species"], "#2563EB"))
            lb = max(0, min(len(xs) - 1, int(pk["start_idx"])))
            rb = max(lb, min(len(xs) - 1, int(pk["end_idx"])))
            poly_pts = [(sx(xs[lb]), y_zero)] + [(sx(xs[i]), sy(y_corr[i])) for i in range(lb, rb + 1)] + [(sx(xs[rb]), y_zero)]
            lines.append(f'<polygon points="{_polyline(poly_pts)}" fill="{col}" fill-opacity="0.28" stroke="none"/>')

    mono_raw = summary.get("monomer_retention_x")
    mono_px: float | None = sx(float(mono_raw)) if (mono_raw is not None and math.isfinite(float(mono_raw))) else None
    for pk in focus["peaks"]:
        col = safe_hex_color(species_colors.get(pk["species"], "#2563EB"))
        px_pk = sx(pk["retention_x"])
        py_pk = sy(pk["height"])
        if pk["area_pct"] >= 0.8:
            sh_tag = "*" if pk.get("is_shoulder") else ""
            lbl_txt = f'{escape(pk["species"])}{sh_tag} ({pk["area_pct"]:.1f}%)'
            near_left = mono_px is not None and pk["species"] == "HMW" and (pk.get("is_shoulder") or 0.0 < (mono_px - px_pk) < 95.0)
            near_right = mono_px is not None and pk["species"] == "LMW" and (pk.get("is_shoulder") or 0.0 < (px_pk - mono_px) < 95.0)
            if near_left and px_pk - 22.0 > ml + 72.0:
                lx = px_pk - 20.0
                ly = max(mt + 18.0, py_pk - 18.0)
                lines.append(
                    f'<line x1="{px_pk:.1f}" y1="{py_pk - 2.0:.1f}" x2="{lx + 3.0:.1f}" y2="{ly + 2.0:.1f}" '
                    f'stroke="{col}" stroke-width="0.95" stroke-opacity="0.72"/>'
                )
                lines.append(f'<circle cx="{px_pk:.1f}" cy="{py_pk:.1f}" r="2.0" fill="{col}"/>')
                lines.append(
                    f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end" font-size="9.8" font-weight="700" fill="{col}">{lbl_txt}</text>'
                )
            elif near_right and px_pk + 22.0 < ml + pw - 72.0:
                lx = px_pk + 20.0
                ly = max(mt + 18.0, py_pk - 18.0)
                lines.append(
                    f'<line x1="{px_pk:.1f}" y1="{py_pk - 2.0:.1f}" x2="{lx - 3.0:.1f}" y2="{ly + 2.0:.1f}" '
                    f'stroke="{col}" stroke-width="0.95" stroke-opacity="0.72"/>'
                )
                lines.append(f'<circle cx="{px_pk:.1f}" cy="{py_pk:.1f}" r="2.0" fill="{col}"/>')
                lines.append(
                    f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="start" font-size="9.8" font-weight="700" fill="{col}">{lbl_txt}</text>'
                )
            else:
                lines.append(
                    f'<text x="{px_pk:.1f}" y="{max(mt + 14.0, py_pk - 8.0):.1f}" text-anchor="middle" font-size="9.8" font-weight="700" fill="{col}">{lbl_txt}</text>'
                )

    # Observed trace + composite deconvolved fit
    trace_pts = [(sx(xs[i]), sy(y_corr[i])) for i in range(0, len(xs), step)]
    lines.append(f'<polyline fill="none" stroke="#0F172A" stroke-width="1.6" stroke-opacity="0.72" points="{_polyline(trace_pts)}"/>')
    if has_deconv:
        fit_pts = [(sx(xs[i]), sy(y_fit[i])) for i in range(0, len(xs), step)]
        lines.append(f'<polyline fill="none" stroke="#0F172A" stroke-width="1.8" stroke-dasharray="5,3" points="{_polyline(fit_pts)}"/>')
        # Residual strip
        lines.append(f'<line x1="{ml}" y1="{sr(0.0):.1f}" x2="{ml + pw}" y2="{sr(0.0):.1f}" stroke="#94A3B8" stroke-dasharray="4,3" stroke-width="1"/>')
        res_pts = [(sx(xs[i]), sr(residuals[i])) for i in range(0, min(len(xs), len(residuals)), step)]
        lines.append(f'<polyline fill="none" stroke="#0F766E" stroke-width="1.2" points="{_polyline(res_pts)}"/>')
        lines.append(f'<text x="{ml - 8}" y="{sr(rmax_abs * 0.75) + 3:.1f}" text-anchor="end" font-size="9" fill="#64748B">+{rmax_abs * 0.75:.1f}</text>')
        lines.append(f'<text x="{ml - 8}" y="{sr(-rmax_abs * 0.75) + 3:.1f}" text-anchor="end" font-size="9" fill="#64748B">-{rmax_abs * 0.75:.1f}</text>')
        lines.append(f'<text x="22" y="{res_top + res_h / 2:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#475569" transform="rotate(-90 22 {res_top + res_h / 2:.1f})">Residuals</text>')

    # Right summary card
    lx = ml + pw + 16
    rs_card = f"{rs_val:.2f}" if rs_val is not None else "—"
    r2_card = f"{r2_val:.4f}" if r2_val is not None else "N/A"
    lines.extend(
        [
            f'<rect x="{lx - 4}" y="{mt}" width="176" height="236" rx="6" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>',
            f'<text x="{lx + 6}" y="{mt + 20}" font-size="11" font-weight="700" fill="#0F172A">Purity &amp; USP QC</text>',
            f'<rect x="{lx + 6}" y="{mt + 34}" width="10" height="10" rx="2" fill="#0F766E"/>',
            f'<text x="{lx + 22}" y="{mt + 43}" font-size="10.5" fill="#0F172A">Monomer: <tspan font-weight="700">{_fmt_fixed(summary.get("monomer_pct"), 2)}%</tspan></text>',
            f'<rect x="{lx + 6}" y="{mt + 56}" width="10" height="10" rx="2" fill="#D97706"/>',
            f'<text x="{lx + 22}" y="{mt + 65}" font-size="10.5" fill="#0F172A">HMW Agg: <tspan font-weight="700">{_fmt_fixed(summary.get("hmw_pct"), 2)}%</tspan></text>',
            f'<rect x="{lx + 6}" y="{mt + 78}" width="10" height="10" rx="2" fill="#64748B"/>',
            f'<text x="{lx + 22}" y="{mt + 87}" font-size="10.5" fill="#0F172A">LMW Frag: <tspan font-weight="700">{_fmt_fixed(summary.get("lmw_pct"), 2)}%</tspan></text>',
            f'<line x1="{lx + 6}" y1="{mt + 102}" x2="{lx + 162}" y2="{mt + 102}" stroke="#E2E8F0" stroke-width="1"/>',
            f'<text x="{lx + 6}" y="{mt + 120}" font-size="9.5" fill="#475569">Method: {escape(method_lbl)}</text>',
            f'<text x="{lx + 6}" y="{mt + 137}" font-size="9.5" fill="#475569">V_R (Mono): {_fmt_fixed(summary.get("monomer_retention_x"), 2)} {escape(x_unit)}</text>',
            f'<text x="{lx + 6}" y="{mt + 154}" font-size="9.5" fill="#475569">FWHM: {_fmt_fixed(summary.get("monomer_fwhm"), 3)} {escape(x_unit)}</text>',
            f'<text x="{lx + 6}" y="{mt + 171}" font-size="9.5" fill="#475569">USP Tailing T_f: {_fmt_fixed(summary.get("monomer_tailing_factor"), 2)}</text>',
            f'<text x="{lx + 6}" y="{mt + 188}" font-size="9.5" fill="#475569">Plates N: {_fmt_fixed(summary.get("monomer_theoretical_plates"), 0)}</text>',
            f'<text x="{lx + 6}" y="{mt + 205}" font-size="9.5" fill="#475569">Resolution R_s: {escape(rs_card)}</text>',
            f'<text x="{lx + 6}" y="{mt + 222}" font-size="9.5" fill="#475569">Deconv R²: {escape(r2_card)}</text>',
        ]
    )

    lines.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" font-size="12" font-weight="600" fill="#1E293B">Elution Volume ({escape(x_unit)})</text>')
    lines.append(f'<text x="22" y="{mt + main_h / 2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#1E293B" transform="rotate(-90 22 {mt + main_h / 2:.1f})">UV 280 nm ({escape(y_unit)})</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def render_calibration_svg(overlay: dict[str, Any], *, title: str = "AssayLink Dry-Wet Prediction Calibration") -> str:
    """Render Predicted vs Measured calibration scatter SVG for FigMOL closed-loop validation."""
    cal = overlay.get("calibration") or {}
    pairs = cal.get("pairs") or []
    metric_label = str(cal.get("metric_label") or "pK_D / pIC_50 (-log10 M)")

    width, height = 760, 480
    ml, mr, mt, mb = 78, 40, 66, 62
    pw, ph = width - ml - mr, height - mt - mb

    xs = [float(p["predicted"]) for p in pairs] or [6.0, 9.0]
    ys = [float(p["measured"]) for p in pairs] or [6.0, 9.0]
    lo = min(min(xs), min(ys))
    hi = max(max(xs), max(ys))
    pad = max(0.3, (hi - lo) * 0.14)
    lo, hi = lo - pad, hi + pad

    def sx(v: float) -> float:
        return ml + (v - lo) / max(hi - lo, 1e-6) * pw

    def sy(v: float) -> float:
        return mt + ph - (v - lo) / max(hi - lo, 1e-6) * ph

    r_val = cal.get("pearson_r")
    rho_val = cal.get("spearman_rho")
    rmse = cal.get("rmse")
    sub = (
        f"n = {len(pairs)} constructs · Pearson r = {r_val:.3f} · Spearman ρ = {rho_val:.3f} · RMSE = {rmse:.3f}"
        if (r_val is not None and rho_val is not None and rmse is not None)
        else f"n = {len(pairs)} paired constructs (provide predicted + measured values for correlation stats)"
    )

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#FFFFFF" rx="8"/>',
        f'<text x="{ml}" y="30" font-size="16" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        f'<text x="{ml}" y="49" font-size="11" fill="#475569">{escape(sub)}</text>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>',
    ]

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        v = lo + frac * (hi - lo)
        px, py = sx(v), sy(v)
        lines.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{mt + ph + 18}" text-anchor="middle" font-size="10" fill="#475569">{v:.2f}</text>')
        lines.append(f'<text x="{ml - 8}" y="{py + 3.5:.1f}" text-anchor="end" font-size="10" fill="#475569">{v:.2f}</text>')

    # y = x identity diagonal
    lines.append(f'<line x1="{sx(lo):.1f}" y1="{sy(lo):.1f}" x2="{sx(hi):.1f}" y2="{sy(hi):.1f}" stroke="#94A3B8" stroke-dasharray="6,4" stroke-width="1.3"/>')

    for p in pairs:
        px = sx(float(p["predicted"]))
        py = sy(float(p["measured"]))
        st = str(p.get("qc_status") or "PASS")
        col = safe_hex_color(QC_COLORS.get(st, QC_COLORS["PASS"])[0])
        cid = str(p.get("construct_id") or "")[:18]
        if st == "FAIL":
            lines.append(f'<path d="M {px - 5:.1f} {py - 5:.1f} L {px + 5:.1f} {py + 5:.1f} M {px + 5:.1f} {py - 5:.1f} L {px - 5:.1f} {py + 5:.1f}" stroke="{col}" stroke-width="2.2"/>')
        elif st == "WARN":
            lines.append(f'<polygon points="{px:.1f},{py - 6:.1f} {px - 5.5:.1f},{py + 5:.1f} {px + 5.5:.1f},{py + 5:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')
        else:
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{col}" stroke="#FFFFFF" stroke-width="1.4"/>')
        flip_left = px > (ml + pw * 0.72)
        tx = px - 9.0 if flip_left else px + 9.0
        anchor = "end" if flip_left else "start"
        lines.append(f'<text x="{tx:.1f}" y="{py + 3.5:.1f}" text-anchor="{anchor}" font-size="10" font-weight="600" fill="#1E293B">{escape(cid)}</text>')

    lines.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" font-size="12" font-weight="600" fill="#1E293B">Predicted {escape(metric_label)}</text>')
    lines.append(f'<text x="22" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#1E293B" transform="rotate(-90 22 {mt + ph / 2:.1f})">Measured {escape(metric_label)}</text>')
    lines.append("</svg>")
    return "\n".join(lines)
