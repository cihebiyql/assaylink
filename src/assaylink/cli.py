"""Unified Typer CLI (`assaylink`) for local Web Workbench, SPR/BLI, nanoDSF, 4PL ELISA, SEC-HPLC, FigMOL bridge & MCP."""

from __future__ import annotations

import json
import os
import threading
import time
import webbrowser
from pathlib import Path
from typing import Literal

import typer
import uvicorn
from rich.console import Console

from assaylink._version import __version__
from assaylink.engine import AssayLinkEngine
from assaylink.mcp_server.server import build_mcp_server, install_mcp_config
from assaylink.security import validate_safe_path
from assaylink.server.app import create_app

app = typer.Typer(
    name="assaylink",
    help="AssayLink — Local-first biophysical curve fitting (SPR/BLI, nanoDSF, 4PL ELISA, SEC) & FigMOL dry-wet bridge (MIT, zero GPL).",
)
mcp_app = typer.Typer(help="Start or install AssayLink MCP Server for Claude Code, WorkBuddy, and Cursor.")
app.add_typer(mcp_app, name="mcp")
console = Console()


@app.command("version")
def version_cmd() -> None:
    """Print AssayLink version and compliance mode."""
    console.print(f"assaylink {__version__} (MIT, zero GPL, local-first)")


@app.command("open")
def open_workbench(
    port: int = typer.Option(8768, "--port", "-p", help="Localhost port (strictly binds 127.0.0.1)"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Start server without launching browser"),
    offline: bool = typer.Option(False, "--offline", help="Enable air-gapped offline sandbox"),
) -> None:
    """Launch the local AssayLink Web Workbench (127.0.0.1 only, zero Node.js required)."""
    if offline:
        os.environ["ASSAYLINK_OFFLINE"] = "1"
    engine = AssayLinkEngine()
    fastapi_app = create_app(engine=engine)
    url = f"http://127.0.0.1:{port}"
    console.print(f"[bold teal]AssayLink[/bold teal] running locally at [underline]{url}[/underline] (127.0.0.1 only, privacy-first)")
    if not no_browser:
        def _launch() -> None:
            time.sleep(0.5)
            webbrowser.open(url)

        threading.Thread(target=_launch, daemon=True).start()
    uvicorn.run(fastapi_app, host="127.0.0.1", port=port, log_level="warning")


@app.command("fit-spr")
def fit_spr_cmd(
    data_file: Path = typer.Argument(..., help="SPR/BLI sensorgram CSV, TSV, XLSX, or ASM JSON"),
    diss_start: float | None = typer.Option(None, "--diss-start", help="Dissociation start time (s)"),
    assoc_start: float | None = typer.Option(None, "--assoc-start", help="Association start time (s)"),
    unit: str = typer.Option("RU", "--unit", help="Response unit (`RU` for SPR, `nm` for BLI)"),
    sample_id: str | None = typer.Option(None, "--sample-id", help="Select specific sample_id in multi-sample file"),
    theoretical_rmax: float | None = typer.Option(None, "--theoretical-rmax", help="Optional theoretical Rmax overload limit"),
    model_selection: Literal["auto", "1to1", "mtl", "two_state"] = typer.Option(
        "auto", "--model", help="Kinetic model selection (auto AICc/BIC, 1to1, mtl, two_state)"
    ),
    svg_out: Path | None = typer.Option(None, "--svg", help="Export publication vector SVG"),
    json_out: Path | None = typer.Option(None, "--json", help="Export full fit result JSON"),
) -> None:
    """Fit global SPR/BLI kinetics (1:1 Langmuir, MTL, Two-State via AICc/BIC) with industrial QC alarms."""
    eng = AssayLinkEngine()
    res = eng.run_spr(
        file_path=data_file,
        association_start_s=assoc_start,
        dissociation_start_s=diss_start,
        response_unit=unit,
        sample_id=sample_id,
        theoretical_rmax=theoretical_rmax,
        model_selection=model_selection,
    )
    p = res["parameters"]
    g = res["goodness_of_fit"]
    koff_status = str(p.get("k_off_status") or "unidentifiable")
    if p["k_off_identifiable"]:
        kd_txt = f"{p['kd_nm']:.3g} nM"
    elif p.get("kd_nm_upper_bound") is not None:
        kd_txt = f"<= {p['kd_nm_upper_bound']:.3g} nM (censored, <5% decay)"
    else:
        kd_txt = f"unidentifiable ({koff_status}, no valid upper bound)"

    if p["k_off_identifiable"]:
        koff_txt = f"{p['k_off_s_inv']:.3e} s^-1"
    elif p.get("k_off_upper_bound_s_inv") is not None:
        koff_txt = f"<= {p['k_off_upper_bound_s_inv']:.2e} s^-1 (censored)"
    else:
        koff_txt = f"unidentifiable ({koff_status}, no valid upper bound)"
    console.print(
        f"[bold]SPR/BLI {res['sample_id']}[/bold] (model={res['selected_model']}) | QC: [bold]{res['qc_status']}[/bold] | "
        f"K_D = {kd_txt} | k_on = {p['k_on_m_inv_s_inv']:.3e} M^-1s^-1 | "
        f"k_off = {koff_txt} | Rmax = {p['rmax']:.2f} {unit} | R^2 = {g['r_squared']:.4f} | AICc = {g['aicc']:.1f}"
    )
    for al in res["qc_alarms"]:
        if al["severity"] != "PASS":
            console.print(f"  [{al['severity']}] {al['code']}: {al['message']}")
    if svg_out is not None:
        safe_svg = validate_safe_path(svg_out, allowed_suffixes={".svg"})
        safe_svg.parent.mkdir(parents=True, exist_ok=True)
        safe_svg.write_text(eng.render_svg("spr", sample_id=res["sample_id"]), encoding="utf-8", newline="\n")
        console.print(f"[green]SVG written:[/green] {safe_svg}")
    if json_out is not None:
        safe_js = validate_safe_path(json_out, allowed_suffixes={".json"})
        safe_js.parent.mkdir(parents=True, exist_ok=True)
        safe_js.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        console.print(f"[green]JSON written:[/green] {safe_js}")


@app.command("fit-dsf")
def fit_dsf_cmd(
    data_file: Path = typer.Argument(..., help="nanoDSF/DSF thermal melt CSV, TSV, XLSX, or ASM JSON"),
    reference: str | None = typer.Option(None, "--ref", help="Reference (WT) sample ID for ΔT_m"),
    model_selection: Literal["auto", "single", "dual"] = typer.Option("auto", "--model", help="Single vs Dual-domain AICc"),
    svg_out: Path | None = typer.Option(None, "--svg", help="Export publication vector SVG"),
    json_out: Path | None = typer.Option(None, "--json", help="Export full fit result JSON"),
) -> None:
    """Fit nanoDSF/DSF 350/330 nm ratio thermal unfolding curves (Single/Dual Tm + optional T_agg)."""
    eng = AssayLinkEngine()
    res = eng.run_thermal(file_path=data_file, reference_sample_id=reference, model_selection=model_selection)
    for s in res["samples"]:
        tm2_txt = f" | T_m2 = {s['tm2_c']:.2f} °C" if s.get("tm2_c") is not None else ""
        tagg_txt = f" | T_agg = {s['t_agg_c']:.2f} °C" if s.get("t_agg_c") is not None else ""
        console.print(
            f"[bold]{s['sample_id']}[/bold] (model={s['selected_model']}) | QC: {s['qc_status']} | T_m1 = {s['tm_c']:.2f} °C"
            f"{tm2_txt}{tagg_txt} (ΔT_m = {s['delta_tm_c']:+.2f} °C) | T_onset = {s['t_onset_c']:.2f} °C | R^2 = {s['goodness_of_fit']['r_squared']:.4f}"
        )
    if svg_out is not None:
        safe_svg = validate_safe_path(svg_out, allowed_suffixes={".svg"})
        safe_svg.parent.mkdir(parents=True, exist_ok=True)
        safe_svg.write_text(eng.render_svg("thermal"), encoding="utf-8", newline="\n")
    if json_out is not None:
        safe_js = validate_safe_path(json_out, allowed_suffixes={".json"})
        safe_js.parent.mkdir(parents=True, exist_ok=True)
        safe_js.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


@app.command("fit-elisa")
def fit_elisa_cmd(
    data_file: Path = typer.Argument(..., help="ELISA/viability dose-response CSV, TSV, XLSX, or ASM JSON"),
    mode: Literal["auto", "inhibition", "activation"] = typer.Option("auto", "--mode"),
    fdr_alpha: float = typer.Option(0.05, "--fdr"),
    svg_out: Path | None = typer.Option(None, "--svg", help="Export publication vector SVG"),
    json_out: Path | None = typer.Option(None, "--json", help="Export full fit result JSON"),
) -> None:
    """Fit clean-room 4PL dose-response curves with Benjamini-Hochberg FDR control."""
    eng = AssayLinkEngine()
    res = eng.run_dose_response(file_path=data_file, mode=mode, fdr_alpha=fdr_alpha)
    for s in res["samples"]:
        st = s["statistics"]
        hk = s.get("hook_effect") or {}
        xc50_ident = bool(s.get("xc50_identifiable", True)) and s.get("xc50_nm") is not None
        if not xc50_ident:
            lb = s.get("xc50_nm_lower_bound")
            ub = s.get("xc50_nm_upper_bound")
            pot_txt = (
                f"{s['metric_name']} >= {lb:.3g} nM (censored)"
                if lb is not None
                else (f"{s['metric_name']} <= {ub:.3g} nM (censored)" if ub is not None else "censored (asymptote incomplete)")
            )
        elif st["fdr_pass"]:
            pot_txt = f"{s['metric_name']} = {s['xc50_nm']:.3g} nM | Hill = {s['hill_slope']:.2f}"
        else:
            pot_txt = "inactive (BH q >= alpha)"
        lof_txt = f" | LOF p={st['lack_of_fit_p']:.2e}" if st.get("lack_of_fit_evaluated") and st.get("lack_of_fit_p") is not None else ""
        hk_txt = f" | HOOK({hk['rebound_pct']:.0f}%)" if hk.get("detected") else ""
        console.print(
            f"[bold]{s['sample_id']}[/bold] | QC: {s['qc_status']} | {pot_txt} | "
            f"BH q = {st['q_value_bh']:.2e} (FDR={'PASS' if st['fdr_pass'] else 'NS'}){lof_txt}{hk_txt}"
        )
    if svg_out is not None:
        safe_svg = validate_safe_path(svg_out, allowed_suffixes={".svg"})
        safe_svg.parent.mkdir(parents=True, exist_ok=True)
        safe_svg.write_text(eng.render_svg("dose_response"), encoding="utf-8", newline="\n")
    if json_out is not None:
        safe_js = validate_safe_path(json_out, allowed_suffixes={".json"})
        safe_js.parent.mkdir(parents=True, exist_ok=True)
        safe_js.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


@app.command("fit-sec")
def fit_sec_cmd(
    data_file: Path = typer.Argument(..., help="SEC-HPLC/FPLC chromatogram CSV, TSV, XLSX, or ASM JSON"),
    monomer_x: float | None = typer.Option(None, "--monomer-x", help="Expected monomer elution volume/time"),
    void_x: float | None = typer.Option(None, "--void-x", help="Column void volume V_0 for void-aggregate flagging"),
    salt_x: float | None = typer.Option(None, "--salt-x", help="Post-column buffer/salt cutoff x"),
    deconvolution_mode: Literal["auto", "emg", "gaussian", "perpendicular"] = typer.Option(
        "auto", "--mode", help="Peak integration mode (auto EMG/Gaussian, emg, gaussian, perpendicular)"
    ),
    baseline_mode: Literal["asls", "linear"] = typer.Option("asls", "--baseline", help="Baseline estimator (asls or linear)"),
    svg_out: Path | None = typer.Option(None, "--svg", help="Export publication vector SVG"),
    json_out: Path | None = typer.Option(None, "--json", help="Export full fit result JSON"),
) -> None:
    """Deconvolve & integrate SEC-HPLC/FPLC chromatograms (EMG/Gaussian, HMW/Monomer/LMW %, T_f, N, R_s)."""
    eng = AssayLinkEngine()
    res = eng.run_sec(
        file_path=data_file,
        monomer_target_x=monomer_x,
        void_volume_x=void_x,
        salt_cutoff_x=salt_x,
        baseline_mode=baseline_mode,
        deconvolution_mode=deconvolution_mode,
    )
    for s in res["samples"]:
        sm = s["summary"]
        rs_txt = f" | R_s = {sm['monomer_adjacent_resolution']:.2f}" if sm.get("monomer_adjacent_resolution") is not None else ""
        sh_txt = f" | shoulders={sm['shoulders_resolved']}" if sm.get("shoulders_resolved", 0) > 0 else ""
        console.print(
            f"[bold]{s['sample_id']}[/bold] (method={s['integration_method']}) | QC: {s['qc_status']} | "
            f"Monomer = {sm['monomer_pct']:.2f}% | HMW = {sm['hmw_pct']:.2f}% | LMW = {sm['lmw_pct']:.2f}% | "
            f"T_f = {sm['monomer_tailing_factor']:.2f} | N = {sm['monomer_theoretical_plates']:.0f}{rs_txt}{sh_txt}"
        )
    if svg_out is not None:
        safe_svg = validate_safe_path(svg_out, allowed_suffixes={".svg"})
        safe_svg.parent.mkdir(parents=True, exist_ok=True)
        safe_svg.write_text(eng.render_svg("sec"), encoding="utf-8", newline="\n")
    if json_out is not None:
        safe_js = validate_safe_path(json_out, allowed_suffixes={".json"})
        safe_js.parent.mkdir(parents=True, exist_ok=True)
        safe_js.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


@app.command("dossier-export")
def dossier_export_cmd(
    plate_map: Path | None = typer.Option(None, "--plate-map", help="Optional SeqClone `seqclone_plate_map_v1/v2` JSON"),
    spr_file: Path | None = typer.Option(None, "--spr", help="Optional SPR/BLI dataset"),
    dsf_file: Path | None = typer.Option(None, "--dsf", help="Optional nanoDSF dataset"),
    elisa_file: Path | None = typer.Option(None, "--elisa", help="Optional ELISA 4PL dataset"),
    sec_file: Path | None = typer.Option(None, "--sec", help="Optional SEC-HPLC dataset"),
    sample_id: str | None = typer.Option(None, "--sample-id", help="Focus molecule / construct ID"),
    title: str | None = typer.Option(None, "--title", help="Custom dossier report title"),
    spr_model: Literal["auto", "1to1", "mtl", "two_state"] = typer.Option("auto", "--spr-model"),
    dsf_model: Literal["auto", "single", "dual"] = typer.Option("auto", "--dsf-model"),
    sec_mode: Literal["auto", "emg", "gaussian", "perpendicular"] = typer.Option("auto", "--sec-mode"),
    out_dir: Path = typer.Option(Path("./assaylink_out"), "--out-dir", "-o"),
    stem: str | None = typer.Option(None, "--stem"),
) -> None:
    """Export an offline single-file HTML Biophysical Dossier + embedded vector SVGs + JSON audit summary."""
    eng = AssayLinkEngine()
    if plate_map is not None:
        eng.load_plate_map(plate_map, allow_path=True)
    if spr_file is not None:
        eng.run_spr(file_path=spr_file, model_selection=spr_model)
    if dsf_file is not None:
        eng.run_thermal(file_path=dsf_file, model_selection=dsf_model)
    if elisa_file is not None:
        eng.run_dose_response(file_path=elisa_file)
    if sec_file is not None:
        eng.run_sec(file_path=sec_file, deconvolution_mode=sec_mode)
    exported = eng.export_biophysical_dossier_files(
        output_dir=out_dir,
        stem=stem,
        sample_id=sample_id,
        title=title,
    )
    console.print_json(json.dumps(exported, ensure_ascii=False))


@app.command("bridge-export")
def bridge_export_cmd(
    plate_map: Path | None = typer.Option(None, "--plate-map", help="SeqClone `seqclone_plate_map_v1/v2` JSON"),
    spr_file: Path | None = typer.Option(None, "--spr", help="Optional SPR/BLI dataset"),
    dsf_file: Path | None = typer.Option(None, "--dsf", help="Optional nanoDSF dataset"),
    elisa_file: Path | None = typer.Option(None, "--elisa", help="Optional ELISA 4PL dataset"),
    sec_file: Path | None = typer.Option(None, "--sec", help="Optional SEC-HPLC dataset"),
    spr_model: Literal["auto", "1to1", "mtl", "two_state"] = typer.Option("auto", "--spr-model"),
    dsf_model: Literal["auto", "single", "dual"] = typer.Option("auto", "--dsf-model"),
    calibration_metric: Literal["auto", "kd", "xc50", "tm", "potency"] = typer.Option("auto", "--calibration-metric"),
    out_dir: Path = typer.Option(Path("./assaylink_out"), "--out-dir", "-o"),
    stem: str = typer.Option("assaylink", "--stem"),
) -> None:
    """Join SeqClone plate map + wet-lab assay results and export FigMOL `wetlab_overlay.json`, `assay_link.json`, SVG, CSV & methods.txt."""
    eng = AssayLinkEngine()
    if plate_map is not None:
        eng.load_plate_map(plate_map, allow_path=True)
    if spr_file is not None:
        eng.run_spr(file_path=spr_file, model_selection=spr_model)
    if dsf_file is not None:
        eng.run_thermal(file_path=dsf_file, model_selection=dsf_model)
    if elisa_file is not None:
        eng.run_dose_response(file_path=elisa_file)
    if sec_file is not None:
        eng.run_sec(file_path=sec_file)
    exported = eng.export_bridge_files(output_dir=out_dir, stem=stem, calibration_metric=calibration_metric)
    console.print_json(json.dumps(exported, ensure_ascii=False))


@mcp_app.command("serve")
def mcp_serve(transport: str = typer.Option("stdio", "--transport")) -> None:
    mcp = build_mcp_server()
    mcp.run(transport=transport)


@mcp_app.command("install")
def mcp_install(
    client: str = typer.Argument("workbuddy"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    console.print_json(json.dumps(install_mcp_config(client=client, dry_run=dry_run), ensure_ascii=False))


if __name__ == "__main__":
    app()
