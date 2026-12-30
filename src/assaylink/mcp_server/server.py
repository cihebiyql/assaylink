"""Standard 9-Tool MCP Server (`assaylink-mcp`) for Claude Code, WorkBuddy, and Cursor."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

from assaylink.engine import SAMPLES_DIR, AssayLinkEngine
from assaylink.security import (
    LEGAL_DATA_SUFFIXES,
    check_legal_instrument_extension,
    resolve_effective_base_dir,
    safe_child_path,
    validate_safe_path,
    validate_safe_stem,
)


def _dispatch_input_kwargs(text_or_path: str, base_dir: Path | None) -> dict[str, Any]:
    """Safely classify input as inline payload vs local file path without misclassifying comma-bearing filenames or BOM JSON."""
    cleaned = text_or_path.lstrip("\ufeff")
    raw = cleaned.strip()
    if not raw:
        raise ValueError("Input data_or_path must not be empty.")
    if "\n" in cleaned or "\r" in cleaned or raw.startswith("{"):
        return {"text": cleaned}
    # Always reject UNC/device paths & proprietary binary extensions before touching filesystem
    check_legal_instrument_extension(raw)
    if raw.startswith(("\\\\?\\", "\\\\.\\", "\\\\", "//")):
        raise PermissionError(f"Refused UNC or extended device path: {raw}")

    safe_p = validate_safe_path(
        raw,
        must_exist=True,
        allowed_suffixes=LEGAL_DATA_SUFFIXES,
        base_dir=base_dir,
        extra_allowed_dirs=[SAMPLES_DIR],
    )
    if safe_p.suffix.lower() == ".xlsx":
        return {"raw_bytes": safe_p.read_bytes(), "filename": safe_p.name}
    return {"text": safe_p.read_text(encoding="utf-8-sig"), "filename": safe_p.name}


def build_mcp_server(default_engine: AssayLinkEngine | None = None) -> MCPServer:
    lock = threading.RLock()
    if default_engine is not None:
        eng = default_engine
        if eng.workspace_dir is None:
            eng.workspace_dir = resolve_effective_base_dir(None, default_to_cwd=True)
    else:
        eng = AssayLinkEngine(workspace_dir=resolve_effective_base_dir(None, default_to_cwd=True))
    mcp = MCPServer("assaylink")

    @mcp.tool()
    def list_assay_samples() -> dict[str, Any]:
        """List bundled synthetic SPR/BLI, nanoDSF, 4PL ELISA, SEC-HPLC, and SeqClone plate-map validation datasets."""
        with lock:
            return eng.catalog_info()

    @mcp.tool()
    def fit_spr_kinetics(
        data_or_path: str,
        association_start_s: float | None = None,
        dissociation_start_s: float | None = None,
        response_unit: str = "RU",
        sample_id: str | None = None,
        theoretical_rmax: float | None = None,
        model_selection: Literal["auto", "1to1", "mtl", "two_state"] = "auto",
    ) -> dict[str, Any]:
        """Fit global SPR/BLI kinetics (1:1 Langmuir, MTL, Two-State via AICc/BIC) with industrial QC alarms."""
        kwargs = _dispatch_input_kwargs(data_or_path, eng.workspace_dir)
        with lock:
            res = eng.run_spr(
                **kwargs,
                association_start_s=association_start_s,
                dissociation_start_s=dissociation_start_s,
                response_unit=response_unit,
                sample_id=sample_id,
                theoretical_rmax=theoretical_rmax,
                model_selection=model_selection,
            )
        return {k: v for k, v in res.items() if k != "curves"}

    @mcp.tool()
    def fit_nanodsf_thermal(
        data_or_path: str,
        reference_sample_id: str | None = None,
        onset_fraction: float = 0.01,
        model_selection: Literal["auto", "single", "dual"] = "auto",
    ) -> dict[str, Any]:
        """Fit nanoDSF/DSF 350/330 nm curves (Single vs Dual-Domain Fab/Fc AICc + optional scattering T_agg)."""
        kwargs = _dispatch_input_kwargs(data_or_path, eng.workspace_dir)
        with lock:
            res = eng.run_thermal(
                **kwargs,
                reference_sample_id=reference_sample_id,
                onset_fraction=onset_fraction,
                model_selection=model_selection,
            )
        return {
            **{k: v for k, v in res.items() if k != "samples"},
            "samples": [{k: v for k, v in s.items() if k != "trace"} for s in res["samples"]],
        }

    @mcp.tool()
    def fit_elisa_4pl(
        data_or_path: str,
        mode: Literal["auto", "inhibition", "activation"] = "auto",
        fdr_alpha: float = 0.05,
    ) -> dict[str, Any]:
        """Fit clean-room 4PL ELISA/viability dose-response curves (IC50/EC50, Hill, 95% CI) with Benjamini-Hochberg FDR QC."""
        kwargs = _dispatch_input_kwargs(data_or_path, eng.workspace_dir)
        with lock:
            res = eng.run_dose_response(**kwargs, mode=mode, fdr_alpha=fdr_alpha)
        return {
            **{k: v for k, v in res.items() if k != "samples"},
            "samples": [
                {k: v for k, v in s.items() if k not in ("points", "curve_grid", "replicates")}
                for s in res["samples"]
            ],
        }

    @mcp.tool()
    def integrate_sec_chromatogram(
        data_or_path: str,
        monomer_target_x: float | None = None,
        void_volume_x: float | None = None,
        salt_cutoff_x: float | None = None,
        baseline_mode: Literal["asls", "linear"] = "asls",
        deconvolution_mode: Literal["auto", "emg", "gaussian", "perpendicular"] = "auto",
    ) -> dict[str, Any]:
        """Deconvolve & integrate SEC-HPLC/FPLC traces (EMG/Gaussian, HMW/Monomer/LMW %, T_f, N, R_s)."""
        kwargs = _dispatch_input_kwargs(data_or_path, eng.workspace_dir)
        with lock:
            res = eng.run_sec(
                **kwargs,
                monomer_target_x=monomer_target_x,
                void_volume_x=void_volume_x,
                salt_cutoff_x=salt_cutoff_x,
                baseline_mode=baseline_mode,
                deconvolution_mode=deconvolution_mode,
            )
        return {
            **{k: v for k, v in res.items() if k != "samples"},
            "samples": [{k: v for k, v in s.items() if k != "trace"} for s in res["samples"]],
        }

    @mcp.tool()
    def import_seqclone_plate_map(plate_map_json_or_path: str) -> dict[str, Any]:
        """Import a SeqClone 96/384-well `seqclone_plate_map_v1/v2` JSON for dry-wet closed-loop join."""
        raw = plate_map_json_or_path.lstrip("\ufeff").strip()
        payload_text: str = raw
        if not raw.startswith("{"):
            safe_p = validate_safe_path(
                raw,
                must_exist=True,
                allowed_suffixes={".json"},
                base_dir=eng.workspace_dir,
                extra_allowed_dirs=[SAMPLES_DIR],
            )
            payload_text = safe_p.read_text(encoding="utf-8-sig")
        with lock:
            pm = eng.load_plate_map(payload_text, allow_path=False)
        return {
            "schema": pm["schema"],
            "plate_name": pm["plate_name"],
            "plate_format": pm["plate_format"],
            "well_count": len(pm["wells"]),
        }

    @mcp.tool()
    def export_figmol_wetlab_overlay(
        out_dir: str,
        stem: str = "assaylink",
        calibration_metric: Literal["auto", "kd", "xc50", "tm", "potency"] = "auto",
    ) -> dict[str, Any]:
        """Export FigMOL-compatible `wetlab_overlay.json`, drop-in `assay_link.json`, calibration SVG, safe CSV & methods.txt."""
        with lock:
            return eng.export_bridge_files(output_dir=out_dir, stem=stem, calibration_metric=calibration_metric)

    @mcp.tool()
    def export_assay_svg(
        modality: Literal["spr", "thermal", "dose_response", "sec", "calibration"],
        out_dir: str,
        stem: str = "assay_plot",
        sample_id: str | None = None,
        title: str | None = None,
    ) -> dict[str, str]:
        """Export an editable publication-grade vector SVG for any loaded assay modality."""
        safe_dir = validate_safe_path(out_dir, allow_dir=True, base_dir=eng.workspace_dir)
        safe_stem = validate_safe_stem(stem, fallback="assay_plot")
        with lock:
            safe_dir.mkdir(parents=True, exist_ok=True)
            dest = safe_child_path(safe_dir, f"{safe_stem}.svg")
            svg = eng.render_svg(modality=modality, sample_id=sample_id, title=title)
            fd, tmp_name = tempfile.mkstemp(dir=str(safe_dir), prefix=".svg_", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(svg)
                os.replace(tmp_name, dest)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
        return {"modality": modality, "svg_path": str(dest)}

    @mcp.tool()
    def export_biophysical_dossier(
        out_dir: str,
        stem: str | None = None,
        sample_id: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Export an offline single-file HTML Biophysical Dossier (with embedded vector SVGs) + JSON audit summary."""
        with lock:
            return eng.export_biophysical_dossier_files(
                output_dir=out_dir,
                stem=stem,
                sample_id=sample_id,
                title=title,
            )

    return mcp


def get_mcp_config_snippet() -> dict[str, Any]:
    exe_dir = Path(sys.executable).parent
    al_mcp = exe_dir / ("assaylink-mcp.exe" if sys.platform == "win32" else "assaylink-mcp")
    if al_mcp.exists():
        return {"command": str(al_mcp), "args": []}
    return {"command": sys.executable, "args": ["-m", "assaylink.mcp_server"]}


def install_mcp_config(
    client: str = "workbuddy",
    config_path_override: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    client_key = client.lower().strip()
    targets = {
        "workbuddy": Path.home() / ".workbuddy" / "mcp.json",
        "claude": Path.home() / ".claude.json",
        "claude-code": Path.home() / ".claude.json",
        "cursor": Path.home() / ".cursor" / "mcp.json",
    }
    target_path = config_path_override or targets.get(client_key)
    if target_path is None:
        raise ValueError(f"Unsupported client `{client}`. Supported: {', '.join(targets)}")
    snippet = get_mcp_config_snippet()
    existing: dict[str, Any] = {}
    backup_path: Path | None = None
    if target_path.exists():
        raw = target_path.read_text(encoding="utf-8")
        if raw.strip():
            existing = json.loads(raw)
        if not dry_run:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = target_path.with_suffix(f".bak_{ts}.json")
            shutil.copy2(target_path, backup_path)
    if "mcpServers" not in existing or not isinstance(existing["mcpServers"], dict):
        existing["mcpServers"] = {}
    existing["mcpServers"]["assaylink"] = snippet
    if not dry_run:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "client": client_key,
        "config_path": str(target_path),
        "backup_path": str(backup_path) if backup_path else None,
        "entry": {"assaylink": snippet},
        "dry_run": dry_run,
    }


def main() -> None:
    import argparse

    from assaylink._version import __version__

    parser = argparse.ArgumentParser(
        prog="assaylink-mcp",
        description="AssayLink 9-tool local-first biophysical MCP stdio server (MIT, zero GPL).",
    )
    parser.add_argument("--version", action="version", version=f"assaylink-mcp {__version__}")
    parser.parse_args()
    mcp = build_mcp_server()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
