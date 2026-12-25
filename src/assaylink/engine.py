"""Stateful local-first AssayLinkEngine coordinating parsing, fitting, SVG export, and SeqClone->FigMOL bridging."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Literal

from assaylink._version import __version__
from assaylink.bridge.handoff import (
    build_figmol_wetlab_overlay,
    export_bridge_bundle,
    parse_seqclone_plate_map,
    render_methods_txt,
    render_summary_csv,
)
from assaylink.compiler.svg_plots import (
    render_calibration_svg,
    render_dose_response_svg,
    render_kinetics_svg,
    render_sec_svg,
    render_thermal_svg,
)
from assaylink.science.dose_response import fit_elisa_4pl_batch
from assaylink.science.kinetics import fit_spr_kinetics
from assaylink.science.parsers import (
    parse_dose_response_dataset,
    parse_sec_dataset,
    parse_spr_dataset,
    parse_thermal_dataset,
)
from assaylink.science.sec import fit_sec_batch
from assaylink.science.thermal import fit_nanodsf_batch
from assaylink.security import is_offline_mode, resolve_effective_base_dir, safe_child_path

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

SAMPLE_CATALOG: dict[str, dict[str, str]] = {
    "sample_spr_binder_good.csv": {
        "assay": "spr",
        "label": "SPR 1:1 Good Binder (KD ~ 4.9 nM, PASS)",
        "description": "6-concentration titration + 0 nM blank; passes all kinetic QC gates.",
    },
    "sample_spr_flat_dissociation_trap.csv": {
        "assay": "spr",
        "label": "SPR Flat Dissociation Trap (<5% decay, FAIL)",
        "description": "Deliberate QC trap: <1% decay over 180 s + >1.25x local Rmax dispersion.",
    },
    "sample_nanodsf_variants.csv": {
        "assay": "thermal",
        "label": "nanoDSF 4-Variant Thermal Panel (F350/F330)",
        "description": "WT + thermostabilized & destabilized variants (51–74 °C).",
    },
    "sample_elisa_4pl_plate.csv": {
        "assay": "dose_response",
        "label": "ELISA 4PL Plate (6 Variants + Inactive FDR Control)",
        "description": "Triplicate 9-dose titration with BH-FDR control and steep-Hill artifact.",
    },
    "sample_sec_monomer_batch.csv": {
        "assay": "sec",
        "label": "SEC-HPLC Monomer Purity Batch (Superdex 200)",
        "description": "High-purity monomer (97%) vs aggregate-prone variant (74% monomer / 22% HMW).",
    },
    "sample_seqclone_plate_map.json": {
        "assay": "bridge",
        "label": "SeqClone 96-Well Plate Map + Predictions",
        "description": "Authentic `seqclone_plate_map_v1` JSON bridging dry predictions to FigMOL overlay.",
    },
}


class AssayLinkEngine:
    """Thread-safe local session engine storing fitted biophysical modalities and dry-wet bridge state."""

    def __init__(self, workspace_dir: Path | None = None) -> None:
        self._lock = threading.RLock()
        self.workspace_dir = resolve_effective_base_dir(workspace_dir)
        self.kinetics_fits: dict[str, dict[str, Any]] = {}
        self.last_kinetics_id: str | None = None
        self.thermal_fit: dict[str, Any] | None = None
        self.dose_response_fit: dict[str, Any] | None = None
        self.sec_fit: dict[str, Any] | None = None
        self.plate_map: dict[str, Any] | None = None
        self._has_demo_data: bool = False

    def reset(self) -> None:
        """Clear all loaded wet-lab fits and plate-map state for this session."""
        with self._lock:
            self.kinetics_fits.clear()
            self.last_kinetics_id = None
            self.thermal_fit = None
            self.dose_response_fit = None
            self.sec_fit = None
            self.plate_map = None
            self._has_demo_data = False

    def _clear_demo_if_user_data(self, *, is_demo: bool) -> None:
        """Prevent synthetic demo records from ever contaminating real user wet-lab exports."""
        if not is_demo and self._has_demo_data:
            self.reset()
        elif is_demo:
            self._has_demo_data = True

    def catalog_info(self) -> dict[str, Any]:
        return {
            "version": __version__,
            "offline_mode": is_offline_mode(),
            "license": "MIT (Zero GPL / Zero Proprietary Binary Reverse Engineering)",
            "samples": SAMPLE_CATALOG,
            "loaded": {
                "kinetics_count": len(self.kinetics_fits),
                "has_thermal": self.thermal_fit is not None,
                "has_dose_response": self.dose_response_fit is not None,
                "has_sec": self.sec_fit is not None,
                "has_plate_map": self.plate_map is not None,
                "is_demo_session": self._has_demo_data,
            },
        }

    def load_sample_text(self, sample_name: str) -> str:
        if sample_name not in SAMPLE_CATALOG:
            raise FileNotFoundError(f"Unknown bundled sample `{sample_name}`.")
        path = safe_child_path(SAMPLES_DIR, sample_name)
        if not path.is_file():
            raise FileNotFoundError(f"Sample file not found on disk: `{sample_name}`.")
        return path.read_text(encoding="utf-8")

    def run_spr(
        self,
        *,
        text: str | None = None,
        raw_bytes: bytes | None = None,
        file_path: str | Path | None = None,
        filename: str | None = None,
        association_start_s: float | None = None,
        dissociation_start_s: float | None = None,
        response_unit: str = "RU",
        sample_id: str | None = None,
        rmax_overload_threshold: float | None = None,
        theoretical_rmax: float | None = None,
        is_demo: bool = False,
    ) -> dict[str, Any]:
        parsed = parse_spr_dataset(
            text=text,
            raw_bytes=raw_bytes,
            file_path=file_path,
            filename=filename,
            association_start_s=association_start_s,
            dissociation_start_s=dissociation_start_s,
            response_unit=response_unit,
            sample_id_filter=sample_id,
            base_dir=self.workspace_dir,
        )
        sid = sample_id or parsed["sample_id"]
        result = fit_spr_kinetics(
            parsed["curves"],
            association_start_s=parsed["association_start_s"],
            dissociation_start_s=parsed["dissociation_start_s"],
            response_unit=parsed["response_unit"],
            sample_id=sid,
            well=parsed.get("well"),
            rmax_overload_threshold=rmax_overload_threshold,
            theoretical_rmax=theoretical_rmax,
        )
        result["source_format"] = parsed["source_format"]
        result["synthetic_demo"] = bool(is_demo)
        with self._lock:
            self._clear_demo_if_user_data(is_demo=is_demo)
            self.kinetics_fits[sid] = result
            self.last_kinetics_id = sid
        return result

    def run_thermal(
        self,
        *,
        text: str | None = None,
        raw_bytes: bytes | None = None,
        file_path: str | Path | None = None,
        filename: str | None = None,
        reference_sample_id: str | None = None,
        onset_fraction: float = 0.01,
        is_demo: bool = False,
    ) -> dict[str, Any]:
        parsed = parse_thermal_dataset(
            text=text,
            raw_bytes=raw_bytes,
            file_path=file_path,
            filename=filename,
            base_dir=self.workspace_dir,
        )
        result = fit_nanodsf_batch(
            parsed["samples"],
            reference_sample_id=reference_sample_id,
            onset_fraction=onset_fraction,
        )
        result["source_format"] = parsed["source_format"]
        result["synthetic_demo"] = bool(is_demo)
        with self._lock:
            self._clear_demo_if_user_data(is_demo=is_demo)
            self.thermal_fit = result
        return result

    def run_dose_response(
        self,
        *,
        text: str | None = None,
        raw_bytes: bytes | None = None,
        file_path: str | Path | None = None,
        filename: str | None = None,
        mode: Literal["auto", "inhibition", "activation"] = "auto",
        fdr_alpha: float = 0.05,
        is_demo: bool = False,
    ) -> dict[str, Any]:
        parsed = parse_dose_response_dataset(
            text=text,
            raw_bytes=raw_bytes,
            file_path=file_path,
            filename=filename,
            base_dir=self.workspace_dir,
        )
        result = fit_elisa_4pl_batch(
            parsed["samples"],
            mode=mode,
            fdr_alpha=fdr_alpha,
            response_label=parsed.get("response_label", "Response"),
        )
        result["source_format"] = parsed["source_format"]
        result["synthetic_demo"] = bool(is_demo)
        with self._lock:
            self._clear_demo_if_user_data(is_demo=is_demo)
            self.dose_response_fit = result
        return result

    def run_sec(
        self,
        *,
        text: str | None = None,
        raw_bytes: bytes | None = None,
        file_path: str | Path | None = None,
        filename: str | None = None,
        monomer_target_x: float | None = None,
        void_volume_x: float | None = None,
        salt_cutoff_x: float | None = None,
        is_demo: bool = False,
    ) -> dict[str, Any]:
        parsed = parse_sec_dataset(
            text=text,
            raw_bytes=raw_bytes,
            file_path=file_path,
            filename=filename,
            base_dir=self.workspace_dir,
        )
        result = fit_sec_batch(
            parsed["samples"],
            monomer_target_x=monomer_target_x,
            void_volume_x=void_volume_x,
            salt_cutoff_x=salt_cutoff_x,
        )
        result["source_format"] = parsed["source_format"]
        result["synthetic_demo"] = bool(is_demo)
        with self._lock:
            self._clear_demo_if_user_data(is_demo=is_demo)
            self.sec_fit = result
        return result

    def load_plate_map(
        self,
        payload: str | dict[str, Any] | Path,
        *,
        allow_path: bool = True,
        is_demo: bool = False,
    ) -> dict[str, Any]:
        parsed = parse_seqclone_plate_map(payload, base_dir=self.workspace_dir, allow_path=allow_path)
        with self._lock:
            self._clear_demo_if_user_data(is_demo=is_demo)
            self.plate_map = parsed
        return parsed

    def build_overlay(self, calibration_metric: str = "auto") -> dict[str, Any]:
        with self._lock:
            return build_figmol_wetlab_overlay(
                plate_map=self.plate_map,
                kinetics_fits=list(self.kinetics_fits.values()),
                thermal_fit=self.thermal_fit,
                dose_response_fit=self.dose_response_fit,
                sec_fit=self.sec_fit,
                calibration_metric=calibration_metric,
            )

    def build_bridge_package_in_memory(self, calibration_metric: str = "auto") -> dict[str, Any]:
        overlay = self.build_overlay(calibration_metric=calibration_metric)
        return {
            "overlay": overlay,
            "calibration_svg": render_calibration_svg(overlay),
            "summary_csv": render_summary_csv(overlay),
            "methods_txt": render_methods_txt(overlay),
        }

    def export_bridge_files(
        self,
        output_dir: str | Path,
        stem: str = "assaylink",
        calibration_metric: str = "auto",
    ) -> dict[str, Any]:
        overlay = self.build_overlay(calibration_metric=calibration_metric)
        return export_bridge_bundle(
            output_dir=output_dir,
            overlay=overlay,
            stem=stem,
            base_dir=self.workspace_dir,
        )

    def render_svg(
        self,
        modality: Literal["spr", "thermal", "dose_response", "sec", "calibration"],
        sample_id: str | None = None,
        title: str | None = None,
    ) -> str:
        with self._lock:
            if modality == "spr":
                sid = sample_id or self.last_kinetics_id
                if not sid or sid not in self.kinetics_fits:
                    raise ValueError("No SPR/BLI fit loaded in current session.")
                return render_kinetics_svg(self.kinetics_fits[sid], title=title)
            if modality == "thermal":
                if not self.thermal_fit:
                    raise ValueError("No nanoDSF/DSF thermal fit loaded in current session.")
                return render_thermal_svg(self.thermal_fit, sample_id=sample_id, title=title)
            if modality == "dose_response":
                if not self.dose_response_fit:
                    raise ValueError("No 4PL ELISA dose-response fit loaded in current session.")
                return render_dose_response_svg(self.dose_response_fit, sample_id=sample_id, title=title)
            if modality == "sec":
                if not self.sec_fit:
                    raise ValueError("No SEC-HPLC chromatogram fit loaded in current session.")
                return render_sec_svg(self.sec_fit, sample_id=sample_id, title=title)
            if modality == "calibration":
                overlay = self.build_overlay()
                return render_calibration_svg(overlay, title=title or "AssayLink Dry-Wet Prediction Calibration")
            raise ValueError(f"Unsupported SVG modality `{modality}`.")
