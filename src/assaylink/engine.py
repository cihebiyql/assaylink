"""Stateful local-first AssayLinkEngine coordinating parsing, fitting, SVG export, and SeqClone->FigMOL bridging."""

from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any, Literal

from assaylink._version import __version__
from assaylink.bridge.handoff import (
    build_figmol_triage_sidecar,
    build_figmol_wetlab_overlay,
    export_bridge_bundle,
    parse_seqclone_plate_map,
    render_methods_txt,
    render_summary_csv,
)
from assaylink.compiler.dossier import build_biophysical_dossier, export_biophysical_dossier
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
    "sample_spr_mtl_transport.csv": {
        "assay": "spr",
        "label": "SPR Mass-Transport-Limited (MTL, AICc Auto-Select)",
        "description": "High-k_on mass-transport-limited titration (Da ~ 6.9); AICc decisively selects MTL over 1:1.",
    },
    "sample_nanodsf_variants.csv": {
        "assay": "thermal",
        "label": "nanoDSF 4-Variant Thermal Panel (F350/F330)",
        "description": "WT + thermostabilized & destabilized variants (51–74 °C).",
    },
    "sample_nanodsf_mab_dual_tm_tagg.csv": {
        "assay": "thermal",
        "label": "mAb Dual-Domain (Fab+Fc Tm1/Tm2) + Scattering T_agg",
        "description": "3 IgG1/Fc variants with AICc dual-Tm resolution and premature T_agg colloidal risk trap.",
    },
    "sample_elisa_4pl_plate.csv": {
        "assay": "dose_response",
        "label": "ELISA 4PL Plate (6 Variants + Inactive FDR Control)",
        "description": "Triplicate 9-dose titration with BH-FDR control and steep-Hill artifact.",
    },
    "sample_elisa_hook_effect.csv": {
        "assay": "dose_response",
        "label": "ELISA Hook Effect & Biphasic Lack-of-Fit Demo",
        "description": "Triplicate activation curves showcasing Hook Effect prozone rebound & pure-error LOF F-test.",
    },
    "sample_sec_monomer_batch.csv": {
        "assay": "sec",
        "label": "SEC-HPLC Monomer Purity Batch (Superdex 200)",
        "description": "High-purity monomer (97%) vs aggregate-prone variant (74% monomer / 22% HMW).",
    },
    "sample_sec_emg_shoulder.csv": {
        "assay": "sec",
        "label": "SEC-HPLC EMG Shoulder Deconvolution Batch (mAb)",
        "description": "Right-tailing EMG mAb, unresolved HMW dimer shoulder (R_s < 1.0), and high-tailing clipped stress sample.",
    },
    "sample_seqclone_plate_map.json": {
        "assay": "bridge",
        "label": "SeqClone 96-Well Plate Map + Predictions",
        "description": "Authentic `seqclone_plate_map_v1` JSON bridging dry predictions to FigMOL overlay.",
    },
}


class SessionResetConflictError(RuntimeError):
    """Raised when a concurrent session reset invalidates an in-flight analysis before commit."""


class AssayLinkEngine:
    """Thread-safe local session engine storing fitted biophysical modalities and dry-wet bridge state."""

    def __init__(self, workspace_dir: Path | None = None) -> None:
        self._lock = threading.RLock()
        self.workspace_dir = resolve_effective_base_dir(workspace_dir)
        self.kinetics_fits: dict[str, dict[str, Any]] = {}
        self._kinetics_replicates: dict[str, list[dict[str, Any]]] = {}
        self.last_kinetics_id: str | None = None
        self.thermal_fit: dict[str, Any] | None = None
        self.dose_response_fit: dict[str, Any] | None = None
        self.sec_fit: dict[str, Any] | None = None
        self.plate_map: dict[str, Any] | None = None
        self._has_demo_data: bool = False
        self.session_generation: int = 0
        self._last_calibration_metric: str = "auto"
        self._cached_spr_parsed: dict[str, dict[str, Any]] = {}
        self._cached_thermal_parsed: dict[str, Any] | None = None
        self._cached_elisa_parsed: dict[str, Any] | None = None
        self._cached_sec_parsed: dict[str, Any] | None = None

    @staticmethod
    def _ingestion_summary(parsed: dict[str, Any]) -> dict[str, Any]:
        return {
            "n_rows_read": parsed.get("n_rows_read", 0),
            "n_rows_dropped": parsed.get("n_rows_dropped", 0),
            "dropped_reasons": dict(parsed.get("dropped_reasons") or {}),
            "n_censored_observations": len(parsed.get("censored_observations") or []),
        }

    def reset(self) -> None:
        """Clear all loaded wet-lab fits, cached parsed inputs, and plate-map state for this session."""
        with self._lock:
            self.kinetics_fits.clear()
            self._kinetics_replicates.clear()
            self.last_kinetics_id = None
            self.thermal_fit = None
            self.dose_response_fit = None
            self.sec_fit = None
            self.plate_map = None
            self._has_demo_data = False
            self._cached_spr_parsed.clear()
            self._cached_thermal_parsed = None
            self._cached_elisa_parsed = None
            self._cached_sec_parsed = None
            self.session_generation += 1

    def _clear_demo_if_user_data(self, *, is_demo: bool) -> bool:
        """Prevent synthetic demo records from ever contaminating real user wet-lab exports."""
        if not is_demo and self._has_demo_data:
            self.reset()
            return True
        if is_demo:
            self._has_demo_data = True
        return False

    def catalog_info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "version": __version__,
                "offline_mode": is_offline_mode(),
                "license": "MIT (Zero GPL / Zero Proprietary Binary Reverse Engineering)",
                "samples": copy.deepcopy(SAMPLE_CATALOG),
                "loaded": {
                    "kinetics_count": len(self.kinetics_fits),
                    "has_thermal": self.thermal_fit is not None,
                    "has_dose_response": self.dose_response_fit is not None,
                    "has_sec": self.sec_fit is not None,
                    "has_plate_map": self.plate_map is not None,
                    "is_demo_session": self._has_demo_data,
                    "session_generation": self.session_generation,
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
        model_selection: Literal["auto", "1to1", "mtl", "two_state"] = "auto",
        is_demo: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            start_gen = self.session_generation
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
            model_selection=model_selection,
            censored_observations=parsed.get("censored_observations"),
        )
        result["source_format"] = parsed["source_format"]
        result["ingestion"] = self._ingestion_summary(parsed)
        result["synthetic_demo"] = bool(is_demo)
        with self._lock:
            if self.session_generation != start_gen:
                raise SessionResetConflictError("Session was reset while SPR fit was running; discarded stale result.")
            cleared = self._clear_demo_if_user_data(is_demo=is_demo)
            self._cached_spr_parsed[sid] = {
                "parsed": parsed,
                "rmax_overload_threshold": rmax_overload_threshold,
                "theoretical_rmax": theoretical_rmax,
                "is_demo": bool(is_demo),
            }
            self.kinetics_fits[sid] = result
            self._kinetics_replicates.setdefault(sid, []).append(result)
            self.last_kinetics_id = sid
            result["session_generation"] = self.session_generation
            result["demo_cleared"] = cleared
        return result

    def refit_spr(
        self,
        *,
        model_selection: Literal["auto", "1to1", "mtl", "two_state"] = "auto",
        sample_id: str | None = None,
    ) -> dict[str, Any]:
        """Refit the currently loaded SPR/BLI dataset (including binary XLSX uploads) under a new model selection."""
        with self._lock:
            sid = sample_id or self.last_kinetics_id
            if not sid or sid not in self._cached_spr_parsed:
                raise ValueError("No SPR/BLI dataset cached in current session to refit.")
            cached = self._cached_spr_parsed[sid]
            parsed = cached["parsed"]
            result = fit_spr_kinetics(
                parsed["curves"],
                association_start_s=parsed["association_start_s"],
                dissociation_start_s=parsed["dissociation_start_s"],
                response_unit=parsed["response_unit"],
                sample_id=sid,
                well=parsed.get("well"),
                rmax_overload_threshold=cached["rmax_overload_threshold"],
                theoretical_rmax=cached["theoretical_rmax"],
                model_selection=model_selection,
                censored_observations=parsed.get("censored_observations"),
            )
            result["source_format"] = parsed["source_format"]
            result["ingestion"] = self._ingestion_summary(parsed)
            result["synthetic_demo"] = bool(cached["is_demo"])
            result["session_generation"] = self.session_generation
            result["demo_cleared"] = False
            self.kinetics_fits[sid] = result
            if sid in self._kinetics_replicates and self._kinetics_replicates[sid]:
                self._kinetics_replicates[sid][-1] = result
            else:
                self._kinetics_replicates[sid] = [result]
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
        model_selection: Literal["auto", "single", "dual"] = "auto",
        is_demo: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            start_gen = self.session_generation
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
            model_selection=model_selection,
        )
        result["source_format"] = parsed["source_format"]
        result["ingestion"] = {
            "n_rows_read": parsed.get("n_rows_read", 0),
            "n_rows_dropped": parsed.get("n_rows_dropped", 0),
            "dropped_reasons": dict(parsed.get("dropped_reasons") or {}),
            "n_censored_observations": len(parsed.get("censored_observations") or []),
        }
        result["synthetic_demo"] = bool(is_demo)
        with self._lock:
            if self.session_generation != start_gen:
                raise SessionResetConflictError("Session was reset while thermal fit was running; discarded stale result.")
            cleared = self._clear_demo_if_user_data(is_demo=is_demo)
            self._cached_thermal_parsed = {
                "parsed": parsed,
                "reference_sample_id": reference_sample_id,
                "onset_fraction": onset_fraction,
                "is_demo": bool(is_demo),
            }
            self.thermal_fit = result
            result["session_generation"] = self.session_generation
            result["demo_cleared"] = cleared
        return result

    def refit_thermal(
        self,
        *,
        model_selection: Literal["auto", "single", "dual"] = "auto",
    ) -> dict[str, Any]:
        """Refit the currently loaded nanoDSF/DSF dataset under single/dual/auto AICc selection."""
        with self._lock:
            if not self._cached_thermal_parsed:
                raise ValueError("No nanoDSF/DSF dataset cached in current session to refit.")
            cached = self._cached_thermal_parsed
            parsed = cached["parsed"]
            result = fit_nanodsf_batch(
                parsed["samples"],
                reference_sample_id=cached["reference_sample_id"],
                onset_fraction=cached["onset_fraction"],
                model_selection=model_selection,
            )
            result["source_format"] = parsed["source_format"]
            result["ingestion"] = self._ingestion_summary(parsed)
            result["synthetic_demo"] = bool(cached["is_demo"])
            result["session_generation"] = self.session_generation
            result["demo_cleared"] = False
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
        with self._lock:
            start_gen = self.session_generation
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
        result["ingestion"] = {
            "n_rows_read": parsed.get("n_rows_read", 0),
            "n_rows_dropped": parsed.get("n_rows_dropped", 0),
            "dropped_reasons": dict(parsed.get("dropped_reasons") or {}),
            "n_censored_observations": len(parsed.get("censored_observations") or []),
        }
        result["synthetic_demo"] = bool(is_demo)
        with self._lock:
            if self.session_generation != start_gen:
                raise SessionResetConflictError("Session was reset while 4PL fit was running; discarded stale result.")
            cleared = self._clear_demo_if_user_data(is_demo=is_demo)
            self._cached_elisa_parsed = {
                "parsed": parsed,
                "fdr_alpha": fdr_alpha,
                "is_demo": bool(is_demo),
            }
            self.dose_response_fit = result
            result["session_generation"] = self.session_generation
            result["demo_cleared"] = cleared
        return result

    def refit_dose_response(
        self,
        *,
        mode: Literal["auto", "inhibition", "activation"] = "auto",
        fdr_alpha: float | None = None,
    ) -> dict[str, Any]:
        """Refit the currently loaded ELISA 4PL dataset under a new mode or FDR alpha."""
        with self._lock:
            if not self._cached_elisa_parsed:
                raise ValueError("No 4PL dose-response dataset cached in current session to refit.")
            cached = self._cached_elisa_parsed
            parsed = cached["parsed"]
            alpha = fdr_alpha if fdr_alpha is not None else cached["fdr_alpha"]
            result = fit_elisa_4pl_batch(
                parsed["samples"],
                mode=mode,
                fdr_alpha=alpha,
                response_label=parsed.get("response_label", "Response"),
            )
            result["source_format"] = parsed["source_format"]
            result["ingestion"] = self._ingestion_summary(parsed)
            result["synthetic_demo"] = bool(cached["is_demo"])
            result["session_generation"] = self.session_generation
            result["demo_cleared"] = False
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
        baseline_mode: Literal["asls", "linear"] = "asls",
        deconvolution_mode: Literal["auto", "emg", "gaussian", "perpendicular"] = "auto",
        is_demo: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            start_gen = self.session_generation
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
            baseline_mode=baseline_mode,
            deconvolution_mode=deconvolution_mode,
        )
        result["source_format"] = parsed["source_format"]
        result["ingestion"] = {
            "n_rows_read": parsed.get("n_rows_read", 0),
            "n_rows_dropped": parsed.get("n_rows_dropped", 0),
            "dropped_reasons": dict(parsed.get("dropped_reasons") or {}),
            "n_censored_observations": len(parsed.get("censored_observations") or []),
        }
        result["synthetic_demo"] = bool(is_demo)
        with self._lock:
            if self.session_generation != start_gen:
                raise SessionResetConflictError("Session was reset while SEC integration was running; discarded stale result.")
            cleared = self._clear_demo_if_user_data(is_demo=is_demo)
            self._cached_sec_parsed = {
                "parsed": parsed,
                "monomer_target_x": monomer_target_x,
                "void_volume_x": void_volume_x,
                "salt_cutoff_x": salt_cutoff_x,
                "baseline_mode": baseline_mode,
                "deconvolution_mode": deconvolution_mode,
                "is_demo": bool(is_demo),
            }
            self.sec_fit = result
            result["session_generation"] = self.session_generation
            result["demo_cleared"] = cleared
        return result

    def refit_sec(
        self,
        *,
        baseline_mode: Literal["asls", "linear"] | None = None,
        deconvolution_mode: Literal["auto", "emg", "gaussian", "perpendicular"] | None = None,
        monomer_target_x: float | None = None,
        void_volume_x: float | None = None,
        salt_cutoff_x: float | None = None,
        clear_monomer_target: bool = False,
        clear_void_volume: bool = False,
        clear_salt_cutoff: bool = False,
    ) -> dict[str, Any]:
        """Refit the currently loaded SEC chromatogram batch and persist all effective overrides."""
        with self._lock:
            if not self._cached_sec_parsed:
                raise ValueError("No SEC chromatogram dataset cached in current session to refit.")
            cached = self._cached_sec_parsed
            parsed = cached["parsed"]
            eff_base: Literal["asls", "linear"] = baseline_mode or cached["baseline_mode"]
            eff_dec: Literal["auto", "emg", "gaussian", "perpendicular"] = (
                deconvolution_mode or cached["deconvolution_mode"]
            )
            eff_mono = None if clear_monomer_target else (monomer_target_x if monomer_target_x is not None else cached["monomer_target_x"])
            eff_void = None if clear_void_volume else (void_volume_x if void_volume_x is not None else cached["void_volume_x"])
            eff_salt = None if clear_salt_cutoff else (salt_cutoff_x if salt_cutoff_x is not None else cached["salt_cutoff_x"])
            result = fit_sec_batch(
                parsed["samples"],
                monomer_target_x=eff_mono,
                void_volume_x=eff_void,
                salt_cutoff_x=eff_salt,
                baseline_mode=eff_base,
                deconvolution_mode=eff_dec,
            )
            result["source_format"] = parsed["source_format"]
            result["ingestion"] = self._ingestion_summary(parsed)
            result["synthetic_demo"] = bool(cached["is_demo"])
            result["session_generation"] = self.session_generation
            result["demo_cleared"] = False
            cached["baseline_mode"] = eff_base
            cached["deconvolution_mode"] = eff_dec
            cached["monomer_target_x"] = eff_mono
            cached["void_volume_x"] = eff_void
            cached["salt_cutoff_x"] = eff_salt
            self.sec_fit = result
            return result

    def load_plate_map(
        self,
        payload: str | dict[str, Any] | Path,
        *,
        allow_path: bool = True,
        is_demo: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            start_gen = self.session_generation
        parsed = parse_seqclone_plate_map(payload, base_dir=self.workspace_dir, allow_path=allow_path)
        with self._lock:
            if self.session_generation != start_gen:
                raise SessionResetConflictError("Session was reset while loading plate map; discarded stale result.")
            cleared = self._clear_demo_if_user_data(is_demo=is_demo)
            self.plate_map = parsed
            return {**parsed, "session_generation": self.session_generation, "demo_cleared": cleared}

    def build_overlay(self, calibration_metric: str = "auto") -> dict[str, Any]:
        with self._lock:
            self._last_calibration_metric = calibration_metric
            all_kinetics = (
                [fit for fits in self._kinetics_replicates.values() for fit in fits]
                if self._kinetics_replicates
                else list(self.kinetics_fits.values())
            )
            return build_figmol_wetlab_overlay(
                plate_map=self.plate_map,
                kinetics_fits=all_kinetics,
                thermal_fit=self.thermal_fit,
                dose_response_fit=self.dose_response_fit,
                sec_fit=self.sec_fit,
                calibration_metric=calibration_metric,
            )

    def build_bridge_package_in_memory(self, calibration_metric: str = "auto") -> dict[str, Any]:
        overlay = self.build_overlay(calibration_metric=calibration_metric)
        return {
            "overlay": overlay,
            "triage_sidecar": build_figmol_triage_sidecar(overlay),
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

    def build_biophysical_dossier_in_memory(
        self,
        *,
        sample_id: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            overlay: dict[str, Any] | None = None
            if self.plate_map is not None:
                overlay = self.build_overlay(calibration_metric=self._last_calibration_metric)
            return build_biophysical_dossier(
                kinetics_fits=self.kinetics_fits,
                last_kinetics_id=self.last_kinetics_id,
                thermal_fit=self.thermal_fit,
                dose_response_fit=self.dose_response_fit,
                sec_fit=self.sec_fit,
                overlay=overlay,
                sample_id=sample_id,
                title=title,
            )

    def export_biophysical_dossier_files(
        self,
        *,
        output_dir: str | Path,
        stem: str | None = None,
        sample_id: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        dossier = self.build_biophysical_dossier_in_memory(sample_id=sample_id, title=title)
        return export_biophysical_dossier(
            output_dir=output_dir,
            dossier=dossier,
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
                overlay = self.build_overlay(calibration_metric=self._last_calibration_metric)
                return render_calibration_svg(overlay, title=title or "AssayLink Dry-Wet Prediction Calibration")
            raise ValueError(f"Unsupported SVG modality `{modality}`.")
