"""Deterministic generator for AssayLink's bundled realistic synthetic biophysical validation datasets.

All datasets are 100% synthetic (MIT License, zero proprietary instrument files) with documented ground truth
and physically realistic detector noise, including a deliberate flat-dissociation (<5% decay) QC trap!
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from assaylink.science.dose_response import evaluate_4pl
from assaylink.science.kinetics import simulate_langmuir_1to1
from assaylink.science.thermal import evaluate_boltzmann_two_state

SAMPLES_DIR = Path(__file__).resolve().parent


def generate_all_samples(target_dir: Path | None = None) -> dict[str, Path]:
    """Deterministically generate and write all 6 bundled AssayLink demonstration/validation datasets."""
    out = target_dir or SAMPLES_DIR
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    # 1. SPR Good 1:1 Langmuir Binder (true kon=4.5e5, koff=2.2e-3, KD=4.889 nM, Rmax=85 RU)
    rng = np.random.default_rng(20261226)
    t_spr = np.arange(-16.0, 302.0, 2.0)  # 16s baseline, 120s assoc (0..120), 180s diss (120..300)
    concs_good = [0.0, 0.41, 1.23, 3.70, 11.1, 33.3, 100.0]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["sample_id", "time_s", "concentration_nm", "response_ru", "phase"])
    for c_nm in concs_good:
        clean = simulate_langmuir_1to1(t_spr, c_nm * 1e-9, 4.5e5, 2.2e-3, 85.0, 0.0, 120.0)
        noisy = clean + rng.normal(0.0, 0.42, size=len(t_spr))
        for tv, rv in zip(t_spr, noisy, strict=True):
            phase = "baseline" if tv < 0.0 else ("association" if tv <= 120.0 else "dissociation")
            w.writerow(["Var_A1_Thermostab", f"{tv:.1f}", f"{c_nm:.2f}", f"{rv:.4f}", phase])
    p1 = out / "sample_spr_binder_good.csv"
    p1.write_text(buf.getvalue(), encoding="utf-8", newline="\n")
    written["sample_spr_binder_good.csv"] = p1

    # 2. SPR Flat Dissociation QC Trap (<5% decay over 180s -> koff=4.0e-5 s^-1, ~0.7% decay + >1.4x local Rmax loss!)
    rng2 = np.random.default_rng(20261227)
    concs_trap = [8.0, 16.0, 32.0, 64.0, 128.0]
    buf2 = io.StringIO()
    w2 = csv.writer(buf2, lineterminator="\n")
    w2.writerow(["sample_id", "time_s", "concentration_nm", "response_ru", "phase"])
    # Progressive ligand surface activity loss across cycles -> triggers LOCAL_RMAX_DISPERSION (>1.25x) AND flat dissociation (<5%)
    rmax_factors = [1.0, 0.90, 0.78, 0.66, 0.55]
    for c_nm, rfac in zip(concs_trap, rmax_factors, strict=True):
        clean = simulate_langmuir_1to1(t_spr, c_nm * 1e-9, 3.2e5, 4.0e-5, 110.0 * rfac, 0.0, 120.0)
        noisy = clean + rng2.normal(0.0, 0.45, size=len(t_spr))
        for tv, rv in zip(t_spr, noisy, strict=True):
            phase = "baseline" if tv < 0.0 else ("association" if tv <= 120.0 else "dissociation")
            w2.writerow(["Var_D4_FlatOffTrap", f"{tv:.1f}", f"{c_nm:.2f}", f"{rv:.4f}", phase])
    p2 = out / "sample_spr_flat_dissociation_trap.csv"
    p2.write_text(buf2.getvalue(), encoding="utf-8", newline="\n")
    written["sample_spr_flat_dissociation_trap.csv"] = p2

    # 3. nanoDSF 350/330 nm Dual-Wavelength Thermal Unfolding (4 variants)
    rng3 = np.random.default_rng(20261228)
    temps = np.arange(25.0, 95.5, 0.5)
    dsf_specs = [
        ("WT_Binder", 62.5, 1.85, 0.72, -0.0006, 1.06, -0.0004),
        ("Var_A1_Thermostab", 74.2, 1.65, 0.73, -0.0005, 1.09, -0.0003),
        ("Var_B2_CorePack", 69.8, 1.75, 0.71, -0.0005, 1.05, -0.0004),
        ("Var_C3_Destab", 51.4, 2.20, 0.74, -0.0007, 1.03, -0.0005),
    ]
    buf3 = io.StringIO()
    w3 = csv.writer(buf3, lineterminator="\n")
    w3.writerow(["sample_id", "temp_c", "f350", "f330"])
    for sid, tm, ks, yn, mn, yu, mu in dsf_specs:
        ratio_true = evaluate_boltzmann_two_state(temps, tm, ks, yn, mn, yu, mu)
        f330 = 4200.0 * np.exp(-0.006 * (temps - 25.0)) + rng3.normal(0.0, 8.0, size=len(temps))
        f350 = f330 * (ratio_true + rng3.normal(0.0, 0.0022, size=len(temps)))
        for tv, v350, v330 in zip(temps, f350, f330, strict=True):
            w3.writerow([sid, f"{tv:.1f}", f"{v350:.2f}", f"{v330:.2f}"])
    p3 = out / "sample_nanodsf_variants.csv"
    p3.write_text(buf3.getvalue(), encoding="utf-8", newline="\n")
    written["sample_nanodsf_variants.csv"] = p3

    # 4. ELISA 4PL Plate (6 variants x 8 concentrations x 3 replicates, including 1 flat inactive control for BH-FDR)
    rng4 = np.random.default_rng(20261229)
    concs_elisa = [0.05, 0.15, 0.5, 1.5, 5.0, 15.0, 50.0, 150.0, 500.0]
    elisa_specs: list[tuple[str, str, float | None, float, float, float]] = [
        ("Var_A1_Thermostab", "A1", 2.8, 1.15, 0.08, 2.45),
        ("Var_B2_CorePack", "A2", 11.4, 1.05, 0.09, 2.38),
        ("WT_Binder", "A3", 38.0, 1.00, 0.08, 2.30),
        ("Var_C3_Destab", "A4", 165.0, 0.95, 0.09, 2.15),
        ("Var_E5_SteepAgg", "A5", 18.0, 3.80, 0.10, 2.20),  # triggers STEEP_HILL_SLOPE warning
        ("NegCtrl_Scramble", "A6", None, 1.0, 0.11, 0.11),  # flat inactive -> fails BH-FDR
    ]
    buf4 = io.StringIO()
    w4 = csv.writer(buf4, lineterminator="\n")
    w4.writerow(["sample_id", "well", "concentration_nm", "replicate", "od450"])
    log_c = np.log10(np.array(concs_elisa))
    for sid, well, ic50, hill, bot, top in elisa_specs:
        if ic50 is None:
            mean_curve = np.full_like(log_c, bot)
        else:
            mean_curve = evaluate_4pl(log_c, np.log10(ic50), hill, bot, top, mode="inhibition")
        for c_val, y_true in zip(concs_elisa, mean_curve, strict=True):
            for rep in range(1, 4):
                y_obs = max(0.01, float(y_true + rng4.normal(0.0, 0.032)))
                w4.writerow([sid, well, f"{c_val:.3f}", rep, f"{y_obs:.4f}"])
    p4 = out / "sample_elisa_4pl_plate.csv"
    p4.write_text(buf4.getvalue(), encoding="utf-8", newline="\n")
    written["sample_elisa_4pl_plate.csv"] = p4

    # 5. SEC-HPLC Superdex 200 Increase 10/300 GL traces (high-purity monomer + aggregate-prone variant)
    rng5 = np.random.default_rng(20261230)
    vol = np.arange(6.0, 22.02, 0.04)

    def _gauss(x: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
        return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    buf5 = io.StringIO()
    w5 = csv.writer(buf5, lineterminator="\n")
    w5.writerow(["sample_id", "volume_ml", "uv280_mau"])
    sec_specs = [
        # High-purity monomer (~97% monomer, ~2% HMW dimer, ~1% LMW)
        ("Var_A1_Thermostab", [(11.8, 0.36, 7.5), (14.4, 0.42, 340.0), (17.5, 0.35, 3.6)], 4.5, 0.22),
        # Moderate purity WT (~93% monomer, ~6% HMW)
        ("WT_Binder", [(11.6, 0.40, 22.0), (14.4, 0.43, 305.0), (17.6, 0.36, 5.0)], 5.0, 0.25),
        # Aggregate-prone variant (~74% monomer, ~22% HMW including void peak, ~4% LMW)
        ("Var_C3_Destab", [(8.3, 0.34, 24.0), (11.5, 0.44, 52.0), (14.4, 0.44, 248.0), (17.5, 0.38, 12.0)], 6.0, 0.35),
    ]
    for sid, peak_defs, base_offset, base_slope in sec_specs:
        y = base_offset + base_slope * (vol - 6.0)
        for mu, sigma, amp in peak_defs:
            y = y + _gauss(vol, mu, sigma, amp)
        y = y + rng5.normal(0.0, 0.35, size=len(vol))
        for vv, uv in zip(vol, y, strict=True):
            w5.writerow([sid, f"{vv:.3f}", f"{uv:.4f}"])
    p5 = out / "sample_sec_monomer_batch.csv"
    p5.write_text(buf5.getvalue(), encoding="utf-8", newline="\n")
    written["sample_sec_monomer_batch.csv"] = p5

    # 6. SeqClone `seqclone_plate_map_v1` 96-well plate map JSON with computational predictions for FigMOL bridge
    plate_map: dict[str, Any] = {
        "schema": "seqclone_plate_map_v1",
        "plate_format": 96,
        "plate_name": "Binder_Campaign_P01",
        "target_structure": "EGFR_binder_complex.cif",
        "wells": {
            "A1": {
                "construct_id": "Var_A1_Thermostab",
                "protein_sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYFDYWGQGTLVTVSS",
                "cds_bp": 357,
                "complexity_tier": "STANDARD",
                "predicted_kd_nm": 3.5,
                "predicted_tm_c": 73.0,
                "boltz2_affinity_pred": -2.45,
                "iptm": 0.91,
                "mutations": ["B:A33V", "B:S54W"],
                "chain_id": "B",
            },
            "A2": {
                "construct_id": "Var_B2_CorePack",
                "protein_sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYFDYWGQGTLVTVSS",
                "cds_bp": 357,
                "complexity_tier": "STANDARD",
                "predicted_kd_nm": 14.0,
                "predicted_tm_c": 68.5,
                "boltz2_affinity_pred": -1.85,
                "iptm": 0.87,
                "mutations": ["B:L45I"],
                "chain_id": "B",
            },
            "A3": {
                "construct_id": "WT_Binder",
                "protein_sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYFDYWGQGTLVTVSS",
                "cds_bp": 357,
                "complexity_tier": "STANDARD",
                "predicted_kd_nm": 32.0,
                "predicted_tm_c": 63.0,
                "boltz2_affinity_pred": -1.49,
                "iptm": 0.82,
                "mutations": [],
                "chain_id": "B",
            },
            "A4": {
                "construct_id": "Var_C3_Destab",
                "protein_sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYFDYWGQGTLVTVSS",
                "cds_bp": 357,
                "complexity_tier": "COMPLEX",
                "predicted_kd_nm": 190.0,
                "predicted_tm_c": 53.0,
                "boltz2_affinity_pred": -0.72,
                "iptm": 0.69,
                "mutations": ["B:G55D", "B:W103A"],
                "chain_id": "B",
            },
            "A5": {
                "construct_id": "Var_E5_SteepAgg",
                "protein_sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYFDYWGQGTLVTVSS",
                "cds_bp": 357,
                "complexity_tier": "COMPLEX",
                "predicted_kd_nm": 24.0,
                "predicted_tm_c": 61.0,
                "boltz2_affinity_pred": -1.62,
                "iptm": 0.78,
                "mutations": ["B:F29W"],
                "chain_id": "B",
            },
            "A6": {
                "construct_id": "NegCtrl_Scramble",
                "protein_sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKAAAAAFDYWGQGTLVTVSS",
                "cds_bp": 357,
                "complexity_tier": "STANDARD",
                "predicted_kd_nm": 10000.0,
                "predicted_tm_c": 60.0,
                "boltz2_affinity_pred": 1.0,
                "iptm": 0.31,
                "mutations": ["B:R98A"],
                "chain_id": "B",
            },
            "B1": {
                "construct_id": "Var_D4_FlatOffTrap",
                "protein_sequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYFDYWGQGTLVTVSS",
                "cds_bp": 357,
                "complexity_tier": "STANDARD",
                "predicted_kd_nm": 0.5,
                "predicted_tm_c": 71.0,
                "boltz2_affinity_pred": -3.3,
                "iptm": 0.93,
                "mutations": ["B:Y100W"],
                "chain_id": "B",
            },
        },
    }
    p6 = out / "sample_seqclone_plate_map.json"
    p6.write_text(json.dumps(plate_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    written["sample_seqclone_plate_map.json"] = p6

    return written


if __name__ == "__main__":
    res = generate_all_samples()
    for name, path in res.items():
        print(f"Generated {name} -> {path.stat().st_size} bytes")
