# Bundled Sample Datasets Attribution

All sample datasets in `src/assaylink/samples/` are **100% synthetic biophysical benchmark traces** generated deterministically by `src/assaylink/samples/generator.py` (fixed NumPy PRNG seeds) and released under the **MIT License** (Copyright (c) 2026 Qiule Yu). No proprietary instrument files, third-party academic datasets, or non-commercial data are included.

| File | Description | Documented Ground Truth |
| :--- | :--- | :--- |
| `sample_spr_binder_good.csv` | 6-concentration SPR 1:1 Langmuir titration + 0 nM blank | $k_{\text{on}} = 4.5 \times 10^5\ \text{M}^{-1}\text{s}^{-1}$, $k_{\text{off}} = 2.2 \times 10^{-3}\ \text{s}^{-1}$, $K_D = 4.89\ \text{nM}$, $R_{\max} = 85\ \text{RU}$ |
| `sample_spr_flat_dissociation_trap.csv` | Deliberate QC trap: ultra-slow dissociation (<5% decay over 180 s) + progressive regeneration loss | $k_{\text{off}} = 4.0 \times 10^{-5}\ \text{s}^{-1}$ (~0.7% decay), local $R_{\max}$ spread > 1.25x |
| `sample_nanodsf_variants.csv` | 4-variant dual-wavelength $F_{350}/F_{330}$ thermal melt (25–95 °C) | WT $T_m = 62.5^\circ\text{C}$, `Var_A1` $74.2^\circ\text{C}$, `Var_B2` $69.8^\circ\text{C}$, `Var_C3` $51.4^\circ\text{C}$ |
| `sample_elisa_4pl_plate.csv` | 6-variant × 9-dose × 3-replicate ELISA plate including steep Hill artifact & flat negative control | $\text{IC}_{50} = 2.8, 11.4, 38.0, 165.0, 18.0\ \text{nM}$ ($h=3.8$) + flat inactive control |
| `sample_sec_monomer_batch.csv` | 3-variant Superdex 200 SEC-HPLC UV280 traces with linear baseline drift | `Var_A1` ~97% monomer, `WT` ~93%, `Var_C3` ~74% monomer / ~22% HMW |
| `sample_seqclone_plate_map.json` | `seqclone_plate_map_v1` 96-well mapping + computational predictions | Interoperates seamlessly with `SeqClone` and `FigMOL` |
| `sample_spr_mtl_transport.csv` | 6-concentration Mass-Transport-Limited (MTL) SPR titration + 0 nM blank | $k_{\text{on}}=2.0\times 10^6\ \text{M}^{-1}\text{s}^{-1}$, $k_{\text{off}}=4.0\times 10^{-3}\ \text{s}^{-1}$, $R_{\max}=120\ \text{RU}$, $k_t=3.5\times 10^7$ ($Da \approx 6.9$) |
| `sample_nanodsf_mab_dual_tm_tagg.csv` | 3-variant mAb Fab+Fc dual-domain thermal melt + scattering $T_{\text{agg}}$ | Dual $T_{m1}/T_{m2}$ ($64.5/79.2$, $68.2/82.8$, $65.0/78.5^\circ\text{C}$) + premature $T_{\text{agg}}$ colloidal trap |
| `sample_elisa_hook_effect.csv` | 3-variant × 10-dose × 3-replicate activation plate | Clean 4PL ($\text{EC}_{50}=3.0\ \text{nM}$), Prozone Hook Effect (>55% rebound), Biphasic Lack-of-Fit |
| `sample_sec_emg_shoulder.csv` | 3-variant Superdex 200 Increase EMG chromatograms | Monodisperse mAb (96.5% monomer, $N>3000$), unresolved HMW shoulder (19% HMW / 77.5% monomer, $R_s<1$), high-tailing clipped stress sample |
