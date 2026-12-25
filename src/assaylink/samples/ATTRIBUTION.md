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
