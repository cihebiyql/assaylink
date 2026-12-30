# Changelog

## [0.2.0] - 2026-12-30

### Added
- **SPR / BLI Mechanistic Model Auto-Selection (`kinetics.py`)**:
  - Clean-room **Mass-Transport-Limited (MTL)** global solver using an exact closed-form Lambert-W / log-Newton implicit scheme parameterized by dimensionless Damköhler number ($\text{Da} = k_{\text{on}} R_{\max} / k_t$), invariant across SPR (RU) and BLI (nm) signal scales and immune to stiff ODE ringing.
  - Clean-room **Two-State Conformational Change** global solver via exact $2\times 2$ matrix exponential with delta-method $K_D^{\text{app}}$ 95% CI propagation.
  - Automatic Gaussian NLLS **AICc / BIC** model comparison with parsimony gating ($\Delta\text{AICc} \ge 10$, $\ge 5\%$ RMSD reduction, strict interior optimum), model-coherent flat-dissociation censoring, and active-model local $R_{\max}$ diagnostics.
  - Bundled `sample_spr_mtl_transport.csv` validation dataset.
- **Dual-Domain nanoDSF ($T_{m1}, T_{m2}$) + $T_{\text{agg}}$ (`thermal.py`)**:
  - Single- vs dual-domain (Fab + Fc) two-state Boltzmann fitting with AICc auto-selection and constrained $T_{m2}$ delta-method CIs.
  - Optional backreflection/turbidity scattering **$T_{\text{agg}}$** onset extraction using robust Theil-Sen baseline slopes and colloidal stability margin ($T_{\text{agg}} - T_{m1}$) QC alarms.
  - Wide-table multi-sample fluorescence + scattering CSV/XLSX & ASM JSON parsing, plus bundled `sample_nanodsf_mab_dual_tm_tagg.csv`.
- **4PL Statistical Enhancements (`dose_response.py`)**:
  - Replicate **Lack-of-Fit vs Pure-Error $F$-test** (`LACK_OF_FIT_4PL`) using unrounded replicate values in log10 concentration space (sub-pM safe).
  - High-concentration non-monotonic **`HOOK_EFFECT_SUSPECTED`** prozone detector with validated hook-trimmed $\text{EC}_{50}/\text{IC}_{50}$ refitting and bundled `sample_elisa_hook_effect.csv`.
- **SEC-HPLC / SEC-MALS EMG Deconvolution & USP Chromatography QC (`sec.py`)**:
  - Clean-room overflow-free (`scipy.special.erfcx`) Exponentially Modified Gaussian (EMG) & Gaussian multi-peak deconvolution with $-d^2y/dx^2$ & residual unresolved HMW shoulder discovery (AICc parsimony gated).
  - Dual baseline estimators (`asls` grid-density-invariant & `linear`), full USP `<621>` metrics (Tailing Factor $T_f$, Theoretical Plates $N$, adjacent-peak Resolution $R_s$), and dual-panel SEC SVG + Web UI with residual strip.
  - Bundled `sample_sec_emg_shoulder.csv` validation dataset.
- **Single-File Offline Biophysical Dossier (`compiler/dossier.py`)**:
  - One-click air-gap-safe HTML5 report embedding publication-grade pure-vector SVGs across all loaded assays, unified QC audit ledger, methods text, and machine-readable JSON audit summary (`assaylink.biophysical_dossier.v1`) via CLI (`dossier-export`), HTTP (`/api/dossier/build`), Web UI, and 9th MCP tool (`export_biophysical_dossier`).
- **Cross-Suite Interoperability & Workbench Upgrades**:
  - Full collision-free multi-plate `seqclone_plate_map_v2` ingestion (`Plate:Well` disambiguation), FigMOL drop-in **`assay_link.json`** sidecar export, backend refit APIs (`/api/spr/refit`, `/api/thermal/refit`, `/api/dose-response/refit`), demo-clearing tab synchronization, and stack-safe Web UI charting.

### Hardened & Fixed
- **Scientific & Statistical Robustness**:
  - Fixed Biophysical Dossier missing/empty `qc_status` fallback so missing evidence normalizes to `"UNMEASURED"` and merges safely via `_severity_merge` (never defaulting to `"PASS"`).
  - Replaced digit-concatenation mutation parsing in `bridge/handoff.py` with strict compound & Kabat/IMGT insertion-code regex parsing (`^(?P<wt>[A-Z])(?P<pos>\d+)(?P<ins>[a-z]?)(?P<mut>[A-Z*])$`), splitting `/`, `,`, `+` compounds cleanly, preserving `insertion_code`, and emitting structured `mutation_warnings` instead of fabricating residue numbers.
  - Guarded all `lmfit` NLLS fits against singular/indefinite covariance matrices (`covar[i, i] < 0`), eliminating noisy `RuntimeWarning: invalid value encountered in sqrt` and preventing fabricated `top_ci95` intervals from numerically singular Jacobians.
  - Marked extrapolated 4PL $\text{EC}_{50}/\text{IC}_{50}$ (outside tested concentration range) and scan-boundary-pinned nanoDSF $T_m$ as unidentifiable (`xc50_identifiable=False`, `tm_identifiable=False`) with conservative bounds and downstream overlay/dossier suppression.
- **Bilingual Web UI**:
  - Fixed the hardcoded Chinese `EMG肩峰` badge in SEC English mode (`SecPurityPanel.tsx`) to render `EMG Shoulder` when switched to `EN`.
- **Cross-OS Compliance Gate & Release Pipeline**:
  - Hardened `packaging/collect_third_party_notices.py` with full-text cryptographic SHA-256 verification of canonical FSF `GCC-exception-3.1` / `LGPL-2.1` / `LGPL-3.0` (+ LGPLv3-accompanied `GPL-3.0`) appendices, strict SPDX parenthesis/trailing-token validation, `License :: Other/Proprietary License` and `NO-LICENSE` denial, Linux `twine`/keyring dev exemptions, and cross-OS deterministic Section 2 Python notices.
  - Added `.github/workflows/release.yml` for automated `v*` GitHub Releases (`.whl`, `.tar.gz`, `SHA256SUMS.txt`, clean-venv CLI/MCP wheel smoke test) with gated OIDC PyPI publishing (`vars.ENABLE_PYPI_PUBLISH == 'true'`).

## [0.1.0] - 2026-12-26

### Added
- Clean-room `SciPy` / `lmfit` biophysical fitting engines:
  - SPR/BLI 1:1 Langmuir global kinetics with industrial QC alarms (5% dissociation rule, $>1.25\times$ local $R_{\max}$ dispersion, surface overload, baseline drift).
  - nanoDSF/DSF 350/330 nm ratio Savitzky-Golay derivative & two-state Boltzmann $T_m$ / $T_{\text{onset}}$ fitting.
  - ELISA / cell-viability 4PL dose-response fitting with nested $F$-test and Benjamini-Hochberg FDR control.
  - SEC-HPLC/FPLC AsLS baseline correction and HMW/Monomer/LMW purity integration.
- Legal CSV/TSV/XLSX and Allotrope Simple Model (ASM) JSON parsers (rejecting encrypted `.blr`/`.res` containers).
- Dry-wet closed-loop bridge ingesting `SeqClone` 96-well plate maps and exporting `FigMOL` `wetlab_overlay.json`, calibration scatter SVG, formula-safe summary CSV, and `methods.txt`.
- Publication-grade editable pure vector SVG plotters for all four assay modalities + calibration scatter.
- Local-first FastAPI server (`127.0.0.1`, random session token, `--offline`), Typer CLI (`assaylink`), 8-tool MCP server (`assaylink-mcp`), and bundled React 19 + Tailwind v4 porcelain/dark workbench.
- Full-stack MIT/BSD/Apache CI license compliance gate.
