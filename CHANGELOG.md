# Changelog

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
