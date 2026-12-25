# AssayLink

**Open-source, local-first biophysical wet-lab curve fitting & dry-wet closed-loop workbench (MIT, zero GPL).**

Part of the open-source protein design matrix:
**FigMOL** (3D structure, interactions & triage) → **SeqClone** (MSA, antibody numbering & 96/384 batch cloning) → **FigDock** (molecular docking & virtual screening) → **AssayLink** (SPR/BLI, nanoDSF, 4PL ELISA, SEC-HPLC fitting & 3D wet-lab overlay).

## Core Capabilities

- **SPR / BLI 1:1 Global Kinetics (`assaylink.science.kinetics`)**: Clean-room `SciPy`/`lmfit` shared-$R_{\max}$ nonlinear least squares for $k_{\text{on}}$, $k_{\text{off}}$, $K_D$ with 95% confidence intervals, $R^2$, $\chi^2_\nu$, and industrial QC alarms (5% flat-dissociation $k_{\text{off}}$ unidentifiability detector, local-$R_{\max}$ dispersion $>1.25\times$, surface overload, and baseline drift).
- **nanoDSF / DSF Thermal Stability (`assaylink.science.thermal`)**: $F_{350}/F_{330}$ Savitzky-Golay smoothing + analytical $dR/dT$ peak extraction + sloping-baseline two-state Boltzmann fitting for $T_m$, $T_{\text{onset}}$, and 95% CIs.
- **ELISA / Cell Viability 4PL (`assaylink.science.dose_response`)**: Clean-room 4PL regression ($\text{IC}_{50}/\text{EC}_{50}$, Hill slope, Top/Bottom, 95% CIs) with nested $F$-test and multi-variant Benjamini-Hochberg FDR control.
- **SEC-HPLC / FPLC Purity (`assaylink.science.sec`)**: Asymmetric Least Squares (AsLS) baseline correction, automatic peak detection, perpendicular drop integration, and HMW / Monomer / LMW purity percentages + USP tailing factor.
- **Dry-Wet Bridge (`assaylink.bridge.handoff`)**: Ingests `SeqClone` 96/384-well `seqclone_plate_map_v1` JSON and exports `FigMOL`-compatible `wetlab_overlay.json`, predicted-vs-measured calibration scatter SVG, formula-safe summary CSV, and reproducible `methods.txt`.
- **100% Zero-GPL / Zero-Reverse-Engineering Compliance**: Strictly forbids GPL/AGPL/non-commercial packages (`MoltenProt`, `DSFworld`, `Anabel`, `py50`, `PyCORN`, `drc`, `dr4pl`, `EVILFIT`) and refuses encrypted binary instrument containers (`.blr`, `.res`, `.bfr`), legally ingesting official CSV/TSV/XLSX and Allotrope Simple Model (ASM) JSON.

## Quick Start

```bash
pip install -e ".[dev]"
assaylink open --port 8768
```

## CLI & MCP

- `assaylink open [--port 8768] [--offline] [--no-browser]`
- `assaylink fit-spr <file.csv|xlsx|json> [--svg out.svg]`
- `assaylink fit-dsf <file.csv|xlsx|json> [--svg out.svg]`
- `assaylink fit-elisa <file.csv|xlsx|json> [--mode inhibition|activation] [--svg out.svg]`
- `assaylink fit-sec <file.csv|xlsx|json> [--svg out.svg]`
- `assaylink bridge-export --plate-map <plate_map.json> --out-dir <dir>`
- `assaylink-mcp` (STDIO MCP Server with 8 tools)

## License

MIT License. See [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
