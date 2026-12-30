# AssayLink

**Open-source, local-first biophysical wet-lab curve fitting & dry-wet closed-loop workbench (MIT License, zero GPL).**

**开源、纯本地运行的生物物理湿实验曲线拟合与干湿闭环工作台（MIT 协议、零 GPL 依赖）：覆盖 SPR/BLI 动力学、nanoDSF 热稳定性、4PL ELISA 剂量-响应、SEC-HPLC 分峰纯度、离线 HTML 综合报告以及 SeqClone / FigMOL 干湿回写。**

Part of the open-source protein design suite matrix ([Unified Suite Portal](https://bio.xueguo.us/)):
- [**FigMOL**](https://cihebiyql.github.io/figmol/) ([GitHub](https://github.com/cihebiyql/figmol)) — 3D structure, interactions & triage
- [**SeqClone**](https://cihebiyql.github.io/seqclone/) ([GitHub](https://github.com/cihebiyql/seqclone)) — MSA, antibody numbering & 96/384 batch cloning
- [**FigDock**](https://cihebiyql.github.io/figdock/) ([GitHub](https://github.com/cihebiyql/figdock)) — molecular docking & virtual screening
- [**AssayLink**](https://cihebiyql.github.io/assaylink/) ([GitHub](https://github.com/cihebiyql/assaylink)) — SPR/BLI, nanoDSF, 4PL ELISA, SEC-HPLC fitting, offline biophysical dossiers & 3D wet-lab overlay

> **Interactive Showcase, GitHub Release & Local Execution Notice**
> - **Project Showcase (GitHub Pages)**: Explore verified workflow captures, QC readouts, CLI/MCP/HTTP surfaces, and copyable reproduction commands at **`https://cihebiyql.github.io/assaylink/`** (static interactive showcase; no simulated cloud backend).
> - **Official `v0.2.0` Release**: Prebuilt Python wheels (`.whl`), source tarballs (`.tar.gz`), and `SHA256SUMS.txt` are distributed via [GitHub Releases (`v0.2.0`)](https://github.com/cihebiyql/assaylink/releases/tag/v0.2.0).
> - **Local-First Computation**: Full SPR/BLI, nanoDSF, 4PL ELISA, SEC-HPLC EMG deconvolution, offline Biophysical Dossier compilation, and 9-tool MCP execution run strictly locally on **`http://127.0.0.1`** with zero outbound network requests.
> - **PyPI Distribution**: `assaylink` is **not yet published on PyPI** (HTTP 404 at `pypi.org/pypi/assaylink/json`). Install from the official GitHub Release `v0.2.0` wheel or a source checkout rather than a PyPI package-name install.

---

## Core Capabilities (`v0.2.0`)

- **SPR / BLI Global Kinetics & AICc Model Selection (`assaylink.science.kinetics`)**: Clean-room `SciPy`/`lmfit` shared-$R_{\max}$ nonlinear least squares across **1:1 Langmuir**, **Mass-Transport-Limited (MTL, exact closed-form Lambert-W / dimensionless Damköhler $\text{Da}$)**, and **Two-State Conformational Change** models with automatic AICc/BIC parsimony selection, 95% CIs, $R^2$, $\chi^2_\nu$, and industrial QC gates (5% flat-dissociation censoring, active-model local-$R_{\max}$ dispersion $>1.25\times$, surface overload, concentration range coverage, and baseline drift).
- **nanoDSF / DSF Dual-Domain Thermal Stability & $T_{\text{agg}}$ (`assaylink.science.thermal`)**: $F_{350}/F_{330}$ Savitzky-Golay smoothing + $dR/dT$ peak extraction + **single vs dual-domain (Fab + Fc, $T_{m1}/T_{m2}$)** two-state Boltzmann AICc selection + optional backreflection/turbidity **$T_{\text{agg}}$** onset and colloidal stability margin ($T_{\text{agg}} - T_{m1}$) QC alarms.
- **ELISA / Cell Viability 4PL (`assaylink.science.dose_response`)**: Clean-room 4PL regression ($\text{IC}_{50}/\text{EC}_{50}$, Hill slope, Top/Bottom, 95% CIs) with nested $F$-test, multi-variant Benjamini-Hochberg FDR control, replicate **Lack-of-Fit vs Pure-Error $F$-test**, and high-dose **Hook / Prozone effect** detection with validated hook-trimmed sensitivity refitting.
- **SEC-HPLC / SEC-MALS Purity & EMG Deconvolution (`assaylink.science.sec`)**: Sampling-density-invariant AsLS or linear baseline correction, overflow-free `erfcx` Exponentially Modified Gaussian (EMG) / Gaussian multi-peak deconvolution with $-d^2y/dx^2$ unresolved HMW shoulder discovery, HMW / Monomer / LMW purity percentages, USP `<621>` tailing factor $T_f$, theoretical plates $N$, and adjacent-peak resolution $R_s$.
- **Single-File Biophysical Dossier (`assaylink.compiler.dossier`)**: Air-gap-safe offline HTML5 report (`default-src 'none'; script-src 'none'`) embedding publication-grade pure-vector SVGs across all loaded modalities, unified QC alarm audit ledger, methods disclosure, and machine-readable JSON audit payload (`assaylink.biophysical_dossier.v1`).
- **Dry-Wet Closed-Loop Bridge (`assaylink.bridge.handoff`)**: Ingests `SeqClone` 96/384-well `seqclone_plate_map_v1` & multi-plate `seqclone_plate_map_v2` JSON collision-free and exports `FigMOL`-compatible `wetlab_overlay.json` (`assaylink.figmol_wetlab_overlay.v1`), drop-in `assay_link.json` sidecar, predicted-vs-measured calibration scatter SVG, formula-safe summary CSV, and reproducible `methods.txt`.
- **100% Zero-GPL / Zero-Reverse-Engineering Compliance**: Strictly forbids GPL/AGPL/non-commercial packages (`MoltenProt`, `DSFworld`, `Anabel`, `py50`, `PyCORN`, `drc`, `dr4pl`, `EVILFIT`) via automated CI policy (`packaging/license_ci_policy.json`) and rejects proprietary/macro binary instrument containers (`.blr`, `.res`, `.bfr`, `.fdr`, `.xps`, `.xlsm`), legally ingesting official open CSV/TSV/XLSX and Allotrope Simple Model (ASM) JSON.

---

## Local Demo & Visual Showcase

All screenshots below were captured locally from the built AssayLink `v0.2.0` Web Workbench on `http://127.0.0.1` (`--offline`) using the bundled MIT-licensed synthetic datasets in `src/assaylink/samples/`. See [docs/SHOWCASE.md](./docs/SHOWCASE.md) for full step-by-step walkthroughs matching every UI control.

| SPR / BLI Global Kinetics (MTL AICc Auto-Selection) | nanoDSF Dual-Domain ($T_{m1}/T_{m2}$) + $T_{\text{agg}}$ |
| :---: | :---: |
| ![SPR MTL Global Kinetics](./docs/assets/01-spr-mtl-kinetics.png) | ![nanoDSF Dual-Domain and T_agg](./docs/assets/02-nanodsf-dual-tm-tagg.png) |

| ELISA 4PL + Hook / Prozone & Lack-of-Fit QC | SEC-HPLC EMG Deconvolution & HMW Shoulder |
| :---: | :---: |
| ![ELISA 4PL Hook Effect QC](./docs/assets/03-elisa-4pl-hook-fdr.png) | ![SEC EMG Shoulder Deconvolution](./docs/assets/04-sec-emg-shoulder.png) |

### Dry-Wet Bridge (SeqClone 96-Well QC Map → Calibration Scatter → FigMOL Overlay & Dossier)

![Dry-Wet Bridge 96-Well Map and Calibration Scatter](./docs/assets/05-dry-wet-bridge-figmol.png)

---

## Installation & Local Quick Start (`v0.2.0` Release Wheel or Source)

> Requires **Python >= 3.11**. Commands below use independent lines (compatible with Windows PowerShell 5.1, macOS, and Linux — no `&&` chaining required). Prebuilt frontend assets are already bundled in the release wheel and `src/assaylink/static_ui/`, so Node.js is only needed if you modify `web/`.

### Option A — Prebuilt Wheel from [GitHub Releases (`v0.2.0`)](https://github.com/cihebiyql/assaylink/releases/tag/v0.2.0)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install the official v0.2.0 wheel directly from GitHub Releases (PyPI not yet published)
pip install https://github.com/cihebiyql/assaylink/releases/download/v0.2.0/assaylink-0.2.0-py3-none-any.whl

# 3. Launch the local Web Workbench (strictly 127.0.0.1)
assaylink open --port 8768
```

### Option B — Source Checkout (`main` branch, `v0.2.0`)

```powershell
# 1. Clone the repository (main branch, v0.2.0)
git clone https://github.com/cihebiyql/assaylink.git
cd assaylink

# 2. Create a virtual environment and install from source
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 3. Launch the local Web Workbench (strictly 127.0.0.1)
assaylink open --port 8768
```

On macOS / Linux, activate with `source .venv/bin/activate` before running `pip install -e ".[dev]"` and `assaylink open --port 8768`.

To start in strict air-gap offline mode without auto-opening a browser:

```powershell
assaylink open --port 8768 --offline --no-browser
```

**Quick local demo steps in the browser (`http://127.0.0.1:8768`)**:
1. The app starts with an initial 4-assay synthetic demonstration loaded. Click **`EN`** / **`中文`** in the header to switch UI language, or **`Reset`** (`清空`) before uploading your own experimental files.
2. In **`SPR / BLI Kinetics`**, click **`MTL Demo (AICc)`** or **`Flat-Off Trap (<5% FAIL)`**, and compare **`Auto AICc`**, **`1:1`**, **`MTL`**, and **`2-State`**.
3. In **`nanoDSF Thermal`**, click **`mAb Dual-Tm + T_agg`** and switch between **`Auto`**, **`Single`**, and **`Dual`**.
4. In **`ELISA 4PL + FDR`**, click **`Hook + LOF Demo`** (or **`6-Variant Plate`**) and adjust **`Auto (IC50/EC50)`** / **`Inhibition (IC50)`** / **`Activation (EC50)`**.
5. In **`SEC Purity`**, click **`mAb HMW Shoulder (EMG)`** and toggle **`Auto` / `EMG` / `Gauss` / `Perp`** and **`AsLS` / `Linear`**.
6. In **`Dry-Wet Bridge`**, click **`Run Full 4-Assay Demo Pipeline`**, click well **`A1`**, switch calibration views (**`pIC50 (4PL)`**, **`pK_D (SPR)`**, **`T_m (°C)`**), and export **`FigMOL wetlab_overlay.json`**, **`assay_link.json`**, **`Calibration SVG`**, **`Safe CSV`**, **`Biophysical Dossier`**, **`Audit JSON`**, or **`methods.txt`**.

To rebuild the frontend from `web/` (optional, Node.js 22+):

```powershell
cd web
npm ci
npx tsc --noEmit
npm run build
```

---

## Input & Output Format Matrix

| Direction | Category | Formats / Schemas | Notes |
| :--- | :--- | :--- | :--- |
| **Input (Accepted)** | Instrument Exports | `.csv`, `.tsv`, `.txt`, macro-free `.xlsx`, Allotrope Simple Model (ASM) `.json` | ZIP-bomb, encryption, and `vbaProject.bin` macro checks enforced before parsing `.xlsx` |
| **Input (Accepted)** | Dry-Wet Plate Maps | `seqclone_plate_map_v1`, `seqclone_plate_map_v2` (`.json`) | 96-well and 384-well layouts; collision-free `Plate:Well` disambiguation for multi-plate v2 |
| **Input (Rejected)** | Proprietary / Macro Containers | `.blr`, `.res`, `.bfr`, `.fdr`, `.xps`, `.xlsm` | Explicitly blocked under `FORMAT-NO-REVERSE-ENG` (DMCA §1201 / EULA boundary) |
| **Input (Bundled)** | Synthetic Benchmark Samples | 10 MIT-licensed files in `src/assaylink/samples/` | Deterministic synthetic traces (`ATTRIBUTION.md`); zero proprietary or third-party academic data |
| **Output** | Publication Figures | Editable pure-vector `.svg` (`spr`, `thermal`, `dose_response`, `sec`, `calibration`) | Escaped XML text and validated `#RGB` / `#RRGGBB` colors |
| **Output** | Single-File Dossier | Self-contained offline `.html` + JSON audit (`assaylink.biophysical_dossier.v1`) | Zero external URLs/scripts/fonts (`default-src 'none'; script-src 'none'`) |
| **Output** | Dry-Wet Handoff Bundle | `wetlab_overlay.json` (`assaylink.figmol_wetlab_overlay.v1`), `assay_link.json`, calibration `.svg`, formula-safe `.csv`, `methods.txt` | CSV cells neutralized against spreadsheet formula injection while preserving negative numbers |

---

## Complete Surface Reference (CLI, MCP & Local HTTP API)

Counts below are verified directly against source AST and runtime inspection (`assaylink.cli`, `assaylink.mcp_server.server`, and `assaylink.server.app`).

### 1. CLI Commands (`assaylink` — 10 executable leaf commands)

| Command | Group | Purpose |
| :--- | :--- | :--- |
| `assaylink version` | Top-level (1/8) | Print package version and MIT/zero-GPL local-first compliance mode |
| `assaylink open [--port 8768] [--offline] [--no-browser]` | Top-level (2/8) | Launch local-only (`127.0.0.1`) FastAPI + bundled React Web Workbench |
| `assaylink fit-spr <file> [--model auto\|1to1\|mtl\|two_state] [--svg] [--json]` | Top-level (3/8) | Fit global SPR/BLI kinetics with AICc/BIC model selection and QC alarms |
| `assaylink fit-dsf <file> [--ref <id>] [--model auto\|single\|dual] [--svg] [--json]` | Top-level (4/8) | Fit nanoDSF/DSF 350/330 nm curves ($T_{m1}/T_{m2}$, $\Delta T_m$, $T_{\text{onset}}$, $T_{\text{agg}}$) |
| `assaylink fit-elisa <file> [--mode auto\|inhibition\|activation] [--fdr 0.05] [--svg] [--json]` | Top-level (5/8) | Fit 4PL dose-response with BH-FDR, Lack-of-Fit $F$-test, and Hook detection |
| `assaylink fit-sec <file> [--mode auto\|emg\|gaussian\|perpendicular] [--baseline asls\|linear] [--svg] [--json]` | Top-level (6/8) | Deconvolve and integrate SEC-HPLC/FPLC traces with USP $T_f$, $N$, $R_s$ QC |
| `assaylink dossier-export [--plate-map] [--spr] [--dsf] [--elisa] [--sec] [--out-dir]` | Top-level (7/8) | Export offline single-file HTML Biophysical Dossier + JSON audit summary |
| `assaylink bridge-export [--plate-map] [--spr] [--dsf] [--elisa] [--sec] [--out-dir]` | Top-level (8/8) | Export FigMOL `wetlab_overlay.json`, `assay_link.json`, calibration SVG, safe CSV & `methods.txt` |
| `assaylink mcp serve [--transport stdio]` | `mcp` (1/2) | Run the 9-tool MCP server over stdio (equivalent to `assaylink-mcp`) |
| `assaylink mcp install [workbuddy\|claude\|claude-code\|cursor] [--dry-run]` | `mcp` (2/2) | Generate or install MCP client configuration with automatic backup |

### 2. MCP Server (`assaylink-mcp` — 9 stdio tools)

| # | Tool Name | Purpose |
| :---: | :--- | :--- |
| 1 | `list_assay_samples` | List the 10 bundled synthetic validation datasets and current session state |
| 2 | `fit_spr_kinetics` | Global SPR/BLI fitting (`auto`, `1to1`, `mtl`, `two_state`) with QC alarms |
| 3 | `fit_nanodsf_thermal` | Single vs dual-domain nanoDSF $T_m$ + scattering $T_{\text{agg}}$ fitting |
| 4 | `fit_elisa_4pl` | 4PL ELISA/viability fitting with BH-FDR, LOF, and Hook detection |
| 5 | `integrate_sec_chromatogram` | SEC-HPLC EMG/Gaussian/perpendicular deconvolution and USP QC |
| 6 | `import_seqclone_plate_map` | Load `seqclone_plate_map_v1` / `seqclone_plate_map_v2` JSON |
| 7 | `export_figmol_wetlab_overlay` | Write `wetlab_overlay.json`, `assay_link.json`, calibration SVG, CSV & `methods.txt` |
| 8 | `export_assay_svg` | Write publication-grade pure-vector SVG for any loaded modality |
| 9 | `export_biophysical_dossier` | Write offline HTML5 Biophysical Dossier + JSON audit payload |

### 3. Local FastAPI HTTP Routes (`create_app()` — 21 `APIRoute`s + 1 `/assets` `Mount`)

| Group | Method | Path | Auth | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| Public / Static (5) | `GET` | `/` | None | Serve built workbench HTML with per-process `<meta name="assaylink-token">` |
| Public / Static (5) | `GET` | `/api/health` | None | Minimal liveness probe (`{"ok": true}`) |
| Public / Static (5) | `GET` | `/robots.txt` | None | Static crawler policy (`text/plain; charset=utf-8`, never injects token) |
| Public / Static (5) | `GET` | `/sitemap.xml` | None | Static XML sitemap (`application/xml; charset=utf-8`, never injects token) |
| Public / Static (5) | `GET` | `/llms.txt` | None | Static AI-agent summary (`text/plain; charset=utf-8`, byte-identical to root `llms.txt`) |
| Static Mount (1) | `MOUNT` | `/assets` | None | Built JS/CSS bundle assets from `src/assaylink/static_ui/assets/` |
| Protected API (16) | `GET` | `/api/catalog` | `X-AssayLink-Token` | Return version, offline flag, sample catalog, and per-tab loaded state |
| Protected API (16) | `POST` | `/api/session/reset` | `X-AssayLink-Token` | Clear loaded wet-lab fits and plate-map state for the active tab session |
| Protected API (16) | `GET` | `/api/sample/{sample_name}` | `X-AssayLink-Token` | Retrieve a bundled synthetic sample dataset by allowlisted filename |
| Protected API (16) | `POST` | `/api/spr/fit` | `X-AssayLink-Token` | Parse and fit SPR/BLI dataset |
| Protected API (16) | `POST` | `/api/spr/refit` | `X-AssayLink-Token` | Refit loaded SPR/BLI dataset under another kinetic model |
| Protected API (16) | `POST` | `/api/thermal/fit` | `X-AssayLink-Token` | Parse and fit nanoDSF/DSF dataset |
| Protected API (16) | `POST` | `/api/thermal/refit` | `X-AssayLink-Token` | Refit loaded thermal dataset (`auto`, `single`, `dual`) |
| Protected API (16) | `POST` | `/api/dose-response/fit` | `X-AssayLink-Token` | Parse and fit 4PL ELISA/viability dataset |
| Protected API (16) | `POST` | `/api/dose-response/refit` | `X-AssayLink-Token` | Refit loaded 4PL dataset with new direction or FDR threshold |
| Protected API (16) | `POST` | `/api/sec/fit` | `X-AssayLink-Token` | Parse and deconvolve/integrate SEC-HPLC chromatogram |
| Protected API (16) | `POST` | `/api/sec/refit` | `X-AssayLink-Token` | Refit loaded SEC dataset with updated deconvolution/baseline parameters |
| Protected API (16) | `POST` | `/api/upload` | `X-AssayLink-Token` | Multipart file upload (50 MB cap, legal open formats only) |
| Protected API (16) | `POST` | `/api/bridge/plate-map` | `X-AssayLink-Token` | Inline-only SeqClone plate-map JSON ingestion (`allow_path=False`) |
| Protected API (16) | `POST` | `/api/bridge/package` | `X-AssayLink-Token` | Build in-memory FigMOL overlay, sidecar, calibration SVG, CSV & `methods.txt` |
| Protected API (16) | `POST` | `/api/export/svg` | `X-AssayLink-Token` | Render publication vector SVG for a loaded modality |
| Protected API (16) | `POST` | `/api/dossier/build` | `X-AssayLink-Token` | Build offline single-file HTML Biophysical Dossier + JSON audit payload |

---

## Privacy, Security & Air-Gap Offline Boundary

A source-wide scan of `src/assaylink/` and `web/src/` confirms **zero outbound external network requests, zero telemetry, and zero external CDN fonts or scripts**:
- **Loopback Only**: FastAPI binds strictly to `127.0.0.1` with `TrustedHostMiddleware`, empty cross-origin CORS allowlist, CSP (`default-src 'self'; script-src 'self'`), `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `X-Frame-Options: DENY`.
- **Per-Process Token & Per-Tab Isolation**: All 16 protected `/api/*` endpoints require a random per-process `X-AssayLink-Token` checked in constant time (`secrets.compare_digest`), and browser tabs are isolated via SHA-256 keyed LRU `X-AssayLink-Session` engine pools with 25 MB JSON and 50 MB upload streaming body caps.
- **Air-Gap Offline Mode**: Pass `--offline` or set `ASSAYLINK_OFFLINE=1` to enforce `ensure_online()` guards. Exported HTML dossiers carry an independent restrictive CSP (`default-src 'none'; script-src 'none'`).
- **Path Hardening**: CLI and MCP file access passes through `validate_safe_path`, blocking UNC/device paths, null bytes, credential dotfiles (`.env`, `.ssh`, `.aws`, `.git`), OS system roots, and workspace jail escapes (`ASSAYLINK_ALLOWED_ROOTS`).

See [SECURITY.md](./SECURITY.md) for full details.

---

## Machine-Readable & Release Documentation

- [llms.txt](./llms.txt) — Machine-readable summary for AI coding agents and search crawlers (synced byte-for-byte to `site/llms.txt`, `web/public/llms.txt`, and `src/assaylink/static_ui/llms.txt`).
- [site/index.html](./site/index.html) — GitHub Pages static interactive showcase (`https://cihebiyql.github.io/assaylink/`).
- [docs/SHOWCASE.md](./docs/SHOWCASE.md) — Step-by-step local demo walkthrough with real screenshots.
- [docs/geo-release-checklist.md](./docs/geo-release-checklist.md) — GitHub metadata, SEO/GEO release readiness, and post-public verification checklist.
- [CHANGELOG.md](./CHANGELOG.md) — Release history (`v0.1.0` and `v0.2.0` changes).
- [src/assaylink/samples/ATTRIBUTION.md](./src/assaylink/samples/ATTRIBUTION.md) — Ground-truth documentation for all 10 bundled synthetic datasets.

---

## License & Citation

AssayLink is released under the **MIT License**. See [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

If you use AssayLink in academic or industrial research, please cite [CITATION.cff](./CITATION.cff):

```bibtex
@software{yu_assaylink,
  author = {Yu, Qiule},
  title = {AssayLink: Local-First Biophysical Curve Fitting \& Dry-Wet Closed-Loop Workbench},
  version = {0.2.0},
  year = {2026},
  license = {MIT},
  url = {https://github.com/cihebiyql/assaylink}
}
```
