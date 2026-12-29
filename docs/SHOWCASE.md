# AssayLink Local Demo & Visual Showcase

> **Showcase & Execution Boundary**: Explore the interactive static project showcase at **`https://cihebiyql.github.io/assaylink/`**. Full biophysical curve fitting, offline HTML dossier generation, and 9-tool MCP execution run locally on `http://127.0.0.1` (no simulated cloud backend). All screenshots below were captured locally from the built AssayLink v0.2.0 Web Workbench running in `--offline` air-gapped mode (`ASSAYLINK_OFFLINE=1`) against the bundled MIT-licensed synthetic datasets in `src/assaylink/samples/`.

---

## Launch the Local Workbench

Use independent commands (safe in Windows PowerShell 5.1, macOS, and Linux — no `&&` chaining required):

```powershell
git clone https://github.com/cihebiyql/assaylink.git
cd assaylink
pip install -e ".[dev]"
assaylink open --port 8768
```

To enforce strict air-gapped offline isolation:

```powershell
assaylink open --port 8768 --offline
```

When opened at `http://127.0.0.1:8768`, AssayLink starts in Chinese (`中文`) by default and runs the initial 4-assay synthetic demonstration pipeline automatically. Click **`EN`** (or **`中文`**) in the top-right header to toggle languages, the moon/sun icon to switch between Porcelain Light and Obsidian Dark themes, or **`Reset`** (`清空`) to clear all demo state before uploading real experimental files.

---

## 1. SPR / BLI Global Kinetics & AICc Mechanistic Model Selection

**Exact UI steps** (English / 中文):
1. Select the **`SPR / BLI Kinetics`** (`SPR / BLI 动力学`) tab.
2. Click **`MTL Demo (AICc)`** (`载入 MTL 传质样例 (AICc)`) to fit `sample_spr_mtl_transport.csv` (or try **`1:1 Good (PASS)`** / **`Flat-Off Trap (<5% FAIL)`**).
3. Inspect the **Mechanistic Model Comparison (AICc / BIC)** table and switch between **`Auto AICc`**, **`1:1`**, **`MTL`**, and **`2-State`**, or click **`Upload CSV/XLSX/ASM`** (`上传 CSV/XLSX/ASM`) / **`Export SVG`** (`导出矢量 SVG`).

**What this demonstrates**:
- Clean-room `SciPy`/`lmfit` global shared-$R_{\max}$ fitting comparing **1:1 Langmuir**, **1:1 Mass-Transport-Limited (MTL)** (exact Lambert-W / dimensionless Damköhler number $\text{Da}$), and **Two-State Conformational Change** models.
- Automatic AICc selection identifies MTL ($\Delta\text{AICc} = 2946.5$, RMSD reduced by 86%, $R^2 = 0.9997$, $\text{Da} = 7.22$) and surfaces industrial QC gates (`DISSOCIATION_DECAY_OK`, `MASS_TRANSPORT_LIMITATION`, `LOCAL_RMAX_CONSISTENT`, `SURFACE_CAPACITY_OK`, `BASELINE_STABLE`, `CONC_RANGE_COVERAGE`) alongside the per-concentration local-$R_{\max}$ diagnostic table.

![AssayLink SPR/BLI MTL Global Kinetics and AICc Model Selection](./assets/01-spr-mtl-kinetics.png)

---

## 2. nanoDSF / DSF Dual-Domain Thermal Stability ($T_{m1}/T_{m2}$) & $T_{\text{agg}}$

**Exact UI steps**:
1. Select the **`nanoDSF Thermal`** (`nanoDSF 热稳定`) tab.
2. Click **`mAb Dual-Tm + T_agg`** (`mAb 双域 Tm + T_agg`) to load `sample_nanodsf_mab_dual_tm_tagg.csv` (or **`4-Variant Single-Tm`** / `4 变体单域样例`).
3. Toggle model mode between **`Auto`**, **`Single`**, and **`Dual`**, click any variant pill or row in the **Thermal Stability Table (ΔT_m vs WT)**, or use **`Upload Data`** (`上传数据`) / **`Export SVG`** (`导出矢量 SVG`).

**What this demonstrates**:
- Dual-domain Fab/Fc Boltzmann unfolding ($T_{m1} = 64.51\,^\circ\text{C}$, $T_{m2} = 79.22\,^\circ\text{C}$, $\Delta\text{AICc} = 617$, $R^2 = 0.9998$) overlaid with $dR/dT$ first-derivative traces and normalized $\Delta\text{Scattering}$ turbidity onset ($T_{\text{agg}} = 71.55\,^\circ\text{C}$).
- Colloidal stability risk detection flags `mAb_ColloidalRisk` as `FAIL` when $T_{\text{agg}}$ ($55.3\,^\circ\text{C}$) precedes $T_{m1}$ ($65.0\,^\circ\text{C}$).

![AssayLink nanoDSF Dual-Domain Tm1/Tm2 and T_agg Analysis](./assets/02-nanodsf-dual-tm-tagg.png)

---

## 3. ELISA / Cell Viability 4PL Dose-Response, BH-FDR & Hook Effect QC

**Exact UI steps**:
1. Select the **`ELISA 4PL + FDR`** tab.
2. Choose curve direction via the dropdown (**`Auto (IC50/EC50)`**, **`Inhibition (IC50)`**, **`Activation (EC50)`**).
3. Click **`Hook + LOF Demo`** (`Hook 钩状 + LOF 样例`) to load `sample_elisa_hook_effect.csv` (or **`6-Variant Plate`** / `6 变体 ELISA 样例` for multi-variant BH-FDR inactive control screening), then click the `Var_Hook_Prozone` row (tagged **`HOOK`**).
4. Click **`Upload Data`** (`上传数据`) or **`Export SVG`** (`导出矢量 SVG`) as needed.

**What this demonstrates**:
- Clean-room 4PL regression with replicate error bars, shaded 95% CI band, residual strip, Benjamini-Hochberg FDR $q$-values, and replicate Lack-of-Fit vs Pure-Error $F$-test (`LOF p`).
- Automatic detection of high-dose **Hook / Prozone rebound (`58.8%`)** with validated hook-trimmed sensitivity refit (`Trimmed EC50 = 2.72 nM`) and explicit `HOOK_EFFECT_SUSPECTED` / `LACK_OF_FIT_4PL` QC alarms.

![AssayLink ELISA 4PL Dose-Response with Hook Effect and Lack-of-Fit QC](./assets/03-elisa-4pl-hook-fdr.png)

---

## 4. SEC-HPLC / SEC-MALS EMG Peak Deconvolution & USP Chromatography QC

**Exact UI steps**:
1. Select the **`SEC Purity`** (`SEC 纯度积分`) tab.
2. Switch deconvolution mode (**`Auto`**, **`EMG`**, **`Gauss`**, **`Perp`**) and baseline estimator (**`AsLS`**, **`Linear`**), or toggle **`Overlay Raw & Baseline`** (`叠加原始曲线与基线`).
3. Click **`mAb HMW Shoulder (EMG)`** (`mAb HMW 肩峰去卷积 (EMG)`) to load `sample_sec_emg_shoulder.csv` (or **`Superdex 200 Demo`** / `Superdex 200 样例`), then click **`mAb_HMW_Shoulder_Deconv`** in the sample strip.
4. Click **`Upload Trace`** (`上传色谱`) or **`Export SVG`** (`导出矢量 SVG`).

**What this demonstrates**:
- Overflow-free `erfcx` Exponentially Modified Gaussian (EMG) deconvolution with $-d^2y/dx^2$ unresolved shoulder discovery resolves the overlapping HMW dimer shoulder (`16.6%` HMW, `80.53%` Monomer, $R^2 = 0.9998$, vs `97.2%` naive perpendicular drop).
- Reports USP `<621>` metrics directly in KPI cards and peak tables: Tailing Factor $T_f = 1.03$, Theoretical Plates $N = 2702$, and adjacent-peak Resolution $R_s = 0.65$ with `LOW_MONOMER_PURITY`, `HIGH_AGGREGATION`, `LOW_PEAK_RESOLUTION`, and `PEAK_FRONTING` QC alerts.

![AssayLink SEC-HPLC EMG Peak Deconvolution and HMW Shoulder Analysis](./assets/04-sec-emg-shoulder.png)

---

## 5. Dry-Wet Closed-Loop Bridge (SeqClone Plate → AssayLink → FigMOL 3D Overlay & Dossier)

**Exact UI steps**:
1. Select the **`Dry-Wet Bridge`** (`干湿回写 FigMOL`) tab.
2. Click **`Run Full 4-Assay Demo Pipeline`** (`一键跑通全套干湿演示闭环`) or import your own plate layout via **`Import SeqClone Plate JSON`** (`导入 SeqClone 孔板 JSON`).
3. Click any occupied well (e.g., **`A1`**) in the **SeqClone 96-Well Wet-Lab QC Map** to inspect the multi-modality construct readout, and toggle the **Predicted vs Measured Calibration Scatter** across **`pIC50 (4PL)`**, **`pK_D (SPR)`**, and **`T_m (°C)`**.
4. Export any deliverable directly from the toolbar: **`FigMOL wetlab_overlay.json`**, **`assay_link.json`**, **`Calibration SVG`**, **`Safe CSV`**, **`Biophysical Dossier`** (`全套质检报告 (.html)`), **`Audit JSON`**, and **`methods.txt`**.

**What this demonstrates**:
- End-to-end collision-free join between `SeqClone` 96/384-well plate coordinates and all four wet-lab modalities (SPR, nanoDSF, 4PL ELISA, SEC-HPLC).
- Quantitative dry-vs-wet calibration metrics (Pearson $r$, Spearman $\rho$, RMSE) and one-click export of `FigMOL`-ready 3D residue overlays plus air-gap-safe single-file HTML5 biophysical dossiers.

![AssayLink Dry-Wet Bridge 96-Well QC Map and Calibration Scatter](./assets/05-dry-wet-bridge-figmol.png)
