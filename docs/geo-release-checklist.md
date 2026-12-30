# AssayLink GitHub SEO / GEO Release Readiness Checklist

> **Phase A Staging Status**: All static showcase files (`site/`), social preview (`site/og-card.png`), synchronized `llms.txt` (4-way byte-identical), and repository metadata documentation are prepared and locally verified for the upcoming public launch of `cihebiyql/assaylink` on `main` (`v0.2.0`) and GitHub Pages (`https://cihebiyql.github.io/assaylink/`). Switching repository visibility (`PRIVATE` -> `PUBLIC`), deleting remote dev branches, enabling GitHub Pages, and tagging `v0.2.0` occur strictly in Phase C after independent review and maintainer approval.

---

## 1. Release Target & Current Pre-Public Baseline

| Dimension | Pre-Public Remote Baseline | Phase C Public Launch Target |
| :--- | :--- | :--- |
| GitHub Repository | `cihebiyql/assaylink` (`git@github.com:cihebiyql/assaylink.git`) | `https://github.com/cihebiyql/assaylink` (`PUBLIC`) |
| Default Branch | `origin/main` (`ff628e4`, `v0.1.0`) | `main` (`v0.2.0`, squash-merged clean public history) |
| Remote Dev Branches | `origin/feat/v02-advanced-models` (`4f499a7`, contains internal review commit labels) | Delete remote `feat/v02-advanced-models` before switching to `PUBLIC` |
| GitHub Pages Showcase | Prepared locally in `site/` (`index.html`, `og-card.png`, `assets/`, `robots.txt`, `sitemap.xml`, `llms.txt`, `.nojekyll`) | `https://cihebiyql.github.io/assaylink/` (static interactive showcase; full computation runs locally on `127.0.0.1`) |
| GitHub Homepage URL | Empty | `https://cihebiyql.github.io/assaylink/` |
| GitHub Description & Topics | Empty / 0 topics | Apply Section 3 description (`212` chars) & `20` topics |
| Custom Social Preview | Prepared at `site/og-card.png` (`1280×640`, `< 1 MB`, `IHDR`/`IDAT`/`IEND` only) | Upload `site/og-card.png` in Settings -> General -> Social preview |
| License | `MIT License` | `MIT License` (zero GPL, CI-enforced) |
| PyPI Status | Not published — HTTP `404 Not Found` (no name conflict) | Distributed via [GitHub Release `v0.2.0`](https://github.com/cihebiyql/assaylink/releases/tag/v0.2.0) wheel & source install; gated OIDC PyPI upload (`vars.ENABLE_PYPI_PUBLISH == 'true'`) |

---

## 2. Exact AST & Runtime Verified Surface Inventory

All counts below are verified directly against source AST and live runtime instantiation (`assaylink.cli:app`, `build_mcp_server()._tool_manager.list_tools()`, `create_app().routes`, `SAMPLE_CATALOG`):

| Surface | Exact Count | Breakdown |
| :--- | :---: | :--- |
| **CLI Executable Leaf Commands** (`assaylink`) | **10** | 8 top-level (`version`, `open`, `fit-spr`, `fit-dsf`, `fit-elisa`, `fit-sec`, `dossier-export`, `bridge-export`) + 2 under `mcp` group (`mcp serve`, `mcp install`) |
| **MCP Server Tools** (`assaylink-mcp`) | **9** | `list_assay_samples`, `fit_spr_kinetics`, `fit_nanodsf_thermal`, `fit_elisa_4pl`, `integrate_sec_chromatogram`, `import_seqclone_plate_map`, `export_figmol_wetlab_overlay`, `export_assay_svg`, `export_biophysical_dossier` |
| **FastAPI HTTP `APIRoute`s** (`create_app()`) | **21** | **5 public/static** (`GET /`, `GET /api/health`, `GET /robots.txt`, `GET /sitemap.xml`, `GET /llms.txt`) + **16 token-protected `/api/*`** (`X-AssayLink-Token`) |
| **FastAPI Static `Mount`s** | **1** | `/assets` (`src/assaylink/static_ui/assets/`) |
| **Bundled Synthetic Datasets** | **10** | 3 SPR, 2 nanoDSF, 2 ELISA 4PL, 2 SEC-HPLC, 1 SeqClone plate map (`src/assaylink/samples/`) |

---

## 3. Ready-to-Apply GitHub Repository Metadata (Character Lengths Python-Verified)

All character lengths below were measured directly via Python `len()` (never hand-counted).

### Recommended GitHub Description (`len = 212 <= 250`)

```text
Open-source, local-first biophysical wet-lab curve fitting workbench (SPR/BLI, nanoDSF, 4PL ELISA, SEC-HPLC) with SeqClone/FigMOL dry-wet bridge, offline HTML dossiers, CLI, and 9-tool MCP server (MIT, zero GPL).
```

### Recommended GitHub Homepage URL

```text
https://cihebiyql.github.io/assaylink/
```

### Recommended GitHub Topics (`count = 20 <= 20`, all unique)

```text
biophysics, spr, bli, nanodsf, dsf, elisa, 4pl, sec-hplc, curve-fitting, protein-design, protein-engineering, antibody-engineering, allotrope-asm, mcp-server, local-first, fastapi, scipy, lmfit, bioinformatics, mit-license
```

### Verified HTML / Open Graph / Twitter Metadata Character Lengths (`site/index.html` & `web/index.html`)

| Metadata Field | Exact Value | Python `len()` | Target Guideline |
| :--- | :--- | :---: | :---: |
| `<title>` | `AssayLink — Biophysical Curve Fitting & Dry-Wet Workbench` | `57` | `<= 60` |
| `meta[name="description"]` | `Open-source MIT local-first biophysical workbench for SPR/BLI kinetics, nanoDSF Tm/T_agg, 4PL ELISA + BH-FDR, SEC-HPLC EMG deconvolution, and FigMOL handoff.` | `157` | `<= 160` |
| `meta[property="og:title"]` | `AssayLink — Biophysical Curve Fitting & Dry-Wet Workbench` | `57` | `<= 60` |
| `meta[property="og:description"]` | `Clean-room SciPy/lmfit SPR/BLI kinetics (1:1, MTL, Two-State AICc), nanoDSF dual-Tm + T_agg, 4PL ELISA + BH-FDR/Hook QC, SEC-HPLC EMG deconvolution, and SeqClone/FigMOL dry-wet closed-loop workbench.` | `199` | `<= 200` |
| `meta[name="twitter:title"]` | `AssayLink — Biophysical Curve Fitting & Dry-Wet Workbench` | `57` | `<= 60` |
| `meta[name="twitter:description"]` | `Open-source MIT local-first workbench for SPR/BLI, nanoDSF, 4PL ELISA, SEC-HPLC deconvolution, offline HTML biophysical dossiers, and SeqClone/FigMOL handoff.` | `158` | `<= 200` |

### Verified Social Preview Image (`site/og-card.png`)

- **Dimensions**: `1280 × 640 px` (2:1 aspect ratio), PNG `< 1 MB`
- **Metadata Hygiene**: Verified strictly `IHDR` / `IDAT` / `IEND` chunks only (zero `tEXt`/`iTXt`/`zTXt`/`eXIf` metadata)
- **Usage**: Referenced by `og:image` and `twitter:image` at `https://cihebiyql.github.io/assaylink/og-card.png` and ready to upload in GitHub Settings -> General -> Social preview

---

## 4. Phase A Completed & Phase C Launch Checklist

### Phase A (Completed Locally)
- [x] Full-history security & privacy audit across `origin/main`, `origin/feat/v02-advanced-models`, and `HEAD` (zero secrets, zero personal emails, zero local paths, zero proprietary raw data).
- [x] Built zero-CDN editorial static interactive showcase in `site/` (`index.html`, `og-card.png`, 5 verified captures in `site/assets/`, `robots.txt`, `sitemap.xml`, `llms.txt`, `.nojekyll`).
- [x] Synchronized 4-way byte-identical `llms.txt` (`llms.txt`, `site/llms.txt`, `web/public/llms.txt`, `src/assaylink/static_ui/llms.txt`).
- [x] Fixed `SECURITY.md` (`0.2.x` Supported Versions) and `tests/test_security_compliance_api_cli_mcp.py` (`9-tool MCP` docstring).
- [x] Verified desktop (`1440×900`) and mobile (`390×844`) Playwright checks (`0` console/page/network/CDN errors, `0` horizontal overflow, `CLS = 0`).
- [x] Added `.github/workflows/release.yml` (tag `v*` GitHub Release attaching `.whl`, `.tar.gz`, and `SHA256SUMS.txt`, with clean-venv CLI/MCP wheel smoke test and gated OIDC PyPI publishing).
- [x] Set `date-released: "2026-12-30"` in `CITATION.cff` and synced `web/package-lock.json` to `0.2.0`.
- [x] Passed full `pytest`, `ruff`, `mypy`, `npm ci` + `tsc` + `vite build`, and `packaging/collect_third_party_notices.py --check`.

### Phase C (Execute After Independent Review & Maintainer Approval)
- [ ] **Branch Cleanup & Squash-Merge**: Squash-merge the reviewed `v0.2.0` + GitHub Pages launch branch into `main` so public commit history contains zero internal review codenames, and delete remote branch `origin/feat/v02-advanced-models` before switching visibility.
- [ ] **Switch Visibility (`PRIVATE` -> `PUBLIC`)**: Apply GitHub Description, Homepage (`https://cihebiyql.github.io/assaylink/`), 20 Topics, and Social Preview (`site/og-card.png`).
- [ ] **Deploy GitHub Pages**: Publish `site/` to `https://cihebiyql.github.io/assaylink/` (via GitHub Actions Pages workflow or `gh-pages` branch) and verify HTTP `200` on `/`, `/og-card.png`, `/robots.txt`, `/sitemap.xml`, `/llms.txt`, and `/assets/01..05*.png`.
- [ ] **Tag `v0.2.0` & Publish GitHub Release**: Create annotated tag `v0.2.0` to trigger `.github/workflows/release.yml` (attaching `.whl`, `.tar.gz`, and `SHA256SUMS.txt`; PyPI OIDC job skips cleanly until `vars.ENABLE_PYPI_PUBLISH == 'true'`).
- [ ] **CI Green Gate**: Confirm both `lint-and-license-gate` and `frontend-and-full-gate` pass on public `main`.
- [ ] **Post-Launch Search & Schema Verification**:
  - Submit `https://cihebiyql.github.io/assaylink/sitemap.xml` in Google Search Console and run URL Inspection on `/`.
  - Validate JSON-LD `@graph` (`WebSite`, `SoftwareApplication`, `SoftwareSourceCode`) via Google Rich Results Test and Schema.org Validator.
  - Verify 4-suite bidirectional links across `figmol`, `seqclone`, `figdock`, and `assaylink`.
