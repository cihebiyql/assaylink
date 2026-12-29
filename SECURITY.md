# Security Policy

## Local-First Security & Legal Compliance Architecture

AssayLink is designed for protein engineers and biophysicists analyzing proprietary SPR/BLI kinetics, nanoDSF thermal stability, ELISA potency, and SEC purity data locally:

1. **Loopback-Only Local Server**: FastAPI binds strictly to `127.0.0.1` with `TrustedHostMiddleware` (`127.0.0.1` / `localhost`) and strict same-origin CORS to mitigate DNS rebinding and cross-origin attacks.
2. **Per-Session Constant-Time Token Authentication**: Every `/api/*` endpoint (except minimal `/api/health`) requires a random per-process token in the `X-AssayLink-Token` HTTP header (never query strings), compared in constant time via `secrets.compare_digest`.
3. **Per-Tab Session Isolation & Body Size Limits**: Concurrent browser tabs are isolated via `X-AssayLink-Session` LRU engine pools with `RLock`, with strict 25 MB JSON body and 50 MB file upload caps.
4. **Air-Gapped Offline Mode (`--offline` / `ASSAYLINK_OFFLINE=1`)**: AssayLink never uploads experimental curves or construct identities to any cloud service. `--offline` enforces strict air-gap mode.
5. **Path Hardening & Workspace Jail (`ASSAYLINK_ALLOWED_ROOTS`)**: All CLI, HTTP API, and MCP path inputs pass through `validate_safe_path`, blocking UNC/device paths, null bytes, hidden credential dotfiles (`.env`, `.ssh`, `.aws`, `.git`, etc.), and OS system roots.
6. **Zero Proprietary Binary Reverse Engineering (`FORMAT-NO-REVERSE-ENG`)**: AssayLink strictly refuses encrypted/proprietary instrument binary containers (`.blr`, `.res`, `.bfr`, `.xlsm`) and legally parses official exported CSV/TSV/XLSX and Allotrope Simple Model (ASM) JSON.
7. **CSV Formula & SVG Sanitization**: Exported CSV summaries neutralize spreadsheet formula prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`) while preserving negative floats, and publication SVG plots escape all text and validate hex colors.

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.2.x` | Yes |
| `0.1.x` | Yes |
