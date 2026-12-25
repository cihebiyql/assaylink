# Contributing to AssayLink

## Compliance Rules (Enforced in CI)
1. **Zero GPL / AGPL / Academic-NonCommercial dependencies**: Never introduce `MoltenProt`, `DSFworld`, `Anabel`, `py50`, `PyCORN`, `drc`, `dr4pl`, `EVILFIT`, or any GPL/LGPL-runtime package.
2. **Zero proprietary binary reverse engineering**: Never decode encrypted instrument files (`.blr`, `.res`, `.bfr`). Only parse official open exports (CSV/TSV/XLSX) and Allotrope Simple Model (ASM) JSON.
3. **Verification before commit**:
   - `ruff check src tests packaging`
   - `mypy src/assaylink packaging`
   - `python packaging/collect_third_party_notices.py --check`
   - `pytest tests -v`
