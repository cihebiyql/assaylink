"""Legal open-format data ingestion (CSV, TSV, macro-free XLSX, Allotrope Simple Model ASM JSON).

Compliance & Safety Boundaries:
  - Strictly rejects proprietary encrypted instrument binaries (`.blr`, `.res`, `.bfr`, `.fdr`, `.xps`, `.xlsm`).
  - Validates XLSX ZIP central directory against ZIP bombs / encrypted / macro archives before `openpyxl`.
  - Enforces finite values, equal array lengths, non-negative fluorescence, and single-sample SPR integrity
    across CSV, TSV, XLSX, canonical JSON, and Allotrope Simple Model (ASM) JSON inputs.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl

from assaylink.security import (
    check_legal_instrument_extension,
    validate_safe_path,
    validate_xlsx_zip_safety,
)

MAX_XLSX_ROWS = 200_000
MAX_XLSX_COLS = 512

_CONC_UNIT_TOKEN = r"(?:pM|nM|uM|µM|μM|mM|PM|NM|UM|MM|M)"
_CONC_HEADER_RE = re.compile(
    r"(?<![A-Za-z0-9.,+-])(?P<val>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(?P<unit>"
    + _CONC_UNIT_TOKEN
    + r")(?![A-Za-z0-9])"
)
_MALFORMED_CONC_HEADER_RE = re.compile(
    r"(?<![A-Za-z0-9.])(?:"
    r"\d[\d,]*,\d+(?:[.,]\d+)?"
    r"|,\d+"
    r"|\d{1,3}(?:[\s\u00a0]\d{3})+(?:[.,]\d+)?"
    r"|\d+(?:\.\d+){2,}(?:,\d+)?"
    r"|\d*\.\.\d+"
    r")(?:[eE][+-]?\d+)?\s*"
    + _CONC_UNIT_TOKEN
    + r"(?![A-Za-z0-9])"
)
_CONC_COL_2CHAR_UNIT_RE = re.compile(r"(?<![A-Za-z0-9])(?P<unit>pM|nM|uM|µM|μM|mM)(?![A-Za-z0-9])", re.IGNORECASE)
_CONC_COL_1CHAR_UNIT_RE = re.compile(r"(?:\(\s*M\s*\)|\[\s*M\s*\]|(?:[_\s/\-])M\s*$|^M$)", re.IGNORECASE)

_LOCALE_GROUPED_NUMBER_RE = re.compile(
    r"^[+-]?(?:"
    r"\d[\d,\s\u00a0]*[,\s\u00a0]\d+(?:[.,]\d+)?"
    r"|,\d+"
    r"|\d+(?:\.\d+){2,}(?:,\d+)?"
    r"|\d*\.\.\d+"
    r")(?:[eE][+-]?\d+)?$"
)
_CENSORED_PREFIX_RE = re.compile(r"^(?P<op>>=|<=|≥|≤|>|<)\s*(?P<rest>.+?)$")
_CENSORED_RIGHT_KW_RE = re.compile(
    r"^(?P<kw>OVER(?:FLOW)?|OVRFLW|SAT(?:URATED)?|ULOQ|ALQ|ABOVE[_\s-]*ULOQ)"
    r"(?:[\s:=()<>≥]+(?P<val>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\)?)?$",
    re.IGNORECASE,
)
_CENSORED_LEFT_KW_RE = re.compile(
    r"^(?P<kw>UNDER(?:FLOW)?|LOD|LLOQ|BLQ|BDL|BELOW[_\s-]*(?:LOD|LLOQ))"
    r"(?:[\s:=()<>≤]+(?P<val>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\)?)?$",
    re.IGNORECASE,
)
_CENSORED_BOUND_KW = {"over", "overflow", "ovrflw", "sat", "saturated", "uloq", "alq", "under", "underflow", "lod", "lloq", "blq", "bdl"}

_UNIT_TO_NM: dict[str, float] = {
    "pm": 1e-3,
    "nm": 1.0,
    "um": 1e3,
    "µm": 1e3,
    "μm": 1e3,
    "mm": 1e6,
    "m": 1e9,
}

_CANONICAL_CONC_UNIT: dict[str, str] = {
    "pm": "pM",
    "nm": "nM",
    "um": "uM",
    "µm": "uM",
    "μm": "uM",
    "mm": "mM",
    "m": "M",
}


def _conc_group_key(c_nm: float) -> float:
    """Group floating-point-equivalent concentrations to 12 significant digits without zeroing sub-fM values."""
    return 0.0 if c_nm == 0.0 else float(f"{float(c_nm):.12g}")


def convert_conc_to_nm(value: float, unit: str = "nM") -> float:
    """Convert a molar concentration in pM/nM/uM/mM/M into nanomolar (nM)."""
    if not math.isfinite(float(value)):
        raise ValueError(f"Non-finite concentration value `{value}`.")
    key = (unit or "nM").strip().lower()
    factor = _UNIT_TO_NM.get(key)
    if factor is None:
        raise ValueError(f"Unsupported concentration unit `{unit}`; expected one of pM, nM, uM, mM, M.")
    return float(value) * factor


def _infer_conc_unit(col_name: str) -> str:
    """Infer molar concentration unit from a column name with longest-match priority (pM/nM/uM/µM/μM/mM/M)."""
    text = (col_name or "").strip()
    if not text:
        return "nM"
    two_char = [_CANONICAL_CONC_UNIT[m.group("unit").lower()] for m in _CONC_COL_2CHAR_UNIT_RE.finditer(text)]
    if two_char:
        distinct = list(dict.fromkeys(two_char))
        if len(distinct) > 1:
            raise ValueError(f"Ambiguous concentration column `{col_name}` specifies multiple molar units: {distinct}.")
        return distinct[0]
    if _CONC_COL_1CHAR_UNIT_RE.search(text):
        return "M"
    return "nM"


def _parse_conc_from_header(header: str) -> float | None:
    """Parse a single anchored concentration token from a wide-table column header.

    - Supports leading-dot decimals (e.g. `.5 nM` -> 0.5 nM).
    - Rejects decimal-comma / thousands-space grouped headers (e.g. `33,3 nM`, `1 000 nM`, `1,000 nM`).
    - Case-sensitive units exclude lowercase nanometer wavelengths (`F350nm`, `Ratio_350nm/330nm`).
    - Raises ValueError if multiple candidate concentrations appear in one header.
    """
    text = header.strip()
    if not text:
        return None
    bad_m = _MALFORMED_CONC_HEADER_RE.search(text)
    if bad_m is not None:
        raise ValueError(
            f"Malformed concentration header `{header}` (matched `{bad_m.group(0)}`): "
            "comma decimal, thousands/space grouping, or repeated decimal points are rejected."
        )
    matches = list(_CONC_HEADER_RE.finditer(text))
    if not matches:
        return None
    if len(matches) > 1:
        found = [m.group(0) for m in matches]
        raise ValueError(
            f"Ambiguous concentration header `{header}` contains multiple candidate concentrations: {found}."
        )
    m = matches[0]
    val = float(m.group("val"))
    if val < 0.0:
        raise ValueError(f"Negative concentration `{m.group(0)}` in header `{header}`.")
    return convert_conc_to_nm(val, m.group("unit"))


def _parse_censored_token(text: str, *, field_name: str, row_index: int) -> dict[str, Any] | None:
    """Recognize right/left-censored instrument observations (`>`, `<`, `≥`, `≤`, OVER/SAT/UNDER/LOD/LLOQ, `< LLOQ (0.05)`)."""
    m_pref = _CENSORED_PREFIX_RE.match(text)
    if m_pref is not None:
        op = m_pref.group("op")
        rest = m_pref.group("rest").strip()
        direction = "right" if op in (">", ">=", "≥") else "left"
        if rest.lower() in _CENSORED_BOUND_KW:
            return {"direction": direction, "operator": op, "bound": None, "raw": text}
        # Compound forms like `< LLOQ (0.05)`, `> ULOQ (4.0)`, `<= LOD 0.01`, `>= SAT (4.0)`
        m_kw = _CENSORED_RIGHT_KW_RE.match(rest) if direction == "right" else _CENSORED_LEFT_KW_RE.match(rest)
        if m_kw is None:
            m_kw = _CENSORED_LEFT_KW_RE.match(rest) if direction == "right" else _CENSORED_RIGHT_KW_RE.match(rest)
        if m_kw is not None:
            raw_v_kw = m_kw.group("val")
            bval_kw: float | None = float(raw_v_kw) if raw_v_kw is not None else None
            if bval_kw is not None and not math.isfinite(bval_kw):
                bval_kw = None
            return {"direction": direction, "operator": f"{op}{m_kw.group('kw').upper()}", "bound": bval_kw, "raw": text}
        if _LOCALE_GROUPED_NUMBER_RE.match(rest):
            raise ValueError(
                f"Malformed locale/grouped numeric value {text!r} in column `{field_name}` (row {row_index}): "
                "comma decimal or thousands/space grouping is rejected."
            )
        try:
            bval = float(rest)
            if math.isfinite(bval):
                return {"direction": direction, "operator": op, "bound": bval, "raw": text}
        except ValueError:
            return None
        return None

    m_right = _CENSORED_RIGHT_KW_RE.match(text)
    if m_right is not None:
        raw_v = m_right.group("val")
        bval_r: float | None = float(raw_v) if raw_v is not None else None
        if bval_r is not None and not math.isfinite(bval_r):
            bval_r = None
        return {"direction": "right", "operator": m_right.group("kw").upper(), "bound": bval_r, "raw": text}

    m_left = _CENSORED_LEFT_KW_RE.match(text)
    if m_left is not None:
        raw_v = m_left.group("val")
        bval_l: float | None = float(raw_v) if raw_v is not None else None
        if bval_l is not None and not math.isfinite(bval_l):
            bval_l = None
        return {"direction": "left", "operator": m_left.group("kw").upper(), "bound": bval_l, "raw": text}

    return None


def _parse_cell_value(
    val: Any,
    *,
    field_name: str,
    row_index: int,
) -> tuple[str, float | None, dict[str, Any] | None, str | None]:
    """Classify a tabular cell into `('value', float, None, None)`, `('censored', None, info, reason)`, or `('dropped', None, None, reason)`.

    Explicitly raises `ValueError` on locale comma/thousands/space-grouped numbers (`1,234`, `33,3`, `1 000`)
    so malformed numeric formatting is never silently dropped.
    """
    if val is None:
        return ("dropped", None, None, "missing_or_na")
    if isinstance(val, bool):
        return ("dropped", None, None, "non_numeric")
    if isinstance(val, (int, float)):
        f = float(val)
        if math.isfinite(f):
            return ("value", f, None, None)
        return ("dropped", None, None, "non_finite")

    s = str(val).strip()
    if not s or s.lower() in ("na", "n/a", "null", "none", "-", "—"):
        return ("dropped", None, None, "missing_or_na")
    if s.lower() in ("nan", "inf", "-inf", "+inf", "infinity", "-infinity"):
        return ("dropped", None, None, "non_finite")

    cens = _parse_censored_token(s, field_name=field_name, row_index=row_index)
    if cens is not None:
        return ("censored", None, cens, f"censored_{cens['direction']}")

    if _LOCALE_GROUPED_NUMBER_RE.match(s):
        raise ValueError(
            f"Malformed locale/grouped numeric value {val!r} in column `{field_name}` (row {row_index}): "
            "comma decimal or thousands/space grouping is rejected; use standard decimal point notation."
        )

    try:
        f = float(s)
        if math.isfinite(f):
            return ("value", f, None, None)
        return ("dropped", None, None, "non_finite")
    except ValueError:
        return ("dropped", None, None, "non_numeric")


def _record_drop(dropped_reasons: dict[str, int], reason: str) -> None:
    dropped_reasons[reason] = dropped_reasons.get(reason, 0) + 1


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    s = str(val).strip()
    if not s or s.lower() in ("na", "n/a", "nan", "null", "none", "-", "inf", "-inf", "+inf"):
        return None
    try:
        f = float(s)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except ValueError:
        return None


def _strict_finite_float(val: Any, field_name: str) -> float:
    f = _safe_float(val)
    if f is None:
        raise ValueError(f"Invalid or non-finite numeric value for `{field_name}`: {val!r}")
    return f


def validate_xy_arrays(
    x_raw: Any,
    y_raw: Any,
    *,
    label: str,
    min_points: int = 2,
    require_positive_x: bool = False,
    allow_duplicate_x: bool = False,
    sort_by_x: bool = True,
) -> tuple[list[float], list[float]]:
    """Validate equal-length finite numeric arrays, rejecting NaN/Inf and handling duplicate x coordinates explicitly."""
    if not isinstance(x_raw, (list, tuple, np.ndarray)) or not isinstance(y_raw, (list, tuple, np.ndarray)):
        raise ValueError(f"`{label}` coordinates must be arrays.")
    if len(x_raw) != len(y_raw):
        raise ValueError(f"`{label}` x/y array length mismatch ({len(x_raw)} vs {len(y_raw)}).")
    if len(x_raw) < min_points:
        raise ValueError(f"`{label}` requires at least {min_points} points (got {len(x_raw)}).")

    xs = [_strict_finite_float(v, f"{label}.x") for v in x_raw]
    ys = [_strict_finite_float(v, f"{label}.y") for v in y_raw]

    if require_positive_x and any(v <= 0.0 for v in xs):
        raise ValueError(f"`{label}` requires strictly positive x values.")

    if sort_by_x:
        order = np.argsort(xs, kind="mergesort")
        xs = [xs[int(i)] for i in order]
        ys = [ys[int(i)] for i in order]

    if not allow_duplicate_x and len(xs) >= 2:
        # Collapse exact duplicate x values by explicit arithmetic mean only if needed? Better: reject non-strictly-increasing
        # unless duplicates are explicitly averaged via helper. Wait: enforce strict uniqueness here!
        for i in range(1, len(xs)):
            if xs[i] <= xs[i - 1]:
                raise ValueError(
                    f"`{label}` contains duplicate or non-monotonic x coordinate ({xs[i]} <= {xs[i - 1]})."
                )
    return xs, ys


def _detect_delimiter(sample_lines: list[str]) -> str:
    joined = "\n".join(sample_lines[:15])
    for delim in ("\t", ",", ";"):
        counts = [line.count(delim) for line in sample_lines[:10] if line.strip() and not line.lstrip().startswith("#")]
        if counts and min(counts) >= 1 and max(counts) == min(counts):
            return delim
    try:
        dialect = csv.Sniffer().sniff(joined, delimiters=",\t;")
        return dialect.delimiter
    except csv.Error:
        return "\t" if "\t" in joined else ","


def read_tabular_records(
    *,
    text: str | None = None,
    raw_bytes: bytes | None = None,
    file_path: str | Path | None = None,
    filename: str | None = None,
    sheet_name: str | None = None,
    base_dir: Path | None = None,
) -> tuple[list[str], list[dict[str, Any]], str]:
    """Read CSV, TSV, or macro-free XLSX into `(headers, rows, detected_format)`."""
    effective_name = filename or (str(file_path) if file_path is not None else "")
    if effective_name:
        check_legal_instrument_extension(effective_name)

    if file_path is not None:
        safe_p = validate_safe_path(
            file_path,
            must_exist=True,
            allowed_suffixes={".csv", ".tsv", ".txt", ".xlsx", ".json"},
            base_dir=base_dir,
        )
        effective_name = safe_p.name
        if safe_p.suffix.lower() == ".xlsx":
            raw_bytes = safe_p.read_bytes()
        else:
            text = safe_p.read_text(encoding="utf-8-sig")

    suf = Path(effective_name).suffix.lower() if effective_name else ""

    if suf == ".xlsx" or (raw_bytes is not None and raw_bytes[:2] == b"PK" and suf != ".json"):
        if raw_bytes is None:
            raise ValueError("XLSX input requires raw_bytes or file_path.")
        validate_xlsx_zip_safety(raw_bytes)
        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        try:
            ws = wb[sheet_name] if (sheet_name and sheet_name in wb.sheetnames) else wb.active
            if ws is None:
                raise ValueError("XLSX workbook contains no active worksheet.")
            rows_iter = ws.iter_rows(values_only=True, max_row=MAX_XLSX_ROWS, max_col=MAX_XLSX_COLS)
            raw_header_cells: list[str] | None = None
            raw_data_rows: list[tuple[Any, ...]] = []
            max_active_col = 0
            for row in rows_iter:
                if raw_header_cells is None:
                    cand = [str(c).strip() if c is not None else "" for c in row]
                    if any(cand):
                        last_hdr = max(i for i, h in enumerate(cand) if h)
                        raw_header_cells = cand[: last_hdr + 1]
                        max_active_col = max(max_active_col, last_hdr + 1)
                    continue
                last_data_idx = -1
                for i in range(len(row) - 1, -1, -1):
                    cell_v = row[i]
                    if cell_v is not None and str(cell_v).strip() != "":
                        last_data_idx = i
                        break
                if last_data_idx < 0:
                    continue
                max_active_col = max(max_active_col, last_data_idx + 1)
                raw_data_rows.append(row[: last_data_idx + 1])
            if raw_header_cells is None or not raw_data_rows or max_active_col == 0:
                raise ValueError("XLSX worksheet contains no tabular data.")
            headers = [
                (raw_header_cells[i] if i < len(raw_header_cells) and raw_header_cells[i] else f"col_{i}")
                for i in range(max_active_col)
            ]
            records = [
                {headers[i]: (r[i] if i < len(r) else None) for i in range(max_active_col)}
                for r in raw_data_rows
            ]
            return headers, records, "xlsx"
        finally:
            wb.close()

    if text is None and raw_bytes is not None:
        text = raw_bytes.decode("utf-8-sig", errors="replace")
    if text is None or not text.strip():
        raise ValueError("Input assay payload is empty.")

    lines = [
        ln
        for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if len(lines) < 2:
        raise ValueError("Input table must contain a header row and at least one data row.")

    delim = "\t" if suf == ".tsv" else _detect_delimiter(lines)
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delim)
    headers = [h.strip() for h in (reader.fieldnames or []) if h is not None]
    if not headers:
        raise ValueError("Failed to parse header columns from tabular input.")
    records = []
    for raw_row in reader:
        rec = {(k.strip() if k is not None else ""): v for k, v in raw_row.items() if k is not None}
        if any(str(v or "").strip() for v in rec.values()):
            records.append(rec)
    if not records:
        raise ValueError("No data rows found in tabular input.")
    fmt = "tsv" if delim == "\t" else "csv"
    return headers, records, fmt


def _find_col(
    headers: list[str],
    candidates: tuple[str, ...],
    *,
    exclude: set[str] | tuple[str, ...] = (),
) -> str | None:
    excl = set(exclude)
    avail = [h for h in headers if h not in excl]
    low_map = {h.lower().strip(): h for h in avail}
    for cand in candidates:
        if cand.lower() in low_map:
            return low_map[cand.lower()]
    for h in avail:
        hl = h.lower().strip()
        for cand in candidates:
            if cand.lower() in hl:
                return h
    return None


def _try_parse_json(
    text: str | None,
    raw_bytes: bytes | None,
    file_path: str | Path | None,
    base_dir: Path | None,
) -> dict[str, Any] | None:
    if file_path is not None:
        safe_p = validate_safe_path(
            file_path,
            must_exist=True,
            allowed_suffixes={".csv", ".tsv", ".txt", ".xlsx", ".json"},
            base_dir=base_dir,
        )
        if safe_p.suffix.lower() != ".json":
            return None
        return json.loads(safe_p.read_text(encoding="utf-8-sig"))
    raw_txt = (
        text
        if text is not None
        else (raw_bytes.decode("utf-8-sig", errors="replace") if raw_bytes is not None else "")
    )
    stripped = raw_txt.lstrip()
    if stripped.startswith("{"):
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    return None


def _extract_asm_datacubes(obj: Any) -> list[dict[str, Any]]:
    cubes: list[dict[str, Any]] = []
    if isinstance(obj, dict):
        if "data" in obj and isinstance(obj["data"], dict):
            d = obj["data"]
            if "dimensions" in d and "measures" in d:
                cubes.append(obj)
        for v in obj.values():
            cubes.extend(_extract_asm_datacubes(v))
    elif isinstance(obj, list):
        for item in obj:
            cubes.extend(_extract_asm_datacubes(item))
    return cubes


def parse_spr_dataset(
    *,
    text: str | None = None,
    raw_bytes: bytes | None = None,
    file_path: str | Path | None = None,
    filename: str | None = None,
    dissociation_start_s: float | None = None,
    association_start_s: float | None = None,
    response_unit: str = "RU",
    sample_id_filter: str | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse SPR/BLI multi-concentration sensorgram data from CSV, TSV, XLSX, or ASM JSON."""
    if filename:
        check_legal_instrument_extension(filename)

    json_obj = _try_parse_json(text, raw_bytes, file_path, base_dir)
    if json_obj is not None:
        return _parse_spr_json(
            json_obj,
            dissociation_start_s=dissociation_start_s,
            association_start_s=association_start_s,
            response_unit=response_unit,
        )

    headers, records, fmt = read_tabular_records(
        text=text, raw_bytes=raw_bytes, file_path=file_path, filename=filename, base_dir=base_dir
    )
    time_col = _find_col(headers, ("time_s", "time (s)", "time", "seconds", "t_s"))
    if not time_col:
        raise ValueError(f"SPR/BLI dataset missing time column. Found columns: {headers}")

    conc_col = _find_col(
        headers,
        (
            "concentration_nm",
            "conc_nm",
            "concentration_um",
            "conc_um",
            "concentration_mm",
            "conc_mm",
            "concentration_pm",
            "conc_pm",
            "concentration_m",
            "conc_m",
            "concentration",
            "analyte_conc_nm",
            "analyte_conc",
            "conc",
        ),
        exclude={time_col},
    )
    used_spr: set[str] = {c for c in (time_col, conc_col) if c is not None}
    resp_col = _find_col(headers, ("response_ru", "response_nm", "response", "ru", "signal", "shift_nm"), exclude=used_spr)
    if resp_col:
        used_spr.add(resp_col)
    phase_col = _find_col(headers, ("phase", "step", "segment"), exclude=used_spr)
    if phase_col:
        used_spr.add(phase_col)
    sample_col = _find_col(headers, ("sample_id", "variant_id", "construct_id", "analyte", "ligand"), exclude=used_spr)
    if sample_col:
        used_spr.add(sample_col)
    well_col = _find_col(headers, ("well", "well_id", "position"), exclude=used_spr)

    inferred_unit = response_unit
    if resp_col and ("_nm" in resp_col.lower() or "(nm)" in resp_col.lower() or "shift" in resp_col.lower()):
        inferred_unit = "nm"

    curves_map: dict[float, tuple[list[float], list[float]]] = {}
    diss_times_from_phase: list[float] = []
    assoc_times_from_phase: list[float] = []
    seen_sample_ids: list[str] = []
    well_id: str | None = None
    n_rows_read = 0
    n_rows_dropped = 0
    dropped_reasons: dict[str, int] = {}
    censored_observations: list[dict[str, Any]] = []

    if conc_col and resp_col:
        # Check for multiple distinct sample IDs BEFORE merging rows
        if sample_col:
            distinct_ids = sorted(
                {str(r.get(sample_col)).strip() for r in records if str(r.get(sample_col) or "").strip()}
            )
            if len(distinct_ids) > 1:
                if sample_id_filter:
                    if sample_id_filter not in distinct_ids:
                        raise ValueError(
                            f"Requested sample_id `{sample_id_filter}` not found in SPR dataset; available: {distinct_ids}"
                        )
                    records = [r for r in records if str(r.get(sample_col) or "").strip() == sample_id_filter]
                    seen_sample_ids = [sample_id_filter]
                else:
                    raise ValueError(
                        f"SPR dataset contains multiple distinct sample_ids ({distinct_ids}); "
                        "refusing to silently merge separate analytes. Supply `sample_id` to select one sample."
                    )
            elif distinct_ids:
                seen_sample_ids = distinct_ids

        conc_unit = _infer_conc_unit(conc_col)
        n_rows_read = len(records)

        for row_idx, rec in enumerate(records, start=1):
            row_well = str(rec[well_col]).strip().upper() if (well_col and rec.get(well_col)) else None
            row_sid = (
                str(rec.get(sample_col)).strip()
                if (sample_col and str(rec.get(sample_col) or "").strip())
                else (seen_sample_ids[0] if seen_sample_ids else (sample_id_filter or "SPR_Sample"))
            )
            t_kind, t_val, t_cens, t_reason = _parse_cell_value(rec.get(time_col), field_name=time_col, row_index=row_idx)
            c_kind, c_val, c_cens, c_reason = _parse_cell_value(rec.get(conc_col), field_name=conc_col, row_index=row_idx)
            r_kind, r_val, r_cens, r_reason = _parse_cell_value(rec.get(resp_col), field_name=resp_col, row_index=row_idx)

            if t_kind != "value" or c_kind != "value" or r_kind != "value":
                n_rows_dropped += 1
                if r_kind == "censored" and r_cens is not None:
                    _record_drop(dropped_reasons, r_reason or "censored")
                    censored_observations.append(
                        {
                            "row_index": row_idx,
                            "sample_id": row_sid,
                            "well": row_well,
                            "column": resp_col,
                            "x": t_val,
                            "concentration_nm": round(convert_conc_to_nm(c_val, conc_unit), 9) if c_val is not None else None,
                            **r_cens,
                        }
                    )
                elif c_kind == "censored" and c_cens is not None:
                    _record_drop(dropped_reasons, c_reason or "censored")
                    censored_observations.append(
                        {
                            "row_index": row_idx,
                            "sample_id": row_sid,
                            "well": row_well,
                            "column": conc_col,
                            "x": t_val,
                            **c_cens,
                        }
                    )
                elif t_kind == "censored" and t_cens is not None:
                    _record_drop(dropped_reasons, t_reason or "censored")
                    censored_observations.append(
                        {
                            "row_index": row_idx,
                            "sample_id": row_sid,
                            "well": row_well,
                            "column": time_col,
                            "x": None,
                            **t_cens,
                        }
                    )
                else:
                    _record_drop(dropped_reasons, t_reason or c_reason or r_reason or "non_numeric")
                continue

            assert t_val is not None and c_val is not None and r_val is not None
            if row_well and well_id is None:
                well_id = row_well
            c_nm = _conc_group_key(convert_conc_to_nm(c_val, conc_unit))
            if c_nm not in curves_map:
                curves_map[c_nm] = ([], [])
            curves_map[c_nm][0].append(t_val)
            curves_map[c_nm][1].append(r_val)
            if phase_col:
                ph = str(rec.get(phase_col) or "").strip().lower()
                if ph.startswith("diss"):
                    diss_times_from_phase.append(t_val)
                elif ph.startswith("assoc"):
                    assoc_times_from_phase.append(t_val)
    else:
        wide_cols: list[tuple[str, float]] = []
        for h in headers:
            if h in (time_col, phase_col, sample_col, well_col):
                continue
            parsed_c = _parse_conc_from_header(h)
            if parsed_c is not None:
                wide_cols.append((h, _conc_group_key(parsed_c)))
        if not wide_cols:
            raise ValueError(
                "Could not detect SPR/BLI concentration columns. Provide long-format "
                "`time_s,concentration_nm,response_ru` or wide headers with units (e.g. `100 nM`, `33.3 nM`)."
            )
        n_rows_read = len(records)
        wide_sid = sample_id_filter or "SPR_Sample"
        for row_idx, rec in enumerate(records, start=1):
            t_kind, t_val, t_cens, t_reason = _parse_cell_value(rec.get(time_col), field_name=time_col, row_index=row_idx)
            if t_kind != "value" or t_val is None:
                n_rows_dropped += 1
                if t_kind == "censored" and t_cens is not None:
                    _record_drop(dropped_reasons, t_reason or "censored")
                    censored_observations.append(
                        {"row_index": row_idx, "sample_id": wide_sid, "well": None, "column": time_col, "x": None, **t_cens}
                    )
                else:
                    _record_drop(dropped_reasons, t_reason or "non_numeric")
                continue
            row_well = str(rec[well_col]).strip().upper() if (well_col and rec.get(well_col)) else None
            if row_well and well_id is None:
                well_id = row_well
            if phase_col:
                ph = str(rec.get(phase_col) or "").strip().lower()
                if ph.startswith("diss"):
                    diss_times_from_phase.append(t_val)
                elif ph.startswith("assoc"):
                    assoc_times_from_phase.append(t_val)
            for col_name, c_nm in wide_cols:
                r_kind, r_val, r_cens, r_reason = _parse_cell_value(rec.get(col_name), field_name=col_name, row_index=row_idx)
                if r_kind != "value" or r_val is None:
                    n_rows_dropped += 1
                    if r_kind == "censored" and r_cens is not None:
                        _record_drop(dropped_reasons, r_reason or "censored")
                        censored_observations.append(
                            {
                                "row_index": row_idx,
                                "sample_id": wide_sid,
                                "well": row_well,
                                "column": col_name,
                                "x": t_val,
                                "concentration_nm": c_nm,
                                **r_cens,
                            }
                        )
                    else:
                        _record_drop(dropped_reasons, r_reason or "non_numeric")
                    continue
                if c_nm not in curves_map:
                    curves_map[c_nm] = ([], [])
                curves_map[c_nm][0].append(t_val)
                curves_map[c_nm][1].append(r_val)

    if not curves_map:
        raise ValueError("No valid SPR/BLI sensorgram traces extracted.")

    curves: list[dict[str, Any]] = []
    for c_nm in sorted(curves_map.keys()):
        ts, rs = curves_map[c_nm]
        t_arr, r_arr = validate_xy_arrays(
            ts,
            rs,
            label=f"SPR[{c_nm} nM]",
            min_points=5,
            allow_duplicate_x=False,
            sort_by_x=True,
        )
        curves.append({"concentration_nm": float(c_nm), "time_s": t_arr, "response": r_arr})

    sample_id = seen_sample_ids[0] if seen_sample_ids else (sample_id_filter or "SPR_Sample")

    t_assoc = association_start_s
    if t_assoc is None:
        if assoc_times_from_phase:
            t_assoc = float(min(assoc_times_from_phase))
        else:
            all_t = curves[-1]["time_s"]
            t_assoc = 0.0 if min(all_t) <= 0.0 <= max(all_t) else float(min(all_t))

    t_diss = dissociation_start_s
    if t_diss is None:
        if diss_times_from_phase:
            t_diss = float(min(diss_times_from_phase))
        else:
            top_c = max(curves, key=lambda c: float(c["concentration_nm"]))
            t_arr_np = np.asarray(top_c["time_s"], dtype=float)
            r_arr_np = np.asarray(top_c["response"], dtype=float)
            mask = t_arr_np > t_assoc
            if np.sum(mask) >= 6:
                t_sub = t_arr_np[mask]
                r_sub = r_arr_np[mask]
                lo_idx = max(1, int(0.15 * len(t_sub)))
                hi_idx = max(lo_idx + 1, int(0.85 * len(t_sub)))
                peak_local = lo_idx + int(np.argmax(r_sub[lo_idx:hi_idx]))
                t_diss = float(t_sub[peak_local])
            else:
                t_diss = float(0.5 * (t_assoc + max(top_c["time_s"])))

    return {
        "source_format": fmt,
        "sample_id": sample_id,
        "well": well_id,
        "response_unit": inferred_unit,
        "association_start_s": _strict_finite_float(t_assoc, "association_start_s"),
        "dissociation_start_s": _strict_finite_float(t_diss, "dissociation_start_s"),
        "n_rows_read": n_rows_read,
        "n_rows_dropped": n_rows_dropped,
        "dropped_reasons": dropped_reasons,
        "censored_observations": censored_observations,
        "curves": curves,
    }


def _parse_spr_json(
    obj: dict[str, Any],
    *,
    dissociation_start_s: float | None,
    association_start_s: float | None,
    response_unit: str,
) -> dict[str, Any]:
    """Parse Allotrope Simple Model (ASM) binding/SPR JSON or AssayLink canonical kinetics JSON."""
    if "curves" in obj and isinstance(obj["curves"], list):
        curves_json: list[dict[str, Any]] = []
        for idx, c in enumerate(obj["curves"]):
            if not isinstance(c, dict):
                raise ValueError(f"SPR JSON curve entry #{idx} must be an object.")
            c_nm = _strict_finite_float(c.get("concentration_nm"), f"curves[{idx}].concentration_nm")
            if c_nm < 0:
                raise ValueError(f"Negative concentration `{c_nm}` in SPR JSON.")
            ts, rs = validate_xy_arrays(
                c.get("time_s"),
                c.get("response"),
                label=f"curves[{idx}]",
                min_points=5,
                allow_duplicate_x=False,
                sort_by_x=True,
            )
            curves_json.append({"concentration_nm": c_nm, "time_s": ts, "response": rs})
        curves_json.sort(key=lambda x: float(x["concentration_nm"]))
        t_assoc = _strict_finite_float(
            association_start_s if association_start_s is not None else obj.get("association_start_s", 0.0),
            "association_start_s",
        )
        t_diss = _strict_finite_float(
            dissociation_start_s if dissociation_start_s is not None else obj.get("dissociation_start_s", 120.0),
            "dissociation_start_s",
        )
        return {
            "source_format": "json",
            "sample_id": str(obj.get("sample_id") or "SPR_Sample"),
            "well": str(obj["well"]).strip().upper() if obj.get("well") else None,
            "response_unit": str(obj.get("response_unit") or response_unit),
            "association_start_s": t_assoc,
            "dissociation_start_s": t_diss,
            "n_rows_read": sum(len(c["time_s"]) for c in curves_json),
            "n_rows_dropped": 0,
            "dropped_reasons": {},
            "censored_observations": [],
            "curves": curves_json,
        }

    cubes = _extract_asm_datacubes(obj)
    if not cubes:
        raise ValueError("JSON input is neither AssayLink SPR JSON nor a valid Allotrope ASM datacube document.")

    curves: list[dict[str, Any]] = []
    t_assoc_val = association_start_s if association_start_s is not None else 0.0
    t_diss_val = dissociation_start_s
    sample_id = str(obj.get("sample_id") or obj.get("sample identifier") or "ASM_SPR_Sample")
    well_id: str | None = str(obj["well location identifier"]).strip().upper() if obj.get("well location identifier") else None

    def _walk_docs(node: Any) -> None:
        nonlocal t_diss_val, t_assoc_val, sample_id, well_id
        if isinstance(node, dict):
            if "dissociation start time" in node and t_diss_val is None:
                val = node["dissociation start time"]
                t_diss_val = _strict_finite_float(val["value"] if isinstance(val, dict) else val, "dissociation start time")
            if "association start time" in node and association_start_s is None:
                val = node["association start time"]
                t_assoc_val = _strict_finite_float(val["value"] if isinstance(val, dict) else val, "association start time")
            if "sample identifier" in node:
                sample_id = str(node["sample identifier"])
            if "well location identifier" in node and well_id is None:
                well_id = str(node["well location identifier"]).strip().upper()
            conc_obj = node.get("analyte concentration") or node.get("concentration")
            local_cubes = [
                v
                for v in node.values()
                if isinstance(v, dict) and "data" in v and isinstance(v["data"], dict) and "dimensions" in v["data"]
            ]
            if conc_obj is not None and local_cubes:
                c_val = _strict_finite_float(
                    conc_obj["value"] if isinstance(conc_obj, dict) else conc_obj,
                    "analyte concentration",
                )
                c_unit = str(conc_obj.get("unit", "nM")) if isinstance(conc_obj, dict) else "nM"
                cube = local_cubes[0]
                dims = cube["data"]["dimensions"]
                meas = cube["data"]["measures"]
                if dims and meas:
                    ts, rs = validate_xy_arrays(
                        dims[0],
                        meas[0],
                        label=f"ASM_SPR[{c_val} {c_unit}]",
                        min_points=5,
                        allow_duplicate_x=False,
                        sort_by_x=True,
                    )
                    curves.append(
                        {
                            "concentration_nm": convert_conc_to_nm(c_val, c_unit),
                            "time_s": ts,
                            "response": rs,
                        }
                    )
                    return
            for v in node.values():
                _walk_docs(v)
        elif isinstance(node, list):
            for it in node:
                _walk_docs(it)

    _walk_docs(obj)
    if not curves:
        raise ValueError("ASM JSON contained data cubes, but no analyte concentration + sensorgram pairs were found.")
    curves.sort(key=lambda x: float(x["concentration_nm"]))
    if t_diss_val is None:
        top_t = curves[-1]["time_s"]
        t_diss_val = float(0.5 * (t_assoc_val + max(top_t)))
    return {
        "source_format": "asm_json",
        "sample_id": sample_id,
        "well": well_id,
        "response_unit": response_unit,
        "association_start_s": float(t_assoc_val),
        "dissociation_start_s": float(t_diss_val),
        "n_rows_read": sum(len(c["time_s"]) for c in curves),
        "n_rows_dropped": 0,
        "dropped_reasons": {},
        "censored_observations": [],
        "curves": curves,
    }


def parse_thermal_dataset(
    *,
    text: str | None = None,
    raw_bytes: bytes | None = None,
    file_path: str | Path | None = None,
    filename: str | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse nanoDSF / DSF melt data (F350/F330 or ratio + optional scattering vs temp_c) from CSV/TSV/XLSX/ASM JSON."""
    if filename:
        check_legal_instrument_extension(filename)

    json_obj = _try_parse_json(text, raw_bytes, file_path, base_dir)
    if json_obj is not None:
        if "samples" in json_obj and isinstance(json_obj["samples"], list):
            validated_samples: list[dict[str, Any]] = []
            for idx, s in enumerate(json_obj["samples"], start=1):
                if not isinstance(s, dict):
                    raise ValueError(f"Thermal JSON sample #{idx} must be an object.")
                sid = str(s.get("sample_id") or f"Sample_{idx}")
                f350_out: list[float] | None = None
                f330_out: list[float] | None = None
                if s.get("ratio") is not None:
                    ts, ys = validate_xy_arrays(
                        s.get("temperature_c"),
                        s.get("ratio"),
                        label=f"thermal[{sid}]",
                        min_points=10,
                        allow_duplicate_x=False,
                        sort_by_x=True,
                    )
                    if s.get("f350") is not None and s.get("f330") is not None:
                        _, f350_out = validate_xy_arrays(s.get("temperature_c"), s.get("f350"), label=f"thermal[{sid}].f350", min_points=10)
                        _, f330_out = validate_xy_arrays(s.get("temperature_c"), s.get("f330"), label=f"thermal[{sid}].f330", min_points=10)
                elif s.get("f350") is not None and s.get("f330") is not None:
                    ts, f350_out = validate_xy_arrays(s.get("temperature_c"), s.get("f350"), label=f"thermal[{sid}].f350", min_points=10)
                    _, f330_out = validate_xy_arrays(s.get("temperature_c"), s.get("f330"), label=f"thermal[{sid}].f330", min_points=10)
                    if any(v <= 0.0 for v in f330_out) or any(v < 0.0 for v in f350_out):
                        raise ValueError(f"Thermal sample `{sid}` contains non-positive F330 or negative F350 intensity.")
                    ys = [a / b for a, b in zip(f350_out, f330_out, strict=True)]
                else:
                    raise ValueError(f"Thermal JSON sample `{sid}` requires either `ratio` or both `f350` and `f330`.")

                entry_js: dict[str, Any] = {
                    "sample_id": sid,
                    "well": str(s["well"]).strip().upper() if s.get("well") else None,
                    "temperature_c": ts,
                    "ratio": ys,
                }
                if f350_out is not None and f330_out is not None:
                    entry_js["f350"] = f350_out
                    entry_js["f330"] = f330_out
                if s.get("scattering") is not None:
                    _, sc = validate_xy_arrays(
                        s.get("temperature_c"),
                        s.get("scattering"),
                        label=f"thermal[{sid}].scattering",
                        min_points=10,
                        allow_duplicate_x=False,
                        sort_by_x=True,
                    )
                    entry_js["scattering"] = sc
                validated_samples.append(entry_js)
            return {
                "source_format": "json",
                "n_rows_read": sum(len(s["temperature_c"]) for s in validated_samples),
                "n_rows_dropped": 0,
                "dropped_reasons": {},
                "censored_observations": [],
                "samples": validated_samples,
            }
        cubes = _extract_asm_datacubes(json_obj)
        if cubes:
            samples = []
            for idx, cube in enumerate(cubes, start=1):
                dims = cube["data"]["dimensions"]
                meas = cube["data"]["measures"]
                label = str(cube.get("label") or f"ASM_Capillary_{idx}")
                if len(meas) >= 2:
                    t350, f350 = validate_xy_arrays(dims[0], meas[0], label=f"{label}.f350", min_points=10)
                    _, f330 = validate_xy_arrays(dims[0], meas[1], label=f"{label}.f330", min_points=10)
                    if any(v <= 0.0 for v in f330) or any(v < 0.0 for v in f350):
                        raise ValueError(f"Thermal sample `{label}` contains non-positive F330 or negative F350 intensity.")
                    ratio = [a / b for a, b in zip(f350, f330, strict=True)]
                    item: dict[str, Any] = {"sample_id": label, "well": None, "temperature_c": t350, "f350": f350, "f330": f330, "ratio": ratio}
                    if len(meas) >= 3:
                        _, sc = validate_xy_arrays(dims[0], meas[2], label=f"{label}.scattering", min_points=10)
                        item["scattering"] = sc
                    samples.append(item)
                else:
                    ts, ratio = validate_xy_arrays(dims[0], meas[0], label=label, min_points=10)
                    samples.append({"sample_id": label, "well": None, "temperature_c": ts, "ratio": ratio})
            return {
                "source_format": "asm_json",
                "n_rows_read": sum(len(s["temperature_c"]) for s in samples),
                "n_rows_dropped": 0,
                "dropped_reasons": {},
                "censored_observations": [],
                "samples": samples,
            }
        raise ValueError("Unsupported thermal JSON format.")

    headers, records, fmt = read_tabular_records(
        text=text, raw_bytes=raw_bytes, file_path=file_path, filename=filename, base_dir=base_dir
    )
    temp_col = _find_col(headers, ("temp_c", "temperature_c", "temperature", "temp", "t_c"))
    if not temp_col:
        raise ValueError(f"nanoDSF/DSF dataset missing temperature column. Found: {headers}")

    used_th: set[str] = {temp_col}
    sample_col = _find_col(headers, ("sample_id", "variant_id", "construct_id", "capillary", "sample"), exclude=used_th)
    if sample_col:
        used_th.add(sample_col)
    well_col = _find_col(headers, ("well", "well_id", "position"), exclude=used_th)
    data_cols = [h for h in headers if h not in (temp_col, sample_col, well_col)]

    f350_matches = [h for h in data_cols if any(tok in h.lower() for tok in ("f350", "fl350", "emission_350", "350nm", "_350"))]
    f330_matches = [h for h in data_cols if any(tok in h.lower() for tok in ("f330", "fl330", "emission_330", "330nm", "_330"))]
    ratio_matches = [h for h in data_cols if any(tok in h.lower() for tok in ("ratio_350_330", "f350_f330", "ratio", "fluorescence", "rfu", "signal"))]
    scat_matches = [h for h in data_cols if any(tok in h.lower() for tok in ("scattering", "turbidity", "backreflection"))]

    # Use long-format branch ONLY when a single fluorescence/ratio channel exists (or sample_col is present);
    # multi-sample wide tables (`mAb1_f350, mAb1_f330, mAb2_f350, mAb2_f330` or `mAb1_ratio, mAb2_ratio`) route to wide!
    use_long_dual = len(f350_matches) == 1 and len(f330_matches) == 1
    use_long_ratio = (not use_long_dual) and len(f350_matches) == 0 and len(ratio_matches) == 1 and (len(data_cols) - len(scat_matches) == 1)
    scat_col = scat_matches[0] if len(scat_matches) == 1 else None

    grouped: dict[str, dict[str, Any]] = {}
    n_rows_read = len(records)
    n_rows_dropped = 0
    dropped_reasons: dict[str, int] = {}
    censored_observations: list[dict[str, Any]] = []
    censored_by_sample: dict[str, list[dict[str, Any]]] = {}

    if use_long_dual:
        f350_col, f330_col = f350_matches[0], f330_matches[0]
        for row_idx, rec in enumerate(records, start=1):
            sid = str(rec.get(sample_col) or "Sample_1").strip() if sample_col else "Sample_1"
            row_well = str(rec[well_col]).strip().upper() if (well_col and rec.get(well_col)) else None
            t_kind, t_val, t_cens, t_reason = _parse_cell_value(rec.get(temp_col), field_name=temp_col, row_index=row_idx)
            k350, v350, c350, r350 = _parse_cell_value(rec.get(f350_col), field_name=f350_col, row_index=row_idx)
            k330, v330, c330, r330 = _parse_cell_value(rec.get(f330_col), field_name=f330_col, row_index=row_idx)
            if t_kind != "value" or k350 != "value" or k330 != "value":
                n_rows_dropped += 1
                if k350 == "censored" and c350 is not None:
                    _record_drop(dropped_reasons, r350 or "censored")
                    ce = {"row_index": row_idx, "sample_id": sid, "well": row_well, "column": f350_col, "x": t_val, **c350}
                    censored_observations.append(ce)
                    censored_by_sample.setdefault(sid, []).append(ce)
                elif k330 == "censored" and c330 is not None:
                    _record_drop(dropped_reasons, r330 or "censored")
                    ce = {"row_index": row_idx, "sample_id": sid, "well": row_well, "column": f330_col, "x": t_val, **c330}
                    censored_observations.append(ce)
                    censored_by_sample.setdefault(sid, []).append(ce)
                elif t_kind == "censored" and t_cens is not None:
                    _record_drop(dropped_reasons, t_reason or "censored")
                    ce = {"row_index": row_idx, "sample_id": sid, "well": row_well, "column": temp_col, "x": None, **t_cens}
                    censored_observations.append(ce)
                    censored_by_sample.setdefault(sid, []).append(ce)
                else:
                    _record_drop(dropped_reasons, t_reason or r350 or r330 or "non_numeric")
                continue
            assert t_val is not None and v350 is not None and v330 is not None
            if v330 <= 0.0 or v350 < 0.0:
                raise ValueError(
                    f"Invalid fluorescence intensity at T={t_val}: F350={v350}, F330={v330} (require F330 > 0 and F350 >= 0)."
                )
            g = grouped.setdefault(
                sid, {"well": None, "temperature_c": [], "f350": [], "f330": [], "ratio": [], "scattering": []}
            )
            if row_well and g["well"] is None:
                g["well"] = row_well
            g["temperature_c"].append(t_val)
            g["f350"].append(v350)
            g["f330"].append(v330)
            g["ratio"].append(v350 / v330)
            if scat_col:
                sk, sv, _, _ = _parse_cell_value(rec.get(scat_col), field_name=scat_col, row_index=row_idx)
                if sk != "value" or sv is None:
                    raise ValueError(
                        f"Thermal sample `{sid}` has missing or non-finite `{scat_col}` value at T={t_val}; fix or remove incomplete scattering column."
                    )
                g["scattering"].append(sv)
    elif use_long_ratio:
        ratio_col = ratio_matches[0]
        for row_idx, rec in enumerate(records, start=1):
            sid = str(rec.get(sample_col) or "Sample_1").strip() if sample_col else "Sample_1"
            row_well = str(rec[well_col]).strip().upper() if (well_col and rec.get(well_col)) else None
            t_kind, t_val, t_cens, t_reason = _parse_cell_value(rec.get(temp_col), field_name=temp_col, row_index=row_idx)
            rk, rv, rc, rr = _parse_cell_value(rec.get(ratio_col), field_name=ratio_col, row_index=row_idx)
            if t_kind != "value" or rk != "value":
                n_rows_dropped += 1
                if rk == "censored" and rc is not None:
                    _record_drop(dropped_reasons, rr or "censored")
                    ce = {"row_index": row_idx, "sample_id": sid, "well": row_well, "column": ratio_col, "x": t_val, **rc}
                    censored_observations.append(ce)
                    censored_by_sample.setdefault(sid, []).append(ce)
                elif t_kind == "censored" and t_cens is not None:
                    _record_drop(dropped_reasons, t_reason or "censored")
                    ce = {"row_index": row_idx, "sample_id": sid, "well": row_well, "column": temp_col, "x": None, **t_cens}
                    censored_observations.append(ce)
                    censored_by_sample.setdefault(sid, []).append(ce)
                else:
                    _record_drop(dropped_reasons, t_reason or rr or "non_numeric")
                continue
            assert t_val is not None and rv is not None
            g = grouped.setdefault(sid, {"well": None, "temperature_c": [], "ratio": [], "scattering": []})
            if row_well and g["well"] is None:
                g["well"] = row_well
            g["temperature_c"].append(t_val)
            g["ratio"].append(rv)
            if scat_col:
                sk, sv, _, _ = _parse_cell_value(rec.get(scat_col), field_name=scat_col, row_index=row_idx)
                if sk != "value" or sv is None:
                    raise ValueError(
                        f"Thermal sample `{sid}` has missing or non-finite `{scat_col}` value at T={t_val}."
                    )
                g["scattering"].append(sv)
    else:
        # Wide-format table: pair `*_f350`/`*_f330` and optional `*_scattering`, or bare ratio columns + optional `*_scattering`
        scat_by_prefix: dict[str, str] = {}
        for h in scat_matches:
            pref = re.sub(r"([_-]?(?:scattering|turbidity|backreflection))$", "", h, flags=re.IGNORECASE).strip()
            scat_by_prefix[pref.lower()] = h

        non_scat_cols = [h for h in data_cols if h not in scat_matches]
        f350_pairs: dict[str, tuple[str, str]] = {}
        for h in non_scat_cols:
            if re.search(r"(_f350|_350|\s+350nm)$", h, flags=re.IGNORECASE):
                prefix = re.sub(r"(_f350|_350|\s+350nm)$", "", h, flags=re.IGNORECASE)
                mate = next(
                    (
                        c
                        for c in non_scat_cols
                        if c.lower() in (f"{prefix.lower()}_f330", f"{prefix.lower()}_330", f"{prefix.lower()} 330nm")
                    ),
                    None,
                )
                if mate:
                    f350_pairs[prefix] = (h, mate)

        if f350_pairs:
            for row_idx, rec in enumerate(records, start=1):
                t_kind, t_val, t_cens, t_reason = _parse_cell_value(rec.get(temp_col), field_name=temp_col, row_index=row_idx)
                if t_kind != "value" or t_val is None:
                    n_rows_dropped += 1
                    _record_drop(dropped_reasons, t_reason or "non_numeric")
                    if t_kind == "censored" and t_cens is not None:
                        censored_observations.append(
                            {"row_index": row_idx, "sample_id": "ALL", "well": None, "column": temp_col, "x": None, **t_cens}
                        )
                    continue
                for sid, (c350_col, c330_col) in f350_pairs.items():
                    k350, v350, c350, r350 = _parse_cell_value(rec.get(c350_col), field_name=c350_col, row_index=row_idx)
                    k330, v330, c330, r330 = _parse_cell_value(rec.get(c330_col), field_name=c330_col, row_index=row_idx)
                    if k350 != "value" or k330 != "value":
                        n_rows_dropped += 1
                        if k350 == "censored" and c350 is not None:
                            _record_drop(dropped_reasons, r350 or "censored")
                            ce = {"row_index": row_idx, "sample_id": sid, "well": None, "column": c350_col, "x": t_val, **c350}
                            censored_observations.append(ce)
                            censored_by_sample.setdefault(sid, []).append(ce)
                        elif k330 == "censored" and c330 is not None:
                            _record_drop(dropped_reasons, r330 or "censored")
                            ce = {"row_index": row_idx, "sample_id": sid, "well": None, "column": c330_col, "x": t_val, **c330}
                            censored_observations.append(ce)
                            censored_by_sample.setdefault(sid, []).append(ce)
                        else:
                            _record_drop(dropped_reasons, r350 or r330 or "non_numeric")
                        continue
                    assert v350 is not None and v330 is not None
                    if v330 <= 0.0 or v350 < 0.0:
                        raise ValueError(f"Invalid fluorescence intensity for `{sid}` at T={t_val}: F350={v350}, F330={v330}.")
                    g = grouped.setdefault(sid, {"well": None, "temperature_c": [], "f350": [], "f330": [], "ratio": [], "scattering": []})
                    g["temperature_c"].append(t_val)
                    g["f350"].append(v350)
                    g["f330"].append(v330)
                    g["ratio"].append(v350 / v330)
                    sc_h = scat_by_prefix.get(sid.lower())
                    if sc_h:
                        sk, sv, _, _ = _parse_cell_value(rec.get(sc_h), field_name=sc_h, row_index=row_idx)
                        if sk != "value" or sv is None:
                            raise ValueError(f"Missing or non-finite `{sc_h}` for `{sid}` at T={t_val}.")
                        g["scattering"].append(sv)
        else:
            for row_idx, rec in enumerate(records, start=1):
                t_kind, t_val, t_cens, t_reason = _parse_cell_value(rec.get(temp_col), field_name=temp_col, row_index=row_idx)
                if t_kind != "value" or t_val is None:
                    n_rows_dropped += 1
                    _record_drop(dropped_reasons, t_reason or "non_numeric")
                    if t_kind == "censored" and t_cens is not None:
                        censored_observations.append(
                            {"row_index": row_idx, "sample_id": "ALL", "well": None, "column": temp_col, "x": None, **t_cens}
                        )
                    continue
                for col in non_scat_cols:
                    sid = re.sub(r"([_-]?(?:ratio|ratio_350_330))$", "", col, flags=re.IGNORECASE).strip() or col
                    rk, rv, rc, rr = _parse_cell_value(rec.get(col), field_name=col, row_index=row_idx)
                    if rk != "value" or rv is None:
                        n_rows_dropped += 1
                        if rk == "censored" and rc is not None:
                            _record_drop(dropped_reasons, rr or "censored")
                            ce = {"row_index": row_idx, "sample_id": sid, "well": None, "column": col, "x": t_val, **rc}
                            censored_observations.append(ce)
                            censored_by_sample.setdefault(sid, []).append(ce)
                        else:
                            _record_drop(dropped_reasons, rr or "non_numeric")
                        continue
                    g = grouped.setdefault(sid, {"well": None, "temperature_c": [], "ratio": [], "scattering": []})
                    g["temperature_c"].append(t_val)
                    g["ratio"].append(rv)
                    sc_h = scat_by_prefix.get(sid.lower())
                    if sc_h:
                        sk, sv, _, _ = _parse_cell_value(rec.get(sc_h), field_name=sc_h, row_index=row_idx)
                        if sk != "value" or sv is None:
                            raise ValueError(f"Missing or non-finite `{sc_h}` for `{sid}` at T={t_val}.")
                        g["scattering"].append(sv)

    if not grouped:
        raise ValueError("No valid nanoDSF/DSF thermal melt curves extracted.")

    samples = []
    for sid, g in grouped.items():
        ts, rs = validate_xy_arrays(
            g["temperature_c"],
            g["ratio"],
            label=f"thermal[{sid}]",
            min_points=10,
            allow_duplicate_x=False,
            sort_by_x=True,
        )
        order = np.argsort(g["temperature_c"], kind="mergesort")
        entry: dict[str, Any] = {
            "sample_id": sid,
            "well": g.get("well"),
            "temperature_c": ts,
            "ratio": rs,
            "censored_observations": censored_by_sample.get(sid, []),
        }
        if "f350" in g and len(g["f350"]) == len(order):
            entry["f350"] = [float(g["f350"][int(i)]) for i in order]
            entry["f330"] = [float(g["f330"][int(i)]) for i in order]
        if "scattering" in g and len(g["scattering"]) > 0:
            if len(g["scattering"]) != len(order):
                raise ValueError(f"Thermal sample `{sid}` has incomplete scattering trace ({len(g['scattering'])} vs {len(order)}).")
            entry["scattering"] = [float(g["scattering"][int(i)]) for i in order]
        samples.append(entry)

    return {
        "source_format": fmt,
        "n_rows_read": n_rows_read,
        "n_rows_dropped": n_rows_dropped,
        "dropped_reasons": dropped_reasons,
        "censored_observations": censored_observations,
        "samples": samples,
    }


def parse_dose_response_dataset(
    *,
    text: str | None = None,
    raw_bytes: bytes | None = None,
    file_path: str | Path | None = None,
    filename: str | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse ELISA / cell viability dose-response data from CSV/TSV/XLSX/ASM JSON."""
    if filename:
        check_legal_instrument_extension(filename)

    json_obj = _try_parse_json(text, raw_bytes, file_path, base_dir)
    if json_obj is not None:
        if "samples" in json_obj and isinstance(json_obj["samples"], list):
            validated: list[dict[str, Any]] = []
            for idx, s in enumerate(json_obj["samples"], start=1):
                if not isinstance(s, dict):
                    raise ValueError(f"Dose-response JSON sample #{idx} must be an object.")
                sid = str(s.get("sample_id") or f"Variant_{idx}")
                cs, ys = validate_xy_arrays(
                    s.get("concentration_nm"),
                    s.get("response"),
                    label=f"4pl[{sid}]",
                    min_points=5,
                    require_positive_x=True,
                    allow_duplicate_x=True,
                    sort_by_x=False,
                )
                validated.append(
                    {
                        "sample_id": sid,
                        "well": str(s["well"]).strip().upper() if s.get("well") else None,
                        "concentration_nm": cs,
                        "response": ys,
                        "censored_observations": [],
                    }
                )
            return {
                "source_format": "json",
                "n_rows_read": sum(len(s["concentration_nm"]) for s in validated),
                "n_rows_dropped": 0,
                "dropped_reasons": {},
                "censored_observations": [],
                "samples": validated,
            }
        cubes = _extract_asm_datacubes(json_obj)
        if cubes:
            samples: list[dict[str, Any]] = []
            for idx, cube in enumerate(cubes, start=1):
                dims = cube["data"]["dimensions"]
                meas = cube["data"]["measures"]
                label = str(cube.get("label") or f"ASM_Curve_{idx}")
                cs, ys = validate_xy_arrays(
                    dims[0],
                    meas[0],
                    label=label,
                    min_points=5,
                    require_positive_x=True,
                    allow_duplicate_x=True,
                    sort_by_x=False,
                )
                samples.append({"sample_id": label, "well": None, "concentration_nm": cs, "response": ys, "censored_observations": []})
            return {
                "source_format": "asm_json",
                "n_rows_read": sum(len(s["concentration_nm"]) for s in samples),
                "n_rows_dropped": 0,
                "dropped_reasons": {},
                "censored_observations": [],
                "samples": samples,
            }
        raise ValueError("Unsupported dose-response JSON format.")

    headers, records, fmt = read_tabular_records(
        text=text, raw_bytes=raw_bytes, file_path=file_path, filename=filename, base_dir=base_dir
    )
    conc_col = _find_col(
        headers,
        (
            "concentration_nm",
            "conc_nm",
            "dose_nm",
            "concentration_um",
            "conc_um",
            "dose_um",
            "concentration_mm",
            "conc_mm",
            "dose_mm",
            "concentration_pm",
            "conc_pm",
            "dose_pm",
            "concentration_m",
            "conc_m",
            "dose_m",
            "concentration",
            "conc",
            "dose",
        ),
    )
    if not conc_col:
        raise ValueError(f"Dose-response dataset missing concentration column. Found: {headers}")

    conc_unit = _infer_conc_unit(conc_col)

    used_dr: set[str] = {conc_col}
    resp_col = _find_col(
        headers,
        ("response", "od450", "absorbance", "viability", "signal", "luminescence", "inhibition"),
        exclude=used_dr,
    )
    if resp_col:
        used_dr.add(resp_col)
    sample_col = _find_col(
        headers,
        ("sample_id", "variant_id", "construct_id", "compound", "sample", "variant"),
        exclude=used_dr,
    )
    if sample_col:
        used_dr.add(sample_col)
    well_col = _find_col(headers, ("well", "well_id", "position"), exclude=used_dr)

    grouped: dict[str, dict[str, Any]] = {}
    n_rows_read = len(records)
    n_rows_dropped = 0
    dropped_reasons: dict[str, int] = {}
    censored_observations: list[dict[str, Any]] = []
    censored_by_sample: dict[str, list[dict[str, Any]]] = {}
    well_by_sample: dict[str, str | None] = {}

    if resp_col:
        for row_idx, rec in enumerate(records, start=1):
            sid = str(rec.get(sample_col) or "Variant_1").strip() if sample_col else "Variant_1"
            row_well = str(rec[well_col]).strip().upper() if (well_col and rec.get(well_col)) else None
            if row_well and sid not in well_by_sample:
                well_by_sample[sid] = row_well
            c_kind, c_val, c_cens, c_reason = _parse_cell_value(rec.get(conc_col), field_name=conc_col, row_index=row_idx)
            r_kind, r_val, r_cens, r_reason = _parse_cell_value(rec.get(resp_col), field_name=resp_col, row_index=row_idx)

            if c_kind != "value":
                n_rows_dropped += 1
                if c_kind == "censored" and c_cens is not None:
                    _record_drop(dropped_reasons, c_reason or "censored")
                    ce = {"row_index": row_idx, "sample_id": sid, "well": row_well, "column": conc_col, "x": None, **c_cens}
                    censored_observations.append(ce)
                    censored_by_sample.setdefault(sid, []).append(ce)
                else:
                    _record_drop(dropped_reasons, c_reason or "non_numeric")
                continue

            assert c_val is not None
            if c_val <= 0.0:
                n_rows_dropped += 1
                _record_drop(dropped_reasons, "non_positive_concentration")
                continue

            c_nm = convert_conc_to_nm(c_val, conc_unit)
            if r_kind != "value" or r_val is None:
                n_rows_dropped += 1
                if r_kind == "censored" and r_cens is not None:
                    _record_drop(dropped_reasons, r_reason or "censored")
                    ce = {
                        "row_index": row_idx,
                        "sample_id": sid,
                        "well": row_well,
                        "column": resp_col,
                        "x": c_nm,
                        "concentration_nm": c_nm,
                        **r_cens,
                    }
                    censored_observations.append(ce)
                    censored_by_sample.setdefault(sid, []).append(ce)
                else:
                    _record_drop(dropped_reasons, r_reason or "non_numeric")
                continue

            g = grouped.setdefault(sid, {"sample_id": sid, "concentration_nm": [], "response": [], "well": None})
            g["concentration_nm"].append(c_nm)
            g["response"].append(r_val)
            if row_well and g["well"] is None:
                g["well"] = row_well
    else:
        val_cols = [h for h in headers if h not in (conc_col, well_col)]
        if not val_cols:
            raise ValueError("Dose-response wide table has no response columns.")
        for row_idx, rec in enumerate(records, start=1):
            row_well = str(rec[well_col]).strip().upper() if (well_col and rec.get(well_col)) else None
            c_kind, c_val, c_cens, c_reason = _parse_cell_value(rec.get(conc_col), field_name=conc_col, row_index=row_idx)
            if c_kind != "value":
                n_rows_dropped += 1
                if c_kind == "censored" and c_cens is not None:
                    _record_drop(dropped_reasons, c_reason or "censored")
                    censored_observations.append(
                        {"row_index": row_idx, "sample_id": "ALL", "well": row_well, "column": conc_col, "x": None, **c_cens}
                    )
                else:
                    _record_drop(dropped_reasons, c_reason or "non_numeric")
                continue
            assert c_val is not None
            if c_val <= 0.0:
                n_rows_dropped += 1
                _record_drop(dropped_reasons, "non_positive_concentration")
                continue
            c_nm = convert_conc_to_nm(c_val, conc_unit)
            for col in val_cols:
                sid = re.sub(r"[_-]?rep\d+$", "", col, flags=re.IGNORECASE).strip() or col
                if row_well and sid not in well_by_sample:
                    well_by_sample[sid] = row_well
                r_kind, r_val, r_cens, r_reason = _parse_cell_value(rec.get(col), field_name=col, row_index=row_idx)
                if r_kind != "value" or r_val is None:
                    n_rows_dropped += 1
                    if r_kind == "censored" and r_cens is not None:
                        _record_drop(dropped_reasons, r_reason or "censored")
                        ce = {
                            "row_index": row_idx,
                            "sample_id": sid,
                            "well": row_well,
                            "column": col,
                            "x": c_nm,
                            "concentration_nm": c_nm,
                            **r_cens,
                        }
                        censored_observations.append(ce)
                        censored_by_sample.setdefault(sid, []).append(ce)
                    else:
                        _record_drop(dropped_reasons, r_reason or "non_numeric")
                    continue
                g = grouped.setdefault(sid, {"sample_id": sid, "concentration_nm": [], "response": [], "well": None})
                g["concentration_nm"].append(c_nm)
                g["response"].append(r_val)

    if not grouped and not censored_by_sample:
        raise ValueError("No valid positive-concentration dose-response records extracted.")

    out_samples: list[dict[str, Any]] = []
    for sid, g in grouped.items():
        g["censored_observations"] = censored_by_sample.get(sid, [])
        out_samples.append(g)
    for sid, c_list in censored_by_sample.items():
        if sid not in grouped:
            out_samples.append(
                {
                    "sample_id": sid,
                    "concentration_nm": [],
                    "response": [],
                    "well": well_by_sample.get(sid),
                    "censored_observations": c_list,
                }
            )

    return {
        "source_format": fmt,
        "response_label": resp_col or "Response",
        "n_rows_read": n_rows_read,
        "n_rows_dropped": n_rows_dropped,
        "dropped_reasons": dropped_reasons,
        "censored_observations": censored_observations,
        "samples": out_samples,
    }


def parse_sec_dataset(
    *,
    text: str | None = None,
    raw_bytes: bytes | None = None,
    file_path: str | Path | None = None,
    filename: str | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse SEC-HPLC / FPLC chromatogram data (volume_ml or time_min vs UV280) from CSV/TSV/XLSX/ASM JSON."""
    if filename:
        check_legal_instrument_extension(filename)

    json_obj = _try_parse_json(text, raw_bytes, file_path, base_dir)
    if json_obj is not None:
        if "samples" in json_obj and isinstance(json_obj["samples"], list):
            validated: list[dict[str, Any]] = []
            for idx, s in enumerate(json_obj["samples"], start=1):
                if not isinstance(s, dict):
                    raise ValueError(f"SEC JSON sample #{idx} must be an object.")
                sid = str(s.get("sample_id") or f"SEC_{idx}")
                xs, ys = validate_xy_arrays(s.get("x"), s.get("signal"), label=f"SEC[{sid}]", min_points=15)
                validated.append(
                    {
                        "sample_id": sid,
                        "well": str(s["well"]).strip().upper() if s.get("well") else None,
                        "x": xs,
                        "signal": ys,
                        "x_unit": str(s.get("x_unit") or "mL"),
                        "y_unit": str(s.get("y_unit") or "mAU"),
                        "censored_observations": [],
                    }
                )
            return {
                "source_format": "json",
                "n_rows_read": sum(len(s["x"]) for s in validated),
                "n_rows_dropped": 0,
                "dropped_reasons": {},
                "censored_observations": [],
                "samples": validated,
            }
        cubes = _extract_asm_datacubes(json_obj)
        if cubes:
            samples: list[dict[str, Any]] = []
            for idx, cube in enumerate(cubes, start=1):
                dims = cube["data"]["dimensions"]
                meas = cube["data"]["measures"]
                label = str(cube.get("label") or f"ASM_SEC_{idx}")
                xs, ys = validate_xy_arrays(dims[0], meas[0], label=label, min_points=15)
                samples.append(
                    {
                        "sample_id": label,
                        "well": None,
                        "x": xs,
                        "signal": ys,
                        "x_unit": "mL",
                        "y_unit": "mAU",
                        "censored_observations": [],
                    }
                )
            return {
                "source_format": "asm_json",
                "n_rows_read": sum(len(s["x"]) for s in samples),
                "n_rows_dropped": 0,
                "dropped_reasons": {},
                "censored_observations": [],
                "samples": samples,
            }
        raise ValueError("Unsupported SEC JSON format.")

    headers, records, fmt = read_tabular_records(
        text=text, raw_bytes=raw_bytes, file_path=file_path, filename=filename, base_dir=base_dir
    )
    x_col = _find_col(headers, ("volume_ml", "elution_volume_ml", "retention_volume", "volume", "time_min", "retention_time", "time"))
    if not x_col:
        raise ValueError(f"SEC chromatogram missing volume/time column. Found: {headers}")
    x_unit = "min" if "time" in x_col.lower() or "min" in x_col.lower() else "mL"

    used_sec: set[str] = {x_col}
    sig_col = _find_col(headers, ("uv280_mau", "uv280", "absorbance_mau", "absorbance", "mau", "signal", "a280"), exclude=used_sec)
    if sig_col:
        used_sec.add(sig_col)
    sample_col = _find_col(headers, ("sample_id", "variant_id", "construct_id", "injection", "sample"), exclude=used_sec)
    if sample_col:
        used_sec.add(sample_col)
    well_col = _find_col(headers, ("well", "well_id", "position"), exclude=used_sec)

    grouped: dict[str, dict[str, Any]] = {}
    n_rows_read = len(records)
    n_rows_dropped = 0
    dropped_reasons: dict[str, int] = {}
    censored_observations: list[dict[str, Any]] = []
    censored_by_sample: dict[str, list[dict[str, Any]]] = {}

    if sig_col:
        for row_idx, rec in enumerate(records, start=1):
            sid = str(rec.get(sample_col) or "SEC_Sample_1").strip() if sample_col else "SEC_Sample_1"
            row_well = str(rec[well_col]).strip().upper() if (well_col and rec.get(well_col)) else None
            xk, xv, xc, xr = _parse_cell_value(rec.get(x_col), field_name=x_col, row_index=row_idx)
            yk, yv, yc, yr = _parse_cell_value(rec.get(sig_col), field_name=sig_col, row_index=row_idx)
            if xk != "value" or yk != "value":
                n_rows_dropped += 1
                if yk == "censored" and yc is not None:
                    _record_drop(dropped_reasons, yr or "censored")
                    ce = {"row_index": row_idx, "sample_id": sid, "well": row_well, "column": sig_col, "x": xv, **yc}
                    censored_observations.append(ce)
                    censored_by_sample.setdefault(sid, []).append(ce)
                elif xk == "censored" and xc is not None:
                    _record_drop(dropped_reasons, xr or "censored")
                    ce = {"row_index": row_idx, "sample_id": sid, "well": row_well, "column": x_col, "x": None, **xc}
                    censored_observations.append(ce)
                    censored_by_sample.setdefault(sid, []).append(ce)
                else:
                    _record_drop(dropped_reasons, xr or yr or "non_numeric")
                continue
            assert xv is not None and yv is not None
            g = grouped.setdefault(sid, {"well": None, "x": [], "y": []})
            if row_well and g["well"] is None:
                g["well"] = row_well
            g["x"].append(xv)
            g["y"].append(yv)
    else:
        val_cols = [h for h in headers if h not in (x_col, well_col)]
        if not val_cols:
            raise ValueError("SEC table has no UV signal columns.")
        for row_idx, rec in enumerate(records, start=1):
            row_well = str(rec[well_col]).strip().upper() if (well_col and rec.get(well_col)) else None
            xk, xv, xc, xr = _parse_cell_value(rec.get(x_col), field_name=x_col, row_index=row_idx)
            if xk != "value" or xv is None:
                n_rows_dropped += 1
                _record_drop(dropped_reasons, xr or "non_numeric")
                if xk == "censored" and xc is not None:
                    censored_observations.append(
                        {"row_index": row_idx, "sample_id": "ALL", "well": row_well, "column": x_col, "x": None, **xc}
                    )
                continue
            for col in val_cols:
                yk, yv, yc, yr = _parse_cell_value(rec.get(col), field_name=col, row_index=row_idx)
                if yk != "value" or yv is None:
                    n_rows_dropped += 1
                    if yk == "censored" and yc is not None:
                        _record_drop(dropped_reasons, yr or "censored")
                        ce = {"row_index": row_idx, "sample_id": col, "well": row_well, "column": col, "x": xv, **yc}
                        censored_observations.append(ce)
                        censored_by_sample.setdefault(col, []).append(ce)
                    else:
                        _record_drop(dropped_reasons, yr or "non_numeric")
                    continue
                g = grouped.setdefault(col, {"well": None, "x": [], "y": []})
                g["x"].append(xv)
                g["y"].append(yv)

    if not grouped:
        raise ValueError("No valid SEC chromatogram traces extracted.")

    samples_out: list[dict[str, Any]] = []
    for sid, g in grouped.items():
        xs, ys = validate_xy_arrays(g["x"], g["y"], label=f"SEC[{sid}]", min_points=15)
        samples_out.append(
            {
                "sample_id": sid,
                "well": g.get("well"),
                "x": xs,
                "signal": ys,
                "x_unit": x_unit,
                "y_unit": "mAU",
                "censored_observations": censored_by_sample.get(sid, []),
            }
        )
    return {
        "source_format": fmt,
        "n_rows_read": n_rows_read,
        "n_rows_dropped": n_rows_dropped,
        "dropped_reasons": dropped_reasons,
        "censored_observations": censored_observations,
        "samples": samples_out,
    }
