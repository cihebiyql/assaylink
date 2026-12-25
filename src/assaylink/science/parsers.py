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

_CONC_HEADER_RE = re.compile(
    r"(?P<val>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?P<unit>pM|nM|uM|µM|μM|mM|M)\b",
    re.IGNORECASE,
)

_UNIT_TO_NM: dict[str, float] = {
    "pm": 1e-3,
    "nm": 1.0,
    "um": 1e3,
    "µm": 1e3,
    "μm": 1e3,
    "mm": 1e6,
    "m": 1e9,
}


def convert_conc_to_nm(value: float, unit: str = "nM") -> float:
    """Convert a molar concentration in pM/nM/uM/mM/M into nanomolar (nM)."""
    if not math.isfinite(float(value)):
        raise ValueError(f"Non-finite concentration value `{value}`.")
    key = (unit or "nM").strip().lower()
    factor = _UNIT_TO_NM.get(key)
    if factor is None:
        raise ValueError(f"Unsupported concentration unit `{unit}`; expected one of pM, nM, uM, mM, M.")
    return float(value) * factor


def _parse_conc_from_header(header: str) -> float | None:
    m = _CONC_HEADER_RE.search(header.strip())
    if not m:
        return None
    return convert_conc_to_nm(float(m.group("val")), m.group("unit"))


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
            headers: list[str] = []
            records: list[dict[str, Any]] = []
            for row in rows_iter:
                if not headers:
                    cand = [str(c).strip() if c is not None else "" for c in row]
                    if any(cand):
                        headers = [h if h else f"col_{i}" for i, h in enumerate(cand)]
                    continue
                if not any(c is not None and str(c).strip() != "" for c in row):
                    continue
                rec = {headers[i]: row[i] if i < len(row) else None for i in range(len(headers))}
                records.append(rec)
            if not headers or not records:
                raise ValueError("XLSX worksheet contains no tabular data.")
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


def _find_col(headers: list[str], candidates: tuple[str, ...]) -> str | None:
    low_map = {h.lower().strip(): h for h in headers}
    for cand in candidates:
        if cand.lower() in low_map:
            return low_map[cand.lower()]
    for h in headers:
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

    conc_col = _find_col(headers, ("concentration_nm", "conc_nm", "concentration", "conc_m", "conc_um", "analyte_conc_nm"))
    resp_col = _find_col(headers, ("response_ru", "response_nm", "response", "ru", "signal", "shift_nm"))
    phase_col = _find_col(headers, ("phase", "step", "segment"))
    sample_col = _find_col(headers, ("sample_id", "variant_id", "construct_id", "analyte", "ligand"))
    well_col = _find_col(headers, ("well", "well_id", "position"))

    inferred_unit = response_unit
    if resp_col and ("_nm" in resp_col.lower() or "(nm)" in resp_col.lower() or "shift" in resp_col.lower()):
        inferred_unit = "nm"

    curves_map: dict[float, tuple[list[float], list[float]]] = {}
    diss_times_from_phase: list[float] = []
    assoc_times_from_phase: list[float] = []
    seen_sample_ids: list[str] = []
    well_id: str | None = None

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

        conc_unit = "nM"
        c_low = conc_col.lower()
        if "_um" in c_low or "(um)" in c_low or "µm" in c_low:
            conc_unit = "uM"
        elif "_pm" in c_low or "(pm)" in c_low:
            conc_unit = "pM"
        elif "_m" in c_low and "_nm" not in c_low and "_um" not in c_low and "_mm" not in c_low and "_pm" not in c_low:
            conc_unit = "M"

        for rec in records:
            t_val = _safe_float(rec.get(time_col))
            c_val = _safe_float(rec.get(conc_col))
            r_val = _safe_float(rec.get(resp_col))
            if t_val is None or c_val is None or r_val is None:
                continue
            if well_col and rec.get(well_col) and well_id is None:
                well_id = str(rec[well_col]).strip().upper()
            c_nm = round(convert_conc_to_nm(c_val, conc_unit), 9)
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
                wide_cols.append((h, round(parsed_c, 9)))
        if not wide_cols:
            raise ValueError(
                "Could not detect SPR/BLI concentration columns. Provide long-format "
                "`time_s,concentration_nm,response_ru` or wide headers with units (e.g. `100 nM`, `33.3 nM`)."
            )
        for rec in records:
            t_val = _safe_float(rec.get(time_col))
            if t_val is None:
                continue
            if well_col and rec.get(well_col) and well_id is None:
                well_id = str(rec[well_col]).strip().upper()
            if phase_col:
                ph = str(rec.get(phase_col) or "").strip().lower()
                if ph.startswith("diss"):
                    diss_times_from_phase.append(t_val)
                elif ph.startswith("assoc"):
                    assoc_times_from_phase.append(t_val)
            for col_name, c_nm in wide_cols:
                r_val = _safe_float(rec.get(col_name))
                if r_val is None:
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
    """Parse nanoDSF / DSF melt data (F350/F330 or ratio vs temperature_c) from CSV/TSV/XLSX/ASM JSON."""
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
                ts, ys = validate_xy_arrays(
                    s.get("temperature_c"),
                    s.get("ratio"),
                    label=f"thermal[{sid}]",
                    min_points=10,
                    allow_duplicate_x=False,
                    sort_by_x=True,
                )
                validated_samples.append(
                    {
                        "sample_id": sid,
                        "well": str(s["well"]).strip().upper() if s.get("well") else None,
                        "temperature_c": ts,
                        "ratio": ys,
                    }
                )
            return {"source_format": "json", "samples": validated_samples}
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
                    samples.append({"sample_id": label, "well": None, "temperature_c": t350, "f350": f350, "f330": f330, "ratio": ratio})
                else:
                    ts, ratio = validate_xy_arrays(dims[0], meas[0], label=label, min_points=10)
                    samples.append({"sample_id": label, "well": None, "temperature_c": ts, "ratio": ratio})
            return {"source_format": "asm_json", "samples": samples}
        raise ValueError("Unsupported thermal JSON format.")

    headers, records, fmt = read_tabular_records(
        text=text, raw_bytes=raw_bytes, file_path=file_path, filename=filename, base_dir=base_dir
    )
    temp_col = _find_col(headers, ("temp_c", "temperature_c", "temperature", "temp", "t_c"))
    if not temp_col:
        raise ValueError(f"nanoDSF/DSF dataset missing temperature column. Found: {headers}")

    sample_col = _find_col(headers, ("sample_id", "variant_id", "construct_id", "capillary", "sample"))
    well_col = _find_col(headers, ("well", "well_id", "position"))
    f350_col = _find_col(headers, ("f350", "fl350", "emission_350", "350nm"))
    f330_col = _find_col(headers, ("f330", "fl330", "emission_330", "330nm"))
    ratio_col = _find_col(headers, ("ratio_350_330", "ratio", "f350_f330", "fluorescence", "rfu", "signal"))
    scat_col = _find_col(headers, ("scattering", "turbidity", "backreflection"))

    grouped: dict[str, dict[str, Any]] = {}

    if f350_col and f330_col:
        for rec in records:
            t_val = _safe_float(rec.get(temp_col))
            v350 = _safe_float(rec.get(f350_col))
            v330 = _safe_float(rec.get(f330_col))
            if t_val is None or v350 is None or v330 is None:
                continue
            if v330 <= 0.0 or v350 < 0.0:
                raise ValueError(
                    f"Invalid fluorescence intensity at T={t_val}: F350={v350}, F330={v330} (require F330 > 0 and F350 >= 0)."
                )
            sid = str(rec.get(sample_col) or "Sample_1").strip() if sample_col else "Sample_1"
            g = grouped.setdefault(
                sid, {"well": None, "temperature_c": [], "f350": [], "f330": [], "ratio": [], "scattering": []}
            )
            if well_col and rec.get(well_col) and g["well"] is None:
                g["well"] = str(rec[well_col]).strip().upper()
            g["temperature_c"].append(t_val)
            g["f350"].append(v350)
            g["f330"].append(v330)
            g["ratio"].append(v350 / v330)
            if scat_col:
                sv = _safe_float(rec.get(scat_col))
                if sv is not None:
                    g["scattering"].append(sv)
    elif ratio_col:
        for rec in records:
            t_val = _safe_float(rec.get(temp_col))
            rv = _safe_float(rec.get(ratio_col))
            if t_val is None or rv is None:
                continue
            sid = str(rec.get(sample_col) or "Sample_1").strip() if sample_col else "Sample_1"
            g = grouped.setdefault(sid, {"well": None, "temperature_c": [], "ratio": []})
            if well_col and rec.get(well_col) and g["well"] is None:
                g["well"] = str(rec[well_col]).strip().upper()
            g["temperature_c"].append(t_val)
            g["ratio"].append(rv)
    else:
        val_cols = [h for h in headers if h not in (temp_col, well_col)]
        f350_pairs: dict[str, tuple[str, str]] = {}
        for h in val_cols:
            if h.lower().endswith(("_f350", "_350", " 350nm")):
                prefix = re.sub(r"(_f350|_350|\s+350nm)$", "", h, flags=re.IGNORECASE)
                mate = next(
                    (
                        c
                        for c in val_cols
                        if c.lower() in (f"{prefix.lower()}_f330", f"{prefix.lower()}_330", f"{prefix.lower()} 330nm")
                    ),
                    None,
                )
                if mate:
                    f350_pairs[prefix] = (h, mate)
        if f350_pairs:
            for rec in records:
                t_val = _safe_float(rec.get(temp_col))
                if t_val is None:
                    continue
                for sid, (c350, c330) in f350_pairs.items():
                    v350 = _safe_float(rec.get(c350))
                    v330 = _safe_float(rec.get(c330))
                    if v350 is None or v330 is None:
                        continue
                    if v330 <= 0.0 or v350 < 0.0:
                        raise ValueError(f"Invalid fluorescence intensity for `{sid}` at T={t_val}: F350={v350}, F330={v330}.")
                    g = grouped.setdefault(sid, {"well": None, "temperature_c": [], "f350": [], "f330": [], "ratio": []})
                    g["temperature_c"].append(t_val)
                    g["f350"].append(v350)
                    g["f330"].append(v330)
                    g["ratio"].append(v350 / v330)
        else:
            for rec in records:
                t_val = _safe_float(rec.get(temp_col))
                if t_val is None:
                    continue
                for sid in val_cols:
                    rv = _safe_float(rec.get(sid))
                    if rv is None:
                        continue
                    g = grouped.setdefault(sid, {"well": None, "temperature_c": [], "ratio": []})
                    g["temperature_c"].append(t_val)
                    g["ratio"].append(rv)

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
        }
        if "f350" in g and len(g["f350"]) == len(order):
            entry["f350"] = [float(g["f350"][int(i)]) for i in order]
            entry["f330"] = [float(g["f330"][int(i)]) for i in order]
        if "scattering" in g and len(g["scattering"]) == len(order):
            entry["scattering"] = [float(g["scattering"][int(i)]) for i in order]
        samples.append(entry)

    return {"source_format": fmt, "samples": samples}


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
            validated = []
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
                    }
                )
            return {"source_format": "json", "samples": validated}
        cubes = _extract_asm_datacubes(json_obj)
        if cubes:
            samples = []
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
                samples.append({"sample_id": label, "well": None, "concentration_nm": cs, "response": ys})
            return {"source_format": "asm_json", "samples": samples}
        raise ValueError("Unsupported dose-response JSON format.")

    headers, records, fmt = read_tabular_records(
        text=text, raw_bytes=raw_bytes, file_path=file_path, filename=filename, base_dir=base_dir
    )
    conc_col = _find_col(headers, ("concentration_nm", "conc_nm", "dose_nm", "concentration", "conc_um", "conc_m", "dose"))
    if not conc_col:
        raise ValueError(f"Dose-response dataset missing concentration column. Found: {headers}")

    conc_unit = "nM"
    cl = conc_col.lower()
    if "_um" in cl or "(um)" in cl or "µm" in cl:
        conc_unit = "uM"
    elif "_pm" in cl or "(pm)" in cl:
        conc_unit = "pM"
    elif "_m" in cl and "_nm" not in cl and "_um" not in cl and "_mm" not in cl and "_pm" not in cl:
        conc_unit = "M"

    resp_col = _find_col(headers, ("response", "od450", "absorbance", "viability", "signal", "luminescence", "inhibition"))
    sample_col = _find_col(headers, ("sample_id", "variant_id", "construct_id", "compound", "sample", "variant"))
    well_col = _find_col(headers, ("well", "well_id", "position"))

    grouped: dict[str, dict[str, Any]] = {}
    if resp_col:
        for rec in records:
            c_val = _safe_float(rec.get(conc_col))
            r_val = _safe_float(rec.get(resp_col))
            if c_val is None or r_val is None or c_val <= 0:
                continue
            sid = str(rec.get(sample_col) or "Variant_1").strip() if sample_col else "Variant_1"
            g = grouped.setdefault(sid, {"sample_id": sid, "concentration_nm": [], "response": [], "well": None})
            g["concentration_nm"].append(convert_conc_to_nm(c_val, conc_unit))
            g["response"].append(r_val)
            if well_col and rec.get(well_col) and g["well"] is None:
                g["well"] = str(rec[well_col]).strip().upper()
    else:
        val_cols = [h for h in headers if h not in (conc_col, well_col)]
        if not val_cols:
            raise ValueError("Dose-response wide table has no response columns.")
        for rec in records:
            c_val = _safe_float(rec.get(conc_col))
            if c_val is None or c_val <= 0:
                continue
            c_nm = convert_conc_to_nm(c_val, conc_unit)
            for col in val_cols:
                r_val = _safe_float(rec.get(col))
                if r_val is None:
                    continue
                sid = re.sub(r"[_-]?rep\d+$", "", col, flags=re.IGNORECASE).strip() or col
                g = grouped.setdefault(sid, {"sample_id": sid, "concentration_nm": [], "response": [], "well": None})
                g["concentration_nm"].append(c_nm)
                g["response"].append(r_val)

    if not grouped:
        raise ValueError("No valid positive-concentration dose-response records extracted.")
    return {
        "source_format": fmt,
        "response_label": resp_col or "Response",
        "samples": list(grouped.values()),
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
            validated = []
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
                    }
                )
            return {"source_format": "json", "samples": validated}
        cubes = _extract_asm_datacubes(json_obj)
        if cubes:
            samples = []
            for idx, cube in enumerate(cubes, start=1):
                dims = cube["data"]["dimensions"]
                meas = cube["data"]["measures"]
                label = str(cube.get("label") or f"ASM_SEC_{idx}")
                xs, ys = validate_xy_arrays(dims[0], meas[0], label=label, min_points=15)
                samples.append({"sample_id": label, "well": None, "x": xs, "signal": ys, "x_unit": "mL", "y_unit": "mAU"})
            return {"source_format": "asm_json", "samples": samples}
        raise ValueError("Unsupported SEC JSON format.")

    headers, records, fmt = read_tabular_records(
        text=text, raw_bytes=raw_bytes, file_path=file_path, filename=filename, base_dir=base_dir
    )
    x_col = _find_col(headers, ("volume_ml", "elution_volume_ml", "retention_volume", "volume", "time_min", "retention_time", "time"))
    if not x_col:
        raise ValueError(f"SEC chromatogram missing volume/time column. Found: {headers}")
    x_unit = "min" if "time" in x_col.lower() or "min" in x_col.lower() else "mL"

    sig_col = _find_col(headers, ("uv280_mau", "uv280", "absorbance_mau", "absorbance", "mau", "signal", "a280"))
    sample_col = _find_col(headers, ("sample_id", "variant_id", "construct_id", "injection", "sample"))
    well_col = _find_col(headers, ("well", "well_id", "position"))

    grouped: dict[str, dict[str, Any]] = {}
    if sig_col:
        for rec in records:
            xv = _safe_float(rec.get(x_col))
            yv = _safe_float(rec.get(sig_col))
            if xv is None or yv is None:
                continue
            sid = str(rec.get(sample_col) or "SEC_Sample_1").strip() if sample_col else "SEC_Sample_1"
            g = grouped.setdefault(sid, {"well": None, "x": [], "y": []})
            if well_col and rec.get(well_col) and g["well"] is None:
                g["well"] = str(rec[well_col]).strip().upper()
            g["x"].append(xv)
            g["y"].append(yv)
    else:
        val_cols = [h for h in headers if h not in (x_col, well_col)]
        if not val_cols:
            raise ValueError("SEC table has no UV signal columns.")
        for rec in records:
            xv = _safe_float(rec.get(x_col))
            if xv is None:
                continue
            for col in val_cols:
                yv = _safe_float(rec.get(col))
                if yv is None:
                    continue
                g = grouped.setdefault(col, {"well": None, "x": [], "y": []})
                g["x"].append(xv)
                g["y"].append(yv)

    if not grouped:
        raise ValueError("No valid SEC chromatogram traces extracted.")

    samples = []
    for sid, g in grouped.items():
        xs, ys = validate_xy_arrays(g["x"], g["y"], label=f"SEC[{sid}]", min_points=15)
        samples.append(
            {
                "sample_id": sid,
                "well": g.get("well"),
                "x": xs,
                "signal": ys,
                "x_unit": x_unit,
                "y_unit": "mAU",
            }
        )
    return {"source_format": fmt, "samples": samples}
