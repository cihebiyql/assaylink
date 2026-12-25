"""Centralized security, path-boundary, XLSX zip-bomb guard, proprietary-binary guard, CSV neutralization & offline sandbox.

Security & Legal Compliance Guarantees:
  - Blocks Windows UNC / extended device paths before touching the filesystem (prevents outbound SMB probes).
  - Blocks hidden credential dotfiles/directories (`.ssh`, `.aws`, `.env`, `.git`, etc.) and OS system roots.
  - Enforces workspace-root jail (`base_dir`) and opt-in `ASSAYLINK_ALLOWED_ROOTS` on API/MCP paths.
  - Strictly rejects proprietary encrypted instrument binary containers (`.blr`, `.res`, `.bfr`, `.fdr`, `.xps`, `.xlsm`)
    per DMCA §1201 / EULA boundary; directs researchers to official CSV/TSV/XLSX or Allotrope ASM JSON export.
  - Validates XLSX ZIP central directory against ZIP bombs (total uncompressed bytes, compression ratio, entry count, encryption).
  - Enforces `--offline` / `ASSAYLINK_OFFLINE=1` air-gap network isolation.
  - Neutralizes CSV formula injection across ASCII and Unicode leading whitespace while preserving genuine negative floats.
  - Validates strict `#RGB` / `#RRGGBB` hex colors before SVG interpolation.
"""

from __future__ import annotations

import io
import os
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

_BLOCKED_DOT_DIRS = {
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
    ".kube",
    ".docker",
    ".git",
    ".npm",
    ".pypirc",
    ".netrc",
    ".env",
}

_ALLOWED_APP_DOTDIRS = {".assaylink", ".pytest_cache"}

PROPRIETARY_ENCRYPTED_SUFFIXES = {".blr", ".res", ".bfr", ".fdr", ".xps", ".xlsm"}
LEGAL_DATA_SUFFIXES = {".csv", ".tsv", ".txt", ".xlsx", ".json"}

MAX_XLSX_ENTRIES = 500
MAX_XLSX_ENTRY_BYTES = 50 * 1024 * 1024
MAX_XLSX_TOTAL_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_XLSX_COMPRESSION_RATIO = 100.0

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_HEX_COLOR_RE = re.compile(r"^#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6})$")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_SHELL_META_CHARS = set(";|&`$\n\r\x00<>")


def _get_os_system_roots() -> list[str]:
    roots = ["/etc", "/proc", "/sys", "/dev"]
    if sys.platform == "win32":
        sys_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        prog_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
        prog_x86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
        for r in (sys_root, prog_files, prog_x86):
            if r:
                roots.append(Path(r).resolve().as_posix().lower())
    return roots


def is_offline_mode() -> bool:
    """Return True when AssayLink is running in air-gapped offline mode."""
    return os.environ.get("ASSAYLINK_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")


def ensure_online(operation: str) -> None:
    if is_offline_mode():
        raise PermissionError(
            f"Operation `{operation}` is blocked because AssayLink is running in --offline (air-gap) mode."
        )


def check_legal_instrument_extension(filename_or_path: str | Path) -> None:
    """Enforce FORMAT-NO-REVERSE-ENG: block proprietary encrypted instrument containers (.blr / .res / .bfr / .xlsm)."""
    suf = Path(str(filename_or_path)).suffix.lower()
    if suf in PROPRIETARY_ENCRYPTED_SUFFIXES:
        raise ValueError(
            f"Unsupported proprietary or macro-enabled container `{suf}` rejected by AssayLink compliance policy "
            "(FORMAT-NO-REVERSE-ENG / DMCA §1201). Please export open CSV, TSV, XLSX (macro-free), or "
            "Allotrope Simple Model (ASM) JSON from your instrument software."
        )


def validate_xlsx_zip_safety(raw_bytes: bytes) -> None:
    """Inspect XLSX ZIP central directory before openpyxl opens it to prevent ZIP bombs & encrypted/macro archives."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes), mode="r")
    except zipfile.BadZipFile as exc:
        raise ValueError("Malformed XLSX archive (invalid ZIP header).") from exc

    with zf:
        infos = zf.infolist()
        if not infos:
            raise ValueError("Empty XLSX archive.")
        if len(infos) > MAX_XLSX_ENTRIES:
            raise ValueError(f"XLSX archive exceeds maximum entry count ({len(infos)} > {MAX_XLSX_ENTRIES}).")

        total_uncompressed = 0
        for info in infos:
            if info.flag_bits & 0x1:
                raise ValueError("Encrypted XLSX archives are not supported.")
            name_low = info.filename.lower()
            if name_low.endswith("vbaproject.bin"):
                raise ValueError(
                    "Macro-bearing XLSX (`vbaProject.bin`) rejected by security policy; export macro-free XLSX or CSV."
                )
            if info.file_size > MAX_XLSX_ENTRY_BYTES:
                raise ValueError(
                    f"XLSX entry `{info.filename}` exceeds per-entry decompressed size limit ({MAX_XLSX_ENTRY_BYTES} bytes)."
                )
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_XLSX_TOTAL_UNCOMPRESSED_BYTES:
                raise ValueError(
                    f"XLSX archive exceeds total decompressed size limit ({MAX_XLSX_TOTAL_UNCOMPRESSED_BYTES} bytes)."
                )
            if info.file_size > 65_536:
                comp = max(1, info.compress_size)
                ratio = info.file_size / comp
                if ratio > MAX_XLSX_COMPRESSION_RATIO:
                    raise ValueError(
                        f"XLSX entry `{info.filename}` rejected as potential ZIP bomb (compression ratio {ratio:.1f}x > {MAX_XLSX_COMPRESSION_RATIO:.0f}x)."
                    )


def get_allowed_roots() -> list[Path]:
    """Return configured `ASSAYLINK_ALLOWED_ROOTS` resolved directories."""
    raw = os.environ.get("ASSAYLINK_ALLOWED_ROOTS", "").strip()
    if not raw:
        return []
    out: list[Path] = []
    for item in raw.split(os.pathsep):
        item = item.strip()
        if item:
            out.append(Path(item).expanduser().resolve())
    return out


def resolve_effective_base_dir(explicit_base: Path | None = None, *, default_to_cwd: bool = False) -> Path | None:
    """Resolve active workspace jail root, honoring `ASSAYLINK_ALLOWED_ROOTS` even when `explicit_base` is None."""
    if explicit_base is not None:
        return explicit_base.expanduser().resolve()
    env_roots = get_allowed_roots()
    if env_roots:
        return env_roots[0]
    if default_to_cwd and os.environ.get("ASSAYLINK_UNRESTRICTED_PATHS", "").strip() != "1":
        return Path.cwd().resolve()
    return None


def validate_safe_path(
    raw_path: str | Path,
    *,
    must_exist: bool = False,
    allow_dir: bool = False,
    allowed_suffixes: set[str] | None = None,
    base_dir: Path | None = None,
    extra_allowed_dirs: list[Path] | None = None,
    strict_name: bool = False,
) -> Path:
    """Validate and resolve a filesystem path, blocking UNC paths, traversal, dotfiles, OS roots & workspace escapes."""
    raw_str = str(raw_path).strip()
    if not raw_str:
        raise ValueError("Path must not be empty.")
    if "\x00" in raw_str:
        raise ValueError("Path contains null byte.")
    if raw_str.startswith(("\\\\?\\", "\\\\.\\", "\\\\", "//")):
        raise PermissionError(f"Refused UNC or extended device path: {raw_str}")

    check_legal_instrument_extension(raw_str)

    p = Path(raw_str).expanduser()
    resolved = p.resolve()

    if strict_name and any(ch in resolved.name for ch in _SHELL_META_CHARS):
        raise ValueError(f"Filename `{resolved.name}` contains disallowed characters.")

    env_roots = get_allowed_roots()
    effective_bases: list[Path] = []
    if base_dir is not None:
        effective_bases.append(base_dir.expanduser().resolve())
    effective_bases.extend(env_roots)
    if extra_allowed_dirs:
        effective_bases.extend(d.expanduser().resolve() for d in extra_allowed_dirs)

    # Enforce jail whenever explicit base_dir OR ASSAYLINK_ALLOWED_ROOTS is active!
    if base_dir is not None or env_roots:
        in_allowed = False
        for ab in effective_bases:
            try:
                resolved.relative_to(ab)
                in_allowed = True
                break
            except ValueError:
                continue
        if not in_allowed:
            raise PermissionError(
                f"Path `{resolved.name}` escapes allowed workspace root. "
                "Set `ASSAYLINK_ALLOWED_ROOTS` to authorize external directories."
            )

    norm_posix = resolved.as_posix().lower()
    for sys_root in _get_os_system_roots():
        if norm_posix == sys_root or norm_posix.startswith(sys_root + "/"):
            raise PermissionError("Access to OS system directory is forbidden.")

    if "/start menu/programs/startup" in norm_posix or "/system32/config/sam" in norm_posix:
        raise PermissionError("Access to protected OS startup or security hive directory is forbidden.")

    for idx, part in enumerate(resolved.parts):
        if idx == 0 and (part.endswith(":\\") or part.endswith(":/") or part == "/"):
            continue
        low = part.lower()
        if low in _BLOCKED_DOT_DIRS:
            raise PermissionError(f"Access to protected credential directory `{part}` is forbidden.")
        if part.startswith(".") and low not in _ALLOWED_APP_DOTDIRS:
            raise PermissionError(f"Access to hidden file or directory `{part}` is forbidden.")

    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Path does not exist: {resolved.name}")
    if resolved.exists() and resolved.is_dir() and not allow_dir:
        raise ValueError(f"Expected file path, got directory: {resolved.name}")
    if allowed_suffixes is not None and not (resolved.exists() and resolved.is_dir()):
        suf = resolved.suffix.lower()
        if suf not in {s.lower() for s in allowed_suffixes}:
            raise ValueError(f"Unsupported file extension `{suf}`; allowed: {sorted(allowed_suffixes)}")

    return resolved


def validate_safe_stem(stem: str, fallback: str = "assaylink_export", max_len: int = 80) -> str:
    """Validate and sanitize a filename stem (no directory separators, dots, or shell characters)."""
    cleaned = _SAFE_ID_RE.sub("_", (stem or "").strip()).strip("._-")
    if not cleaned:
        cleaned = fallback
    return cleaned[:max_len]


def safe_child_path(parent_dir: Path, filename: str) -> Path:
    """Create a child path strictly inside `parent_dir`, preventing path traversal."""
    if "/" in filename or "\\" in filename or ".." in filename or "\x00" in filename:
        raise PermissionError(f"Invalid filename for child path: `{filename}`")
    parent_resolved = parent_dir.resolve()
    target = (parent_resolved / filename).resolve()
    try:
        target.relative_to(parent_resolved)
    except ValueError as exc:
        raise PermissionError(f"Child path `{filename}` escapes `{parent_resolved.name}`.") from exc
    return target


def sanitize_identifier(raw: str, fallback: str = "sample", max_len: int = 80) -> str:
    """Sanitize a variant/construct/sample name into a safe ASCII identifier."""
    cleaned = _SAFE_ID_RE.sub("_", (raw or "").strip()).strip("._-")
    if not cleaned:
        cleaned = fallback
    return cleaned[:max_len]


def safe_hex_color(value: str, fallback: str = "#0F766E") -> str:
    """Validate `#RGB` or `#RRGGBB` hex color before injecting into SVG markup."""
    cand = (value or "").strip()
    return cand if _HEX_COLOR_RE.match(cand) else fallback


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection (`= + - @ \\t \\r`) across ASCII & Unicode leading whitespace."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if text and text[0] in ("\t", "\r"):
        return "'" + text
    stripped = text.lstrip()
    if stripped and stripped[0] in _FORMULA_PREFIXES:
        if stripped[0] == "-":
            try:
                float(stripped)
                return text
            except ValueError:
                pass
        return "'" + text
    return text
