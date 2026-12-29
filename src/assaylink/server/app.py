"""Local-only FastAPI server hosting AssayLink static UI & per-session isolated AssayLinkEngine pool.

Security & concurrency:
  - Strict 127.0.0.1 + TrustedHostMiddleware + strict same-origin CORS + constant-time `X-AssayLink-Token`.
  - Pure-ASGI streaming body-size cap middleware enforcing 25 MB JSON / 50 MB upload limits on chunked & sized requests.
  - Strict security response headers (CSP, X-Content-Type-Options, Referrer-Policy, X-Frame-Options).
  - Per-tab `X-AssayLink-Session` SHA-256 hashed LRU engine pool with `RLock` and workspace jail fail-closed default.
  - Inline-only plate map ingestion on HTTP API (`allow_path=False`, preventing unjailed local file read oracle).
  - Explicit session reset endpoint (`POST /api/session/reset`) and demo-state separation.
"""

from __future__ import annotations

import hashlib
import html
import math
import os
import secrets
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from assaylink._version import __version__
from assaylink.engine import AssayLinkEngine, SessionResetConflictError
from assaylink.security import (
    LEGAL_DATA_SUFFIXES,
    check_legal_instrument_extension,
    resolve_effective_base_dir,
)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_JSON_BODY_BYTES = 25 * 1024 * 1024
STATIC_UI_DIR = Path(__file__).resolve().parent.parent / "static_ui"

_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)


class _BodyTooLargeError(BaseException):
    pass


class _SecurityAndBodyCapASGIMiddleware:
    """Pure-ASGI middleware enforcing header token auth, streaming body byte caps, and security headers."""

    def __init__(self, app: Any, *, session_token: str, json_limit: int, upload_limit: int) -> None:
        self.app = app
        self.token_bytes = session_token.encode("utf-8")
        self.json_limit = json_limit
        self.upload_limit = upload_limit

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path: str = scope.get("path", "")
        method: str = scope.get("method", "GET").upper()
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in (scope.get("headers") or [])}

        async def _send_with_sec_headers(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                hdrs = list(message.get("headers") or [])
                hdrs.extend(
                    [
                        (b"content-security-policy", _CSP_POLICY.encode("ascii")),
                        (b"x-content-type-options", b"nosniff"),
                        (b"referrer-policy", b"no-referrer"),
                        (b"x-frame-options", b"DENY"),
                    ]
                )
                message = {**message, "headers": hdrs}
            await send(message)

        if method != "OPTIONS" and path.startswith("/api/") and path != "/api/health":
            supplied = (headers.get("x-assaylink-token") or "").encode("utf-8")
            if not secrets.compare_digest(supplied, self.token_bytes):
                resp = JSONResponse(status_code=403, content={"detail": "Invalid or missing local session token."})
                await resp(scope, receive, _send_with_sec_headers)
                return

            limit = self.upload_limit if path.endswith("/upload") else self.json_limit
            cl = headers.get("content-length")
            if cl and cl.isdigit() and int(cl) > limit:
                resp = JSONResponse(status_code=413, content={"detail": "Request body exceeds local size cap."})
                await resp(scope, receive, _send_with_sec_headers)
                return

            total = 0

            async def _capped_receive() -> dict[str, Any]:
                nonlocal total
                msg = await receive()
                if msg.get("type") == "http.request":
                    total += len(msg.get("body") or b"")
                    if total > limit:
                        raise _BodyTooLargeError()
                return msg

            response_started = False

            async def _tracked_send(message: dict[str, Any]) -> None:
                nonlocal response_started
                if message["type"] == "http.response.start":
                    response_started = True
                await _send_with_sec_headers(message)

            try:
                await self.app(scope, _capped_receive, _tracked_send)
            except _BodyTooLargeError:
                if not response_started:
                    resp = JSONResponse(status_code=413, content={"detail": "Request body exceeds local size cap."})
                    await resp(scope, receive, _send_with_sec_headers)
            return

        await self.app(scope, receive, _send_with_sec_headers)


class _SessionEnginePool:
    """Thread-safe SHA-256 keyed LRU session pool isolating wet-lab datasets between browser tabs."""

    def __init__(self, default_engine: AssayLinkEngine | None = None, max_sessions: int = 64) -> None:
        self._lock = threading.RLock()
        self._max_sessions = max_sessions
        self._pool: OrderedDict[str, AssayLinkEngine] = OrderedDict()
        self._evicted: OrderedDict[str, None] = OrderedDict()
        self._default_workspace = resolve_effective_base_dir(None, default_to_cwd=True)
        if default_engine is not None:
            if default_engine.workspace_dir is None:
                default_engine.workspace_dir = self._default_workspace
            self._pool["default"] = default_engine

    def get(self, session_id: str | None, *, require_active: bool = False, clear_eviction: bool = True) -> AssayLinkEngine:
        raw = (session_id or "default").strip() or "default"
        key = "default" if raw == "default" else hashlib.sha256(raw.encode("utf-8")).hexdigest()
        with self._lock:
            if key in self._pool:
                self._pool.move_to_end(key)
                return self._pool[key]
            if require_active and key in self._evicted:
                raise HTTPException(
                    status_code=410,
                    detail="Local session expired after LRU eviction; re-upload data or run demo pipeline to start a new session.",
                )
            if clear_eviction:
                self._evicted.pop(key, None)
            eng = AssayLinkEngine(workspace_dir=self._default_workspace)
            self._pool[key] = eng
            while len(self._pool) > self._max_sessions:
                evicted_key, _ = self._pool.popitem(last=False)
                self._evicted[evicted_key] = None
                while len(self._evicted) > 512:
                    self._evicted.popitem(last=False)
            return eng


class SprFitRequest(BaseModel):
    text: str = Field(max_length=20_000_000)
    filename: str | None = None
    sample_id: str | None = None
    association_start_s: float | None = None
    dissociation_start_s: float | None = None
    response_unit: str = "RU"
    rmax_overload_threshold: float | None = None
    theoretical_rmax: float | None = None
    model_selection: Literal["auto", "1to1", "mtl", "two_state"] = "auto"
    is_demo: bool = False


class ThermalFitRequest(BaseModel):
    text: str = Field(max_length=20_000_000)
    filename: str | None = None
    reference_sample_id: str | None = None
    onset_fraction: float = Field(default=0.01, gt=0.0001, le=0.25)
    model_selection: Literal["auto", "single", "dual"] = "auto"
    is_demo: bool = False


class DoseResponseFitRequest(BaseModel):
    text: str = Field(max_length=20_000_000)
    filename: str | None = None
    mode: Literal["auto", "inhibition", "activation"] = "auto"
    fdr_alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    is_demo: bool = False


def _check_finite_opt(v: float | None) -> float | None:
    if v is not None and not math.isfinite(float(v)):
        raise ValueError(f"Parameter value must be finite (got {v}).")
    return v


class SecFitRequest(BaseModel):
    text: str = Field(max_length=20_000_000)
    filename: str | None = None
    monomer_target_x: float | None = None
    void_volume_x: float | None = None
    salt_cutoff_x: float | None = None
    baseline_mode: Literal["asls", "linear"] = "asls"
    deconvolution_mode: Literal["auto", "emg", "gaussian", "perpendicular"] = "auto"
    is_demo: bool = False

    @field_validator("monomer_target_x", "void_volume_x", "salt_cutoff_x")
    @classmethod
    def _validate_finite(cls, v: float | None) -> float | None:
        return _check_finite_opt(v)


class SecRefitRequest(BaseModel):
    baseline_mode: Literal["asls", "linear"] | None = None
    deconvolution_mode: Literal["auto", "emg", "gaussian", "perpendicular"] | None = None
    monomer_target_x: float | None = None
    void_volume_x: float | None = None
    salt_cutoff_x: float | None = None
    clear_monomer_target: bool = False
    clear_void_volume: bool = False
    clear_salt_cutoff: bool = False

    @field_validator("monomer_target_x", "void_volume_x", "salt_cutoff_x")
    @classmethod
    def _validate_finite(cls, v: float | None) -> float | None:
        return _check_finite_opt(v)


class DossierBuildRequest(BaseModel):
    sample_id: str | None = None
    title: str | None = None


class PlateMapImportRequest(BaseModel):
    payload: str | dict[str, Any]
    is_demo: bool = False


class BridgeBuildRequest(BaseModel):
    calibration_metric: Literal["auto", "kd", "xc50", "tm", "potency"] = "auto"


class SprRefitRequest(BaseModel):
    model_selection: Literal["auto", "1to1", "mtl", "two_state"] = "auto"
    sample_id: str | None = None


class ThermalRefitRequest(BaseModel):
    model_selection: Literal["auto", "single", "dual"] = "auto"


class DoseResponseRefitRequest(BaseModel):
    mode: Literal["auto", "inhibition", "activation"] = "auto"
    fdr_alpha: float | None = Field(default=None, gt=0.0, le=1.0)


class SvgExportRequest(BaseModel):
    modality: Literal["spr", "thermal", "dose_response", "sec", "calibration"]
    sample_id: str | None = None
    title: str | None = None


def create_app(engine: AssayLinkEngine | None = None, session_token: str | None = None) -> FastAPI:
    pool = _SessionEnginePool(default_engine=engine)
    token = session_token or secrets.token_urlsafe(24)

    app = FastAPI(title="AssayLink Local Server", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.pool = pool
    app.state.session_token = token

    allowed_hosts = ["127.0.0.1", "localhost"]
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("ASSAYLINK_TESTING") == "1" or session_token is not None:
        allowed_hosts.append("testserver")

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-AssayLink-Token", "X-AssayLink-Session"],
    )
    app.add_middleware(
        _SecurityAndBodyCapASGIMiddleware,
        session_token=token,
        json_limit=MAX_JSON_BODY_BYTES,
        upload_limit=MAX_UPLOAD_BYTES,
    )

    def _verify(x_assaylink_token: str | None) -> None:
        if not secrets.compare_digest((x_assaylink_token or "").encode("utf-8"), token.encode("utf-8")):
            raise HTTPException(status_code=403, detail="Invalid or missing local session token.")

    @app.get("/api/health")
    def health() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/api/catalog")
    def catalog(
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        return pool.get(x_assaylink_session, clear_eviction=False).catalog_info()

    @app.post("/api/session/reset")
    def reset_session(
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        eng = pool.get(x_assaylink_session)
        eng.reset()
        return {"ok": True, "loaded": eng.catalog_info()["loaded"]}

    @app.get("/api/sample/{sample_name}")
    def get_sample(
        sample_name: str,
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> PlainTextResponse:
        _verify(x_assaylink_token)
        try:
            content = pool.get(x_assaylink_session).load_sample_text(sample_name)
            media = "application/json; charset=utf-8" if sample_name.endswith(".json") else "text/plain; charset=utf-8"
            return PlainTextResponse(content, media_type=media)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/spr/fit")
    def spr_fit(
        req: SprFitRequest,
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        try:
            return pool.get(x_assaylink_session).run_spr(
                text=req.text,
                filename=req.filename,
                sample_id=req.sample_id,
                association_start_s=req.association_start_s,
                dissociation_start_s=req.dissociation_start_s,
                response_unit=req.response_unit,
                rmax_overload_threshold=req.rmax_overload_threshold,
                theoretical_rmax=req.theoretical_rmax,
                model_selection=req.model_selection,
                is_demo=req.is_demo,
            )
        except SessionResetConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/thermal/fit")
    def thermal_fit(
        req: ThermalFitRequest,
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        try:
            return pool.get(x_assaylink_session).run_thermal(
                text=req.text,
                filename=req.filename,
                reference_sample_id=req.reference_sample_id,
                onset_fraction=req.onset_fraction,
                model_selection=req.model_selection,
                is_demo=req.is_demo,
            )
        except SessionResetConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/dose-response/fit")
    def dose_response_fit(
        req: DoseResponseFitRequest,
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        try:
            return pool.get(x_assaylink_session).run_dose_response(
                text=req.text,
                filename=req.filename,
                mode=req.mode,
                fdr_alpha=req.fdr_alpha,
                is_demo=req.is_demo,
            )
        except SessionResetConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sec/fit")
    def sec_fit(
        req: SecFitRequest,
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        try:
            return pool.get(x_assaylink_session).run_sec(
                text=req.text,
                filename=req.filename,
                monomer_target_x=req.monomer_target_x,
                void_volume_x=req.void_volume_x,
                salt_cutoff_x=req.salt_cutoff_x,
                baseline_mode=req.baseline_mode,
                deconvolution_mode=req.deconvolution_mode,
                is_demo=req.is_demo,
            )
        except SessionResetConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sec/refit")
    def sec_refit(
        req: SecRefitRequest,
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        try:
            return pool.get(x_assaylink_session, require_active=True).refit_sec(
                baseline_mode=req.baseline_mode,
                deconvolution_mode=req.deconvolution_mode,
                monomer_target_x=req.monomer_target_x,
                void_volume_x=req.void_volume_x,
                salt_cutoff_x=req.salt_cutoff_x,
                clear_monomer_target=req.clear_monomer_target,
                clear_void_volume=req.clear_void_volume,
                clear_salt_cutoff=req.clear_salt_cutoff,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/dossier/build")
    def dossier_build(
        req: DossierBuildRequest,
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        try:
            return pool.get(x_assaylink_session, require_active=True).build_biophysical_dossier_in_memory(
                sample_id=req.sample_id,
                title=req.title,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/spr/refit")
    def spr_refit(
        req: SprRefitRequest,
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        try:
            return pool.get(x_assaylink_session, require_active=True).refit_spr(
                model_selection=req.model_selection, sample_id=req.sample_id
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/thermal/refit")
    def thermal_refit(
        req: ThermalRefitRequest,
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        try:
            return pool.get(x_assaylink_session, require_active=True).refit_thermal(model_selection=req.model_selection)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/dose-response/refit")
    def dose_response_refit(
        req: DoseResponseRefitRequest,
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        try:
            return pool.get(x_assaylink_session, require_active=True).refit_dose_response(
                mode=req.mode, fdr_alpha=req.fdr_alpha
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/upload")
    async def upload_file(
        modality: Literal["spr", "thermal", "dose_response", "sec", "plate_map"] = Form(...),
        model_selection: str | None = Form(default=None),
        mode: Literal["auto", "inhibition", "activation"] = Form(default="auto"),
        baseline_mode: Literal["asls", "linear"] = Form(default="asls"),
        deconvolution_mode: Literal["auto", "emg", "gaussian", "perpendicular"] = Form(default="auto"),
        monomer_target_x: float | None = Form(default=None),
        void_volume_x: float | None = Form(default=None),
        salt_cutoff_x: float | None = Form(default=None),
        file: UploadFile = File(...),
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        fname = file.filename or "upload.csv"
        try:
            check_legal_instrument_extension(fname)
            suffix = Path(fname).suffix.lower()
            if suffix not in LEGAL_DATA_SUFFIXES:
                raise ValueError(
                    f"Unsupported upload extension `{suffix or '<none>'}`. Allowed open formats: {', '.join(sorted(LEGAL_DATA_SUFFIXES))}."
                )
            _check_finite_opt(monomer_target_x)
            _check_finite_opt(void_volume_x)
            _check_finite_opt(salt_cutoff_x)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 50 MB local limit.")
        eng = pool.get(x_assaylink_session)
        try:
            if modality == "spr":
                spr_sel: Literal["auto", "1to1", "mtl", "two_state"] = "auto"
                if model_selection in (None, "", "auto"):
                    spr_sel = "auto"
                elif model_selection == "1to1":
                    spr_sel = "1to1"
                elif model_selection == "mtl":
                    spr_sel = "mtl"
                elif model_selection == "two_state":
                    spr_sel = "two_state"
                else:
                    raise ValueError(f"Invalid SPR model_selection `{model_selection}`.")
                return eng.run_spr(raw_bytes=raw, filename=fname, model_selection=spr_sel, is_demo=False)
            if modality == "thermal":
                dsf_sel: Literal["auto", "single", "dual"] = "auto"
                if model_selection in (None, "", "auto"):
                    dsf_sel = "auto"
                elif model_selection == "single":
                    dsf_sel = "single"
                elif model_selection == "dual":
                    dsf_sel = "dual"
                else:
                    raise ValueError(f"Invalid thermal model_selection `{model_selection}`.")
                return eng.run_thermal(raw_bytes=raw, filename=fname, model_selection=dsf_sel, is_demo=False)
            if modality == "dose_response":
                return eng.run_dose_response(raw_bytes=raw, filename=fname, mode=mode, is_demo=False)
            if modality == "sec":
                return eng.run_sec(
                    raw_bytes=raw,
                    filename=fname,
                    monomer_target_x=monomer_target_x,
                    void_volume_x=void_volume_x,
                    salt_cutoff_x=salt_cutoff_x,
                    baseline_mode=baseline_mode,
                    deconvolution_mode=deconvolution_mode,
                    is_demo=False,
                )
            if modality == "plate_map":
                return eng.load_plate_map(raw.decode("utf-8-sig"), allow_path=False, is_demo=False)
            raise ValueError(f"Unknown upload modality `{modality}`.")
        except SessionResetConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/bridge/plate-map")
    def bridge_plate_map(
        req: PlateMapImportRequest,
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        try:
            return pool.get(x_assaylink_session).load_plate_map(req.payload, allow_path=False, is_demo=req.is_demo)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/bridge/package")
    def bridge_package(
        req: BridgeBuildRequest,
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_assaylink_token)
        try:
            return pool.get(x_assaylink_session).build_bridge_package_in_memory(
                calibration_metric=req.calibration_metric
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/export/svg")
    def export_svg(
        req: SvgExportRequest,
        x_assaylink_token: str | None = Header(default=None),
        x_assaylink_session: str | None = Header(default=None),
    ) -> dict[str, str]:
        _verify(x_assaylink_token)
        try:
            svg = pool.get(x_assaylink_session).render_svg(
                modality=req.modality,
                sample_id=req.sample_id,
                title=req.title,
            )
            return {"svg": svg}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    assets_dir = STATIC_UI_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    def _read_static_meta_file(filename: str, media_type: str) -> Response:
        target = STATIC_UI_DIR / filename
        if not target.is_file():
            return PlainTextResponse(
                "Static resource not available.",
                status_code=404,
                media_type="text/plain; charset=utf-8",
            )
        return Response(content=target.read_bytes(), media_type=media_type)

    @app.get("/robots.txt")
    def robots_txt() -> Response:
        return _read_static_meta_file("robots.txt", "text/plain; charset=utf-8")

    @app.get("/sitemap.xml")
    def sitemap_xml() -> Response:
        return _read_static_meta_file("sitemap.xml", "application/xml; charset=utf-8")

    @app.get("/llms.txt")
    def llms_txt() -> Response:
        return _read_static_meta_file("llms.txt", "text/plain; charset=utf-8")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        index_file = STATIC_UI_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse(
                "<html><body><h2>AssayLink frontend not built yet.</h2><p>Run <code>npm run build</code> inside <code>web/</code>.</p></body></html>",
                status_code=503,
            )
        raw_html = index_file.read_text(encoding="utf-8")
        safe_tok = html.escape(token, quote=True)
        meta = f'<meta name="assaylink-token" content="{safe_tok}" />'
        return HTMLResponse(raw_html.replace("</head>", f"  {meta}\n  </head>", 1))

    return app
