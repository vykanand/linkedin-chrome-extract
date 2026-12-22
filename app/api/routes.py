"""FastAPI routes for the DOM scraper."""

from __future__ import annotations

import datetime
import httpx
import os
from typing import Any

from fastapi import APIRouter, Body, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import get_settings
from app.models.manager import ALL_MODELS, get_model_manager
from app.services.extractor import ExtractionService

router = APIRouter()

# Module-level services (created lazily on first request to avoid startup failure
# when vLLM is not yet reachable; MOCK_LLM can be set to test offline).
_service: ExtractionService | None = None
_local_service: Any = None
_enrichment_service: Any = None


def _get_service() -> ExtractionService:
    global _service
    if _service is None:
        _service = ExtractionService()
    return _service


def _get_local_service():
    global _local_service
    if _local_service is None:
        from app.services.local_extractor import LocalExtractionService

        _local_service = LocalExtractionService()
    return _local_service


def _get_enrichment_service():
    global _enrichment_service
    if _enrichment_service is None:
        from app.services.enrichment import EnrichmentService

        _enrichment_service = EnrichmentService()
    return _enrichment_service


def _dump_html(html: str) -> str:
    """Save *html* to app/html_dumps/<YYYY-MM-DD_HHMMSS>.html."""
    today = datetime.date.today().isoformat()
    ts = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    outdir = "app/html_dumps"
    os.makedirs(outdir, exist_ok=True)
    path = f"{outdir}/{today}_{ts}.html"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return path


class ExtractRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    html: str = Field(..., description="Raw page HTML to extract from.")
    output_format: str = Field(
        "markdown",
        description="'markdown' (ReaderLM-v2) or 'json' (NuExtract-1.5).",
    )
    # Aliased to "schema" for API compatibility; renamed to avoid shadowing
    # BaseModel.schema and the protected "model_" namespace.
    json_schema: dict[str, Any] | None = Field(
        None,
        alias="schema",
        description="JSON Schema for guided decoding (required for json mode). "
        "Can also be produced from a Pydantic model via model_json_schema().",
    )
    many: bool = Field(
        False,
        description="If True, treat each semantic chunk as a separate record "
        "(repeating cards / table rows) and return a list.",
    )
    keep_main_only: bool = Field(
        False,
        description="If True, prune down to <main>/<article> before chunking.",
    )
    url: str | None = Field(
        None,
        description="If provided, fetch this URL first and extract from its HTML.",
    )
    backend: str = Field(
        "auto",
        description="Extraction backend: 'auto' (MOCK_LLM -> deterministic rules, "
        "else vLLM), 'local' (on-demand NuExtract-1.5 / ReaderLM-v2 via "
        "transformers + bitsandbytes), 'vllm' (force the vLLM endpoint), "
        "'rules' (deterministic only, no model).",
    )
    follow_website: bool = Field(
        True,
        description="If True and the profile links a website, fetch it (+ its "
        "Contact page) and fill any missing email/phone from it. Website-derived "
        "contacts are tagged source_section='website', reliability='medium'. "
        "Network failures are non-fatal.",
    )


class ExtractResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    data: Any
    confidence: float
    model_used: str
    chunks_processed: int
    output_format: str
    warnings: list[str]
    evidence: dict[str, Any] | None = None
    enrichment: dict[str, Any] | None = None


@router.post(
    "/extract",
    response_model=ExtractResponse,
    summary="Extract structured data from HTML",
)
async def extract(req: ExtractRequest = Body(...)) -> ExtractResponse:
    service = _get_service()

    html = req.html

    # ------------------------------ DEBUG: dump raw HTML ------------------------------
    _dump_html(html)
    # ---------------------------------------------------------------

    if req.url:
        try:
            async with httpx.AsyncClient(
                timeout=30.0,
                headers={"User-Agent": "DOMScraper/1.0 (+https://example.com/bot)"},
            ) as http_client:
                resp = await http_client.get(req.url)
                resp.raise_for_status()
                html = resp.text
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to fetch url: {exc!s}",
            )

    backend = (req.backend or "auto").lower()
    settings = get_settings()

    try:
        if backend == "local":
            if not settings.LOCAL_MODELS_ENABLED:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="LOCAL_MODELS_ENABLED=false",
                )
            local = _get_local_service()
            if req.output_format == "markdown":
                result = await local.to_markdown(
                    html, keep_main_only=req.keep_main_only
                )
            else:
                result = await local.extract(
                    html,
                    schema=req.json_schema,
                    many=req.many,
                    keep_main_only=req.keep_main_only,
                )
        elif backend == "rules":
            result = await service.extract_rules(
                html=html,
                output_format=req.output_format,
                schema=req.json_schema,
                many=req.many,
                keep_main_only=req.keep_main_only,
            )
        else:  # "auto" | "vllm" — existing vLLM/rules pipeline
            result = await service.extract(
                html=html,
                output_format=req.output_format,
                schema=req.json_schema,
                many=req.many,
                keep_main_only=req.keep_main_only,
            )
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - service path
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Extraction failed: {exc!s}",
        )

    # Optional website enrichment: fetch the person's linked website (+ its
    # Contact page) and fill any missing email/phone. Best-effort — a network
    # failure never breaks the profile-derived result.
    if req.follow_website and req.output_format == "json":
        try:
            result = await service.attach_website_contacts(html, result)
        except Exception:
            pass

    return ExtractResponse(
        data=result.data,
        confidence=result.confidence,
        model_used=result.model_used,
        chunks_processed=result.chunks_processed,
        output_format=result.output_format,
        warnings=result.warnings,
        evidence=result.evidence,
        enrichment=result.enrichment,
    )


@router.get("/health", summary="Health check")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/models", summary="Configured models")
async def models() -> dict[str, str]:
    settings = _get_service().settings
    return {
        "reader": settings.READER_MODEL,
        "nuextract": settings.NUEXTRACT_MODEL,
        "fallback": settings.FALLBACK_MODEL,
        "vllm_base_url": settings.VLLM_BASE_URL,
    }


# ------------------------------------------------------------------ enrichment
class EnrichRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    html: str = Field(..., description="Raw page HTML to enrich.")
    labels: list[str] | None = Field(
        None,
        description="GLiNER entity labels (zero-shot, free-form). Defaults to a "
        "business set: person, organization, location, date, job_title, company, "
        "product, price, skill, email, phone, event.",
    )
    threshold: float = Field(
        0.4, ge=0.0, le=1.0, description="Minimum entity confidence."
    )
    keep_main_only: bool = Field(
        True, description="Prune to <main>/<article> before NER."
    )


@router.post("/enrich", summary="Enrich a page with named entities + contacts")
async def enrich(req: EnrichRequest = Body(...)) -> dict[str, Any]:
    """GLiNER zero-shot NER + deterministic contact extraction (emails/phones/urls)."""
    if not get_settings().LOCAL_MODELS_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="LOCAL_MODELS_ENABLED=false",
        )
    try:
        return await _get_enrichment_service().enrich(
            html=req.html,
            labels=req.labels,
            threshold=req.threshold,
            keep_main_only=req.keep_main_only,
        )
    except Exception as exc:  # pragma: no cover - service path
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Enrichment failed: {exc!s}",
        )


# ------------------------------------------------------------------ local model management
class ModelActionRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model: str | None = Field(
        None, description="'gliner' | 'nuextract' | 'reader' | 'all' (default)."
    )


def _resolve_model_names(value: str | None) -> list[str]:
    name = (value or "all").lower()
    if name == "all":
        return list(ALL_MODELS)
    if name not in ALL_MODELS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"unknown model {value!r}; expected one of {list(ALL_MODELS)} or 'all'",
        )
    return [name]


@router.get("/models/status", summary="Local on-demand model status")
async def models_status() -> dict[str, Any]:
    return get_model_manager().status()


@router.post(
    "/models/load",
    summary="Load a local model on demand (downloads from HuggingFace on first use)",
)
async def models_load(req: ModelActionRequest = Body(default=ModelActionRequest())) -> dict[str, Any]:
    if not get_settings().LOCAL_MODELS_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="LOCAL_MODELS_ENABLED=false",
        )
    names = _resolve_model_names(req.model)
    manager = get_model_manager()
    results: dict[str, str] = {}
    for name in names:
        try:
            await manager.ensure(name)
            results[name] = "loaded"
        except Exception as exc:
            results[name] = f"error: {exc!s}"
    return {"models": results, "status": manager.status()}


@router.post("/models/unload", summary="Unload local models (frees VRAM)")
async def models_unload(req: ModelActionRequest = Body(default=ModelActionRequest())) -> dict[str, Any]:
    names = _resolve_model_names(req.model)
    manager = get_model_manager()
    results: dict[str, str] = {}
    for name in names:
        try:
            await manager.unload(name)
            results[name] = "unloaded"
        except Exception as exc:
            results[name] = f"error: {exc!s}"
    return {"models": results, "status": manager.status()}
