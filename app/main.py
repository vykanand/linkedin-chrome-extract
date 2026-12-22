"""FastAPI application entrypoint."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api import routes
from app.core.config import get_settings

settings = get_settings()

# Allow all origins for the extension's popup fetch (the extension runs in its own context).
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Production-grade HTML DOM scraper: selectolax DOM pruning + "
        "vLLM ReaderLM-v2 / NuExtract-1.5 with guided JSON decoding and "
        "Pydantic post-validation."
    ),
    debug=settings.DEBUG,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

app.include_router(routes.router, prefix="/api/v1")


@app.get("/health", include_in_schema=False)
async def health_root() -> dict[str, str]:
    """Root-level health alias (external monitors often poll /health)."""
    return {"status": "ok"}


@app.on_event("shutdown")
async def _shutdown() -> None:
    service = routes._service
    if service is not None:
        await service.close()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
