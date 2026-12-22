"""Local on-demand extraction: NuExtract-1.5 (JSON) and ReaderLM-v2 (Markdown).

Pipeline (json mode):
    prune -> clean semantic text -> chunk -> NuExtract per chunk -> merge ->
    nullify empty markers -> Pydantic validate -> rules guardrail -> result.

NuExtract expects clean text rather than noisy ``div`` soup, so the pruned
document is converted to the a11y-like semantic text view before chunking.
Models download from HuggingFace on first use and load on demand (see
``app.models.manager``); only one LLM stays in VRAM at a time.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from app.core.config import get_settings
from app.dom.pruner import prune_html
from app.dom.semantic import accessibility_text
from app.models.manager import get_model_manager
from app.models.templates import json_schema_to_nuextract_template, nullify_empty
from app.schemas.extraction import ExtractionResult, model_from_json_schema
from app.services.extractor import ExtractionService
from app.services.rules import collect_enrichment, fill_missing

NUEXTRACT_MODEL_LABEL = "nuextract-1.5-local"
READER_MODEL_LABEL = "readerlm-v2-local"


def split_text(text: str, max_chars: int) -> list[str]:
    """Split text into <= max_chars chunks on line boundaries."""
    chunks: list[str] = []
    buf = ""
    for line in text.splitlines():
        if len(buf) + len(line) + 1 > max_chars and buf:
            chunks.append(buf)
            buf = line
        else:
            buf = f"{buf}\n{line}" if buf else line
    if buf:
        chunks.append(buf)
    return chunks


class LocalExtractionService:
    def __init__(self, manager=None) -> None:
        self.settings = get_settings()
        self.manager = manager or get_model_manager()
        # Reuse the vLLM service's merge/finalize helpers (same Stage 3 logic).
        self._base = ExtractionService()

    # ------------------------------------------------------------------ json mode
    async def extract(
        self,
        html: str,
        schema: type[BaseModel] | dict[str, Any] | None = None,
        many: bool = False,
        keep_main_only: bool = True,
    ) -> ExtractionResult:
        warnings: list[str] = []

        if len(html) > self.settings.MAX_HTML_CHARS:
            html = html[: self.settings.MAX_HTML_CHARS]
            warnings.append("input_truncated")

        pruned = prune_html(html, keep_main_only=keep_main_only)
        if not pruned.strip():
            return ExtractionResult(
                data=None,
                confidence=0.0,
                model_used="none",
                chunks_processed=0,
                output_format="json",
                warnings=["empty_after_pruning"] + warnings,
            )

        enrichment = collect_enrichment(pruned, (self.settings.PHONE_DEFAULT_CC or None))

        # Resolve schema (same semantics as the vLLM path).
        schema_dict: dict[str, Any] | None = None
        pydantic_model: type[BaseModel] | None = None
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            pydantic_model = schema
            schema_dict = schema.model_json_schema()
        elif isinstance(schema, dict):
            schema_dict = schema
            try:
                pydantic_model = model_from_json_schema(schema_dict)
            except Exception as exc:
                warnings.append(f"schema_model_build_error:{exc!s}")
        else:
            return ExtractionResult(
                data=None,
                confidence=0.0,
                model_used="none",
                chunks_processed=0,
                output_format="json",
                warnings=["json_mode_requires_schema"] + warnings,
            )

        # Clean semantic text -> chunks (NuExtract prefers text over div soup).
        text = accessibility_text(pruned)
        chunks = split_text(text, self.settings.LOCAL_CHUNK_CHARS)
        truncated = False
        if len(chunks) > self.settings.LOCAL_MAX_CHUNKS:
            chunks = chunks[: self.settings.LOCAL_MAX_CHUNKS]
            truncated = True
        if truncated:
            warnings.append("chunks_truncated")
        if not chunks:
            return ExtractionResult(
                data=None,
                confidence=0.0,
                model_used="none",
                chunks_processed=0,
                output_format="json",
                warnings=["no_chunks"] + warnings,
            )

        template = json_schema_to_nuextract_template(schema_dict)
        raw_texts: list[str] = []
        for chunk in chunks:
            try:
                raw = await self.manager.run_nuextract(chunk, template)
            except Exception as exc:
                warnings.append(f"nuextract_error:{exc!s}")
                break
            if raw:
                raw_texts.append(raw)

        merged = self._base._merge_json(raw_texts, many=many)
        merged = nullify_empty(merged)

        # Deterministic guardrail: fill fields NuExtract left null/empty.
        rules_evidence: dict[str, Any] = {}
        if isinstance(merged, dict):
            try:
                fill_missing(
                    merged,
                    pruned,
                    schema_dict,
                    warnings,
                    evidence=rules_evidence,
                    country_cc=(self.settings.PHONE_DEFAULT_CC or None),
                )
            except Exception:
                pass

        return self._base._finalize_json(
            merged=merged,
            pydantic_model=pydantic_model,
            output_format="json",
            model_used=NUEXTRACT_MODEL_LABEL,
            chunks_processed=len(chunks),
            warnings=warnings,
            evidence=rules_evidence or None,
            enrichment=enrichment,
        )

    # ------------------------------------------------------------------ markdown mode
    async def to_markdown(
        self,
        html: str,
        keep_main_only: bool = True,
        instruction: str | None = None,
    ) -> ExtractionResult:
        warnings: list[str] = []
        pruned = prune_html(html, keep_main_only=keep_main_only)
        if not pruned.strip():
            return ExtractionResult(
                data=None,
                confidence=0.0,
                model_used="none",
                chunks_processed=0,
                output_format="markdown",
                warnings=["empty_after_pruning"],
            )
        try:
            markdown = await self.manager.run_reader(pruned, instruction)
        except Exception as exc:
            return ExtractionResult(
                data=None,
                confidence=0.0,
                model_used="none",
                chunks_processed=1,
                output_format="markdown",
                warnings=[f"reader_error:{exc!s}"],
            )
        return ExtractionResult(
            data=markdown or None,
            confidence=1.0 if markdown else 0.0,
            model_used=READER_MODEL_LABEL,
            chunks_processed=1,
            output_format="markdown",
            warnings=warnings,
        )

    async def close(self) -> None:
        await self._base.close()