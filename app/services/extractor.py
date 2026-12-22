"""Stage 2+3 orchestration: prune -> chunk -> vLLM -> validate -> fallback."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel

from app.core.config import get_settings
from app.dom.chunker import chunk_html
from app.dom.semantic import accessibility_text
from app.dom.pruner import prune_html
from app.llm.client import VLLMClient
from app.llm.prompts import (
    NUEXTRACT_SYSTEM_PROMPT,
    READER_SYSTEM_PROMPT,
    build_user_prompt,
)
from app.schemas.extraction import ExtractionResult, model_from_json_schema
from app.services.rules import (
    collect_enrichment,
    deterministic_extract,
    deterministic_extract_with_evidence,
    fill_missing,
)
from app.validators.field import validate_instance

_MARKDOWN_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S | re.I)

# Label used when the deterministic rule-based extractor produces the result
# (offline MOCK_LLM mode, or vLLM unavailable).
DETERMINISTIC_MODEL = "deterministic-rules"


class ExtractionService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = VLLMClient()

    async def extract(
        self,
        html: str,
        output_format: str = "markdown",
        schema: type[BaseModel] | dict[str, Any] | None = None,
        many: bool = False,
        keep_main_only: bool = False,
    ) -> ExtractionResult:
        """Run the full hybrid pipeline on one HTML document.

        Args:
            html: Raw page HTML.
            output_format: "markdown" (ReaderLM-v2) or "json" (NuExtract-1.5).
            schema: Pydantic model or JSON Schema dict (required for json mode).
            many: If True, treat each semantic chunk as a separate record
                  (e.g. repeating product cards) and return a list.
            keep_main_only: If True, only keep <main>/<article> before chunking.
        """
        warnings: list[str] = []

        # Hard cap on raw input to avoid pathological payloads.
        if len(html) > self.settings.MAX_HTML_CHARS:
            html = html[: self.settings.MAX_HTML_CHARS]
            warnings.append("input_truncated")

        # ------------------------------------------------------------------ Stage 1
        pruned = prune_html(html, keep_main_only=keep_main_only)
        if not pruned.strip():
            return ExtractionResult(
                data=None,
                confidence=0.0,
                model_used="none",
                chunks_processed=0,
                output_format=output_format,
                warnings=["empty_after_pruning"] + warnings,
            )

        # Model-free enrichment bundle (json mode): Experience-section entries
        # + every contact detail found on the page.
        enrichment = (
            collect_enrichment(pruned, (self.settings.PHONE_DEFAULT_CC or None))
            if output_format == "json"
            else None
        )

        # ------------------------------------------------------------------ Stage 2 (chunking)
        # Semantic chunking by default (no fragile CSS class selectors).
        # Optional INPUT_MODE="semantic_text" feeds an a11y-like text view instead.
        if self.settings.INPUT_MODE == "semantic_text":
            content = accessibility_text(pruned)
            chunks = [content] if content.strip() else []
        else:
            chunks = chunk_html(
                pruned,
                max_chars=self.settings.MAX_CHUNK_CHARS,
                many=many,
            )
        if not chunks:
            return ExtractionResult(
                data=None,
                confidence=0.0,
                model_used="none",
                chunks_processed=0,
                output_format=output_format,
                warnings=["no_chunks"] + warnings,
            )

        # Resolve schema for guided decoding.
        schema_dict: dict[str, Any] | None = None
        pydantic_model: type[BaseModel] | None = None
        if output_format == "json":
            if isinstance(schema, type) and issubclass(schema, BaseModel):
                pydantic_model = schema
                schema_dict = schema.model_json_schema()
            elif isinstance(schema, dict):
                schema_dict = schema
                # Build a Pydantic model from the client's dict schema so that
                # Stage 3 validation, confidence scoring and the fallback
                # guardrail also apply to client-provided schemas.
                try:
                    pydantic_model = model_from_json_schema(schema_dict)
                except Exception as exc:
                    warnings.append(f"schema_model_build_error:{exc!s}")
            else:
                return ExtractionResult(
                    data=None,
                    confidence=0.0,
                    model_used="none",
                    chunks_processed=len(chunks),
                    output_format=output_format,
                    warnings=["json_mode_requires_schema"] + warnings,
                )

        # ------------------------------------------------------------------ Stage 2 (inference) over chunks
        model_name = self.settings.NUEXTRACT_MODEL if output_format == "json" else self.settings.READER_MODEL
        system_prompt = (
            NUEXTRACT_SYSTEM_PROMPT if output_format == "json" else READER_SYSTEM_PROMPT
        )

        # Offline mode (MOCK_LLM=true): deterministic rule-based extraction over
        # the whole pruned document — no network required, and it returns real
        # values (emails, phone, title/company heuristics) instead of nulls.
        if self.settings.MOCK_LLM and output_format == "json":
            rules_data, rules_evidence = deterministic_extract_with_evidence(
                pruned, schema_dict, (self.settings.PHONE_DEFAULT_CC or None)
            )
            return self._finalize_json(
                merged=rules_data,
                pydantic_model=pydantic_model,
                output_format=output_format,
                model_used=DETERMINISTIC_MODEL,
                chunks_processed=len(chunks),
                warnings=warnings + ["mock_mode:deterministic_rules"],
                evidence=rules_evidence or None,
                enrichment=enrichment,
            )

        llm_unavailable = False
        chunk_texts: list[str] = []
        for chunk in chunks:
            user_prompt = build_user_prompt(chunk, schema_dict)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            if self.settings.MOCK_LLM:
                text = self._mock_response(output_format, chunk, schema_dict)
            else:
                try:
                    text = await self.client.chat(
                        messages=messages,
                        model=model_name,
                        temperature=0.0,
                        max_tokens=4096,
                        guided_json=schema_dict if output_format == "json" else None,
                    )
                except Exception as exc:  # pragma: no cover - network path
                    # vLLM unreachable: stop hammering it per chunk; fall back
                    # to deterministic extraction once, with a clear warning.
                    warnings.append(f"llm_error:{exc!s}")
                    llm_unavailable = True
                    break

            chunk_texts.append(self._strip_fences(text))

        # ------------------------------------------------------------------ Merge chunk outputs
        merged: Any
        model_used = model_name
        if llm_unavailable and output_format == "json":
            merged = deterministic_extract(pruned, schema_dict)
            model_used = DETERMINISTIC_MODEL
            warnings.append("llm_unavailable_rules_fallback")
        elif output_format == "json":
            merged = self._merge_json(chunk_texts, many=many)
        else:
            merged = "\n\n---\n\n".join(t for t in chunk_texts if t)

        # ------------------------------------------------------------------ Stage 3 (validation / confidence)
        rules_evidence: dict[str, Any] = {}
        if output_format == "json" and isinstance(merged, dict):
            # Deterministic guardrail: fill fields the model left null with
            # regex/structure-based values (never overwrite real values).
            try:
                fill_missing(
                    merged,
                    pruned,
                    schema_dict,
                    warnings,
                    evidence=rules_evidence,
                    country_cc=(self.settings.PHONE_DEFAULT_CC or None),
                )
            except Exception:  # guardrail must never break the request
                pass

        if output_format == "json":
            result = self._finalize_json(
                merged=merged,
                pydantic_model=pydantic_model,
                output_format=output_format,
                model_used=model_used,
                chunks_processed=len(chunks),
                warnings=warnings,
                evidence=rules_evidence or None,
                enrichment=enrichment,
            )
            # Fallback guardrail: low-confidence extractions are retried with
            # the larger FALLBACK_MODEL. Skipped in mock mode or when the LLM
            # was already unreachable (the deterministic result stands).
            if (
                self.settings.ENABLE_FALLBACK
                and result.confidence < self.settings.MIN_CONFIDENCE
                and not self.settings.MOCK_LLM
                and not llm_unavailable
            ):
                result = await self._run_fallback(
                    base=result,
                    system_prompt=system_prompt,
                    schema_dict=schema_dict,
                    pydantic_model=pydantic_model,
                    pruned=pruned,
                    chunks_processed=len(chunks),
                )
            return result

        result = ExtractionResult(
            data=merged,
            confidence=1.0 if merged else 0.0,
            model_used=model_used,
            chunks_processed=len(chunks),
            output_format=output_format,
            warnings=warnings,
        )
        if (
            self.settings.ENABLE_FALLBACK
            and not merged
            and not self.settings.MOCK_LLM
            and not llm_unavailable
        ):
            # Markdown mode: retry empty extractions with the fallback model.
            try:
                fallback_text = await self.client.chat(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": build_user_prompt(pruned, schema_dict)},
                    ],
                    model=self.settings.FALLBACK_MODEL,
                    temperature=0.0,
                    max_tokens=4096,
                )
                fallback_text = self._strip_fences(fallback_text)
                if fallback_text.strip():
                    result = ExtractionResult(
                        data=fallback_text,
                        confidence=1.0,
                        model_used=self.settings.FALLBACK_MODEL,
                        chunks_processed=len(chunks),
                        output_format=output_format,
                        warnings=warnings + ["fallback_used"],
                    )
            except Exception as exc:  # pragma: no cover - network path
                result.warnings.append(f"fallback_error:{exc!s}")
        return result

    async def extract_rules(
        self,
        html: str,
        output_format: str = "json",
        schema: type[BaseModel] | dict[str, Any] | None = None,
        many: bool = False,
        keep_main_only: bool = False,
    ) -> ExtractionResult:
        """Deterministic rule-based extraction only — no model involved."""
        from app.services.rules import visible_text

        warnings: list[str] = ["rules_mode"]
        pruned = prune_html(html, keep_main_only=keep_main_only)
        if not pruned.strip():
            return ExtractionResult(
                data=None,
                confidence=0.0,
                model_used="none",
                chunks_processed=0,
                output_format=output_format,
                warnings=["empty_after_pruning"] + warnings,
            )

        if output_format != "json":
            text = visible_text(pruned)
            return ExtractionResult(
                data=text or None,
                confidence=1.0 if text else 0.0,
                model_used=DETERMINISTIC_MODEL,
                chunks_processed=1,
                output_format=output_format,
                warnings=warnings + ["rules_mode_text_fallback"],
            )

        if isinstance(schema, type) and issubclass(schema, BaseModel):
            pydantic_model: type[BaseModel] | None = schema
            schema_dict = schema.model_json_schema()
        elif isinstance(schema, dict):
            schema_dict = schema
            try:
                pydantic_model = model_from_json_schema(schema_dict)
            except Exception as exc:
                pydantic_model = None
                warnings.append(f"schema_model_build_error:{exc!s}")
        else:
            return ExtractionResult(
                data=None,
                confidence=0.0,
                model_used="none",
                chunks_processed=0,
                output_format=output_format,
                warnings=["json_mode_requires_schema"] + warnings,
            )

        data, evidence = deterministic_extract_with_evidence(
            pruned, schema_dict, (self.settings.PHONE_DEFAULT_CC or None)
        )
        return self._finalize_json(
            merged=data,
            pydantic_model=pydantic_model,
            output_format=output_format,
            model_used=DETERMINISTIC_MODEL,
            chunks_processed=1,
            warnings=warnings,
            evidence=evidence or None,
            enrichment=collect_enrichment(pruned, (self.settings.PHONE_DEFAULT_CC or None)),
        )

    async def attach_website_contacts(
        self,
        html: str,
        result: ExtractionResult,
        timeout: float = 8.0,
    ) -> ExtractionResult:
        """Fetch the person's linked website and fill contact gaps from it.

        LinkedIn members often link their own/company website, which publishes
        the contact email/phone in its header, footer, or Contact page. Website-
        derived values are tagged source_section='website', reliability='medium'
        (related to the person, but not their own LinkedIn-verified contact);
        existing higher-reliability values are never overwritten. Network
        failures are non-fatal — the profile-derived data stands.
        """
        from app.services.rules import (
            _resolve_phone_country,
            find_person_website,
            format_phone,
        )
        from app.services.website_enrichment import fetch_website_contacts

        enrichment = result.enrichment if isinstance(result.enrichment, dict) else {}
        website = find_person_website(html)
        if not website:
            enrichment["website"] = {"url": None, "error": "no_website_found"}
            result.enrichment = enrichment
            return result

        web = await fetch_website_contacts(website, timeout=timeout)
        enrichment["website"] = web
        result.enrichment = enrichment

        phone_cc, _ = _resolve_phone_country(html, self.settings.PHONE_DEFAULT_CC or None)
        data = result.data
        if isinstance(data, dict):
            evidence = dict(result.evidence) if isinstance(result.evidence, dict) else {}
            pages = ", ".join(web.get("pages_checked", [])) or web.get("url", "")
            # Only fill fields the profile extraction left null.
            if not data.get("email") and web.get("emails"):
                data["email"] = web["emails"][0]
                evidence["email"] = {
                    "method": "website_contact",
                    "source": web["url"],
                    "source_section": "website",
                    "reliability": "medium",
                    "context": pages,
                }
            if not data.get("phone") and web.get("phones"):
                data["phone"] = format_phone(web["phones"][0], phone_cc)
                evidence["phone"] = {
                    "method": "website_contact",
                    "source": web["url"],
                    "source_section": "website",
                    "reliability": "medium",
                    "context": pages,
                    "raw": web["phones"][0],
                }
            result.evidence = evidence
        return result

    async def _run_fallback(
        self,
        *,
        base: ExtractionResult,
        system_prompt: str,
        schema_dict: dict[str, Any] | None,
        pydantic_model: type[BaseModel] | None,
        pruned: str,
        chunks_processed: int,
    ) -> ExtractionResult:
        """Retry a low-confidence JSON extraction with the larger FALLBACK_MODEL."""
        try:
            fallback_text = await self.client.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": build_user_prompt(pruned, schema_dict)},
                ],
                model=self.settings.FALLBACK_MODEL,
                temperature=0.0,
                max_tokens=4096,
                guided_json=schema_dict,
            )
        except Exception as exc:  # pragma: no cover - network path
            base.warnings.append(f"fallback_error:{exc!s}")
            return base

        try:
            fb = json.loads(self._strip_fences(fallback_text))
        except json.JSONDecodeError:
            base.warnings.append("fallback_failed")
            return base

        fb_result = self._finalize_json(
            merged=fb,
            pydantic_model=pydantic_model,
            output_format="json",
            model_used=self.settings.FALLBACK_MODEL,
            chunks_processed=chunks_processed,
            warnings=[],
        )
        if fb_result.confidence >= base.confidence:
            fb_result.warnings = list(base.warnings) + fb_result.warnings + ["fallback_used"]
            return fb_result
        return base

    # ------------------------------------------------------------------ json finalize
    def _finalize_json(
        self,
        merged: Any,
        pydantic_model: type[BaseModel] | None,
        output_format: str,
        model_used: str,
        chunks_processed: int,
        warnings: list[str],
        evidence: dict[str, Any] | None = None,
        enrichment: dict[str, Any] | None = None,
    ) -> ExtractionResult:
        """Stage 3 for json mode: Pydantic-validate, score confidence, build result."""
        warnings = list(warnings)
        confidence = 1.0
        cleaned_data: Any = merged

        if merged is None:
            confidence = 0.0
            warnings.append("json_output_empty")
        elif pydantic_model is not None:
            try:
                if isinstance(merged, list):
                    parsed = [pydantic_model.model_validate(item) for item in merged]
                    cleaned = [p.model_dump(exclude_none=False) for p in parsed]
                    per_item_confs: list[float] = []
                    all_issues: list[str] = []
                    for p in parsed:
                        _c_data, c_conf, c_issues = validate_instance(p)
                        per_item_confs.append(c_conf)
                        all_issues.extend(c_issues)
                    confidence = (
                        round(sum(per_item_confs) / len(per_item_confs), 4)
                        if per_item_confs
                        else 0.0
                    )
                    cleaned_data = cleaned
                    warnings.extend(all_issues)
                elif isinstance(merged, dict):
                    instance = pydantic_model.model_validate(merged)
                    cleaned, confidence, issues = validate_instance(instance)
                    cleaned_data = cleaned
                    warnings.extend(issues)
                else:
                    confidence = 0.0
                    warnings.append("json_output_not_object")
            except Exception as exc:  # pragma: no cover - validation path
                confidence = 0.0
                warnings.append(f"validation_error:{exc!s}")

        return ExtractionResult(
            data=cleaned_data,
            confidence=confidence,
            model_used=model_used,
            chunks_processed=chunks_processed,
            output_format=output_format,
            warnings=warnings,
            evidence=evidence,
            enrichment=enrichment,
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _strip_fences(text: str) -> str:
        return _MARKDOWN_FENCE_RE.sub("", text).strip()

    @staticmethod
    def _merge_json(chunk_texts: list[str], many: bool) -> Any:
        parsed: list[Any] = []
        for text in chunk_texts:
            if not text:
                continue
            try:
                parsed.append(json.loads(text))
            except json.JSONDecodeError:
                # Try to salvage a JSON object from inside the text.
                match = re.search(r"\{.*\}", text, re.S)
                if match:
                    try:
                        parsed.append(json.loads(match.group(0)))
                    except json.JSONDecodeError:
                        continue

        if not parsed:
            return None

        if many:
            return parsed

        # Merge multiple single-object chunks into one object.
        # Keep every key (including nulls) so required fields still appear as null.
        merged: dict[str, Any] = {}
        for obj in parsed:
            if not isinstance(obj, dict):
                continue
            for key, value in obj.items():
                existing = merged.get(key)
                if key not in merged:
                    # First time we see this key -> store as-is (even if None).
                    merged[key] = value
                elif existing is None and value is not None:
                    # Previous null, now we have a real value -> upgrade.
                    merged[key] = value
                elif existing is not None and value is None:
                    # Previous real value, now null -> keep the real value.
                    continue
                elif isinstance(existing, list) and isinstance(value, list):
                    merged[key] = existing + value
                elif existing != value:
                    # Conflicting values: keep the more informative one instead
                    # of promoting to a list, so the result stays conformant to
                    # the scalar (string|null) schema types.
                    if isinstance(existing, str) and isinstance(value, str):
                        merged[key] = value if len(value) > len(existing) else existing
                    else:
                        merged[key] = value
        return merged

    @staticmethod
    def _mock_response(
        output_format: str, chunk: str, schema: dict[str, Any] | None
    ) -> str:
        """Deterministic stub for markdown mode.

        JSON mode never reaches here: MOCK_LLM short-circuits to the
        deterministic rule-based extractor (app.services.rules), which returns
        real values instead of nulls.
        """
        return f"# Extracted Content\n\n{chunk[:200]}..."

    async def close(self) -> None:
        await self.client.close()
