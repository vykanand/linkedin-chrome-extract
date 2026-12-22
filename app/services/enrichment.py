"""Business-data enrichment: GLiNER zero-shot NER + deterministic contacts.

``POST /api/v1/enrich`` runs the pruned page's semantic text through GLiNER
(free-form label list — no training, no schema needed) and merges the result
with regex-extracted contact details (emails/phones/urls) from the rules
extractor. Entity labels are arbitrary strings chosen per request, e.g.:

    ["person", "organization", "location", "date", "job_title", "company",
     "product", "price", "skill", "email", "phone"]
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from app.dom.pruner import prune_html
from app.dom.semantic import accessibility_text
from app.models.manager import get_model_manager
from app.services.rules import (
    extract_all_emails,
    extract_all_phones,
    extract_all_urls,
    visible_text,
)

GLINER_MODEL_LABEL = "gliner-local"

def dedupe_entities(entities: list[dict]) -> list[dict]:
    """Deduplicate by (label, lowercased text), keeping the highest score."""
    seen: dict[tuple[str, str], dict] = {}
    for e in entities:
        text = (e.get("text") or "").strip()
        if not text:
            continue
        key = (e.get("label", ""), text.lower())
        existing = seen.get(key)
        if existing is None or float(e.get("score", 0)) > float(existing.get("score", 0)):
            seen[key] = {**e, "text": text}
    return list(seen.values())


# Sensible default label set for business-data enrichment.
DEFAULT_BUSINESS_LABELS = [
    "person",
    "organization",
    "location",
    "date",
    "job_title",
    "company",
    "product",
    "price",
    "skill",
    "email",
    "phone",
    "event",
]


class EnrichmentService:
    def __init__(self, manager=None) -> None:
        self.manager = manager or get_model_manager()

    async def enrich(
        self,
        html: str,
        labels: list[str] | None = None,
        threshold: float = 0.4,
        keep_main_only: bool = True,
    ) -> dict[str, Any]:
        labels = labels or DEFAULT_BUSINESS_LABELS
        warnings: list[str] = []

        pruned = prune_html(html, keep_main_only=keep_main_only)
        if not pruned.strip():
            return {
                "entities": [],
                "entity_counts": {},
                "contacts": {"emails": [], "phones": [], "urls": []},
                "model_used": "none",
                "warnings": ["empty_after_pruning"],
            }

        text = accessibility_text(pruned)

        # GLiNER zero-shot NER (chunked inside the backend; deduplicated here
        # so the API contract holds regardless of backend implementation).
        try:
            entities = dedupe_entities(await self.manager.run_gliner(text, labels, threshold))
        except Exception as exc:
            entities = []
            warnings.append(f"gliner_error:{exc!s}")

        # Deterministic contacts (regex, guarded against timestamps/IDs).
        raw_text = visible_text(pruned)
        contacts = {
            "emails": extract_all_emails(raw_text),
            "phones": extract_all_phones(raw_text),
            "urls": extract_all_urls(pruned),
        }

        entity_counts = dict(Counter(e["label"] for e in entities))

        model_used = GLINER_MODEL_LABEL
        if not entities and warnings:
            model_used = "none"

        return {
            "entities": entities,
            "entity_counts": entity_counts,
            "contacts": contacts,
            "labels": labels,
            "threshold": threshold,
            "model_used": model_used,
            "warnings": warnings,
        }