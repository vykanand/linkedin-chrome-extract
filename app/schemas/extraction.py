"""Pydantic schemas for extraction results and example domain models."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ExtractionResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    # Holds Markdown (str) for markdown mode, or a dict/list of records for json mode.
    data: Any
    confidence: float = Field(ge=0.0, le=1.0)
    model_used: str
    chunks_processed: int
    output_format: str
    warnings: list[str] = Field(default_factory=list)
    # Per-field provenance for rule-extracted values:
    # {field: {"method": str, "source": str, "context": str}}.
    evidence: dict[str, Any] | None = None
    # Model-free enrichment bundle: experience_entries, emails, phones
    # (raw + formatted), urls.
    enrichment: dict[str, Any] | None = None


# ------------------------------------------------------------------ Example schemas
# Replace / extend these with your own domain models. NuExtract-1.5 is guided by
# the JSON Schema produced from these models via model_json_schema().


class ContactProfile(BaseModel):
    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    company: str | None = None
    job_title: str | None = None
    location: str | None = None
    linkedin: str | None = None


class ProductSpec(BaseModel):
    product_name: str | None = None
    brand: str | None = None
    price: str | None = None
    currency: str | None = None
    sku: str | None = None
    dimensions: str | None = None
    weight: str | None = None
    in_stock: bool | None = None


def json_schema_for(model: type[BaseModel]) -> dict[str, Any]:
    """Produce the JSON Schema dict used for vLLM guided_json decoding."""
    return model.model_json_schema()


# ------------------------------------------------------------------ Dynamic models
# Clients (e.g. the Chrome extension) send plain JSON Schema dicts. Building a
# Pydantic model from them keeps Stage 3 validation, confidence scoring and the
# fallback guardrail working for arbitrary client-provided schemas.

_JSON_TYPE_MAP: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "object": dict,
    "array": list,
}

# Field names that would collide with BaseModel internals / protected namespace.
_RESERVED_FIELD_NAMES = frozenset(
    {"copy", "fields", "json", "schema", "dict", "validate", "model_config", "model_fields"}
)


def _safe_field_name(name: str) -> str:
    if not name.isidentifier():
        name = re.sub(r"\W", "_", name) or "field"
    if name.isidentifier() and (name in _RESERVED_FIELD_NAMES or name.startswith("model_")):
        name = f"{name}_"
    return name


def model_from_json_schema(
    schema: dict[str, Any], model_name: str = "DynamicExtraction"
) -> type[BaseModel]:
    """Build a Pydantic model from a JSON-Schema-like dict.

    Every property becomes an optional field defaulting to ``None`` (extraction
    semantics: absent value -> null). Supported property types: string, integer,
    number, boolean, object, array, and nullable unions such as
    ``{"type": ["string", "null"]}``.
    """
    from typing import Optional, Union

    from pydantic import create_model

    properties = schema.get("properties") or {}
    fields: dict[str, Any] = {}

    for raw_name, spec in properties.items():
        if not isinstance(spec, dict):
            continue
        prop_type = spec.get("type", "string")
        types = prop_type if isinstance(prop_type, list) else [prop_type]
        py_types = [_JSON_TYPE_MAP.get(t, str) for t in types if t != "null"]
        if not py_types:
            py_types = [str]
        ann: Any = py_types[0] if len(py_types) == 1 else Union[tuple(py_types)]
        # Extraction results may legitimately omit/null any field.
        field_name = _safe_field_name(str(raw_name))
        fields[field_name] = (Optional[ann], None)

    if not fields:
        return create_model(model_name)
    return create_model(model_name, **fields)
