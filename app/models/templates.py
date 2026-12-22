"""Convert client JSON Schemas into NuExtract template skeletons.

NuExtract takes a JSON "template" whose *values* are type hints — the model
fills in the skeleton:

    {"Name": "", "Architecture": []}   ->  strings as "", arrays as [], ...

Missing values come back as "" / [] / 0 / false; :func:`nullify_empty` maps
them back to ``None`` so results conform to the client's nullable schema.
"""

from __future__ import annotations

import json
from typing import Any

_TYPE_VALUES: dict[str, Any] = {
    "string": "",
    "integer": 0,
    "number": 0.0,
    "boolean": False,
    "array": [],
    "object": {},
}


def _type_hint(spec: Any) -> Any:
    if not isinstance(spec, dict):
        return ""
    prop_type = spec.get("type", "string")
    types = [t for t in (prop_type if isinstance(prop_type, list) else [prop_type]) if t != "null"]
    t0 = types[0] if types else "string"
    if t0 == "object" and isinstance(spec.get("properties"), dict):
        return {str(k): _type_hint(v) for k, v in spec["properties"].items()}
    return _TYPE_VALUES.get(t0, "")


def json_schema_to_nuextract_template(schema: dict[str, Any] | None) -> str:
    """Build a NuExtract template string from a JSON Schema dict."""
    properties = (schema or {}).get("properties") or {}
    skeleton = {str(name): _type_hint(spec) for name, spec in properties.items()}
    return json.dumps(skeleton, indent=4)


def nullify_empty(value: Any) -> Any:
    """Recursively map NuExtract's empty markers ("" / [] / {}) to None.

    0 and False are legitimate extracted values and are preserved.
    """
    if isinstance(value, str):
        return None if value == "" else value
    if isinstance(value, list):
        if not value:
            return None
        return [nullify_empty(v) for v in value]
    if isinstance(value, dict):
        if not value:
            return None
        return {k: nullify_empty(v) for k, v in value.items()}
    return value