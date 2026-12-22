"""Deterministic field validators (regex / Pydantic) run after inference.

Used as a confidence/null guardrail: emails, URLs, phones and currencies are
re-validated; rows that fail are routed to a larger fallback model.
"""

from __future__ import annotations

import re
from typing import Any, Callable

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
URL_RE = re.compile(r"^https?://\S+$", re.I)
PHONE_RE = re.compile(r"^\+?[\d\s\-().]{7,}$")
CURRENCY_RE = re.compile(
    r"^\d{1,3}(,\d{3})*(\.\d{2})?$|^\d+(\.\d{2})?$|^\d+(\.\d{1,2})?$"
)


def validate_email(value: str | None) -> tuple[str | None, bool, str]:
    if value is None:
        return None, True, ""
    v = value.strip()
    if not EMAIL_RE.match(v):
        return value, False, "invalid_email"
    return v, True, ""


def validate_url(value: str | None) -> tuple[str | None, bool, str]:
    if value is None:
        return None, True, ""
    v = value.strip()
    if not URL_RE.match(v):
        return value, False, "invalid_url"
    return v, True, ""


def validate_phone(value: str | None) -> tuple[str | None, bool, str]:
    if value is None:
        return None, True, ""
    v = value.strip()
    if not PHONE_RE.match(v):
        return value, False, "invalid_phone"
    return v, True, ""


def validate_currency(value: str | None) -> tuple[str | None, bool, str]:
    if value is None:
        return None, True, ""
    v = value.strip()
    if not CURRENCY_RE.match(v):
        return value, False, "invalid_currency"
    return v, True, ""


# Map field-name substrings -> validator. Extend for your domain.
FIELD_VALIDATORS: dict[str, Callable[[str | None], tuple[str | None, bool, str]]] = {
    "email": validate_email,
    "mail": validate_email,
    "phone": validate_phone,
    "tel": validate_phone,
    "mobile": validate_phone,
    "url": validate_url,
    "link": validate_url,
    "website": validate_url,
    "linkedin": validate_url,
    "price": validate_currency,
    "cost": validate_currency,
    "amount": validate_currency,
}


def _matches(field_name: str) -> bool:
    key = field_name.lower()
    return any(k in key for k in FIELD_VALIDATORS)


def _validator_for(field_name: str) -> Callable[[str | None], tuple[str | None, bool, str]] | None:
    key = field_name.lower()
    for k, fn in FIELD_VALIDATORS.items():
        if k in key:
            return fn
    return None


def validate_instance(instance: BaseModel) -> tuple[dict[str, Any], float, list[str]]:
    """Validate every field of a Pydantic instance.

    Returns (cleaned_data, confidence, issues). Confidence = fraction of
    validated fields that passed. Fields without a validator pass by default.
    """
    from pydantic import BaseModel as _BM

    if not isinstance(instance, _BM):
        raise TypeError("instance must be a Pydantic BaseModel")

    data = instance.model_dump(exclude_none=False)
    cleaned: dict[str, Any] = {}
    issues: list[str] = []
    passed = 0
    total = 0

    # Degenerate case: an extraction where every field is null/empty is a
    # failure, not a success. Scoring it as confidence=1.0 would mask the
    # failure and prevent the fallback guardrail from firing.
    if data and all(v is None or v == "" or v == [] or v == {} for v in data.values()):
        return {k: None for k in data}, 0.0, ["all_fields_null"]

    for field_name, value in data.items():
        total += 1
        validator = _validator_for(field_name)
        if validator is None:
            # No domain validator for this field -> treat as pass.
            cleaned[field_name] = value
            passed += 1
            continue

        clean_val, ok, issue = validator(value)
        if ok:
            cleaned[field_name] = clean_val
            passed += 1
        else:
            # Keep the raw value so the user can inspect it, but flag the issue.
            cleaned[field_name] = value
            issues.append(f"{field_name}: {issue} (value={value!r})")

    confidence = (passed / total) if total else 1.0
    return cleaned, round(confidence, 4), issues
