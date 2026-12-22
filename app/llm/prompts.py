"""System prompts and user-prompt builders for ReaderLM-v2 and NuExtract-1.5."""

from __future__ import annotations

import json
from typing import Any

READER_SYSTEM_PROMPT = """You are ReaderLM-v2, an expert at converting HTML into clean Markdown.

Rules:
- Preserve document structure: headings, lists, tables, links, and images.
- Convert tables into Markdown tables; keep exact cell values (do not invent numbers).
- Keep URLs and emails verbatim.
- Remove navigation, boilerplate, ads, and cookie banners.
- Output ONLY the Markdown. No preamble, no explanation, no code fences.
"""


NUEXTRACT_SYSTEM_PROMPT = """You are NuExtract-1.5, an information-extraction model.

Task: copy-paste exact spans from the provided HTML/text into the JSON schema below.

Rules:
- Return ONLY valid JSON that matches the schema.
- If a field is not present in the text, return null for that field (do not hallucinate).
- Preserve exact values for names, numbers, dates, URLs, emails, and phone numbers.
- Do not add fields that are not present in the schema.
- Output ONLY the JSON object. No markdown fences, no explanation.
"""


def build_user_prompt(html_chunk: str, schema: dict[str, Any] | None = None) -> str:
    if schema is not None:
        schema_str = json.dumps(schema, indent=2, ensure_ascii=False)
        return (
            f"JSON Schema:\n{schema_str}\n\n"
            f"HTML Content:\n{html_chunk}\n\n"
            f"Extract into the schema above:"
        )
    return f"Convert the following HTML to clean Markdown:\n\n{html_chunk}"
