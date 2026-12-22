"""Verify /api/v1/extract dumps raw HTML and the offline (mock) path returns real data."""

import asyncio
import glob
import os
import sys

sys.path.insert(0, ".")

os.environ["MOCK_LLM"] = "true"

from app.core.config import get_settings

get_settings.cache_clear()

from app.services.extractor import ExtractionService
from app.schemas.extraction import json_schema_for, ContactProfile

HTML = (
    '<html><body><main><h1>Jane Doe</h1>'
    '<p>jane@example.com</p><p>Acme Corp</p><p>Senior Engineer</p>'
    '<table><tr><th>Field</th><th>Value</th></tr>'
    '<tr><td>email</td><td>jane@example.com</td></tr>'
    '<tr><td>company</td><td>Acme Corp</td></tr>'
    '</table></main></body></html>'
)


def test_dump_with_mock():
    async def run():
        svc = ExtractionService()
        try:
            result = await svc.extract(
                HTML,
                output_format="json",
                schema=json_schema_for(ContactProfile),
                many=False,
            )
            return result
        finally:
            await svc.close()

    result = asyncio.run(run())

    dumps = glob.glob("app/html_dumps/*.html")
    assert len(dumps) > 0, "Expected html_dumps to contain files"
    for d in dumps:
        with open(d, encoding="utf-8") as f:
            first = f.read(100).lstrip()
        assert first.startswith("<html") or first.startswith("<!DOCTYPE"), (
            f"Unexpected dump start: {first}"
        )

    # The offline path must return real extracted values, not all-nulls.
    assert result.data is not None
    assert result.data["email"] == "jane@example.com"
    assert result.data["full_name"] == "Jane Doe"
    assert result.confidence > 0.0
    print("Dump test PASSED:", result.data)


if __name__ == "__main__":
    test_dump_with_mock()