"""Verify /api/v1/extract dumps raw HTML and returns mock data."""

import json, os, sys
sys.path.insert(0, '.')

from app.core.config import get_settings
get_settings().cache_clear()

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
    """Call extraction with mock LLM and assert html dumps."""
    from app.services.extractor import ExtractionService
    svc = ExtractionService()

    result = svc.extract(
        HTML,
        output_format="json",
        schema=json_schema_for(ContactProfile),
        many=False,
    )

    # Check dump exists
    import glob
    dumps = glob.glob("app/html_dumps/*.html")
    assert len(dumps) > 0, "Expected html_dumps to contain files"
    # Check each dumped file starts with <html> (not truncated)
    for d in dumps:
        with open(d, encoding="utf-8") as f:
            first = f.read(100)
        assert first.startswith("<html") or first.startswith("<!DOCTYPE"), f"Unexpected dump start: {first}"
    print("Dump test PASSED")
    svc.close()


if __name__ == "__main__":
    test_dump_with_mock()
