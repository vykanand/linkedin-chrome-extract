"""Integration test simulating the Chrome extension flow (mock LLM)."""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ["MOCK_LLM"] = "true"

from app.schemas.extraction import ContactProfile, json_schema_for
from app.services.extractor import ExtractionService

HTML = (
    "<html><body><main><h1>Jane Doe</h1>"
    "<p>jane@example.com</p><p>Acme Corp</p><p>Senior Engineer</p>"
    '<table><tr><th>Field</th><th>Value</th></tr>'
    "<tr><td>email</td><td>jane@example.com</td></tr>"
    "<tr><td>company</td><td>Acme Corp</td></tr></table>"
    "</main></body></html>"
)


async def main() -> None:
    svc = ExtractionService()
    result = await svc.extract(
        HTML,
        output_format="json",
        schema=json_schema_for(ContactProfile),
        many=False,
    )
    print("Extracted data:", result.data)
    print("Confidence:", result.confidence)
    print("Model used:", result.model_used)
    print("Warnings:", result.warnings)
    await svc.close()


if __name__ == "__main__":
    asyncio.run(main())
