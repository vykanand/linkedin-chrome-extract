"""End-to-end smoke test in MOCK_LLM mode (no vLLM required)."""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ["MOCK_LLM"] = "true"

from app.services.extractor import ExtractionService
from app.schemas.extraction import ContactProfile, json_schema_for

HTML = """
<html><body>
  <script>alert(1)</script>
  <nav class="nav-menu">Nav</nav>
  <div class="profile-card">
    <h2>Jane Doe</h2>
    <p>jane@example.com</p>
    <p>Acme Corp</p>
    <p>Senior Engineer</p>
  </div>
  <table>
    <tr><th>Field</th><th>Value</th></tr>
    <tr><td>email</td><td>jane@example.com</td></tr>
    <tr><td>company</td><td>Acme Corp</td></tr>
  </table>
  <footer>Footer</footer>
</body></html>
"""


async def main() -> None:
    svc = ExtractionService()

    # Markdown mode
    r = await svc.extract(HTML, output_format="markdown")
    print("MARKDOWN:", r.model_used, "conf=", r.confidence, "chunks=", r.chunks_processed)
    print("  data:", (r.data or "")[:120].replace("\n", " "))
    print("  warnings:", r.warnings)

    # JSON mode with schema, multiple cards
    schema = json_schema_for(ContactProfile)
    r2 = await svc.extract(HTML, output_format="json", schema=schema, many=True)
    print("JSON:", r2.model_used, "conf=", r2.confidence, "chunks=", r2.chunks_processed)
    print("  data:", r2.data)
    print("  warnings:", r2.warnings)

    await svc.close()
    print("SMOKE OK")


if __name__ == "__main__":
    asyncio.run(main())
