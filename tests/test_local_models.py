"""Tests for the local on-demand model layer (stubbed — no torch/GPU needed).

Covers: NuExtract template conversion, empty-marker nullification, text
chunking, LocalExtractionService merge/validation/rules-fill wiring,
EnrichmentService entity dedup + contacts, and the rules backend routing.
"""

import asyncio
import os
import sys

sys.path.insert(0, ".")

os.environ["MOCK_LLM"] = "true"

from app.core.config import get_settings

get_settings.cache_clear()

from app.models.templates import json_schema_to_nuextract_template, nullify_empty
from app.services.local_extractor import LocalExtractionService, split_text
from app.services.enrichment import EnrichmentService
from app.services.extractor import ExtractionService

LINKEDIN_SCHEMA = {
    "type": "object",
    "properties": {
        "job_title": {"type": ["string", "null"]},
        "company_name": {"type": ["string", "null"]},
        "experience": {"type": ["string", "null"]},
        "email": {"type": ["string", "null"]},
        "phone": {"type": ["string", "null"]},
    },
    "required": ["job_title", "company_name", "email", "phone"],
}

PROFILE_HTML = """
<html><body><main>
  <h2>Rom Harshan Vats</h2>
  <div><span>UX Designer at FGITO | Figma Enthusiast</span></div>
  <div>harshanrom84@gmail.com</div>
</main></body></html>
"""


# ------------------------------------------------------------------ stubs
class StubManager:
    """Mimics app.models.manager.LocalModelManager without loading models."""

    def __init__(self, nuextract_outputs=None, gliner_entities=None, markdown="# MD"):
        self._outputs = list(nuextract_outputs or [])
        self._gliner = gliner_entities or []
        self._markdown = markdown
        self.nuextract_calls: list[tuple[str, str]] = []

    async def run_nuextract(self, text: str, template: str) -> str:
        self.nuextract_calls.append((text, template))
        if self._outputs:
            return self._outputs.pop(0)
        return "{}"

    async def run_gliner(self, text: str, labels, threshold: float = 0.5):
        return list(self._gliner)

    async def run_reader(self, html: str, instruction=None) -> str:
        return self._markdown


# ------------------------------------------------------------------ templates
def test_template_conversion():
    template = json_schema_to_nuextract_template(LINKEDIN_SCHEMA)
    import json

    skeleton = json.loads(template)
    assert skeleton == {
        "job_title": "",
        "company_name": "",
        "experience": "",
        "email": "",
        "phone": "",
    }


def test_nullify_empty():
    assert nullify_empty({"a": "", "b": "x", "c": [], "d": 0, "e": False}) == {
        "a": None,
        "b": "x",
        "c": None,
        "d": 0,  # 0 and False are legitimate values
        "e": False,
    }
    assert nullify_empty([{"x": ""}]) == [{"x": None}]


def test_split_text_respects_boundaries():
    text = "\n".join(f"line {i} " + "x" * 40 for i in range(20))
    chunks = split_text(text, 500)
    assert all(len(c) <= 500 + 60 for c in chunks)  # line-granular overshoot ok
    assert "\n".join(chunks).split("\n")[0].startswith("line 0")


# ------------------------------------------------------------------ local extraction service
def test_local_extract_merge_nullify_and_rules_fill():
    # NuExtract returns the title/company but empty strings for the rest.
    stub = StubManager(
        nuextract_outputs=[
            '{"job_title": "UX Designer", "company_name": "FGITO", "experience": "", "email": "", "phone": ""}'
        ]
    )
    svc = LocalExtractionService(manager=stub)

    result = asyncio.run(
        svc.extract(PROFILE_HTML, schema=LINKEDIN_SCHEMA, keep_main_only=True)
    )

    assert result.model_used == "nuextract-1.5-local"
    data = result.data
    assert data["job_title"] == "UX Designer"          # from NuExtract
    assert data["company_name"] == "FGITO"             # from NuExtract
    assert data["email"] == "harshanrom84@gmail.com"   # rules guardrail filled it
    assert data["experience"] is None                  # "" -> None
    assert data["phone"] is None
    assert result.confidence > 0.0
    assert any(w.startswith("rules_filled:") for w in result.warnings)
    assert stub.nuextract_calls, "NuExtract should have been called"
    # The template passed to NuExtract must be the skeleton form.
    import json

    assert json.loads(stub.nuextract_calls[0][1])["job_title"] == ""


def test_local_extract_handles_nuextract_error():
    class FailingManager(StubManager):
        async def run_nuextract(self, text, template):
            raise RuntimeError("cuda out of memory")

    svc = LocalExtractionService(manager=FailingManager())
    result = asyncio.run(svc.extract(PROFILE_HTML, schema=LINKEDIN_SCHEMA))
    assert result.data is None or result.confidence == 0.0
    assert any("nuextract_error" in w for w in result.warnings)


def test_local_markdown_mode():
    stub = StubManager(markdown="# Rom Harshan Vats\n\nUX Designer at FGITO")
    svc = LocalExtractionService(manager=stub)
    result = asyncio.run(svc.to_markdown(PROFILE_HTML))
    assert result.model_used == "readerlm-v2-local"
    assert "Rom Harshan Vats" in result.data
    assert result.confidence == 1.0


# ------------------------------------------------------------------ enrichment service
def test_enrichment_dedup_and_contacts():
    stub = StubManager(
        gliner_entities=[
            {"text": "Rom Harshan Vats", "label": "person", "score": 0.9},
            {"text": "FGITO", "label": "organization", "score": 0.8},
            {"text": "rom harshan vats", "label": "person", "score": 0.7},  # dupe
        ]
    )
    svc = EnrichmentService(manager=stub)
    out = asyncio.run(svc.enrich(PROFILE_HTML, labels=["person", "organization"]))
    assert out["entity_counts"] == {"person": 1, "organization": 1}
    assert len(out["entities"]) == 2
    assert out["contacts"]["emails"] == ["harshanrom84@gmail.com"]
    assert out["model_used"] == "gliner-local"


def test_enrichment_gliner_error_is_survivable():
    class FailingManager(StubManager):
        async def run_gliner(self, text, labels, threshold=0.5):
            raise RuntimeError("model not loaded")

    svc = EnrichmentService(manager=FailingManager())
    out = asyncio.run(svc.enrich(PROFILE_HTML))
    assert out["entities"] == []
    assert any("gliner_error" in w for w in out["warnings"])
    # contacts still extracted deterministically
    assert out["contacts"]["emails"] == ["harshanrom84@gmail.com"]


# ------------------------------------------------------------------ API routing
def test_api_status_and_rules_backend():
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)

    r = client.get("/api/v1/models/status")
    assert r.status_code == 200
    body = r.json()
    assert body["enabled"] is True
    assert set(body["models"]) == {"gliner", "nuextract", "reader"}

    r2 = client.post(
        "/api/v1/extract",
        json={
            "html": PROFILE_HTML,
            "output_format": "json",
            "schema": LINKEDIN_SCHEMA,
            "backend": "rules",
            "follow_website": False,  # hermetic: no network fetch in tests
        },
    )
    assert r2.status_code == 200
    data = r2.json()["data"]
    assert data["email"] == "harshanrom84@gmail.com"
    assert r2.json()["model_used"] == "deterministic-rules"


# ------------------------------------------------------------------ rules backend (service level)
def test_extract_rules_backend():
    svc = ExtractionService()

    async def run():
        try:
            return await svc.extract_rules(
                PROFILE_HTML, output_format="json", schema=LINKEDIN_SCHEMA
            )
        finally:
            pass

    result = asyncio.run(run())
    assert result.model_used == "deterministic-rules"
    assert result.data["email"] == "harshanrom84@gmail.com"
    assert result.data["job_title"] == "UX Designer"
    assert result.data["company_name"] == "FGITO"