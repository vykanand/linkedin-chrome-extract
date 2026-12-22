"""Tests for website enrichment — the person's linked website is fetched and
its header/footer/Contact-page email+phone harvested. httpx is mocked (no
real network)."""

import asyncio
import os
import sys

sys.path.insert(0, ".")

os.environ["MOCK_LLM"] = "true"

from app.core.config import get_settings

get_settings.cache_clear()

import app.services.website_enrichment as we
from app.services.rules import (
    extract_contact_details,
    find_person_website,
)
from app.services.website_enrichment import _find_contact_link, fetch_website_contacts


# ---------------------------------------------------------------- pure helpers
def test_find_person_website_modal_priority_and_social_skip():
    html = """
    <html><body>
      <div role="dialog">
        <a href="https://facebook.com/hh">Company</a>
        <a href="https://nurturinggreen.in">Website</a>
      </div>
      <a href="https://randomblog.org">random</a>
    </body></html>
    """
    # social hosts skipped; the modal's real website wins over the rest
    assert find_person_website(html) == "https://nurturinggreen.in"


def test_find_person_website_none_when_only_social():
    html = '<html><body><a href="https://linkedin.com/in/x">in</a></body></html>'
    assert find_person_website(html) is None


def test_find_person_website_unwraps_linkedin_safety_redirect():
    """LinkedIn hides real outbound links behind /safety/go/?url=<encoded>."""
    from app.services.rules import _unwrap_linkedin_redirect

    href = (
        "https://www.linkedin.com/safety/go/"
        "?url=http%3A%2F%2Fwww%2Enurturinggreen%2Ein&urlhash=TZob&mt=abc"
    )
    assert _unwrap_linkedin_redirect(href) == "http://www.nurturinggreen.in"

    html = f'<html><body><div role="dialog"><a href="{href}">Website</a></div></body></html>'
    assert find_person_website(html) == "http://www.nurturinggreen.in"


def test_extract_contact_details_from_text_and_links():
    html = """
    <html><body>
      <a href="mailto:info@example.com">email us</a>
      <a href="tel:+919818797782">call</a>
      <div>or write sales@site.org anytime</div>
    </body></html>
    """
    emails, phones = extract_contact_details(html)
    assert "info@example.com" in emails
    assert "sales@site.org" in emails
    assert "+919818797782" in phones


def test_find_contact_link_resolves_relative():
    html = '<html><body><a href="/about">About</a><a href="contact-us">Contact Us</a></body></html>'
    assert _find_contact_link(html, "https://acme.com/team") == "https://acme.com/contact-us"


def test_website_field_prefers_contact_modal():
    """The website field must use the contact-modal link (unwrapped), not a
    random news article elsewhere on the page."""
    from app.services.rules import extract_website

    html = """
    <html><body>
      <div role="dialog">
        <a href="https://www.linkedin.com/safety/go/?url=http%3A%2F%2Fwww%2Enurturinggreen%2Ein&mt=x">Website</a>
      </div>
      <div><a href="https://economictimes.com/article-about-her">News</a></div>
    </body></html>
    """
    assert extract_website(html) == "http://www.nurturinggreen.in"


def test_linkedin_field_canonical():
    """The linkedin field is canonicalised (no /overlay/contact-info/ junk)."""
    from app.services.rules import extract_linkedin

    html = (
        '<html><body><a href="https://www.linkedin.com/in/annugrover/'
        'overlay/contact-info/">profile</a></body></html>'
    )
    assert extract_linkedin(html) == "https://www.linkedin.com/in/annugrover"


# ---------------------------------------------------------------- mocked fetch
class _FakeResponse:
    def __init__(self, text: str, status: int = 200):
        self.text = text
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeClient:
    def __init__(self, responses):
        self._responses = responses

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def get(self, url):
        return self._responses.get(url, _FakeResponse("<html></html>", 404))


def _run_with_fake_responses(responses, coro_factory):
    """Run an async task with httpx.AsyncClient faked to return `responses`."""
    real = we.httpx.AsyncClient
    we.httpx.AsyncClient = lambda *a, **k: _FakeClient(responses)
    try:
        return asyncio.run(coro_factory())
    finally:
        we.httpx.AsyncClient = real


def test_fetch_website_contacts_homepage_and_contact_page():
    homepage = (
        "<html><body>"
        '<a href="mailto:hi@acme.com">email</a>'
        "<div>Call 98187 97782</div>"
        '<a href="/contact">Contact Us</a>'
        "</body></html>"
    )
    contact_page = "<html><body><div>Reach support@acme.com today</div></body></html>"
    responses = {
        "https://acme.com": _FakeResponse(homepage),
        "https://acme.com/contact": _FakeResponse(contact_page),
    }

    result = _run_with_fake_responses(
        responses, lambda: fetch_website_contacts("https://acme.com")
    )

    assert result["error"] is None
    assert "hi@acme.com" in result["emails"]
    assert "support@acme.com" in result["emails"]  # from the Contact page
    assert "98187 97782" in result["phones"]
    assert result["pages_checked"] == ["https://acme.com", "https://acme.com/contact"]


def test_fetch_website_contacts_network_error_is_graceful():
    result = _run_with_fake_responses({}, lambda: fetch_website_contacts("https://down.example"))
    assert result["error"] is not None  # 404 fake -> recorded, never raises
    assert result["emails"] == []
    assert result["phones"] == []


def test_fetch_website_contacts_invalid_url():
    result = asyncio.run(fetch_website_contacts("not-a-url"))
    assert result["error"] == "invalid_url"


# ---------------------------------------------------------------- integration
def test_attach_website_contacts_fills_gaps():
    from app.schemas.extraction import ExtractionResult
    from app.services.extractor import ExtractionService

    linkedin_html = """
    <html><body><main>
      <h2>Person</h2>
      <div>Pune, Maharashtra, India</div>
      <div role="dialog"><a href="https://acme.com">Website</a></div>
    </main></body></html>
    """
    # Profile extraction found no email/phone; the website has them.
    result = ExtractionResult(
        data={"email": None, "phone": None},
        confidence=0.0,
        model_used="deterministic-rules",
        chunks_processed=1,
        output_format="json",
        warnings=[],
        evidence={},
        enrichment={},
    )

    async def fake_fetch(url, timeout=8.0, follow_contact_page=True):
        return {
            "url": url,
            "pages_checked": [url],
            "emails": ["contact@acme.com"],
            "phones": ["98187 97782"],
            "error": None,
        }

    real_fetch = we.fetch_website_contacts
    svc = ExtractionService()

    async def run():
        # monkeypatch the symbol resolved inside the method
        we.fetch_website_contacts = fake_fetch
        try:
            return await svc.attach_website_contacts(linkedin_html, result)
        finally:
            we.fetch_website_contacts = real_fetch

    out = asyncio.run(run())
    assert out.data["email"] == "contact@acme.com"
    assert out.data["phone"] == "+91 98187 97782"  # formatted with inferred CC
    assert out.evidence["email"]["source_section"] == "website"
    assert out.evidence["email"]["reliability"] == "medium"
    assert out.enrichment["website"]["emails"] == ["contact@acme.com"]


def test_attach_website_contacts_does_not_overwrite():
    from app.schemas.extraction import ExtractionResult
    from app.services.extractor import ExtractionService

    linkedin_html = """
    <html><body><main>
      <h2>Person</h2>
      <div role="dialog"><a href="https://acme.com">Website</a></div>
    </main></body></html>
    """
    # Profile already found an email (high reliability) — website must NOT override.
    result = ExtractionResult(
        data={"email": "person@gmail.com", "phone": None},
        confidence=1.0,
        model_used="deterministic-rules",
        chunks_processed=1,
        output_format="json",
        warnings=[],
        evidence={"email": {"source_section": "profile", "reliability": "high"}},
        enrichment={},
    )

    async def fake_fetch(url, timeout=8.0, follow_contact_page=True):
        return {"url": url, "pages_checked": [url], "emails": ["contact@acme.com"],
                "phones": [], "error": None}

    real_fetch = we.fetch_website_contacts
    svc = ExtractionService()

    async def run():
        we.fetch_website_contacts = fake_fetch
        try:
            return await svc.attach_website_contacts(linkedin_html, result)
        finally:
            we.fetch_website_contacts = real_fetch

    out = asyncio.run(run())
    assert out.data["email"] == "person@gmail.com"  # kept the profile value
    assert out.evidence["email"]["source_section"] == "profile"