"""Fetch a person's linked website and extract contact details from it.

LinkedIn members often link their own (or their company's) website. Those
sites commonly publish a contact email/phone in the header, footer, or a
Contact-Us page. This module fetches the site (and, optionally, its Contact
page) and harvests email/phone via the same guarded rules extractor used for
the profile itself.

Network failures are non-fatal: the caller still has the LinkedIn-derived data.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urljoin

import httpx
from selectolax.lexbor import LexborHTMLParser as HTMLParser

from app.services.rules import extract_contact_details

# Link href/text patterns that mark a Contact page.
_CONTACT_LINK_RE = re.compile(
    r"contact|reach[-_]?us|get[-_]?in[-_]?touch|contact[-_]?us|say[-_]?hello", re.I
)

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36 DOMScraper/1.0"
)


def _find_contact_link(html: str, base_url: str) -> str | None:
    """First link whose href/text looks like a Contact page (absolute URL)."""
    parser = HTMLParser(html)
    for a in parser.css("a[href]"):
        href = (a.attributes or {}).get("href") or ""
        if not href or href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        text = a.text() or ""
        if _CONTACT_LINK_RE.search(href) or _CONTACT_LINK_RE.search(text):
            return urljoin(base_url, href)
    return None


async def fetch_website_contacts(
    website_url: str,
    timeout: float = 8.0,
    follow_contact_page: bool = True,
) -> dict[str, Any]:
    """Fetch a website (+ its Contact page) and return its contact details.

    Returns {url, pages_checked, emails, phones, error}. `error` is set (and
    emails/phones empty) when the site could not be fetched — never raises.
    """
    result: dict[str, Any] = {
        "url": website_url,
        "pages_checked": [],
        "emails": [],
        "phones": [],
        "error": None,
    }
    if not website_url or not website_url.startswith(("http://", "https://")):
        result["error"] = "invalid_url"
        return result

    emails: list[str] = []
    phones: list[str] = []

    def _merge(html: str, page_url: str) -> None:
        page_emails, page_phones = extract_contact_details(html)
        for e in page_emails:
            if e not in emails:
                emails.append(e)
        for p in page_phones:
            if p not in phones:
                phones.append(p)
        result["pages_checked"].append(page_url)

    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": _UA},
        ) as client:
            resp = await client.get(website_url)
            resp.raise_for_status()
            html = resp.text
            _merge(html, website_url)

            if follow_contact_page:
                contact_url = _find_contact_link(html, website_url)
                if contact_url and contact_url != website_url:
                    try:
                        resp2 = await client.get(contact_url)
                        resp2.raise_for_status()
                        _merge(resp2.text, contact_url)
                    except Exception:
                        pass  # Contact page optional — homepage data stands
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    result["emails"] = emails
    result["phones"] = phones
    return result