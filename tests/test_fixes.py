"""Regression tests for the fixes: pruner token matching, semantic div/span
capture, deterministic rules extraction, and all-null confidence handling."""

import asyncio
import os
import re
import sys

sys.path.insert(0, ".")

os.environ["MOCK_LLM"] = "true"

from app.core.config import get_settings

get_settings.cache_clear()

from app.dom.pruner import prune_html
from app.dom.chunker import chunk_html
from app.dom.semantic import accessibility_text
from app.services.rules import deterministic_extract, deterministic_extract_with_evidence
from app.services.extractor import ExtractionService
from app.schemas.extraction import json_schema_for, ContactProfile, model_from_json_schema


# ------------------------------------------------------------------ pruner
def test_pruner_keeps_obfuscated_classes():
    """LinkedIn-style obfuscated classes containing 'ad' as a SUBSTRING must
    survive (they are not noise); real noise classes must still be removed."""
    html = """
    <html><body><main>
      <ul class="fcukzd fcukze fcuayy fcug7y fcuiae fcuiad fcukfu">
        <li><span>harshanrom84@gmail.com</span></li>
      </ul>
      <div class="load-more">Load more content</div>
      <div class="shadow-box">Shadowed content</div>
      <div class="thread-item">Thread content</div>
      <div class="ad-banner">Advertisement</div>
      <div class="social-share">Share buttons</div>
      <div class="cookie-consent">Accept cookies</div>
    </main></body></html>
    """
    cleaned = prune_html(html)
    # Obfuscated / false-positive classes: content preserved.
    assert "harshanrom84@gmail.com" in cleaned
    assert "Load more content" in cleaned
    assert "Shadowed content" in cleaned
    assert "Thread content" in cleaned
    # Real noise: removed.
    assert "Advertisement" not in cleaned
    assert "Share buttons" not in cleaned
    assert "Accept cookies" not in cleaned


# ------------------------------------------------------------------ semantic chunker
def test_chunker_captures_div_span_text():
    """Text in plain divs/spans (modern SPA markup) must reach the chunks."""
    html = """
    <html><body><main>
      <div class="top-card">
        <h2>Rom Harshan Vats</h2>
        <div><span>UX Designer at FGITO</span></div>
        <div>Pune City, Maharashtra, India</div>
      </div>
    </main></body></html>
    """
    joined = "\n".join(chunk_html(html, max_chars=100000))
    assert "Rom Harshan Vats" in joined
    assert "UX Designer at FGITO" in joined
    assert "Pune City, Maharashtra, India" in joined

    text = accessibility_text(html)
    assert "UX Designer at FGITO" in text
    assert "Pune City, Maharashtra, India" in text


# ------------------------------------------------------------------ rules extractor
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

LINKEDIN_LIKE_HTML = """
<html><body><main>
  <h2>Rom Harshan Vats</h2>
  <div><span>UX Designer at FGITO | Figma &amp; Adobe XD Enthusiast</span></div>
  <div>FGITO &#183; Chitkara University</div>
  <div>Pune City, Maharashtra, India</div>
  <section aria-label="Activity">
    <div><span>harshanrom84@gmail.com</span></div>
    <div data-time="1768561604330">1768561604330</div>
  </section>
</main></body></html>
"""


def test_rules_extract_linkedin_like_page():
    data = deterministic_extract(LINKEDIN_LIKE_HTML, LINKEDIN_SCHEMA)
    assert data["email"] == "harshanrom84@gmail.com"
    assert data["job_title"] == "UX Designer"
    assert data["company_name"] == "FGITO"
    # Epoch-ms timestamps must not be mistaken for phone numbers.
    assert data["phone"] is None


HIRING_POST_HTML = """
<html><body><main>
  <div>📢 Hiring: HR Recruiter (Fresher)</div>
  <div>Company: Henry Harvin Education</div>
  <div>Experience: Fresher (0–6 Months)</div>
  <div>Contact: Komal Kumari (HR) Mobile/WhatsApp: 98187 97782</div>
  <div>Email: komal.kumari@henryharvin.in</div>
</main></body></html>
"""


def test_headline_heuristic_rejects_prose_sentences():
    """Regression: an 'X at Y' inside ordinary prose must NOT become
    job_title/company. ('When people look at urban farming, they only see…'
    used to yield job_title='When people look', company='urban farming'.)"""
    prose = (
        "<html><body><main>"
        "<h2>Some Profile</h2>"
        "<div>When people look at urban farming, they only see the initial "
        "setup cost and think: This is an expensive hobby.</div>"
        "<div>She has worked at many companies over the years.</div>"
        "<div>Most people I meet at conferences love automation.</div>"
        "</main></body></html>"
    )
    data = deterministic_extract(prose, LINKEDIN_SCHEMA)
    assert data["job_title"] is None, data
    assert data["company_name"] is None, data


def test_headline_heuristic_still_extracts_real_headlines():
    """A genuine short 'X at Y' headline is still extracted."""
    for headline, want_title, want_company in [
        ("Founder and CEO at Legalyti", "Founder and CEO", "Legalyti"),
        ("Senior Software Engineer at Google", "Senior Software Engineer", "Google"),
        ("UX Designer at FGITO | Figma Enthusiast", "UX Designer", "FGITO"),
        ("Product Manager at Acme Corp, Pune", "Product Manager", "Acme Corp"),
    ]:
        html = f"<html><body><main><h2>Profile</h2><div>{headline}</div></main></body></html>"
        data = deterministic_extract(html, LINKEDIN_SCHEMA)
        assert data["job_title"] == want_title, (headline, data)
        assert data["company_name"] == want_company, (headline, data)


def test_job_title_not_from_activity_feed():
    """Regression (the real bug): a profile whose Activity/feed section holds a
    clean 'X at Y' line must NOT leak it into job_title/company. The top-card
    headline is authoritative; the feed is not. Mirrors the 'CEO at SUGAR
    Cosmetics' post appearing under Activity while the owner is 'Founder & CEO
    - Nurturing Green'."""
    profile = """
    <html><body><main>
      <h2>Annu Grover</h2>
      <div><span>Founder &amp; CEO - Nurturing Green | Shark Tank Winner</span></div>
      <h2>About</h2>
      <div>Passionate about urban farming and sustainability.</div>
      <h2>Activity</h2>
      <div>Congratulations to the team</div>
      <div>CEO at SUGAR Cosmetics</div>
      <div>on the new funding round</div>
    </main></body></html>
    """
    data = deterministic_extract(profile, LINKEDIN_SCHEMA)
    # Top-card headline (dash separator) wins; the Activity line is excluded.
    assert data["job_title"] == "Founder & CEO", data
    assert data["company_name"] == "Nurturing Green", data
    assert data["job_title"] != "CEO", data
    assert data["company_name"] != "SUGAR Cosmetics", data


def test_dash_separator_headline():
    """LinkedIn headlines often use 'Role - Company' (spaced dash), not ' at '."""
    html = (
        "<html><body><main><h2>P</h2>"
        "<div>Founder &amp; CEO - Nurturing Green | Investor</div>"
        "<h2>About</h2><div>bio</div></main></body></html>"
    )
    data = deterministic_extract(html, LINKEDIN_SCHEMA)
    assert data["job_title"] == "Founder & CEO", data
    assert data["company_name"] == "Nurturing Green", data


def test_at_separator_headline_and_long_headline():
    """Regression (the James Gunning capture): the headline
    'Founder @ Madison Bridge | Hiring AI & LLM Engineers …' produced
    job_title=null/company_name=null because (a) the '@' separator was
    unsupported and (b) multi-segment LinkedIn headlines exceed the old
    whole-line length cap. Both must now extract."""
    html = (
        "<html><body><main>"
        "<h2>James Gunning</h2>"
        "<div>Founder @ Madison Bridge | Hiring AI &amp; LLM Engineers for "
        "VC-backed Start-ups &amp; Scale-ups | Applied AI · Agentic · ML · "
        "FDE | UK &amp; Europe | 20+ yrs building tech teams</div>"
        "<h2>About</h2><div>bio</div>"
        "</main></body></html>"
    )
    data = deterministic_extract(html, LINKEDIN_SCHEMA)
    assert data["job_title"] == "Founder", data
    assert data["company_name"] == "Madison Bridge", data


def test_spent_years_experience_self_reference():
    """Regression: 'I've spent 20+ years building tech teams … helping
    start-ups hire engineers' — the distant hiring vocabulary ('hire') must
    not veto a first-person 'spent N years' statement."""
    html = (
        "<html><body><main>"
        "<h2>About</h2>"
        "<div>I've spent 20+ years building tech teams and founded Madison "
        "Bridge to focus on one thing: helping AI start-ups and scale-ups "
        "hire the engineers who ship production AI.</div>"
        "</main></body></html>"
    )
    data = deterministic_extract(html, LINKEDIN_SCHEMA)
    assert data["experience"] == "20+ years", data


def test_experience_requirement_filter_still_blocks_job_ads():
    """The wide requirement-word window still applies to non-'spent'
    patterns: 'Hiring: 5 years of experience required' stays null."""
    html = (
        "<html><body><main>"
        "<div>Hiring: Senior Engineer. 5 years of experience required in "
        "distributed systems, Kafka and Kubernetes at scale.</div>"
        "</main></body></html>"
    )
    data = deterministic_extract(html, LINKEDIN_SCHEMA)
    assert data["experience"] is None, data


def test_unhydrated_experience_company_falls_back_to_headline():
    """Regression (the Grace Lucas capture): LinkedIn sometimes captures an
    Experience entry with the company-name sub-element unhydrated — a bare
    'Present' placeholder line and a company link with no name text. The
    placeholder must never become company_name; the top-card 'X at Y'
    headline must supply the real company instead."""
    profile = """
    <html><body><main>
      <h2>Grace Lucas</h2>
      <div>Investment and Income Manager at PLFM Ltd</div>
      <h2>About</h2><div>bio</div>
      <h2>Experience</h2>
      <section><ul>
        <li>
          <a href="https://www.linkedin.com/company/19536157/">
            <p>Investment and Income Manager</p>
            <p>Aug 2026 - Present · 5 mos</p>
          </a>
          <p><span>Present</span></p>
        </li>
      </ul></section>
    </main></body></html>
    """
    data = deterministic_extract(profile, LINKEDIN_SCHEMA)
    assert data["job_title"] == "Investment and Income Manager", data
    assert data["company_name"] == "PLFM Ltd", data
    assert data["company_name"] != "Present", data


def test_experience_entry_with_real_company_keeps_section_value():
    """A fully-rendered entry keeps its own company (section > headline)."""
    profile = """
    <html><body><main>
      <h2>Someone</h2>
      <div>UX Designer at Old Headline Co</div>
      <h2>Experience</h2>
      <section><ul>
        <li>
          <p>UX Designer</p>
          <p>FGITO · Full-time</p>
          <p>Jan 2024 - Present · 1 yr</p>
        </li>
      </ul></section>
    </main></body></html>
    """
    data = deterministic_extract(profile, LINKEDIN_SCHEMA)
    assert data["company_name"] == "FGITO", data


def test_contact_source_reliability():
    """Contact details are tagged with the section they came from + reliability:
    contact_modal/profile (own) > activity (feed) > feed (other people's)."""
    # Email in the About section of a profile -> profile / high.
    profile_about = """
    <html><body><main>
      <h2>Name</h2><h2>About</h2>
      <div>Reach me at jane.doe@example.com for inquiries.</div>
      <h2>Activity</h2><div>Posted something.</div>
    </main></body></html>
    """
    values, ev = deterministic_extract_with_evidence(profile_about, LINKEDIN_SCHEMA)
    assert values["email"] == "jane.doe@example.com"
    assert ev["email"]["source_section"] == "profile"
    assert ev["email"]["reliability"] == "high"

    # Email only in the Activity feed -> activity / medium.
    profile_activity = """
    <html><body><main>
      <h2>Name</h2><h2>About</h2><div>About text.</div>
      <h2>Activity</h2>
      <div>DM me: john.smith@example.com for work.</div>
    </main></body></html>
    """
    values2, ev2 = deterministic_extract_with_evidence(profile_activity, LINKEDIN_SCHEMA)
    assert values2["email"] == "john.smith@example.com"
    assert ev2["email"]["source_section"] == "activity"
    assert ev2["email"]["reliability"] == "medium"

    # Feed page (no profile sections) -> feed / low (other people's content).
    feed = """
    <html><body><main>
      <div>Hiring now! Email hr@company.com to apply.</div>
    </main></body></html>
    """
    values3, ev3 = deterministic_extract_with_evidence(feed, LINKEDIN_SCHEMA)
    assert values3["email"] == "hr@company.com"
    assert ev3["email"]["source_section"] == "feed"
    assert ev3["email"]["reliability"] == "low"


def test_experience_requires_context_not_ranges():
    """Job-requirement ranges/phrasing must not be mistaken for held experience."""
    from app.services.rules import extract_experience

    assert extract_experience("Hiring: HR Recruiter (Fresher) Experience: Fresher (0–6 Months)") is None
    assert extract_experience("Experience: 6 Months") == "6 Months"
    assert extract_experience("I have 5+ years of experience in sales") == "5+ years"
    assert extract_experience("worked 3 years at Acme") == "3 years"
    # Hiring/requirement context -> rejected even when "N years of experience" matches.
    assert extract_experience(
        "Henry Harvin Education is hiring an AI Developer with 2 years of experience"
    ) is None
    assert extract_experience("Required: 5 years of experience in ML. Apply now!") is None
    # Structured job-post block -> rejected.
    assert extract_experience(
        "📌 Experience: 2 Years 💰 Salary: depends on interview 💼 Position: AI Developer 🏢 Company: Acme"
    ) is None
    # But a genuine profile line still extracts.
    assert extract_experience("Rom Harshan Vats, UX Designer with 4 years of experience") == "4 years"


def test_hiring_post_extraction_with_evidence():
    """The Komal-style hiring post: contact details found verbatim, with provenance;
    the '0–6 Months' requirement must NOT become an experience value."""
    data = deterministic_extract(HIRING_POST_HTML, LINKEDIN_SCHEMA)
    assert data["email"] == "komal.kumari@henryharvin.in"
    # Primary phone field = the clean NATIONAL number (no country code).
    assert data["phone"] == "9818797782"
    assert data["experience"] is None  # requirement range, not held experience

    values, evidence = deterministic_extract_with_evidence(HIRING_POST_HTML, LINKEDIN_SCHEMA)
    assert values == data
    assert "email" in evidence
    assert evidence["email"]["method"] == "email_regex"
    assert "komal.kumari" in evidence["email"]["context"].lower()
    assert "phone" in evidence
    assert evidence["phone"]["method"] == "phone_regex"
    assert "WhatsApp" in evidence["phone"]["context"]
    # Evidence keeps the verbatim raw match + the national number + provenance.
    assert evidence["phone"]["raw"] == "98187 97782"
    assert evidence["phone"]["national"] == "9818797782"
    assert evidence["phone"]["country_code"] is None  # no country identifiable -> not guessed
    assert evidence["phone"]["country_source"] == "none"


# ------------------------------------------------------------------ experience section
LINKEDIN_PROFILE_HTML = """
<html><body><main>
  <h2>Rom Harshan Vats</h2>
  <div><span>UX Designer at FGITO | Figma Enthusiast</span></div>
  <section aria-label="profile-section-experience">
    <h2>Experience</h2>
    <ul>
      <li>
        <div>Senior UX Designer</div>
        <div>FGITO &#183; Full-time</div>
        <div>Jan 2024 - Present &#183; 1 yr 2 mos</div>
        <div>Pune, Maharashtra, India &#183; On-site</div>
        <div>Designing product experiences for the design tooling team.</div>
      </li>
      <li>
        <div>UI/UX Design Intern</div>
        <div>Chitkara University &#183; Internship</div>
        <div>Jun 2022 - Dec 2022 &#183; 7 mos</div>
        <div>Chandigarh, India</div>
      </li>
    </ul>
  </section>
  <div>harshanrom84@gmail.com</div>
  <div>Contact: 98187 97782</div>
</main></body></html>
"""


def test_experience_section_priority_over_headline():
    """job_title/company/experience must come from the Experience section
    (most recent entry) and take priority over the headline heuristic."""
    from app.services.rules import extract_experience_section

    entries = extract_experience_section(LINKEDIN_PROFILE_HTML)
    assert len(entries) == 2
    top = entries[0]
    assert top["job_title"] == "Senior UX Designer"
    assert top["company"] == "FGITO"  # '· Full-time' suffix stripped
    assert top["dates"] == "Jan 2024 - Present"
    assert top["duration"] == "1 yr 2 mos"
    assert top["location"] == "Pune, Maharashtra, India"
    second = entries[1]
    assert second["company"] == "Chitkara University"  # '· Internship' stripped
    assert second["duration"] == "7 mos"

    data = deterministic_extract(LINKEDIN_PROFILE_HTML, LINKEDIN_SCHEMA)
    # Experience section wins over the headline "UX Designer at FGITO".
    assert data["job_title"] == "Senior UX Designer"
    assert data["company_name"] == "FGITO"
    assert data["experience"] == "1 yr 2 mos"
    assert data["email"] == "harshanrom84@gmail.com"
    # Primary phone field = clean national number (country code kept separate).
    assert data["phone"] == "9818797782"


def test_experience_company_not_work_mode():
    """Regression (the 'Hybrid' bug): when LinkedIn hasn't hydrated the
    company-name sub-element, an Experience entry shows the job title, dates,
    and a STANDALONE work-mode line ('Hybrid'/'Remote'/'On-site'). The work
    mode must never become the company — it stays null."""
    from app.services.rules import extract_experience_section

    html = """
    <html><body><main>
      <section>
        <h2>Experience</h2>
        <ul>
          <li>
            <a href="https://www.linkedin.com/company/1073/"><div>
              <p>Director</p>
              <p>Oct 2026 - Present &#183; 3 mos</p>
              <p>Hybrid</p>
            </div></a>
          </li>
        </ul>
      </section>
    </main></body></html>
    """
    entries = extract_experience_section(html)
    assert len(entries) == 1
    assert entries[0]["job_title"] == "Director"
    assert entries[0]["company"] != "Hybrid"
    assert entries[0]["company"] is None  # company unhydrated -> stays null


def test_experience_company_falls_back_to_headline():
    """When the Experience company is unhydrated (null), the top-card headline
    'X at Y' supplies the real company instead of the work mode."""
    html = """
    <html><body><main>
      <h2>Jane Smith</h2>
      <div><span>Director at EY</span></div>
      <section>
        <h2>Experience</h2>
        <ul>
          <li>
            <a href="https://www.linkedin.com/company/1073/"><div>
              <p>Director</p>
              <p>Oct 2026 - Present &#183; 3 mos</p>
              <p>Hybrid</p>
            </div></a>
          </li>
        </ul>
      </section>
    </main></body></html>
    """
    data = deterministic_extract(html, LINKEDIN_SCHEMA)
    assert data["job_title"] == "Director"
    assert data["company_name"] == "EY"  # from the headline, not "Hybrid"


def test_profile_location_extracted():
    """The 'location' field returns the profile's own location (top card)."""
    html = """
    <html><body><main>
      <h2>Jane Smith</h2>
      <div>Kolkata, West Bengal, India</div>
    </main></body></html>
    """
    schema = {"type": "object", "properties": {"location": {"type": ["string", "null"]}}}
    data = deterministic_extract(html, schema)
    assert data["location"] == "Kolkata, West Bengal, India"


def test_experience_section_evidence_and_enrichment():
    from app.services.rules import collect_enrichment

    values, evidence = deterministic_extract_with_evidence(LINKEDIN_PROFILE_HTML, LINKEDIN_SCHEMA)
    assert evidence["job_title"]["method"] == "experience_section"
    assert evidence["job_title"]["source"] == "section:Experience"
    assert "Senior UX Designer" in evidence["job_title"]["context"]
    # Country code is inferred from the profile and carried as metadata...
    assert evidence["phone"]["national"] == "9818797782"
    assert evidence["phone"]["country_code"] == "91"
    assert evidence["phone"]["country_source"] == "profile_inferred:india"

    enrichment = collect_enrichment(LINKEDIN_PROFILE_HTML)
    assert len(enrichment["experience_entries"]) == 2
    assert enrichment["emails"] == ["harshanrom84@gmail.com"]
    # ...while enrichment offers the country-code-appended version for later use.
    assert enrichment["phones"][0]["national"] == "9818797782"
    assert enrichment["phones"][0]["with_country_code"] == "+91 98187 97782"
    assert enrichment["country"]["dial_code"] == "91"


def test_country_inference():
    """Country is inferred from profile location details — never guessed."""
    from app.services.rules import infer_country_dial

    # Via the Experience section's location ("Pune, Maharashtra, India").
    cc, name = infer_country_dial(LINKEDIN_PROFILE_HTML)
    assert cc == "91"
    assert name == "india"

    # Via a top-card location line.
    us_html = (
        "<html><body><main><h2>Jane Smith</h2>"
        "<div>San Francisco, California, United States</div>"
        "</main></body></html>"
    )
    cc2, name2 = infer_country_dial(us_html)
    assert cc2 == "1"
    assert name2 == "united states"

    # No country anywhere -> None (callers must not attach a code).
    cc3, _ = infer_country_dial(
        "<html><body><main><div>hello world</div></main></body></html>"
    )
    assert cc3 is None


def test_explicit_country_code_is_preserved_as_metadata():
    """A number carrying its own country code (+1) is reduced to its national
    digits in the primary field; the code is preserved in evidence/enrichment
    (source beats the profile's inferred country)."""
    html = (
        "<html><body><main>"
        "<h2>Global Dev</h2>"
        "<div>Berlin, Germany</div>"
        "<div>Mobile: +1 650 555 1234</div>"
        "</main></body></html>"
    )
    data, evidence = deterministic_extract_with_evidence(html, LINKEDIN_SCHEMA)
    assert data["phone"] == "6505551234"  # national digits, country code stripped
    assert evidence["phone"]["country_code"] == "1"  # kept from the number itself
    assert evidence["phone"]["country_source"] == "in_number"

    from app.services.rules import collect_enrichment

    enr = collect_enrichment(html)
    assert enr["phones"][0]["with_country_code"] == "+1 650 555 1234"


def test_phone_shape_variants():
    """All common shapes normalize correctly: +code, 00 prefix, trunk 0,
    parentheses, dashes, dots, bare national numbers."""
    html = (
        "<html><body><main>"
        "<h2>Formats Test</h2>"
        "<div>Mumbai, Maharashtra, India</div>"
        "<div>a: +91 98187 97782</div>"
        "<div>b: 0091 98187 97783</div>"
        "<div>c: 09818797784</div>"
        "<div>d: (98187) 97785</div>"
        "<div>e: 98187-97786</div>"
        "</main></body></html>"
    )
    from app.services.rules import extract_all_phones, format_phone

    raws = extract_all_phones(html)
    assert len(raws) == 5, raws
    expected = [
        "+91 98187 97782",
        "+91 98187 97783",
        "+91 98187 97784",
        "+91 98187 97785",
        "+91 98187 97786",
    ]
    got = [format_phone(r, "91") for r in raws]
    assert got == expected, got


def test_headline_fallback_without_experience_section():
    """Without an Experience section, the headline 'X at Y' heuristic applies."""
    data = deterministic_extract(LINKEDIN_LIKE_HTML, LINKEDIN_SCHEMA)
    assert data["job_title"] == "UX Designer"
    assert data["company_name"] == "FGITO"


# ------------------------------------------------------------------ phone formatting
def test_format_phone():
    from app.services.rules import format_phone

    # Explicit country code in the number always wins.
    assert format_phone("+91 98187 97782") == "+91 98187 97782"
    assert format_phone("+919818797782") == "+91 98187 97782"
    assert format_phone("0091 98187 97782") == "+91 98187 97782"
    assert format_phone("+1 650 555 1234") == "+1 650 555 1234"
    assert format_phone("16505551234") == "+1 650 555 1234"  # NANP
    assert format_phone("+44 7123 456789") == "+44 7123 456789"
    # Bare national number + supplied country code.
    assert format_phone("98187 97782", "91") == "+91 98187 97782"
    assert format_phone("9818797782", "91") == "+91 98187 97782"
    assert format_phone("(650) 555-1234", "1") == "+1 650 555 1234"
    assert format_phone("011-2345-6789", "91") == "+91 11 2345 6789"  # trunk 0
    assert format_phone("09818797782", "91") == "+91 98187 97782"     # trunk 0
    # No country code available: separators normalized, code NEVER guessed.
    assert format_phone("98187 97782") == "98187 97782"
    assert format_phone("98187-97782") == "98187 97782"
    # Unknown/landline shapes keep every digit (never lose information).
    formatted = format_phone("021 2345 6789")
    assert re.sub(r"\D", "", formatted) == "02123456789"


def test_rules_real_dump_if_present():
    """End-to-end rules check against the captured LinkedIn dump, when present."""
    dump = "app/html_dumps/2026-12-21_20261221_132740.html"
    if not os.path.exists(dump):
        return
    html = open(dump, encoding="utf-8").read()
    data = deterministic_extract(html, LINKEDIN_SCHEMA)
    assert data["email"] == "harshanrom84@gmail.com"
    assert data["job_title"] == "UX Designer"
    assert data["company_name"] == "FGITO"
    assert data["phone"] is None  # no real phone on this page


# ------------------------------------------------------------------ service wiring
def test_offline_extraction_returns_real_values():
    async def run():
        svc = ExtractionService()
        try:
            return await svc.extract(
                LINKEDIN_LIKE_HTML,
                output_format="json",
                schema=LINKEDIN_SCHEMA,
                keep_main_only=True,
            )
        finally:
            await svc.close()

    result = asyncio.run(run())
    assert result.model_used == "deterministic-rules"
    assert result.data["email"] == "harshanrom84@gmail.com"
    assert result.data["job_title"] == "UX Designer"
    assert result.data["company_name"] == "FGITO"
    assert result.confidence > 0.0


def test_all_null_extraction_scores_zero_confidence():
    """An extraction where every field is null must NOT score confidence=1.0."""
    model = model_from_json_schema(LINKEDIN_SCHEMA)
    html = "<html><body><main><div>nothing extractable here</div></main></body></html>"

    async def run():
        svc = ExtractionService()
        try:
            return await svc.extract(html, output_format="json", schema=LINKEDIN_SCHEMA)
        finally:
            await svc.close()

    result = asyncio.run(run())
    assert result.confidence == 0.0
    assert "all_fields_null" in result.warnings


def test_dynamic_model_from_dict_schema():
    model = model_from_json_schema(LINKEDIN_SCHEMA)
    instance = model.model_validate(
        {"job_title": "UX Designer", "company_name": "FGITO", "email": None}
    )
    assert instance.job_title == "UX Designer"
    assert instance.email is None
    # Pydantic-style schema round-trip works.
    assert "properties" in model.model_json_schema()