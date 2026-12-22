"""Deterministic rule-based extraction (offline mode + LLM guardrail).

Used when vLLM is unavailable (``MOCK_LLM=true`` or a connection failure):
regex for contact details plus structure-driven heuristics for the rest.
Fully deterministic — no network, no GPU, no hallucination: fields that
cannot be found confidently stay ``null``.

**Extractive, not generative**: every value is copied verbatim from the page
(a regex match on its visible text or an href). Nothing is invented, and every
value carries *evidence* — the method plus the surrounding text context where
it was found — so consumers can verify provenance.

The heuristics operate on *visible text structure* (headings, line shapes,
hrefs), not on CSS class names, so they survive site redesigns the same way
the semantic chunker does.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from selectolax.lexbor import LexborHTMLParser as HTMLParser

# ---------------------------------------------------------------- regexes
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# Phone-ish: optional international prefix (+ or 00) with country code,
# optional parenthesized area code, digits with optional separators.
# Backtracking lets multi-digit runs (e.g. "98187 97782") split across groups.
PHONE_RE = re.compile(
    r"(?<![\d(])(?:(?:\+|00)\d{1,3}[\s.\-]?)?(?:\(\d{2,5}\)[\s.\-]?)?\d{2,4}(?:[\s.\-]?\d{2,4}){1,4}(?![\d)])"
)

# Conservative experience patterns — the duration must sit *adjacent* to an
# experience keyword. A loose "\d+ months" match would pick up job-requirement
# ranges ("Hiring: Fresher (0–6 Months)") which are not held experience.
_EXP_PATTERNS = (
    # "5+ years of experience", "5 years professional experience"
    re.compile(
        r"\b(\d{1,2}\+?\s*(?:years?|yrs?))\s*(?:of\s+)?"
        r"(?:professional\s+|work\s+|relevant\s+|total\s+|hands-on\s+)?experience\b",
        re.I,
    ),
    # "Experience: 2 years", "Exp - 3 yrs", "worked 4 years"
    re.compile(
        r"(?:experience|exp|worked|total\s+exp)\b\s*[:\-–]?\s*"
        r"(\d{1,2}\+?\s*(?:years?|yrs?|months?))\b",
        re.I,
    ),
    # "I've spent 20+ years building tech teams" — held experience stated in
    # the About/top-card prose without the word "experience" after the number.
    re.compile(r"\bspent\s+(\d{1,2}\+?\s*(?:years?|yrs?|months?))\b", re.I),
)

# "Senior Engineer at Acme Corp" / "Founder & CEO - Nurturing Green" /
# "Founder @ Madison Bridge" — title before the separator (" at ", "@", or a
# spaced dash -/–/—), company after, terminated by a pipe/ middot / comma /
# end of line. The spaced-dash and "@" forms are common in LinkedIn headlines;
# requiring surrounding spaces avoids matching hyphenated words ("full-time")
# or numeric ranges ("0-6").
AT_RE = re.compile(
    r"^(?P<title>[A-Za-z][A-Za-z&/+,.\- ]{1,80}?)\s+(?:at|@|[-–—])\s+"
    r"(?P<company>[A-Za-z][A-Za-z0-9&+,.\- ]{1,80}?)"
    r"(?=\s*(?:\||·|•|,|$))",
    re.M,
)

# "Pune City, Maharashtra, India" — comma-separated place segments, no digits.
LOCATION_RE = re.compile(
    r"^(?P<location>[A-Z][A-Za-z .'\-]+,\s*[A-Z][A-Za-z .'\-]+(?:,\s*[A-Za-z .'\-]+){0,2})$"
)

# Name-like heading: 2-5 words, no digits, not a UI label.
_NAME_STOPWORDS = {
    "notifications", "notifications(1)", "activity", "followers", "connections",
    "ad options", "skip to", "sign in", "join now",
}

# ---------------------------------------------------------------- experience section
# LinkedIn profile pages carry an "Experience" section whose entries hold the
# most reliable job title / company / duration data. Located semantically:
# heading text -> nearest <section> ancestor -> <li> entries, parsed by text
# order (title, company, date-range line, location line, description...).

_EXP_HEADING_RE = re.compile(r"^experience\s*$", re.I)

# "Jan 2024 - Present", "Jun 2022 - Dec 2022", "March 2020 to Present"
_EXP_DATE_RE = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{4}\s*"
    r"(?:-|–|—|to)\s*(?:present|current|i\s+am\s+here|[a-z]+\.?\s+\d{4})",
    re.I,
)

# "2 yrs 3 mos", "1 yr", "5+ years", "7 mos", "3 years 6 months"
_EXP_DURATION_RE = re.compile(
    r"\b(\d+\+?\s*(?:yrs?|years?)\s*(?:\d+\+?\s*(?:mos?|months?))?"
    r"|\d+\+?\s*mos?|\d+\+?\s*months?)\b",
    re.I,
)

_LOCATION_SUFFIX_RE = re.compile(r"\s*(?:·|\|)\s*(?:On-?site|Remote|Hybrid)\s*$", re.I)

_EMPLOYMENT_TYPES = frozenset({
    "full-time", "part-time", "contract", "freelance", "self-employed",
    "internship", "intern", "seasonal", "temporary", "trainee",
    "apprenticeship", "volunteer",
})

# Date-range terminal tokens that can leak as a STANDALONE line inside an
# Experience entry when LinkedIn hasn't hydrated the company-name
# sub-element yet (it renders a bare <span>Present</span> placeholder in its
# place, next to a company <a href> with no name text). These are never
# company names — the entry's company must stay null so the top-card
# headline fallback ("X at Y") can supply the real value instead.
_DATE_TOKEN_LINE_RE = re.compile(r"^(?:present|current|i\s+am\s+here)$", re.I)

# Work-mode lines ("Hybrid" / "Remote" / "On-site") that LinkedIn renders as a
# STANDALONE line under the role. Like the date-token placeholders, these are
# never a company name — when the company sub-element hasn't hydrated, the
# work mode would otherwise be mis-read as the company (the "Hybrid" bug).
_WORK_MODE_LINE_RE = re.compile(r"^(?:hybrid|remote|on-?site|on\s+site)$", re.I)


# Tags whose content is never visible text (scripts/styles carry hashes,
# timestamps and IDs that must not leak into regex extraction).
_NON_VISIBLE_TAGS = ("script", "style", "noscript", "template", "svg", "iframe", "head")


def visible_text(html: str) -> str:
    """Visible text of the document, one line per block-level boundary."""
    if not html or not html.strip():
        return ""
    parser = HTMLParser(html)
    # selectolax .text() also picks up <script>/<style> contents — strip them
    # first so hashes/IDs/timestamps can't be mistaken for data.
    for tag in _NON_VISIBLE_TAGS:
        for el in parser.css(tag):
            el.decompose()
    root = parser.css_first("body") or parser.root
    return root.text(separator="\n") or ""


def _lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


# ---------------------------------------------------------------- page sections
# LinkedIn profiles are a sequence of sections, each introduced by a heading
# that renders as a short standalone line in the visible text ("About",
# "Experience", "Activity", …). Segmenting by those headings lets us apply a
# SOURCE-RELIABILITY hierarchy: the Experience section and the top card are the
# person's own authoritative data; the Activity feed is NOT (it can contain
# other people's posts, hiring ads, and prose that merely looks like a job
# title). "contact info" is deliberately excluded — it is a modal/button label,
# not a profile section, and would otherwise truncate the top-card region.
_PROFILE_SECTION_HEADINGS = frozenset({
    "about", "experience", "education", "skills", "recommendations",
    "activity", "interests", "projects", "languages", "volunteer",
    "volunteering", "certifications", "licenses & certifications", "honor",
    "honors", "honors & awards", "publications", "courses", "organizations",
    "cause", "causes",
})


def _section_heading_of(line: str) -> str | None:
    """Return the normalized section name if *line* is a section heading."""
    norm = " ".join(line.split()).lower()
    if norm in _PROFILE_SECTION_HEADINGS and len(line.strip()) <= 30:
        return norm
    return None


def top_card_text(text: str) -> str:
    """Visible text of the top card — everything before the first section
    heading. This is where the person's name + headline live; restricting
    headline extraction to it keeps Activity/feed prose out of job_title."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if _section_heading_of(ln) is not None:
            return "\n".join(lines[:i])
    return text


def text_before_first_heading(text: str, heading: str) -> str:
    """Text before the first line equal to *heading* (whole text if absent)."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if " ".join(ln.split()).lower() == heading:
            return "\n".join(lines[:i])
    return text


def text_from_first_heading(text: str, heading: str) -> str:
    """Text from the first line equal to *heading* to the end ("" if absent)."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if " ".join(ln.split()).lower() == heading:
            return "\n".join(lines[i:])
    return ""


def is_profile_page(text: str) -> bool:
    """True when the page renders at least one profile section heading.

    Feed pages (the home timeline, search results, a user's post feed) have no
    About/Experience/Activity section headings, so job title/company must not be
    inferred there — there is no single profile owner.
    """
    return any(_section_heading_of(ln) is not None for ln in text.splitlines())


def contact_modal_html(html: str) -> str:
    """HTML of dialog/modal elements (native <dialog>, role=dialog, aria-modal).

    LinkedIn renders the "Contact info" overlay as a dialog; when the harvest
    opens it, the person's own website / phone / email live inside it — the most
    trustworthy contact source, ahead of any feed or post content. LinkedIn uses
    both native <dialog> portals and role="dialog" overlays, so capture both.
    """
    if not html:
        return ""
    parser = HTMLParser(html)
    parts = []
    seen = set()
    for dlg in parser.css('[role="dialog"], [aria-modal="true"], dialog'):
        if id(dlg) in seen:
            continue
        seen.add(id(dlg))
        frag = dlg.html or ""
        if frag:
            parts.append(frag)
    return "\n".join(parts)


def _context_around(text: str, start: int, end: int, width: int = 70) -> str:
    """Collapsed ±width chars of context around a match (provenance snippet)."""
    s = max(0, start - width)
    e = min(len(text), end + width)
    ctx = re.sub(r"\s+", " ", text[s:e]).strip()
    return ("…" if s > 0 else "") + ctx + ("…" if e < len(text) else "")


def _evidence(method: str, source: str, context: str | None) -> dict[str, Any]:
    return {"method": method, "source": source, "context": context}


# ---------------------------------------------------------------- field extractors
def extract_all_emails(text: str) -> list[str]:
    """All email-like matches in order, deduplicated (case-insensitive)."""
    seen: set[str] = set()
    out: list[str] = []
    for candidate in EMAIL_RE.findall(text or ""):
        key = candidate.lower()
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _find_email(text: str) -> tuple[str | None, dict | None]:
    for m in EMAIL_RE.finditer(text or ""):
        return (
            m.group(0).lower(),
            _evidence("email_regex", "visible_text", _context_around(text, m.start(), m.end())),
        )
    return None, None


def extract_email(html: str, text: str) -> str | None:
    """First email in visible text; fall back to raw HTML (mailto: links, JSON)."""
    value, _ = _find_email(text)
    if value:
        return value
    value, _ = _find_email(html)
    return value


def _phone_is_plausible(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    if not (7 <= len(digits) <= 15):
        return False
    has_sep = bool(re.search(r"[\s.\-()]", raw))
    has_intl_prefix = raw.lstrip().startswith("+") or raw.lstrip().startswith("00")
    if has_sep or has_intl_prefix:
        # Separated or +/00-prefixed numbers pass on length alone.
        return True
    # Bare run (no separators, no international prefix): page data is full of
    # epoch timestamps, hashes and IDs — accept only clear phone shapes:
    #   * national trunk prefix:  "09818797784", "01123456789"
    #   * Indian-mobile-style:    10 digits starting with 6-9
    if digits.startswith("0") and 10 <= len(digits) <= 12:
        return True
    if len(digits) == 10 and digits[0] in "6789":
        return True
    return False


def extract_all_phones(text: str) -> list[str]:
    """All plausible phone numbers in visible text, deduplicated."""
    seen: set[str] = set()
    out: list[str] = []
    for match in PHONE_RE.finditer(text or ""):
        raw = match.group(0).strip()
        if _phone_is_plausible(raw) and raw not in seen:
            seen.add(raw)
            out.append(raw)
    return out


def _source_country_code(raw: str) -> str | None:
    """Country code written into the number itself (+cc / 00cc / NANP '1').

    Returns the dial code digits (e.g. "91"), or None when the number carries
    no explicit country code (a bare national number).
    """
    stripped = (raw or "").lstrip()
    digits = re.sub(r"\D", "", raw or "")
    if not digits:
        return None
    if stripped.startswith("+"):
        cc, _ = _split_cc(digits)
        return cc
    if digits.startswith("00") and len(digits) > 4:
        cc, _ = _split_cc(digits[2:])
        return cc
    if len(digits) == 11 and digits.startswith("1"):
        return "1"  # NANP
    return None


def extract_national_digits(raw: str) -> str:
    """National subscriber digits with country code + trunk prefix stripped.

    '+91 98187 97782' / '0091 98187 97782' / '98187 97782' / '09818797782'
    all reduce to '9818797782'. This is the pure number the person published,
    with the (often inferred) country code kept as separate metadata.
    """
    digits = re.sub(r"\D", "", raw or "")
    if not digits:
        return ""
    stripped = (raw or "").lstrip()
    if stripped.startswith("+"):
        _, national = _split_cc(digits)
        return national
    if digits.startswith("00") and len(digits) > 4:
        _, national = _split_cc(digits[2:])
        return national
    if len(digits) == 11 and digits.startswith("1"):
        return digits[1:]  # NANP country code
    if digits.startswith("0") and len(digits) >= 10:
        return digits[1:]  # national trunk prefix
    return digits


def _find_phone(
    text: str, country_cc: str | None = None, cc_source: str = "none"
) -> tuple[str | None, dict | None]:
    """Return the first plausible phone as its NATIONAL number (no country
    code); the country code — from the number itself when present, else
    inferred from the profile — is carried in the evidence for later use."""
    for match in PHONE_RE.finditer(text or ""):
        raw = match.group(0).strip()
        if not _phone_is_plausible(raw):
            continue
        source_cc = _source_country_code(raw)
        effective_cc = source_cc or country_cc
        cc_src = "in_number" if source_cc else cc_source
        ev = _evidence(
            "phone_regex", "visible_text", _context_around(text, match.start(), match.end())
        )
        ev["raw"] = raw                          # verbatim match on the page
        ev["national"] = extract_national_digits(raw)
        ev["country_code"] = effective_cc        # None when not determinable
        ev["country_source"] = cc_src
        return ev["national"], ev
    return None, None


def extract_phone(text: str) -> str | None:
    """First plausible phone number in visible text."""
    found = extract_all_phones(text)
    return found[0] if found else None


# Function words that never begin a real job title. If a candidate title starts
# with one of these, the line is prose/sentence, not a headline.
_SENTENCE_STARTERS = frozenset({
    "when", "if", "while", "because", "although", "though", "the", "this",
    "that", "these", "those", "it", "its", "their", "they", "them", "we",
    "our", "us", "you", "your", "i", "as", "after", "before", "once",
    "unless", "until", "since", "what", "where", "how", "why", "people",
    "person", "most", "many", "some", "any", "all", "both", "each", "few",
    "more", "my", "his", "her", "he", "she", "him", "there", "here", "then",
    "so", "but", "and", "or", "also", "now", "just", "only", "even", "still",
    "already", "never", "always", "everyone", "everybody", "someone", "anyone",
    "nothing", "everything", "about", "into", "with", "without", "for", "from",
})

# Verb/adjective openings that signal a bio sentence rather than a title.
_VERB_STARTERS = (
    "worked", "working", "hired", "join", "apply", "looking", "seeking",
    "helping", "help", "passionate", "driven", "focused", "love", "enjoy",
    "believe", "think", "know", "see", "find", "make", "build", "create",
    "leading", "want", "need", "keep", "start", "started", "turn", "turning",
    "explore", "exploring", "support", "supporting", "grow", "growing",
)


def _find_job_title_and_company(text: str) -> tuple[str | None, str | None, dict | None]:
    """First genuine "X at Y" headline line, or None.

    Conservative by design: prose sentences that merely contain " at "
    ("When people look at urban farming, they only see…") are rejected, so a
    false headline is never returned. A wrong value is worse than null.
    """
    for line in _lines(text):
        stripped = line.strip()
        # A headline can only START a line, and LinkedIn headlines grow long
        # with multiple pipe-separated segments ("Founder @ Acme | Hiring … |
        # Applied AI · …"), so only the first 160 chars are considered — a
        # 2000-char post that merely contains " at " still never matches.
        head = stripped[:160]
        m = AT_RE.match(head)
        if not m:
            continue
        title = m.group("title").strip(" |·•,-")
        company = m.group("company").strip(" |·•,-")
        if not title or not company:
            continue
        words = title.split()
        if len(words) > 6:
            continue
        # Reject prose: titles never start with a function word or a bio verb.
        if words[0].lower() in _SENTENCE_STARTERS:
            continue
        if title.lower().startswith(_VERB_STARTERS):
            continue
        # Reject a lowercase sentence continuation after the company
        # (", they only see…"). A separator ("| …", "· …"), end-of-line, or
        # ", Capitalized" (a location) are all fine.
        after = head[m.end():].strip()
        if after.startswith(","):
            rest = after[1:].strip()
            if rest and rest[0].islower():
                continue
        ev = _evidence("headline_at_pattern", "top_card", line[:160])
        ev["source_section"] = "top_card"
        ev["reliability"] = "high"  # the person's own profile headline
        return title, company, ev
    return None, None, None


def extract_job_title_and_company(text: str) -> tuple[str | None, str | None]:
    title, company, _ = _find_job_title_and_company(text)
    return title, company


def _find_name(html: str) -> tuple[str | None, dict | None]:
    """First heading that looks like a person's name (2-5 words, no digits)."""
    parser = HTMLParser(html)
    for h in parser.css("h1, h2, h3"):
        txt = " ".join((h.text() or "").split())
        if not txt or any(ch.isdigit() for ch in txt):
            continue
        words = txt.split()
        if not (2 <= len(words) <= 5):
            continue
        if txt.lower() in _NAME_STOPWORDS:
            continue
        return txt, _evidence("heading_name", "heading", txt)
    return None, None


def extract_name(html: str) -> str | None:
    value, _ = _find_name(html)
    return value


def _find_location(text: str) -> tuple[str | None, dict | None]:
    for line in _lines(text):
        m = LOCATION_RE.match(line)
        if m and 2 <= len(m.group("location").split(", ")) <= 4:
            return m.group("location"), _evidence("location_regex", "visible_text", line[:160])
    return None, None


def extract_location(text: str) -> str | None:
    value, _ = _find_location(text)
    return value


# Hiring/requirement vocabulary: an experience mention inside this kind of
# context ("hiring ... with 2 years of experience", "required: 5 years") is a
# job requirement, not the profile owner's held experience. Also catches
# structured job-post blocks ("📌 Experience: 2 Years 💰 Salary: … 💼 Position: …").
_REQUIREMENT_CONTEXT_RE = re.compile(
    r"\b(hiring|hire|looking for|required?|must have|should have|candidates?|"
    r"applicants?|apply|recruiter|recruitment|job description|opening|vacancy|"
    r"seeking|ideal candidate|minimum)\b"
    r"|\b(salary|ctc|position|company|qualification|responsibilit(?:y|ies)|"
    r"work mode|notice period|immediate joiner|per month|lpa|annum|joining)\s*[:\-]",
    re.I,
)


def _find_experience(text: str) -> tuple[str | None, dict | None]:
    for pattern in _EXP_PATTERNS:
        for m in pattern.finditer(text or ""):
            context = _context_around(text, m.start(), m.end(), width=120)
            # "spent N years …" is inherently a first-person statement about
            # the profile owner, so hiring vocabulary elsewhere in the same
            # paragraph ("…helping start-ups hire engineers") must not veto
            # it — only requirement words CLOSE to the match do. Other
            # patterns keep the wide 120-char requirement window.
            check_width = 50 if m.group(0).lower().startswith("spent") else 120
            near = _context_around(text, m.start(), m.end(), width=check_width)
            if _REQUIREMENT_CONTEXT_RE.search(near):
                # Job-requirement phrasing — not the profile owner's experience.
                continue
            return m.group(1).strip(), _evidence(
                "experience_pattern", "visible_text", context
            )
    return None, None


def extract_experience(text: str) -> str | None:
    value, _ = _find_experience(text)
    return value


# ---------------------------------------------------------------- experience section
def _parse_location_line(line: str) -> str | None:
    """'Pune, Maharashtra, India · On-site' -> 'Pune, Maharashtra, India'."""
    stripped = _LOCATION_SUFFIX_RE.sub("", line).strip()
    if LOCATION_RE.match(stripped):
        return stripped
    return None


def _strip_employment_type(line: str) -> str:
    """'FGITO · Full-time' -> 'FGITO'."""
    for sep in ("·", "|"):
        if sep in line:
            head, tail = line.rsplit(sep, 1)
            if tail.strip().lower() in _EMPLOYMENT_TYPES:
                return head.strip(" |·•,-")
    return line.strip(" |·•,-")


def _parse_exp_entry(li) -> dict[str, Any] | None:
    """Parse one Experience <li> into {job_title, company, dates, duration, location}."""
    lines = [l.strip() for l in (li.text(separator="\n") or "").splitlines() if l.strip()]
    if len(lines) < 2:
        return None

    title: str | None = None
    company: str | None = None
    dates: str | None = None
    duration: str | None = None
    location: str | None = None
    rest: list[str] = []

    for line in lines:
        m_date = _EXP_DATE_RE.search(line)
        m_dur = _EXP_DURATION_RE.search(line)
        if m_date or (m_dur and not rest):
            # Date/duration line ("Jan 2024 - Present · 1 yr 2 mos").
            if m_date:
                dates = m_date.group(0)
            if m_dur:
                duration = m_dur.group(1).strip()
            # A location may share the line after a "·" separator.
            for part in re.split(r"[·|]", line):
                loc = _parse_location_line(part.strip())
                if loc:
                    location = loc
            continue
        loc = _parse_location_line(line)
        if loc:
            location = loc
            continue
        # Skip unhydrated placeholders ("Present"/"Current" standing alone):
        # they are date-range terminal tokens, never a company name.
        if _DATE_TOKEN_LINE_RE.match(line):
            continue
        # Skip standalone work-mode lines ("Hybrid"/"Remote"/"On-site") — they
        # are the work mode, never a company name (the "Hybrid" bug).
        if _WORK_MODE_LINE_RE.match(line.strip()):
            continue
        rest.append(line)

    if rest:
        title = rest[0].strip(" |·•,-") or None
        if len(rest) > 1:
            company = _strip_employment_type(rest[1]) or None

    if not title and not company:
        return None
    return {
        "job_title": title,
        "company": company,
        "dates": dates,
        "duration": duration,
        "location": location,
    }


def extract_experience_section(html: str) -> list[dict[str, Any]]:
    """Parse the profile's Experience section into structured entries.

    Semantic location strategy (no brittle class selectors): find the heading
    whose text is "Experience", take its nearest <section> ancestor, and parse
    each top-level <li> as one position. Entries keep document order (LinkedIn
    lists the most recent role first).
    """
    if not html or not html.strip():
        return []
    parser = HTMLParser(html)

    heading = None
    for h in parser.css("h1, h2, h3, h4"):
        if _EXP_HEADING_RE.match(" ".join((h.text() or "").split())):
            heading = h
            break
    if heading is None:
        return []

    container = None
    node = heading.parent
    while node is not None and node.tag not in ("#document", None):
        if node.tag == "section":
            container = node
            break
        node = node.parent
    if container is None:
        container = heading.parent
    if container is None:
        return []

    entries: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for ul in container.css("ul"):
        for li in _li_children(ul):
            entry = _parse_exp_entry(li)
            if not entry:
                continue
            # Skip obvious non-entries ("Show all ..."-style rows).
            key = (entry.get("job_title") or "").lower()
            if key in seen_titles:
                continue
            seen_titles.add(key)
            entries.append(entry)
    return entries


def _li_children(node):
    c = node.first_child
    while c is not None:
        if getattr(c, "tag", None) == "li":
            yield c
        c = c.next


# ---------------------------------------------------------------- countries
# Country name (English, incl. common variants) -> international dial code.
# Used to infer the profile owner's country from location details so bare
# national phone numbers get the right country code.
_COUNTRY_DIAL: dict[str, str] = {
    "india": "91",
    "united states": "1",
    "united states of america": "1",
    "usa": "1",
    "u.s.a.": "1",
    "canada": "1",
    "united kingdom": "44",
    "great britain": "44",
    "britain": "44",
    "uk": "44",
    "ireland": "353",
    "australia": "61",
    "new zealand": "64",
    "germany": "49",
    "france": "33",
    "spain": "34",
    "portugal": "351",
    "italy": "39",
    "netherlands": "31",
    "belgium": "32",
    "luxembourg": "352",
    "switzerland": "41",
    "austria": "43",
    "sweden": "46",
    "norway": "47",
    "denmark": "45",
    "finland": "358",
    "iceland": "354",
    "poland": "48",
    "czechia": "420",
    "czech republic": "420",
    "slovakia": "421",
    "hungary": "36",
    "romania": "40",
    "bulgaria": "359",
    "greece": "30",
    "croatia": "385",
    "slovenia": "386",
    "serbia": "381",
    "ukraine": "380",
    "russia": "7",
    "russian federation": "7",
    "kazakhstan": "7",
    "lithuania": "370",
    "latvia": "371",
    "estonia": "372",
    "turkey": "90",
    "türkiye": "90",
    "china": "86",
    "japan": "81",
    "south korea": "82",
    "korea": "82",
    "singapore": "65",
    "malaysia": "60",
    "indonesia": "62",
    "thailand": "66",
    "vietnam": "84",
    "philippines": "63",
    "myanmar": "95",
    "cambodia": "855",
    "laos": "856",
    "pakistan": "92",
    "bangladesh": "880",
    "sri lanka": "94",
    "nepal": "977",
    "afghanistan": "93",
    "uzbekistan": "998",
    "united arab emirates": "971",
    "uae": "971",
    "saudi arabia": "966",
    "qatar": "974",
    "kuwait": "965",
    "oman": "968",
    "bahrain": "973",
    "jordan": "962",
    "lebanon": "961",
    "israel": "972",
    "iraq": "964",
    "iran": "98",
    "syria": "963",
    "egypt": "20",
    "south africa": "27",
    "nigeria": "234",
    "kenya": "254",
    "ghana": "233",
    "morocco": "212",
    "algeria": "213",
    "tunisia": "216",
    "ethiopia": "251",
    "brazil": "55",
    "argentina": "54",
    "mexico": "52",
    "colombia": "57",
    "chile": "56",
    "peru": "51",
    "venezuela": "58",
    "ecuador": "593",
    "uruguay": "598",
    "paraguay": "595",
    "bolivia": "591",
    "panama": "507",
    "costa rica": "506",
    "guatemala": "502",
}

# All dial codes represented in the map (plus the shared-code extras) — used
# to split "+<cc><national>" correctly.
_KNOWN_DIAL_CODES = frozenset(set(_COUNTRY_DIAL.values()))

# Longest names first so "united states" wins over shorter overlapping names.
_COUNTRY_NAMES_SORTED = sorted(_COUNTRY_DIAL, key=len, reverse=True)


def _find_country_in_line(line: str) -> tuple[str, str] | None:
    """(dial_code, country_name) for the first country mentioned in a line."""
    low = line.lower()
    for name in _COUNTRY_NAMES_SORTED:
        if re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", low):
            return _COUNTRY_DIAL[name], name
    return None


def infer_country_dial(html: str) -> tuple[str | None, str | None]:
    """Infer the profile owner's country from their profile details.

    Priority:
    1. Country named inside location-like lines (profile top card, Experience
       entries' locations) — the most reliable signal.
    2. Last resort: the most-mentioned country across all visible lines,
       requiring at least 2 mentions to avoid one-off false positives.

    Returns (dial_code, country_name); (None, None) when no country is
    confidently identifiable — callers must then NOT attach a country code.
    """
    if not html or not html.strip():
        return None, None
    text = visible_text(html)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    # 1) Location-like lines first (top card + experience locations).
    candidates: list[str] = []
    for line in lines:
        if LOCATION_RE.match(line):
            candidates.append(line)
            if len(candidates) >= 5:
                break
    for entry in extract_experience_section(html):
        loc = entry.get("location")
        if loc:
            candidates.append(loc)

    for line in candidates:
        found = _find_country_in_line(line)
        if found:
            return found

    # 2) Most-mentioned country fallback (>= 2 mentions).
    from collections import Counter

    counts: Counter = Counter()
    names: dict[str, str] = {}
    for line in lines:
        found = _find_country_in_line(line)
        if found:
            counts[found[0]] += 1
            names.setdefault(found[0], found[1])
    if counts:
        cc, n = counts.most_common(1)[0]
        if n >= 2:
            return cc, names.get(cc)
    return None, None


# ---------------------------------------------------------------- phone formatting
def _split_cc(digits: str) -> tuple[str, str]:
    """Split leading country code from the rest of the digits."""
    for cc_len in (1, 2, 3):
        national_len = len(digits) - cc_len
        if not (6 <= national_len <= 13):
            continue
        cc = digits[:cc_len]
        if cc in _KNOWN_DIAL_CODES:
            return cc, digits[cc_len:]
    # Unknown shape: heuristic split (2-digit cc when that leaves a plausible
    # national number, else 1-digit).
    if len(digits) >= 10:
        return digits[:2], digits[2:]
    return digits[:1], digits[1:]


def _group_generic(n: str) -> str:
    """Readable grouping for countries without a specific rule."""
    length = len(n)
    if length <= 4:
        return n
    if length <= 6:
        return f"{n[:2]} {n[2:]}"
    if length == 7:
        return f"{n[:3]} {n[3:]}"
    if length == 8:
        return f"{n[:4]} {n[4:]}"
    if length in (9, 10):
        return f"{n[:3]} {n[3:6]} {n[6:]}"
    if length == 11:
        return f"{n[:4]} {n[4:7]} {n[7:]}"
    return " ".join(n[i : i + 4] for i in range(0, length, 4))


def _format_national(cc: str, national: str) -> str:
    """National (subscriber) part formatting per country convention."""
    if cc == "1" and len(national) == 10:  # NANP (US/Canada)
        return f"{national[:3]} {national[3:6]} {national[6:]}"
    if cc == "91":  # India
        if len(national) == 10 and national[0] in "6789":
            return f"{national[:5]} {national[5:]}"  # mobile 5-5
        if len(national) == 10:
            return f"{national[:2]} {national[2:6]} {national[6:]}"  # landline 2-4-4
        return _group_generic(national)
    if cc == "44" and len(national) == 10:  # United Kingdom
        if national.startswith("7"):
            return f"{national[:4]} {national[4:]}"  # mobile 4-6
        if national.startswith("2"):
            return f"{national[:2]} {national[2:6]} {national[6:]}"  # London 2-4-4
        return _group_generic(national)
    if cc == "61" and len(national) == 9:  # Australia
        return f"{national[:2]} {national[2:5]} {national[5:]}"
    if cc == "61" and len(national) == 10:
        return f"{national[:3]} {national[3:6]} {national[6:]}"
    return _group_generic(national)


def format_phone(raw: str, cc: str | None = None) -> str:
    """Normalize a phone string to a consistent, high-quality format.

    Country-code resolution order:
    1. The number's own explicit code: '+91…', '0091…', or NANP '1XXXXXXXXXX'.
    2. *cc* — the country code inferred from the profile's location details
       (see :func:`infer_country_dial`). Applied to bare national numbers.
    3. Neither: the digits are preserved with normalized spacing — a country
       code is NEVER guessed.

    Handles all common shapes: with/without '+', '00' international prefix,
    trunk '0', parentheses, dashes, dots and arbitrary spacing.
    """
    raw = (raw or "").strip()
    if not raw:
        return raw
    digits = re.sub(r"\D", "", raw)
    if not digits:
        return re.sub(r"\s+", " ", raw)

    explicit_cc: str | None = None
    stripped = raw.lstrip()
    if stripped.startswith("+"):
        explicit_cc, national = _split_cc(digits)
    elif digits.startswith("00") and len(digits) > 4:
        explicit_cc, national = _split_cc(digits[2:])
    else:
        national = digits
        if len(national) == 11 and national.startswith("1"):
            explicit_cc, national = "1", national[1:]  # NANP
        elif national.startswith("0") and len(national) >= 10:
            national = national[1:]  # national trunk prefix

    effective_cc = explicit_cc or (cc.lstrip("+") if cc else None)
    if not effective_cc:
        # No country code available: normalize separators, never guess a code.
        return re.sub(r"[\s.\-()]+", " ", raw).strip()
    return f"+{effective_cc} {_format_national(effective_cc, national)}"


# ---------------------------------------------------------------- enrichment bundle
def collect_enrichment(html: str, country_cc: str | None = None) -> dict[str, Any]:
    """High-quality business enrichment that needs no models.

    Returns the full Experience-section entries plus every contact detail
    found on the page (emails, phones raw+formatted with country provenance,
    external urls, inferred country).
    """
    text = visible_text(html)
    phone_cc, cc_source = _resolve_phone_country(html, country_cc)
    phones = []
    seen_national: set[str] = set()
    for raw in extract_all_phones(text):
        national = extract_national_digits(raw)
        if not national or national in seen_national:
            continue  # same number in a different written shape
        seen_national.add(national)
        source_cc = _source_country_code(raw)
        effective_cc = source_cc or phone_cc
        cc_src = "in_number" if source_cc else cc_source
        phones.append(
            {
                "raw": raw,                                   # as written on the page
                "national": national,                         # == data.phone (no country code)
                "with_country_code": format_phone(raw, effective_cc) if effective_cc else None,
                "country_code": effective_cc,
                "country_source": cc_src,
            }
        )
    return {
        "experience_entries": extract_experience_section(html),
        "emails": extract_all_emails(text),
        "phones": phones,
        "urls": extract_all_urls(html),
        "country": {"dial_code": phone_cc, "source": cc_source},
    }


_LINKEDIN_PROFILE_RE = re.compile(
    r"(?:https?://)?(?:[a-z]{2,3}\.)?linkedin\.com/in/([^/?#]+)", re.I
)


def _find_linkedin_in(src: str) -> tuple[str | None, str | None]:
    """(canonical profile URL, label) for the first linkedin.com/in/ link.

    Canonicalises to https://www.linkedin.com/in/<username>, dropping LinkedIn's
    trailing junk (/overlay/contact-info/, /recent-activity/, tracking params).
    """
    if not src:
        return None, None
    parser = HTMLParser(src)
    for a in parser.css("a[href]"):
        href = (a.attributes or {}).get("href", "") or ""
        m = _LINKEDIN_PROFILE_RE.search(href)
        if not m:
            continue
        value = f"https://www.linkedin.com/in/{m.group(1)}"
        label = " ".join((a.text() or "").split())[:80] or None
        return value, label
    return None, None


def _find_linkedin(html: str) -> tuple[str | None, dict | None]:
    # Contact modal / top card first (the person's own profile), then the page.
    for src in (contact_modal_html(html), html):
        value, label = _find_linkedin_in(src)
        if value:
            return value, _evidence("href_linkedin", "href", label)
    return None, None


def extract_linkedin(html: str) -> str | None:
    value, _ = _find_linkedin(html)
    return value


_LINKEDIN_SAFETY_MARKER = "linkedin.com/safety/go/"


def _unwrap_linkedin_redirect(href: str) -> str | None:
    """LinkedIn wraps outbound links in /safety/go/?url=<encoded-target>.

    Return the decoded target URL when *href* is such a wrapper, else None.
    This is how a member's real website (and other external links) surface on
    LinkedIn — without unwrapping, the target hides behind linkedin.com.
    """
    if not href or _LINKEDIN_SAFETY_MARKER not in href.lower():
        return None
    try:
        target = parse_qs(urlparse(href).query).get("url", [None])[0]
    except Exception:
        return None
    if target and target.startswith(("http://", "https://")):
        return target
    return None


def _resolve_href(raw_href: str) -> str:
    """Real destination of an <a href>: unwrap LinkedIn redirects, then drop
    tracking query params."""
    target = _unwrap_linkedin_redirect(raw_href)
    if target:
        return target
    return raw_href.split("?")[0]


def _iter_external_links(html: str, skip_hosts):
    """Yield (href, label) for external http(s) links that are not social,
    unwrapping LinkedIn safety redirects to their real target."""
    if not html:
        return
    parser = HTMLParser(html)
    for a in parser.css("a[href]"):
        raw = (a.attributes or {}).get("href") or ""
        if not raw:
            continue
        href = _resolve_href(raw)
        if not href.startswith(("http://", "https://")):
            continue
        low = href.lower()
        if any(host in low for host in skip_hosts):
            continue
        label = " ".join((a.text() or "").split())[:80] or None
        yield href, label


def _find_website(html: str) -> tuple[str | None, dict | None]:
    """First external http(s) link that is not LinkedIn/social media.

    Contact-modal first (the person's own linked website, e.g. their company
    site), then the rest of the page — so a news article or random link elsewhere
    on the page can't win over the website they actually published.
    """
    for src in (contact_modal_html(html), html):
        for href, label in _iter_external_links(src, SOCIAL_HOSTS):
            return href, _evidence("href_external", "href", label)
    return None, None


def extract_website(html: str) -> str | None:
    value, _ = _find_website(html)
    return value


def find_person_website(html: str) -> str | None:
    """The person's own website (not a social profile), contact-modal first.

    LinkedIn surfaces a member's linked website in the Contact-info modal and
    the top card (behind a /safety/go/ redirect, which is unwrapped here). That
    site often publishes the contact email/phone in its header/footer/Contact
    page, so it is the gateway to deeper enrichment.
    """
    modal = contact_modal_html(html)
    for href, _label in _iter_external_links(modal, SOCIAL_HOSTS):
        return href
    for href, _label in _iter_external_links(html, SOCIAL_HOSTS):
        return href
    return None


def extract_contact_details(html: str) -> tuple[list[str], list[str]]:
    """Emails + phones from a page's visible text AND its mailto:/tel: links.

    Used for website enrichment: contact details are frequently only in a
    mailto:/tel: href (header/footer/Contact page), not in visible text.
    """
    if not html:
        return [], []
    text = visible_text(html)
    emails = list(extract_all_emails(text))
    phones = list(extract_all_phones(text))
    for m in re.finditer(r"mailto:([^\"'?>\s]+)", html, re.I):
        candidate = m.group(1).strip().lower()
        if EMAIL_RE.match(candidate) and candidate not in emails:
            emails.append(candidate)
    for m in re.finditer(r"tel:([^\"'?>\s]+)", html, re.I):
        candidate = m.group(1).strip()
        digits = re.sub(r"\D", "", candidate)
        if 7 <= len(digits) <= 15 and candidate not in phones:
            phones.append(candidate)
    return emails, phones


# ---------------------------------------------------------------- field dispatch
def _exp_evidence(entry: dict[str, Any]) -> dict[str, Any]:
    context = " | ".join(
        str(v)
        for v in (
            entry.get("job_title"),
            entry.get("company"),
            entry.get("dates"),
            entry.get("duration"),
            entry.get("location"),
        )
        if v
    )
    return _evidence("experience_section", "section:Experience", context[:200])


# Source-reliability hierarchy for contact details (email / phone / website /
# links). Regions are searched in this order and the first hit wins; every
# result is annotated with the section it came from and how trustworthy that
# section is, so provenance is always visible to the consumer.
_CONTACT_RELIABILITY = {
    "contact_modal": "high",  # the person's own "Contact info" modal
    "profile": "high",        # top card / About / Experience — own profile
    "activity": "medium",     # Activity feed — own posts on a profile, but on
    #                         # feed pages this is other people's content
    "page": "medium",         # a link present on the page, section unknown
    "feed": "low",            # non-profile feed content (other people's posts)
    "other": "low",
}


def _first_contact(find_fn, regions) -> tuple[Any, dict | None]:
    """Search (source, region) pairs in priority order.

    ``find_fn(region)`` returns ``(value, evidence|None)``. The first non-empty
    hit wins and is annotated with ``source_section`` + ``reliability``.
    """
    for source, region in regions:
        if not region:
            continue
        try:
            value, ev = find_fn(region)
        except Exception:
            continue
        if value:
            ev = dict(ev) if ev else {}
            ev["source_section"] = source
            ev["reliability"] = _CONTACT_RELIABILITY.get(source, "low")
            return value, ev
    return None, None


def _extract_field_ev(field: str, ctx: dict[str, Any]) -> tuple[Any, dict | None]:
    key = field.lower()
    html = ctx["html"]
    text = ctx["text"]
    exp = ctx["exp"]

    if "email" in key or "mail" in key:
        # Contact-info modal first, then own profile, then feed — never guess.
        value, ev = _first_contact(ctx["find_email"], ctx["email_regions"])
        if value is None:
            value, ev = _find_email(html)  # last resort: mailto hrefs / JSON
            if ev is not None:
                ev["source"] = "raw_html"
                ev["source_section"] = "other"
                ev["reliability"] = _CONTACT_RELIABILITY["other"]
        return value, ev
    if any(k in key for k in ("phone", "mobile", "telephone", "cell", "whatsapp")):
        return _first_contact(ctx["find_phone"], ctx["email_regions"])
    if "linkedin" in key:
        return _first_contact(ctx["find_linkedin"], ctx["href_regions"])
    if any(k in key for k in ("website", "url", "link", "portfolio")):
        return _first_contact(ctx["find_website"], ctx["href_regions"])
    if "experience" in key or "years" in key:
        # Priority: Experience section, then conservative patterns on the
        # person's OWN profile text (never the feed).
        if exp and (exp.get("duration") or exp.get("dates")):
            return (exp.get("duration") or exp.get("dates")), ctx["exp_ev"]
        return _find_experience(ctx["pre_activity"])
    if "company" in key or "employer" in key or "organization" in key:
        # Priority: Experience section, then the top-card headline.
        if exp and exp.get("company"):
            return exp["company"], ctx["exp_ev"]
        return ctx["company"], ctx["title_ev"]
    if "title" in key or "position" in key or "role" in key or "headline" in key:
        # Priority: Experience section, then the top-card headline.
        if exp and exp.get("job_title"):
            return exp["job_title"], ctx["exp_ev"]
        return ctx["title"], ctx["title_ev"]
    if "location" in key or "address" in key or "city" in key:
        return _find_location(text)
    if ("name" in key and not any(k in key for k in ("user", "file", "company", "field"))) or key in (
        "full_name",
        "person",
        "candidate",
    ):
        return _find_name(html)
    return None, None


def _resolve_phone_country(
    html: str, country_cc: str | None
) -> tuple[str | None, str]:
    """(dial_code, source) for phone formatting: explicit override, else
    inferred from the profile's own location details, else nothing."""
    if country_cc:
        return country_cc.lstrip("+"), "explicit"
    inferred_cc, country_name = infer_country_dial(html)
    if inferred_cc:
        return inferred_cc, f"profile_inferred:{country_name}"
    return None, "none"


def deterministic_extract_with_evidence(
    html: str, schema: dict[str, Any] | None = None, country_cc: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fill every schema property deterministically, with source awareness.

    Source-reliability hierarchy applied:
      * job_title / company  -> Experience section, then the TOP-CARD headline
        only (never the Activity feed; null on feed pages, which have no single
        profile owner).
      * email / phone / links -> contact-info modal, then own profile, then feed.
    Returns (values, evidence); each evidence entry carries method, source
    section, reliability and a context snippet.
    """
    properties = (schema or {}).get("properties") or {}
    if not html or not html.strip():
        return {name: None for name in properties}, {}

    text = visible_text(html)
    is_profile = is_profile_page(text)

    # --- job title / company: Experience section, then the top card. ---
    # top_card_text stops at the first section heading, so on a profile page
    # the Activity/feed prose (e.g. a post mentioning "CEO at …") can never
    # leak into job_title/company. The conservative headline guards reject
    # ordinary prose everywhere else.
    exp_entries = extract_experience_section(html)
    exp = exp_entries[0] if exp_entries else None
    exp_ev = _exp_evidence(exp) if exp else None
    title, company, title_ev = _find_job_title_and_company(top_card_text(text))

    # --- contact-info regions, in reliability order. ---
    modal_html = contact_modal_html(html)
    modal_text = visible_text(modal_html) if modal_html else ""
    pre_activity = text_before_first_heading(text, "activity")
    activity_text = text_from_first_heading(text, "activity")
    if is_profile:
        email_regions = [
            ("contact_modal", modal_text),
            ("profile", pre_activity),
            ("activity", activity_text),
        ]
    else:
        email_regions = [
            ("contact_modal", modal_text),
            ("feed", text),
        ]
    href_regions = [
        ("contact_modal", modal_html),
        ("page", html),
    ]

    phone_cc, cc_source = _resolve_phone_country(html, country_cc)

    ctx: dict[str, Any] = {
        "html": html,
        "text": text,
        "pre_activity": pre_activity,
        "exp": exp,
        "exp_ev": exp_ev,
        "title": title,
        "company": company,
        "title_ev": title_ev,
        "find_email": _find_email,
        "find_phone": lambda region: _find_phone(region, phone_cc, cc_source),
        "find_linkedin": _find_linkedin,
        "find_website": _find_website,
        "email_regions": email_regions,
        "href_regions": href_regions,
    }

    values: dict[str, Any] = {}
    evidence: dict[str, Any] = {}
    for name in properties:
        try:
            value, ev = _extract_field_ev(str(name), ctx)
            values[name] = value
            if ev is not None:
                evidence[name] = ev
        except Exception:  # never let one field break the whole extraction
            values[name] = None
    return values, evidence


def deterministic_extract(
    html: str, schema: dict[str, Any] | None = None, country_cc: str | None = None
) -> dict[str, Any]:
    """Fill every schema property deterministically; unfound fields stay null."""
    values, _ = deterministic_extract_with_evidence(html, schema, country_cc)
    return values


SOCIAL_HOSTS = (
    "linkedin.com",
    "facebook.com",
    "twitter.com",
    "x.com",
    "instagram.com",
    "youtube.com",
    "tiktok.com",
)


def extract_all_urls(html: str, skip_hosts: tuple[str, ...] = SOCIAL_HOSTS) -> list[str]:
    """External http(s) links (hrefs), deduplicated, social/media hosts skipped."""
    parser = HTMLParser(html)
    seen: set[str] = set()
    out: list[str] = []
    for a in parser.css("a[href]"):
        href = ((a.attributes or {}).get("href") or "").split("?")[0]
        if not href.startswith(("http://", "https://")):
            continue
        low = href.lower()
        if any(host in low for host in skip_hosts):
            continue
        if href not in seen:
            seen.add(href)
            out.append(href)
    return out


def fill_missing(
    merged: dict[str, Any],
    html: str,
    schema: dict[str, Any] | None,
    warnings: list[str] | None = None,
    evidence: dict[str, Any] | None = None,
    country_cc: str | None = None,
) -> list[str]:
    """Deterministic guardrail: fill null/empty fields with rule-based values.

    Never overwrites values the model already produced. Returns the list of
    filled field names; when *evidence* is given, provenance for each filled
    field is recorded there.
    """
    rules_data, rules_ev = deterministic_extract_with_evidence(html, schema, country_cc)
    filled = [
        key
        for key, value in rules_data.items()
        if value is not None and not merged.get(key)
    ]
    for key in filled:
        merged[key] = rules_data[key]
        if evidence is not None and key in rules_ev:
            evidence[key] = rules_ev[key]
    if filled and warnings is not None:
        warnings.append("rules_filled:" + ",".join(filled))
    return filled