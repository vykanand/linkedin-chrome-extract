"""Semantic / accessibility-style chunking and text (no brittle CSS class selectors).

Why: CSS class selectors (div.profile-card, tr.product-row, .card, ...) are the #1
source of scraping brittleness -- a redesign renames classes or re-wraps nodes and
selectors silently break. Instead we drive chunking/extraction from *semantic*
structure that is stable across redesigns: landmarks, heading (h1-h6) hierarchy,
lists (ul/ol), tables (table/tr/td/th), definition lists (dl/dt/dd), figures, and
structural repetition of record-like tags (li/tr/dt + repeated article/section).

No browser or heavy dependency is used: we compute an a11y-*like semantic view
statically with the already-installed lexbor parser. (A browser-computed
accessibility tree -- Playwright/Puppeteer -- is heavier/slower; not needed for
server-side extraction.)
"""

from __future__ import annotations

import re

from selectolax.lexbor import LexborHTMLParser as HTMLParser

# Leaf content blocks that carry extraction-relevant structure.
_LEAF_TAGS = {
    "h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "dt", "dd",
    "figcaption", "blockquote", "pre", "tr",
}
# Containers whose children are themselves semantic records.
_CONTAINER_TAGS = {"ul", "ol", "dl", "table", "figure"}
# Tags treated as "records" in many-mode (plus structurally-repeated article/section).
_RECORD_TAGS = ("li", "tr", "dt", "article", "section")
# Anything emitted on its own during the walk (avoids double-emission).
_SEMANTIC_TAGS = _LEAF_TAGS | _CONTAINER_TAGS

_WS_RE = re.compile(r"\s+")
# Minimum meaningful text length (skips lone separators/icons like "·" or "›").
_MIN_TEXT_LEN = 2


def _children(node):
    c = node.first_child
    while c is not None:
        yield c
        c = c.next


def _is_text(node) -> bool:
    return getattr(node, "tag", None) == "-text"


def _collapse(text: str | None) -> str:
    """Collapse whitespace so inline markup (spans, <b>, links) stays on one line."""
    return _WS_RE.sub(" ", text or "").strip()


def _meaningful(text: str) -> bool:
    return len(text) >= _MIN_TEXT_LEN


def _has_semantic_descendant(node) -> bool:
    """True if any descendant is a leaf/container tag (i.e. emitted on its own)."""
    stack = [c for c in _children(node) if not _is_text(c)]
    while stack:
        n = stack.pop()
        if n.tag in _SEMANTIC_TAGS:
            return True
        stack.extend(c for c in _children(n) if not _is_text(c))
    return False


def _content_root(parser):
    body = parser.css_first("body")
    return body if body is not None else parser.root


def _siblings(node):
    parent = node.parent
    if parent is None:
        return []
    return [s for s in _children(parent) if not _is_text(s)]


def _many_units(root) -> list[str]:
    """One unit per semantic record: li/tr/dt, plus structurally-repeated article/section."""
    units: list[str] = []
    for n in root.css(",".join(_RECORD_TAGS)):
        if n.tag in ("article", "section"):
            # Only treat as a record if it structurally repeats (sibling of same tag).
            if not any(s.tag == n.tag for s in _siblings(n) if s is not n):
                continue
        html = n.html or ""
        if html:
            units.append(html)
    return units


def _walk_units(root, max_chars: int) -> list[str]:
    """Document-order semantic units; small lists/tables kept intact, large ones split into records."""
    units: list[str] = []

    def emit(node) -> bool:
        tag = node.tag
        if tag in _CONTAINER_TAGS:
            html = node.html or ""
            if len(html) <= max_chars:
                units.append(html)
                return True
            # Large container -> decompose into record items.
            if tag == "table":
                for tr in node.css("tr"):
                    if tr.html:
                        units.append(tr.html)
            elif tag == "dl":
                for dt in node.css("dt"):
                    if dt.html:
                        units.append(dt.html)
            else:  # ul/ol
                for li in node.css("li"):
                    if li.html:
                        units.append(li.html)
            return True
        if tag in _LEAF_TAGS:
            if node.html:
                units.append(node.html)
            return True
        return False

    def recurse(node) -> None:
        for c in _children(node):
            if _is_text(c):
                # Direct text of a mixed container (e.g. "Hello <p>World</p>")
                # would otherwise be dropped.
                txt = _collapse(c.text())
                if _meaningful(txt):
                    units.append(txt)
                continue
            if emit(c):
                continue
            # Generic element (div/span/section/a/...): modern SPA pages keep
            # most content in plain divs/spans. If the node has no semantic
            # descendants, its text *is* the content -> emit it as one unit.
            # Otherwise descend so nested leaves/containers are emitted once.
            if _has_semantic_descendant(c):
                recurse(c)
            else:
                txt = _collapse(c.text())
                if _meaningful(txt):
                    units.append(txt)

    recurse(root)
    return units


def chunk_semantically(html: str, max_chars: int = 4000, many: bool = False) -> list[str]:
    """Split HTML into semantic chunks.

    many=False: pack semantic blocks into <= max_char chunks (single document).
    many=True:  one chunk per semantic record (li/tr/dt + repeated article/section).
    """
    if not html or not html.strip():
        return []
    parser = HTMLParser(html)
    root = _content_root(parser)
    units = _many_units(root) if many else _walk_units(root, max_chars)
    units = [u for u in units if u]

    if many:
        return units

    chunks: list[str] = []
    cur = ""
    for u in units:
        if len(cur) + len(u) + 1 > max_chars and cur:
            chunks.append(cur)
            cur = u
        else:
            cur = (cur + "\n" + u) if cur else u
    if cur:
        chunks.append(cur)

    # Hard cap so no chunk exceeds the limit (oversized single units).
    final: list[str] = []
    for c in chunks:
        if len(c) <= max_chars:
            final.append(c)
        else:
            for i in range(0, len(c), max_chars):
                final.append(c[i : i + max_chars])
    return final


def accessibility_text(html: str) -> str:
    """Compact a11y-*like text: heading hierarchy, lists, and tables as pipe rows.

    Optional input representation -- more stable and token-efficient than raw
    HTML. Note: ReaderLM-v2 is typically trained on HTML, so this is opt-in
    (see INPUT_MODE in settings); NuExtract also accepts text.
    """
    if not html or not html.strip():
        return ""
    parser = HTMLParser(html)
    root = _content_root(parser)
    out: list[str] = []

    def fmt_table(node) -> str:
        rows = node.css("tr")
        if not rows:
            return (node.text() or "").strip()
        lines = []
        for tr in rows:
            cells = tr.css("th, td")
            lines.append("| " + " | ".join((c.text() or "").strip() for c in cells) + " |")
        return "\n".join(lines)

    def walk(node) -> None:
        for c in _children(node):
            if _is_text(c):
                txt = _collapse(c.text())
                if _meaningful(txt):
                    out.append(txt)
                continue
            tag = c.tag
            if tag == "table":
                out.append(fmt_table(c))
            elif tag == "tr":
                cells = c.css("th, td")
                out.append("| " + " | ".join((x.text() or "").strip() for x in cells) + " |")
            elif tag in _CONTAINER_TAGS:
                walk(c)
            elif tag in _LEAF_TAGS:
                if tag.startswith("h"):
                    lvl = int(tag[1])
                    out.append("#" * min(lvl, 6) + " " + (c.text() or "").strip())
                elif tag == "li":
                    out.append("- " + (c.text() or "").strip())
                elif tag in ("td", "th"):
                    pass  # handled inside table/tr
                else:
                    txt = (c.text() or "").strip()
                    if txt:
                        out.append(txt)
            elif _has_semantic_descendant(c):
                walk(c)
            else:
                # Generic div/span without semantic children: its text is content.
                txt = _collapse(c.text())
                if _meaningful(txt):
                    out.append(txt)

    walk(root)
    text = "\n".join(line for line in out if line and line.strip())
    return text
