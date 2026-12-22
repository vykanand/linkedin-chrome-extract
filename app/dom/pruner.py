"""Stage 1 — Deterministic DOM pruning with selectolax (C-based).

Strips ~85-95% page noise (<script>, <style>, SVG, tracking pixels, hidden
nav/ads/cookie banners) in a few milliseconds so the LLM sees a small,
high-signal DOM.
"""

from __future__ import annotations

import re
from typing import Final

from selectolax.lexbor import LexborHTMLParser as HTMLParser, LexborNode as Node

# Tags that are almost always noise for extraction.
REMOVE_TAGS: Final[frozenset[str]] = frozenset({
    "script", "style", "noscript", "svg", "math",
    "iframe", "nav", "footer", "aside", "meta",
    "link", "button", "input", "select", "textarea",
    "canvas", "picture", "source", "track", "form",
    "header",
})

# Class / id hints for tracking pixels, ads, cookie banners, popups, widgets.
NOISE_CLASSES: Final[frozenset[str]] = frozenset({
    "ad", "ads", "advertisement", "banner", "popup", "modal",
    "cookie", "consent", "newsletter", "social", "share",
    "tracking", "tracker", "pixel", "widget", "related",
    "recommended", "comments", "comment", "sidebar",
    "sponsored", "promoted",
})
NOISE_IDS: Final[frozenset[str]] = frozenset({
    "ad", "ads", "banner", "popup", "modal", "cookie",
    "consent", "newsletter", "social-share", "tracking-pixel",
    "fb-root", "google_ads", "adslot",
})

HIDDEN_STYLE_RE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
# Class/id tokens are delimited by whitespace and common naming separators.
_ATTR_TOKEN_RE = re.compile(r"[\s\-_/:.]+")


def _attr_is_noise(value: str, noise: frozenset[str]) -> bool:
    """Match noise keywords as whole class/id tokens, never as substrings.

    Substring matching is unsafe: obfuscated/minified class names (e.g.
    LinkedIn's ``fcuiad``) and ordinary words (``header``, ``load``,
    ``shadow``, ``thread``) all contain ``ad``, and naive matching silently
    deletes real content. We therefore split the attribute into tokens and
    compare whole tokens (plus an exact full-string match for ids like
    ``fb-root`` / ``adslot``).
    """
    if not value:
        return False
    v = value.lower()
    if v in noise:
        return True
    return any(tok in noise for tok in _ATTR_TOKEN_RE.split(v) if tok)


def _is_noise(node: Node) -> bool:
    tag = node.tag
    if tag in REMOVE_TAGS:
        return True

    class_attr = (node.attributes or {}).get("class", "") or ""
    if _attr_is_noise(class_attr, NOISE_CLASSES):
        return True

    node_id = (node.attributes or {}).get("id", "") or ""
    if _attr_is_noise(node_id, NOISE_IDS):
        return True

    # Hidden via inline style.
    style = (node.attributes or {}).get("style", "") or ""
    if HIDDEN_STYLE_RE.search(style):
        return True

    # aria-hidden / hidden attribute.
    attrs = node.attributes or {}
    if attrs.get("aria-hidden") == "true":
        return True
    if attrs.get("hidden") is not None:
        return True

    # 1x1 tracking pixels.
    if tag == "img":
        try:
            w = int(attrs.get("width", "0") or 0)
            h = int(attrs.get("height", "0") or 0)
            if w <= 1 and h <= 1:
                return True
        except (TypeError, ValueError):
            pass
        src = (attrs.get("src") or "").lower()
        if any(tok in src for tok in ("pixel", "tracking", "beacon")):
            return True

    return False


def prune_html(html: str, keep_main_only: bool = False) -> str:
    """Return a cleaned HTML string with noise tags/nodes removed.

    When ``keep_main_only`` is set the <main>/<article> subtree is kept — but
    modal dialogs are preserved as well, because LinkedIn renders the
    Contact-info overlay (the member's website / contact links) as a portal
    OUTSIDE <main>. Dropping it would silently lose high-reliability contact
    data, so dialogs are appended back after pruning.
    """
    if not html or not html.strip():
        return ""

    parser = HTMLParser(html)

    # Prune noise across the whole document (covers <main> and any dialog).
    for node in list(parser.root.traverse()):
        if _is_noise(node):
            node.decompose()

    if keep_main_only:
        main = parser.css_first("main, article, [role='main']")
        if main is not None:
            parts = [main.html or ""]
            # Preserve modal dialogs: LinkedIn renders the Contact-info overlay
            # (member website / contact links) as a portal OUTSIDE <main>, as a
            # native <dialog> and/or role=dialog. Without this, keep_main_only
            # silently drops that high-reliability contact data.
            seen = set()
            for dlg in parser.css("[role='dialog'], [aria-modal='true'], dialog"):
                if id(dlg) in seen:
                    continue
                seen.add(id(dlg))
                frag = dlg.html or ""
                if frag:
                    parts.append(frag)
            cleaned = "\n".join(parts)
        else:
            cleaned = parser.root.html or ""
    else:
        cleaned = parser.root.html or ""

    cleaned = COMMENT_RE.sub("", cleaned)
    # Collapse whitespace between tags to keep the payload compact.
    cleaned = re.sub(r">\s+<", "><", cleaned)
    return cleaned
