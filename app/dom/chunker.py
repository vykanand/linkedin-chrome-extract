"""Semantic HTML chunking (replaces fragile CSS class selectors).

Delegates to app.dom.semantic, which chunks by semantic structure (landmarks,
headings, lists, tables, definition lists, structural repetition) instead of
class names like .profile-card / .product-card that break on redesigns.
"""

from __future__ import annotations

from app.dom.semantic import accessibility_text, chunk_semantically

__all__ = ["chunk_html", "accessibility_text"]


def chunk_html(html: str, max_chars: int = 4000, many: bool = False) -> list[str]:
    """Semantic chunking; many=True emits one chunk per record."""
    return chunk_semantically(html, max_chars=max_chars, many=many)
