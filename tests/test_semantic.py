"""Semantic/accessibility chunking tests: prove no reliance on fragile class selectors."""

from app.dom.chunker import chunk_html
from app.dom.semantic import accessibility_text


# Deliberately messy classes (the old brittle selectors) that must NOT matter.
HTML = """
<html><body>
  <nav>Nav</nav>
  <main>
    <h1>Article</h1>
    <p>Intro paragraph.</p>
    <div class="profile-card stupid-class"><h2>Alice</h2><p>alice@example.com</p></div>
    <ul><li>One</li><li>Two</li></ul>
    <table>
      <tr><th>Name</th><th>Val</th></tr>
      <tr><td>A</td><td>1</td></tr>
    </table>
  </main>
  <footer>Foot</footer>
</body></html>
"""


def test_single_captures_semantic_content_ignoring_classes():
    chunks = chunk_html(HTML, max_chars=100000)
    joined = "\n".join(chunks)
    # Content present regardless of class names / wrappers.
    assert "Article" in joined
    assert "Intro paragraph." in joined
    assert "alice@example.com" in joined
    assert "One" in joined and "Two" in joined
    assert "A" in joined and "1" in joined
    # Noise removed/irrelevant: footer not expected as content here (pruner handles that);
    # this test focuses on the chunker preserving semantic content.


def test_many_mode_splits_records():
    units = chunk_html(HTML, max_chars=100000, many=True)
    joined = "\n".join(units)
    # li/tr/dt records are split individually.
    assert "One" in joined and "Two" in joined
    assert "A" in joined and "1" in joined
    # Div-based card is NOT a record in many-mode (documented limitation).
    assert "alice@example.com" not in joined


def test_accessibility_text_formats_structure():
    text = accessibility_text(HTML)
    assert "Article" in text
    assert "One" in text and "Two" in text
    assert "|" in text  # table as pipe row
    assert "alice@example.com" in text


def test_pure_semantics_without_classes():
    # No classes/ids at all -- proves extraction does not depend on them.
    pure = """
    <main>
      <h1>Title</h1>
      <p>Body text.</p>
      <ul><li>a</li><li>b</li></ul>
    </main>
    """
    joined = "\n".join(chunk_html(pure, max_chars=100000))
    assert "Title" in joined and "Body text." in joined
    assert "a" in joined and "b" in joined
