"""Tests for the selectolax DOM pruner (offline, no vLLM required)."""

from app.dom.pruner import prune_html


RAW = """
<html>
  <head>
    <script>alert('xss')</script>
    <style>body{display:none}</style>
    <noscript>no js</noscript>
    <svg width="100"><path d="M0 0"/></svg>
  </head>
  <body>
    <nav class="nav-menu">Navigation</nav>
    <div class="ad-banner">Ad</div>
    <footer id="site-footer">Footer</footer>
    <img src="tracking-pixel.gif" width="1" height="1"/>
    <main>
      <article>
        <h1>Article Title</h1>
        <p>Real content here.</p>
        <a href="https://example.com">Link</a>
      </article>
    </main>
    <div class="modal popup">Popup</div>
  </body>
</html>
"""


def test_removes_noise():
    cleaned = prune_html(RAW)
    assert "<script" not in cleaned
    assert "<style" not in cleaned
    assert "<svg" not in cleaned
    assert "<nav" not in cleaned
    assert "<footer" not in cleaned
    assert "tracking-pixel" not in cleaned
    assert "modal" not in cleaned
    assert "Article Title" in cleaned
    assert "Real content here." in cleaned


def test_keep_main_only():
    cleaned = prune_html(RAW, keep_main_only=True)
    assert "Navigation" not in cleaned
    assert "Footer" not in cleaned
    assert "Article Title" in cleaned
    assert "Real content here." in cleaned
