// content.js — injects a floating "⚡ Extract" button on every page.
// On click, it sends the current page HTML to the DOM scraper API
// (output_format=json, default LinkedIn-style schema) and shows an overlay
// with the extracted data (preview) and the full response.

const API_URL = "http://localhost:8000/api/v1/extract";

// Default schema for LinkedIn‑like profiles (job title, company, experience,
// email, phone, plus website/linkedin from the contact-info modal).
const DEFAULT_SCHEMA = {
  "type": "object",
  "properties": {
    "job_title": { "type": ["string", "null"] },
    "company_name": { "type": ["string", "null"] },
    "experience": { "type": ["string", "null"] },
    "email": { "type": ["string", "null"] },
    "phone": { "type": ["string", "null"] },
    "website": { "type": ["string", "null"] },
    "linkedin": { "type": ["string", "null"] }
  },
  "required": ["job_title", "company_name", "email", "phone"]
};

function injectButton() {
  // Skip if already injected.
  if (document.getElementById("dom-scraper-extract-btn")) return;

  const btn = document.createElement("button");
  btn.id = "dom-scraper-extract-btn";
  btn.textContent = "⚡ Extract";
  btn.style.cssText = [
    "position:fixed", "bottom:20px", "right:20px", "z-index:999999",
    "padding:10px 14px", "background:#1a73e8", "color:#fff",
    "border:none", "border-radius:6px", "cursor:pointer",
    "font-size:14px", "box-shadow:0 2px 6px rgba(0,0,0,0.3)"
  ].join(";");
  btn.addEventListener("click", onExtractClick);

  document.body.appendChild(btn);
}

// Harvest the page via the shared harvest.js module (scroll + contact modal +
// clean compact HTML). Falls back to a raw snapshot if harvest.js is absent.
async function capturePageHtml() {
  if (typeof window.__domScraperHarvest === "function") {
    return await window.__domScraperHarvest();
  }
  return { html: document.documentElement.outerHTML, diag: { fallback: true } };
}

async function onExtractClick() {
  // Show a small loading overlay.
  createOverlay("Scrolling & capturing page…");
  let html, diag;
  try {
    ({ html, diag } = await capturePageHtml());
  } catch (err) {
    const overlay = createOverlay("Error", { error: err.message });
    renderOverlay(overlay, { error: err.message });
    return;
  }

  const sections = (diag && diag.sectionsFound) || [];
  if (!sections.includes("experience")) {
    // Surface the lazy-load diagnostic in the overlay title area.
    createOverlay("Extracting… (⚠ Experience section not rendered)");
  } else {
    createOverlay("Extracting…");
  }

  const payload = {
    html: html,
    output_format: "json",
    schema: DEFAULT_SCHEMA,
    many: false,
    keep_main_only: true
  };

  createOverlay("Extracting…");
  fetch(API_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  })
    .then((resp) => {
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      return resp.json();
    })
    .then((result) => {
      // result is the ExtractionResult: { data, confidence, model_used, chunks_processed, output_format, warnings }
      const overlay = createOverlay("Extracted Data", { data: result.data, response: result });
      renderOverlay(overlay, result);
    })
    .catch((err) => {
      const overlay = createOverlay("Error", { error: err.message });
      renderOverlay(overlay, { error: err.message });
    });
}

function createOverlay(title, content) {
  // Remove any existing overlay.
  const existing = document.getElementById("dom-scraper-extract-overlay");
  if (existing) existing.remove();

  const overlay = document.createElement("div");
  overlay.id = "dom-scraper-extract-overlay";
  overlay.style.cssText = [
    "position:fixed", "top:50%", "left:50%", "transform:translate(-50%,-50%)",
    "z-index:999999", "max-width:900px", "max-height:700px", "overflow:auto",
    "background:#fff", "border:2px solid #1a73e8", "border-radius:8px",
    "padding:20px", "box-shadow:0 4px 20px rgba(0,0,0,0.4)"
  ].join(";");
  overlay.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
    <strong>${title}</strong>
    <button id="dom-scraper-close" style="cursor:pointer;">✕</button>
  </div>`;

  const closeBtn = overlay.querySelector("#dom-scraper-close");
  closeBtn.addEventListener("click", () => overlay.remove());

  // content div for the result
  const contentDiv = document.createElement("div");
  contentDiv.id = "dom-scraper-overlay-content";
  overlay.appendChild(contentDiv);

  return overlay;
}

function renderOverlay(overlay, result) {
  const contentDiv = overlay.querySelector("#dom-scraper-overlay-content");
  let html = "";

  // Show the extracted data (preview).
  if (result.data) {
    html += `<h4>Extracted Data</h4><pre>${JSON.stringify(result.data, null, 2)}</pre>`;
  }
  // Show the full response.
  html += `<h4>Full Response</h4><pre>${JSON.stringify(result, null, 2)}</pre>`;
  if (result.error) {
    html = `<h4>Error</h4><pre>${result.error}</pre>`;
  }
  contentDiv.innerHTML = html;
}

// Inject the button once the page is ready.
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", injectButton);
} else {
  injectButton();
}
