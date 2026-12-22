/**
 * popup.js — Chrome extension popup logic.
 *
 * 1. Click "Extract".
 * 2. Grab the active tab's full HTML (wait ~1.5s so lazy-loaded/hidden
 *    content is included).
 * 3. POST it to the DOM scraper API (output_format=json with a LinkedIn
 *    profile schema).
 * 4. Render both the extracted data (preview) and the full JSON response
 *    side-by-side inside the popup.
 */

const API_URL = "http://localhost:8000/api/v1/extract";

// Default LinkedIn-style profile schema the model is guided to fill.
// website/linkedin are pulled from the contact-info modal (highest reliability)
// and used to fetch deeper contact details from the person's own site.
// location is the profile's own location (top card / contact modal).
const DEFAULT_SCHEMA = {
  type: "object",
  properties: {
    job_title: { type: ["string", "null"] },
    company_name: { type: ["string", "null"] },
    location: { type: ["string", "null"] },
    experience: { type: ["string", "null"] },
    email: { type: ["string", "null"] },
    phone: { type: ["string", "null"] },
    website: { type: ["string", "null"] },
    linkedin: { type: ["string", "null"] }
  },
  required: ["job_title", "company_name", "email", "phone"]
};

function htmlEscape(str) {
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function prettyJson(value) {
  return JSON.stringify(value, null, 2);
}

function setStatus(msg) {
  const el = document.getElementById("status");
  el.textContent = msg || "";
}

function setError(msg) {
  const el = document.getElementById("error");
  el.style.display = msg ? "block" : "none";
  el.textContent = msg;
}

function showResult(dataObj, fullObj) {
  document.getElementById("result").style.display = "grid";
  const container = document.getElementById("result");

  let preview = "";
  if (dataObj && typeof dataObj === "object") {
    preview = `
      <div>
        <h4>Extracted Data</h4>
        <pre class="preview-json">${prettyJson(dataObj)}</pre>
      </div>
    `;
  } else if (dataObj && typeof dataObj === "string") {
    preview = `
      <div>
        <h4>Extracted Data</h4>
        <pre class="preview-json">${htmlEscape(dataObj)}</pre>
      </div>
    `;
  } else {
    preview = `<div><h4>Extracted Data</h4><pre class="preview-json">null</pre></div>`;
  }

  const full = `
    <div class="full-json">
      <h4>Full Response</h4>
      <pre class="full-response">${prettyJson(fullObj)}</pre>
    </div>
  `;

  container.innerHTML = preview + full;
}

async function getTabHtml() {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tabs.length) throw new Error("No active tab found");

  const tab = tabs[0];

  // Delegate to the shared harvest.js module (loaded as a content script in
  // this same isolated world). It scrolls to mount lazy sections, opens the
  // contact-info modal, then returns a CLEAN compact HTML snapshot (noise
  // stripped) plus diagnostics. Falls back to a raw snapshot if absent.
  const results = await chrome.scripting.executeScript({
    target: { tabId: tab.id },
    func: async () => {
      if (typeof window.__domScraperHarvest === "function") {
        return await window.__domScraperHarvest();
      }
      return { html: document.documentElement.outerHTML, diag: { fallback: true } };
    },
  });

  return results[0].result; // { html, diag }
}

document.getElementById("extractBtn").addEventListener("click", async () => {
  document.getElementById("extractBtn").disabled = true;
  document.getElementById("extractBtn").textContent = "Extracting…";
  setStatus("");
  setError("");
  document.getElementById("result").style.display = "none";

  try {
    setStatus("Capturing page HTML (scrolling + contact info)…");
    const { html, diag } = await getTabHtml();

    // Report what the capture actually saw — exposes lazy-loading + cleaning.
    let capMsg;
    if (diag && diag.fallback) {
      capMsg = "⚠ harvest.js not loaded — reload the extension AND refresh this page (sent raw HTML)";
    } else {
      const sections = (diag && diag.sectionsFound) || [];
      capMsg = `Sections rendered: ${sections.length ? sections.join(", ") : "none"}`;
      if (diag && diag.contactModalOpened) capMsg += " · contact-info modal opened";
      if (!sections.includes("experience")) {
        capMsg += " · ⚠ Experience not rendered (lazy load)";
      }
      if (diag && diag.cleaned && diag.rawBytes) {
        const kb = (n) => `${Math.round(n / 1024)}KB`;
        const pct = Math.round((1 - diag.cleanBytes / diag.rawBytes) * 100);
        capMsg += ` · harvested ${kb(diag.rawBytes)} → ${kb(diag.cleanBytes)} (−${pct}%)`;
      }
    }

    const resp = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        html,
        output_format: "json",
        schema: DEFAULT_SCHEMA,
        many: false,
        keep_main_only: true
      })
    });

    if (!resp.ok) {
      const text = await resp.text().catch(() => "");
      throw new Error(`HTTP ${resp.status}: ${text}`);
    }

    const result = await resp.json();

    // result.data is the extracted JSON object; result is the full Envelope.
    // Keep the capture diagnostic visible alongside the result.
    setStatus(capMsg);
    showResult(result.data, result);
  } catch (err) {
    console.error(err);
    setStatus("");
    setError(err.message || "Unknown error");
  } finally {
    document.getElementById("extractBtn").disabled = false;
    document.getElementById("extractBtn").textContent = "Extract";
  }
});
