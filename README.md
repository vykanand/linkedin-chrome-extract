# Production-Grade HTML DOM Scraper

Hybrid two-stage pipeline:

1. **Stage 1 — Deterministic DOM pruning** (`selectolax`, C-based): strips `<script>`, `<style>`, SVG, tracking pixels, hidden nav/ads/cookie banners in <3 ms, cutting input tokens up to 10×.
2. **Stage 2 — Purpose-built extraction on vLLM**:
   - `ReaderLM-v2` (1.5B, FP16/BF16) → clean Markdown / tables
   - `NuExtract-1.5` (3.8B, FP16/BF16) → strict nested JSON
3. **Stage 3 — Guided JSON Schema decoding (vLLM `guided_json` / Outlines) + Pydantic post-validation**, with regex guards for emails/URLs/phones/currencies and automatic fallback to a larger model on low confidence.

> Target latency: <100–200 ms per page on a single entry server GPU (L4 / T4 / RTX 3090 / 4090).

## Project layout

```
app/
  core/config.py          # pydantic-settings (env vars)
  dom/pruner.py           # Stage 1: selectolax DOM pruning (token-safe noise matching)
  dom/chunker.py          # Semantic chunking (delegates to dom/semantic.py)
  dom/semantic.py         # Structural chunking + a11y-like text (landmarks, headings,
                          # lists, tables, div/span text — no class selectors)
  llm/client.py           # Async vLLM client (OpenAI-compatible) + retries
  llm/prompts.py          # ReaderLM-v2 / NuExtract-1.5 system prompts
  schemas/extraction.py   # Pydantic models + JSON Schema generation + dynamic models
  validators/field.py     # Stage 3: email / url / phone / currency validators
  services/extractor.py   # Stage 2+3 orchestration + fallback guardrail
  services/rules.py       # Deterministic rule-based extraction (offline/guardrail)
  services/local_extractor.py # On-demand NuExtract-1.5 / ReaderLM-v2 pipeline
  services/enrichment.py  # GLiNER zero-shot NER + contact enrichment
  models/manager.py       # On-demand model manager (lazy load, VRAM eviction)
  models/nuextract_backend.py # NuExtract-1.5 (4-bit bitsandbytes, native prompt)
  models/reader_backend.py    # ReaderLM-v2 (4-bit bitsandbytes, chat template)
  models/gliner_backend.py    # GLiNER zero-shot NER (chunked + deduplicated)
  models/templates.py     # JSON Schema -> NuExtract template conversion
  api/routes.py           # FastAPI endpoints (/extract, /enrich, /models/*)
  main.py                 # FastAPI app
tests/                    # Offline tests (no vLLM / GPU required)
html_dumps/               # Auto-generated raw HTML files for debugging (timestamped)
chrome-extension/         # Popup + floating-button extract UI
```

## Parser choice & extraction strategy (semantic / accessibility, not DOM selectors)

**Brittleness comes from selectors, not the parser.** Any modern HTML5 parser (lxml, lexbor/selectolax, html5lib) is robust to malformed markup; the fragility comes from hard-coding CSS classes like `div.profile-card` / `tr.product-row`, which a redesign renames or re-wraps and then silently breaks.

- **Parsers (lightweight, production-grade):** `lxml` (C/libxml2, very fast, huge ecosystem) and `lexbor`/`selectolax` (C, fastest, lowest memory — used here) are the strongest "light + stable" choices. `BeautifulSoup` is the most popular/forgiving (highest adoption) but slower/more overhead. `html5lib` is spec-compliant but heavy. This app uses **selectolax/lexbor** (actively maintained backend) for speed and low overhead.
- **Semantic / accessibility approach (recommended here):** instead of CSS classes, chunking and extraction are driven by stable *semantic structure* — landmarks, heading hierarchy (`h1`–`h6`), lists (`ul/ol`), tables (`table/tr/td/th`), definition lists (`dl/dt/dd`), figures, and structural repetition of record tags (`li`/`tr`/`dt` + repeated `article`/`section`). This removes brittle class selectors entirely.
- **Accessibility tree:** a browser-computed a11y tree (Playwright/Puppeteer) is heavier/slower; this app computes an **a11y-*like* semantic view statically** (no browser). Set `INPUT_MODE=semantic_text` to feed that compact text view to the model instead of HTML (more stable/token-efficient; ReaderLM-v2 is typically fed HTML, so it's opt-in).
- **Documented limitation:** in `many` mode, records are `li`/`tr`/`dt` and structurally-repeated `article`/`section`. Div-based cards that aren't in a list/table and don't structurally repeat will not be split as individual records in many-mode; use single-document extraction (merge) or wrap them semantically.

## Quick start

### 1. Install

```bash
cd dom-scraper
cp .env.example .env
# edit .env to point VLLM_BASE_URL at your vLLM instance
pip install -r requirements.txt
```

### 2. Serve vLLM models (separate GPU container)

ReaderLM-v2 (Markdown):

```bash
vllm serve ReaderLM-v2 \
  --dtype fp16 \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --gpu-utilization 0.90
```

NuExtract-1.5 (JSON):

```bash
vllm serve NuExtract-1.5 \
  --dtype fp16 \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --gpu-utilization 0.90
```

vLLM exposes an OpenAI-compatible endpoint at `http://localhost:8001/v1/chat/completions`.

> Do **not** use aggressive 4-bit quantization on 1.5B–3.8B models in production — it raises typos in URLs, emails, and numbers. Use FP16/BF16 on GPU or Q8_0 on CPU.

### 3. Run the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Test offline without vLLM by setting `MOCK_LLM=true` in `.env`: JSON mode then runs the deterministic rule-based extractor (no GPU, no network) and returns real extracted values instead of nulls. With `MOCK_LLM=false` the same rules act as a guardrail (fill null fields) and as the fallback when vLLM is unreachable.

> **Note:** `VLLM_BASE_URL` must point at your vLLM server (default `http://localhost:8001`), **not** at this API itself (port 8000).

### Using the Chrome extension

Load `chrome-extension/` as an unpacked extension (chrome://extensions → Developer mode → Load unpacked). It ships two entry points:

- A popup ("Extract" button) that captures the active tab's HTML and POSTs it to `http://localhost:8000/api/v1/extract`.
- A content script that injects a floating "⚡ Extract" button on every page (requires reloading the extension after manifest changes).

### 4. Example requests

**HTML → Markdown**

```bash
curl -X POST http://localhost:8000/api/v1/extract \
  -H "Content-Type: application/json" \
  -d '{
    "html": "<html><body><article><h1>Hello</h1><p>World</p></article></body></html>",
    "output_format": "markdown"
  }'
```

**HTML → Strict JSON (guided schema)**

```bash
curl -X POST http://localhost:8000/api/v1/extract \
  -H "Content-Type: application/json" \
  -d '{
    "html": "<div class=\"profile-card\"><h2>Jane Doe</h2><p>jane@example.com</p><p>Acme Corp</p></div>",
    "output_format": "json",
    "schema": {
      "type": "object",
      "properties": {
        "full_name": {"type": ["string","null"]},
        "email": {"type": ["string","null"]},
        "company": {"type": ["string","null"]}
      },
      "required": []
    }
  }'
```

**Fetch a URL then extract**

```bash
curl -X POST http://localhost:8000/api/v1/extract \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/product/123", "output_format": "json", "many": true}'
```

### Using a Pydantic schema (Python)

```python
from app.schemas.extraction import ContactProfile, json_schema_for
schema = json_schema_for(ContactProfile)
# POST schema to /api/v1/extract with output_format=json
```

## Local on-demand models (no vLLM server required)

The app can run three models **in-process, on demand** (lazy download + load,
VRAM-aware eviction) instead of talking to a vLLM server:

| Model | Role | Size | VRAM (4-bit) |
|---|---|---|---|
| `gliner-community/gliner_small-v2.5` | Zero-shot NER → business entity enrichment (`/api/v1/enrich`) | ~150M | ~0.4 GB (FP16) |
| `numind/NuExtract-1.5` | Strict JSON extraction against any JSON Schema | 3.8B (Phi-3.5-mini) | ~2.2 GB |
| `jinaai/ReaderLM-v2` | HTML → Markdown | 1.5B (Qwen2) | ~0.9 GB |

Install (Windows/CUDA note: the default PyPI torch is **CPU-only** — install
the CUDA build from the PyTorch index; bitsandbytes needs torch ≥ 2.6):

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install bitsandbytes gliner        # or: pip install -r requirements-local.txt
```

Usage:

```bash
# JSON extraction with local NuExtract-1.5 (downloads on first use, ~7.6 GB):
curl -X POST http://localhost:8000/api/v1/extract -H "Content-Type: application/json" \
  -d '{"html": "...", "output_format": "json", "schema": {...}, "backend": "local"}'

# HTML -> Markdown with local ReaderLM-v2:
curl -X POST http://localhost:8000/api/v1/extract -H "Content-Type: application/json" \
  -d '{"html": "...", "output_format": "markdown", "backend": "local"}'

# Business-data enrichment (GLiNER zero-shot NER + regex contacts):
curl -X POST http://localhost:8000/api/v1/enrich -H "Content-Type: application/json" \
  -d '{"html": "...", "labels": ["person","organization","location","date"], "threshold": 0.4}'

# Model lifecycle:
curl http://localhost:8000/api/v1/models/status
curl -X POST http://localhost:8000/api/v1/models/load -H "Content-Type: application/json" -d '{"model": "gliner"}'
curl -X POST http://localhost:8000/api/v1/models/unload -H "Content-Type: application/json" -d '{"model": "all"}'
```

`backend` on `/extract`: `"auto"` (default: MOCK_LLM → rules, else vLLM),
`"local"` (on-demand transformers models), `"vllm"` (force vLLM),
`"rules"` (deterministic only, no model).

VRAM policy for small GPUs (tested against a 4 GB RTX 3050):

- Only **one LLM** (NuExtract or ReaderLM) is in VRAM at a time — loading one
  evicts the other and frees the CUDA cache.
- 4-bit NF4 via bitsandbytes, with automatic fallbacks: 4-bit → plain
  bf16/fp16 on CUDA → CPU.
- Inference is serialized (single asyncio lock) and runs in worker threads so
  the API stays responsive; NuExtract uses its native
  `<|input|>### Template:…### Text:…<|output|>` prompt format with greedy
  decoding, and the deterministic rule-based extractor still acts as the
  null-fill guardrail on top of model output.

> Licenses: NuExtract-1.5 is MIT; GLiNER is Apache-2.0; **ReaderLM-v2 is
> CC-BY-NC-4.0 (non-commercial)**.

## Enrichment & source reliability

Extraction is **source-aware**: every value records where it came from, and
contact details are gathered from the most trustworthy sources first.

**Reliability hierarchy** (each field's `evidence` carries `source_section` +
`reliability`):

| Source | Reliability | What it is |
|---|---|---|
| `contact_modal` | high | the member's own Contact-info modal (website / phone / email they published) |
| `profile` / `top_card` | high | top card, About, Experience — their own profile |
| `website` | medium | their linked website's header/footer/Contact page |
| `activity` | medium | Activity feed (own posts on a profile) |
| `feed` / `other` | low | non-profile feed content (hiring ads, other people's posts) |

- **job_title / company** come from the **Experience section** first, then the
  top-card headline — never the Activity feed. Prose that merely contains " at "
  / " - " ("When people look at urban farming…") is rejected.
- **Website enrichment** (`follow_website`, on by default): the member's linked
  website is detected (LinkedIn hides it behind a `/safety/go/?url=…` redirect,
  which is unwrapped), then fetched — **plus its Contact-Us page** — and any
  missing email/phone are harvested from its header/footer/Contact page.
- **Contact-info modal is preserved**: LinkedIn renders it as a `<dialog>`
  portal *outside* `<main>`, so the pruner keeps dialogs even with
  `keep_main_only=true` (otherwise the website/contact links would be lost).

## Production guardrails implemented

- No 4-bit quantization on small models by default (FP16/BF16; Q8_0 on CPU).
- Semantic chunking by structure (landmarks, headings, lists, tables, definition lists, structural repetition, and plain div/span text in SPA pages) — **no fragile CSS class selectors** — batched in parallel. Optional `INPUT_MODE=semantic_text` feeds an a11y-like text view.
- Noise pruning matches class/id keywords as **whole tokens**, never substrings, so obfuscated/minified class names (e.g. LinkedIn's `fcuiad`) and words like `header`/`load`/`shadow` are not mistaken for ads and stripped.
- Deterministic confidence/null check: emails, URLs, phones, and currencies are re-validated with regex/Pydantic after inference; an all-null extraction scores confidence 0 (not 1) so the fallback fires; rows below `MIN_CONFIDENCE` are retried with `FALLBACK_MODEL` (e.g. Qwen2.5-14B). Client-supplied JSON Schema dicts (e.g. from the Chrome extension) get the same Pydantic validation via a dynamically built model.
- `guided_json` constrains token generation to your exact JSON schema, so malformed JSON cannot be emitted.
- **Deterministic rule-based extractor** (`app/services/rules.py`): regex (emails/phones, with guards against timestamps/IDs) + semantic heuristics (headings, "X at Y" lines, hrefs). It powers offline mode (`MOCK_LLM=true`), acts as a guardrail that fills null fields after LLM inference, and takes over when vLLM is unreachable. **No LLM models are required** — the whole pipeline runs on regex + DOM structure alone.
- **Extractive, with provenance**: the rule extractor never invents values — every field is copied verbatim from the page, and the response carries an `evidence` map (`{field: {method, source, context}}`) showing the exact surrounding text each value was found in, so you can verify where an email/phone/title came from. Conservative by design: e.g. experience durations are rejected when the context is a hiring post or job-requirement block ("hiring … with 2 years of experience", "📌 Experience: 2 Years 💰 Salary: …"), because those are job requirements, not the profile owner's experience.
- **Experience-section priority**: on LinkedIn profiles the `Experience` section holds the most reliable data, so `job_title` / `company_name` / `experience` are taken from its most recent entry (located semantically via the "Experience" heading → `<section>` → `<li>` entries, parsed by text order — no brittle class selectors). The headline "X at Y" heuristic is only a fallback. The whole section (every entry: title, company, dates, duration, location) is returned in the response's `enrichment.experience_entries`.
- **Phone country inference (no hardcoded default)**: a number's own `+cc` / `00` prefix always wins; otherwise the country is **inferred from the profile's own location details** (location lines + Experience locations, else most-mentioned country) and applied to bare national numbers — e.g. an India-located profile's `98187 97782` → `+91 98187 97782`. If no country is identifiable, **no code is guessed** (digits preserved). Handles `+cc`, `00` prefix, trunk `0`, parentheses, dashes, dots and arbitrary spacing; per-country national grouping (NANP 3-3-4, India mobile 5-5 / landline 2-4-4, UK, AU, …). Set `PHONE_DEFAULT_CC` to force a code instead of inferring.
- **Model-free enrichment bundle**: every json response carries `enrichment` — `experience_entries`, all `emails`, all unique `phones` (raw + formatted + country provenance), external `urls`, and the inferred `country`. No LLM required.

## Sizing reference

| Workload | Model | Precision | Hardware | Latency |
|---|---|---|---|---|
| HTML → Markdown | ReaderLM-v2 1.5B | FP16/BF16 | 1× entry GPU (8–16 GB) | <120 ms |
| HTML → JSON | NuExtract-1.5 3.8B | FP16/BF16 | 1× mid GPU (16–24 GB) | 150–250 ms |
| CPU-only | ReaderLM-v2 Q8_0 | llama.cpp | 8–16 vCPU + 16 GB RAM | ~5–12 pages/s |

## License

MIT — adapt the schemas and selectors to your target domains.
