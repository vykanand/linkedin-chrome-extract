"""Application settings (pydantic-settings). Copy .env.example to .env and adjust."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ------------------------------------------------------------------ Server
    APP_NAME: str = "DOM Scraper API"
    APP_VERSION: str = "1.0.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False

    # ------------------------------------------------------------------ vLLM
    # vLLM exposes an OpenAI-compatible /v1/chat/completions endpoint.
    VLLM_BASE_URL: str = "http://localhost:8001"
    VLLM_API_KEY: str | None = None
    VLLM_TIMEOUT: float = 120.0
    VLLM_MAX_RETRIES: int = 3

    # ------------------------------------------------------------------ Models
    # Model names / HuggingFace repo IDs served by your vLLM instance(s).
    READER_MODEL: str = "ReaderLM-v2"          # HTML -> Markdown (1.5B, FP16/BF16)
    NUEXTRACT_MODEL: str = "NuExtract-1.5"     # HTML -> Strict JSON (3.8B, FP16/BF16)
    FALLBACK_MODEL: str = "Qwen2.5-14B"        # larger fallback for low-confidence rows

    # ------------------------------------------------------------------ Feature flags / thresholds
    MOCK_LLM: bool = False                      # True = return deterministic stubs (no vLLM needed)
    ENABLE_FALLBACK: bool = True                # retry low-confidence rows with FALLBACK_MODEL
    MIN_CONFIDENCE: float = 0.70                # route below this to fallback model
    MAX_CHUNK_CHARS: int = 4000                 # semantic chunk size (chars, ~1k tokens)
    MAX_HTML_CHARS: int = 4_000_000              # hard cap on input HTML before pruning. The
    # extension sends CLEAN html (~hundreds of KB), so this only bounds raw
    # direct-API payloads; kept generous so critical content is never truncated.
    # "html" = feed pruned HTML to the model (ReaderLM-v2 default); "semantic_text"
    # = feed an a11y-like semantic text view (more stable/token-efficient, opt-in).
    INPUT_MODE: str = "html"

    # ------------------------------------------------------------------ Local on-demand models
    # Run GLiNER / NuExtract-1.5 / ReaderLM-v2 directly in-process (transformers +
    # bitsandbytes 4-bit) instead of via a vLLM server. Models download from
    # HuggingFace on first use (cached under HF_HOME) and load on demand; only one
    # LLM stays in VRAM at a time (evict-on-load) so small GPUs are safe.
    LOCAL_MODELS_ENABLED: bool = True
    GLINER_REPO: str = "gliner-community/gliner_small-v2.5"
    NUEXTRACT_LOCAL_REPO: str = "numind/NuExtract-1.5"
    READER_LOCAL_REPO: str = "jinaai/ReaderLM-v2"
    LOCAL_LOAD_IN_4BIT: bool = True          # bitsandbytes NF4 (fits 4 GB GPUs)
    LOCAL_DEVICE: str = "auto"               # "auto" | "cuda" | "cpu"
    LOCAL_MAX_INPUT_TOKENS: int = 4096       # prompt cap per NuExtract call
    LOCAL_READER_MAX_INPUT_TOKENS: int = 12000  # ReaderLM prompt cap (small KV cache)
    LOCAL_MAX_NEW_TOKENS: int = 1024         # generation cap per call
    LOCAL_MAX_CHUNKS: int = 20               # cap chunks per request (latency guard)
    LOCAL_CHUNK_CHARS: int = 4000            # text chunk size for local extraction

    # ------------------------------------------------------------------ Local GGUF (llama.cpp)
    # In-process GGUF runtime for the "AI Extract" pipeline
    # (POST /api/v1/extract-ai). The model is a ReaderLM-style reading model
    # (Qwen2 0.5B fine-tuned HTML -> Markdown) served by llama-cpp-python.
    # It is loaded once at server startup and reused for every request.
    GGUF_ENABLED: bool = True
    GGUF_MODEL_PATH: str = "reader-lm-0.5b-Q4_0.gguf"  # relative to app root or absolute
    GGUF_LOAD_ON_STARTUP: bool = True     # warm the model in the background at boot
    GGUF_N_CTX: int = 8192                # context window (tokens)
    GGUF_N_GPU_LAYERS: int = 0            # 0 = CPU only (PyPI wheels are CPU builds)
    GGUF_N_THREADS: int = 0               # 0 = llama.cpp auto-detect
    GGUF_TEMPERATURE: float = 0.0         # greedy decoding: reproducible output
    GGUF_MAX_NEW_TOKENS: int = 1536       # generation cap per HTML chunk (markdown mode)
    GGUF_JSON_MAX_NEW_TOKENS: int = 512   # generation cap for the JSON field pass
    GGUF_MAX_CHUNKS: int = 6              # cap LLM chunks per request (CPU latency guard)
    GGUF_CHUNK_CHARS: int = 6000          # semantic chunk size fed to the GGUF model

    # ------------------------------------------------------------------ Phone formatting
    # Optional country-code override for bare (country-code-less) phone
    # numbers. Empty (default) = infer the country from the profile's own
    # location details; numbers carrying their own code always win.
    PHONE_DEFAULT_CC: str = ""

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
    }


@lru_cache()
def get_settings() -> Settings:
    return Settings()
