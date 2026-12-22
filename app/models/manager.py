"""On-demand local model manager (GLiNER / NuExtract-1.5 / ReaderLM-v2).

VRAM policy for small GPUs (e.g. a 4 GB laptop card):

- Only ONE LLM (NuExtract or ReaderLM) is kept in VRAM at a time; loading one
  evicts the other and frees the CUDA cache.
- GLiNER is small and may coexist with an LLM; backends fall back to CPU on
  CUDA out-of-memory.
- Inference is serialized through a single asyncio lock (``generate`` is not
  safe to run concurrently on the same device) and executed in a worker thread
  so the FastAPI event loop stays responsive.

Heavy imports happen lazily inside the backends' load paths — importing this
module never touches torch/transformers/gliner.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from app.core.config import get_settings

GLINER = "gliner"
NUEXTRACT = "nuextract"
READER = "reader"
ALL_MODELS = (GLINER, NUEXTRACT, READER)
LLM_MODELS = (NUEXTRACT, READER)  # mutually exclusive in VRAM

_REPO_ATTR = {GLINER: "GLINER_REPO", NUEXTRACT: "NUEXTRACT_LOCAL_REPO", READER: "READER_LOCAL_REPO"}


class LocalModelManager:
    """Lazy, VRAM-aware manager for the local on-demand models."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._backends: dict[str, Any] = {}
        self._load_locks: dict[str, asyncio.Lock] = {m: asyncio.Lock() for m in ALL_MODELS}
        self._gen_lock = asyncio.Lock()

    # ------------------------------------------------------------------ device
    @staticmethod
    def _detect_device() -> str:
        mode = get_settings().LOCAL_DEVICE
        if mode in ("cuda", "cpu"):
            return mode
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    # ------------------------------------------------------------------ backends
    def _get_backend(self, name: str):
        backend = self._backends.get(name)
        if backend is not None:
            return backend
        if name == NUEXTRACT:
            from app.models.nuextract_backend import NuExtractBackend

            backend = NuExtractBackend()
        elif name == READER:
            from app.models.reader_backend import ReaderBackend

            backend = ReaderBackend()
        elif name == GLINER:
            from app.models.gliner_backend import GlinerBackend

            backend = GlinerBackend()
        else:
            raise ValueError(f"unknown model: {name!r}")
        self._backends[name] = backend
        return backend

    async def ensure(self, name: str):
        """Download (if needed) and load a model; returns the loaded backend."""
        if not get_settings().LOCAL_MODELS_ENABLED:
            raise RuntimeError("LOCAL_MODELS_ENABLED=false")
        async with self._load_locks[name]:
            backend = self._get_backend(name)
            if backend.is_loaded:
                return backend
            # Evict the other LLM before loading this one (VRAM budget).
            if name in LLM_MODELS:
                for other in LLM_MODELS:
                    if other != name:
                        self._unload_quiet(other)
            await asyncio.to_thread(backend.load, self._detect_device())
            return backend

    def _unload_quiet(self, name: str) -> None:
        backend = self._backends.get(name)
        if backend is not None:
            try:
                backend.unload()
            except Exception:
                pass

    async def unload(self, name: str) -> None:
        if name not in ALL_MODELS:
            raise ValueError(f"unknown model: {name!r}")
        async with self._load_locks[name]:
            await asyncio.to_thread(self._unload_quiet, name)

    async def unload_all(self) -> None:
        for name in ALL_MODELS:
            await self.unload(name)

    # ------------------------------------------------------------------ inference (serialized)
    async def run_nuextract(self, text: str, template: str) -> str:
        backend = await self.ensure(NUEXTRACT)
        async with self._gen_lock:
            return await asyncio.to_thread(backend.generate_json, text, template)

    async def run_reader(self, html: str, instruction: Optional[str] = None) -> str:
        backend = await self.ensure(READER)
        async with self._gen_lock:
            return await asyncio.to_thread(backend.to_markdown, html, instruction)

    async def run_gliner(self, text: str, labels: list[str], threshold: float = 0.5) -> list[dict]:
        backend = await self.ensure(GLINER)
        async with self._gen_lock:
            return await asyncio.to_thread(backend.predict_entities, text, labels, threshold)

    # ------------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        settings = get_settings()
        out: dict[str, Any] = {
            "enabled": settings.LOCAL_MODELS_ENABLED,
            "device": self._detect_device_safe(),
            "models": {},
        }
        for name in ALL_MODELS:
            backend = self._backends.get(name)
            out["models"][name] = {
                "repo": getattr(settings, _REPO_ATTR[name], None),
                "loaded": bool(backend is not None and backend.is_loaded),
                "device": getattr(backend, "device", None),
                "error": getattr(backend, "error", None),
            }
        try:
            import torch

            if torch.cuda.is_available():
                out["vram"] = {
                    "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
                    "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
                    "total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
                }
        except Exception:
            pass
        return out

    @staticmethod
    def _detect_device_safe() -> str:
        try:
            return LocalModelManager._detect_device()
        except Exception:
            return "unknown"


_manager: Optional[LocalModelManager] = None


def get_model_manager() -> LocalModelManager:
    global _manager
    if _manager is None:
        _manager = LocalModelManager()
    return _manager