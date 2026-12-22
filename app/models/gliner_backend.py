"""GLiNER local backend: zero-shot named-entity recognition.

Small models (gliner_small-v2.5, ~150M params) run comfortably on CUDA or CPU
with FP16 quantization. Long documents are chunked internally and the
per-chunk entities are merged/deduplicated.
"""

from __future__ import annotations

from typing import Any, Optional

from app.core.config import get_settings

# Entities merged across chunks: keep first occurrence, highest score wins.
_CHUNK_CHARS = 3000


class GlinerBackend:
    name = "gliner"

    def __init__(self) -> None:
        self.settings = get_settings()
        self.repo = self.settings.GLINER_REPO
        self.model: Any = None
        self.device: Optional[str] = None
        self.error: Optional[str] = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ------------------------------------------------------------------ load / unload
    def load(self, device: str) -> None:
        self.error = None
        try:
            from gliner import GLiNER

            model = None
            used_device = device
            if device == "cuda":
                try:
                    model = GLiNER.from_pretrained(self.repo, map_location="cuda", quantize=True)
                except Exception as exc:
                    self.error = f"cuda load failed ({exc!s}); falling back to cpu"
                    model = None
            if model is None:
                model = GLiNER.from_pretrained(self.repo, map_location="cpu")
                used_device = "cpu"

            self.model = model
            self.device = used_device
            self._loaded = True
        except Exception as exc:
            self._loaded = False
            self.error = f"{type(exc).__name__}: {exc}"
            raise

    def unload(self) -> None:
        self.model = None
        self.device = None
        self._loaded = False
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ------------------------------------------------------------------ inference
    def predict_entities(
        self, text: str, labels: list[str], threshold: float = 0.5
    ) -> list[dict]:
        """Zero-shot NER over (possibly long) text; returns deduplicated entities."""
        if not self._loaded or self.model is None:
            raise RuntimeError("GLiNER model not loaded")

        entities: list[dict] = []
        for chunk in self._chunk(text, _CHUNK_CHARS):
            try:
                preds = self.model.predict_entities(chunk, labels, threshold=threshold)
            except Exception as exc:
                self.error = f"predict error: {exc!s}"
                continue
            for p in preds:
                entities.append(
                    {
                        "text": (p.get("text") or "").strip(),
                        "label": p.get("label", ""),
                        "score": round(float(p.get("score", 0.0) or 0.0), 4),
                    }
                )
        return self._dedupe(entities)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _chunk(text: str, max_chars: int) -> list[str]:
        if len(text) <= max_chars:
            return [text]
        chunks: list[str] = []
        buf = ""
        for line in text.splitlines():
            if len(buf) + len(line) + 1 > max_chars and buf:
                chunks.append(buf)
                buf = line
            else:
                buf = f"{buf}\n{line}" if buf else line
        if buf:
            chunks.append(buf)
        return chunks

    @staticmethod
    def _dedupe(entities: list[dict]) -> list[dict]:
        seen: dict[tuple[str, str], dict] = {}
        for e in entities:
            if not e["text"]:
                continue
            key = (e["label"], e["text"].lower())
            existing = seen.get(key)
            if existing is None or e["score"] > existing["score"]:
                seen[key] = e
        return list(seen.values())