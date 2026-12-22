"""On-demand local model runtime (GLiNER / NuExtract-1.5 / ReaderLM-v2).

All heavy imports (torch, transformers, gliner) are lazy — this package must
stay import-safe on machines where they are not installed.
"""

from app.models.manager import (
    ALL_MODELS,
    GLINER,
    LLM_MODELS,
    NUEXTRACT,
    READER,
    LocalModelManager,
    get_model_manager,
)

__all__ = [
    "ALL_MODELS",
    "GLINER",
    "NUEXTRACT",
    "READER",
    "LLM_MODELS",
    "LocalModelManager",
    "get_model_manager",
]