"""NuExtract-1.5 local backend (Phi-3.5-mini architecture, 3.8B).

Loads 4-bit NF4 via bitsandbytes on CUDA (≈2.2 GB VRAM) with automatic
fallbacks: 4-bit -> plain bf16/fp16 on CUDA -> CPU. Uses the model's native
prompt format (see the official numind/NuExtract-1.5 handler):

    <|input|>
    ### Template:
    {template}
    ### Text:
    {text}

    <|output|>

Greedy decoding (temperature 0) — NuExtract is trained for pure extraction.
"""

from __future__ import annotations

from typing import Any, Optional

from app.core.config import get_settings


class NuExtractBackend:
    name = "nuextract"

    def __init__(self) -> None:
        self.settings = get_settings()
        self.repo = self.settings.NUEXTRACT_LOCAL_REPO
        self.model: Any = None
        self.tokenizer: Any = None
        self.device: Optional[str] = None
        self.error: Optional[str] = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ------------------------------------------------------------------ load / unload
    def load(self, device: str) -> None:
        """Download (if needed) and load the model. Raises on total failure."""
        self.error = None
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForCausalLM, AutoTokenizer

            local_dir = snapshot_download(repo_id=self.repo)
            model = None
            used_device = device

            # Attempt 1: 4-bit NF4 on CUDA (fits 4 GB cards).
            if device == "cuda" and self.settings.LOCAL_LOAD_IN_4BIT:
                try:
                    from transformers import BitsAndBytesConfig

                    model = AutoModelForCausalLM.from_pretrained(
                        local_dir,
                        quantization_config=BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_use_double_quant=True,
                        ),
                        device_map={"": 0},
                    )
                except Exception as exc:
                    self.error = f"4bit load failed ({exc!s}); trying plain weights"
                    model = None

            # Attempt 2: plain weights on CUDA (needs ~8 GB — larger GPUs only).
            if model is None and torch.cuda.is_available():
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        local_dir, torch_dtype=torch.bfloat16, device_map={"": 0}
                    )
                    used_device = "cuda"
                except Exception as exc:
                    self.error = (self.error or "") + f" | cuda fp16 failed ({exc!s})"
                    model = None

            # Attempt 3: CPU (slow but always available; ~8 GB RAM with bf16).
            if model is None:
                model = AutoModelForCausalLM.from_pretrained(
                    local_dir, torch_dtype=torch.bfloat16
                )
                used_device = "cpu"

            model.eval()
            self.tokenizer = AutoTokenizer.from_pretrained(local_dir)
            self.model = model
            self.device = used_device
            self._loaded = True
        except Exception as exc:
            self._loaded = False
            self.error = f"{type(exc).__name__}: {exc}"
            raise

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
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
    def generate_json(self, text: str, template: str) -> str:
        """Run NuExtract on one text chunk; returns the raw JSON string."""
        if not self._loaded or self.model is None:
            raise RuntimeError("NuExtract model not loaded")
        import torch

        prompt = f"<|input|>\n### Template:\n{template}\n### Text:\n{text}\n\n<|output|>"
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.settings.LOCAL_MAX_INPUT_TOKENS,
        ).to(self.device)

        with torch.no_grad():
            out_ids = self.model.generate(
                **enc,
                max_new_tokens=self.settings.LOCAL_MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        decoded = self.tokenizer.decode(out_ids[0], skip_special_tokens=True)
        return self._extract_json_text(decoded)

    @staticmethod
    def _extract_json_text(decoded: str) -> str:
        """Pull the JSON object out of the decoded generation."""
        text = decoded
        if "<|output|>" in text:
            text = text.split("<|output|>")[-1]
        # NuExtract escapes some characters; undo (per official handler).
        text = text.replace("\\#", "#").replace("\\&", "&").strip()
        start = text.find("{")
        if start == -1:
            return ""
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        return text[start:]  # truncated output — downstream salvage handles it