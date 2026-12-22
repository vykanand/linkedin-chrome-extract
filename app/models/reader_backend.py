"""ReaderLM-v2 local backend (Qwen2 architecture, 1.5B): HTML -> Markdown.

Loads 4-bit NF4 via bitsandbytes on CUDA (≈0.9 GB VRAM) with fallbacks to
plain bf16/fp16 on CUDA and CPU. Uses the model's chat template with Jina's
canonical instruction + fenced-HTML prompt format.
"""

from __future__ import annotations

from typing import Any, Optional

from app.core.config import get_settings

DEFAULT_INSTRUCTION = (
    "Extract the main content from the given HTML and convert it to Markdown format."
)


class ReaderBackend:
    name = "reader"

    def __init__(self) -> None:
        self.settings = get_settings()
        self.repo = self.settings.READER_LOCAL_REPO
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
        self.error = None
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForCausalLM, AutoTokenizer

            local_dir = snapshot_download(repo_id=self.repo)
            model = None
            used_device = device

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

            if model is None and torch.cuda.is_available():
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        local_dir, torch_dtype=torch.bfloat16, device_map={"": 0}
                    )
                    used_device = "cuda"
                except Exception as exc:
                    self.error = (self.error or "") + f" | cuda bf16 failed ({exc!s})"
                    model = None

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
    def to_markdown(self, html: str, instruction: Optional[str] = None) -> str:
        """Convert pruned HTML to Markdown via ReaderLM-v2."""
        if not self._loaded or self.model is None:
            raise RuntimeError("ReaderLM model not loaded")
        import torch

        prompt_text = f"{instruction or DEFAULT_INSTRUCTION}\n```html\n{html}\n```"
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.settings.LOCAL_READER_MAX_INPUT_TOKENS,
        ).to(self.device)

        with torch.no_grad():
            out_ids = self.model.generate(
                **enc,
                max_new_tokens=self.settings.LOCAL_MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=1.08,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        new_tokens = out_ids[0][enc["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()