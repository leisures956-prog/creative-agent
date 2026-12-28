from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any


class Qwen3VLModelError(RuntimeError):
    """Raised when the local Qwen3-VL provider cannot produce valid output."""


ANALYSIS_KEYS = ("subject", "style", "colors", "composition", "text")


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a model response.

    VLMs sometimes wrap JSON in Markdown fences or add a short explanation.
    Keeping this parser separate makes it easy to test without loading a model.
    """

    if not isinstance(text, str) or not text.strip():
        raise Qwen3VLModelError("Qwen3-VL returned an empty response")

    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    candidates = [cleaned]
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S | re.I)
    candidates.extend(fenced)

    # Collect balanced JSON-object candidates so prose before/after the
    # answer, multiple braces, or a <think> block do not break parsing.
    for start, char in enumerate(cleaned):
        if char != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for end in range(start, len(cleaned)):
            current = cleaned[end]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
                continue
            if current == '"':
                in_string = True
            elif current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(cleaned[start : end + 1])
                    break

    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(value, dict):
            return value

    preview = repr(text[:1200])
    raise Qwen3VLModelError(
        "Qwen3-VL response does not contain a valid JSON object; "
        f"raw_response_preview={preview}"
    )


def normalize_analysis(value: dict[str, Any]) -> dict[str, Any]:
    """Normalize the model output to the project's stable analysis contract."""

    result = {key: value.get(key) for key in ANALYSIS_KEYS}
    result["subject"] = str(result["subject"] or "")
    result["style"] = str(result["style"] or "")
    result["composition"] = str(result["composition"] or "")

    for key in ("colors", "text"):
        item = result[key]
        if item is None:
            result[key] = []
        elif isinstance(item, str):
            result[key] = [item]
        elif isinstance(item, list):
            result[key] = [str(entry) for entry in item]
        else:
            result[key] = [str(item)]
    return result


class Qwen3VLImageAnalyzer:
    """Lazy local Transformers wrapper for Qwen3-VL image understanding.

    Importing this class does not import torch or transformers. The existing
    offline tests therefore continue to run in environments without a VLM.
    """

    def __init__(
        self,
        model_path: str,
        *,
        max_new_tokens: int = 512,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        do_sample: bool = True,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        repetition_penalty: float = 1.05,
        seed: int = 3407,
        device: int | None = None,
        dtype: str | None = None,
        attn_implementation: str | None = None,
    ):
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty
        self.seed = seed
        # Qwen3-VL-8B currently runs reliably in this project when the whole
        # model is kept on one A800.  ``device_map=auto`` split the decoder
        # across two GPUs in our environment and produced NaN logits.
        self.device = (
            device
            if device is not None
            else int(os.environ.get("QWEN3VL_DEVICE", "0"))
        )
        self.dtype_name = (
            dtype or os.environ.get("QWEN3VL_DTYPE", "bfloat16")
        ).lower()
        self.attn_implementation = (
            attn_implementation
            or os.environ.get("QWEN3VL_ATTN_IMPLEMENTATION", "eager")
        )
        self._model = None
        self._processor = None

    def _resolve_dtype(self, torch):
        if not torch.cuda.is_available():
            return torch.float32
        if self.dtype_name in {"float32", "fp32"}:
            return torch.float32
        if self.dtype_name in {"float16", "fp16"}:
            return torch.float16
        if self.dtype_name in {"bfloat16", "bf16"}:
            return torch.bfloat16
        raise Qwen3VLModelError(
            "Unsupported QWEN3VL_DTYPE; use bfloat16, float16, or float32"
        )

    def _load(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        try:
            import torch
            from transformers import (
                AutoProcessor,
                Qwen3VLForConditionalGeneration,
            )
        except ImportError as exc:  # pragma: no cover - depends on runtime env
            raise Qwen3VLModelError(
                "Qwen3-VL runtime is missing; install torch and transformers"
            ) from exc

        if torch.cuda.is_available() and self.device >= torch.cuda.device_count():
            raise Qwen3VLModelError(
                f"QWEN3VL_DEVICE={self.device} is unavailable; "
                f"visible CUDA devices: {torch.cuda.device_count()}"
            )

        dtype = self._resolve_dtype(torch)
        device_map = {"": self.device} if torch.cuda.is_available() else {"": "cpu"}
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_path,
            dtype=dtype,
            attn_implementation=self.attn_implementation,
            device_map=device_map,
        )
        self._model.eval()
        self._processor = AutoProcessor.from_pretrained(self.model_path)

    def analyze(self, image_path: str, request: str | None = None) -> dict[str, Any]:
        path = Path(image_path).expanduser().resolve()
        if not path.is_file():
            raise Qwen3VLModelError(f"image file does not exist: {path}")

        self._load()

        instruction = request or "分析图片中的主体、风格、颜色、构图和文字。"
        prompt = (
            f"{instruction}\n"
            "只输出合法 JSON，不要 Markdown，不要解释。JSON 字段必须包括："
            "subject、style、colors、composition、text。"
        )
        messages = [
            {
                "role": "user",
                "content": [
                    # Transformers 4.57 accepts a local absolute path here.
                    # The file:// URI form is rejected by its fast image
                    # loader on this runtime.
                    {"type": "image", "image": str(path)},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        if self.min_pixels is not None or self.max_pixels is not None:
            image_processor = self._processor.image_processor
            size = dict(getattr(image_processor, "size", {}) or {})
            if self.min_pixels is not None:
                size["shortest_edge"] = self.min_pixels
            if self.max_pixels is not None:
                size["longest_edge"] = self.max_pixels
            image_processor.size = size

        # Use Qwen3-VL's official processor path for images. It avoids the
        # Qwen2.5 default patch size in qwen-vl-utils and keeps image tokens
        # aligned with the model's vision encoder.
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        inputs = inputs.to(self._model.device)
        import torch

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "renormalize_logits": True,
            "repetition_penalty": self.repetition_penalty,
            "use_cache": True,
        }
        if self.do_sample:
            generation_kwargs.update(
                {
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "top_k": self.top_k,
                }
            )

        try:
            generated_ids = self._model.generate(**inputs, **generation_kwargs)
        except RuntimeError as exc:
            raise Qwen3VLModelError(
                "Qwen3-VL generation failed. Keep the model on one visible GPU "
                "(set CUDA_VISIBLE_DEVICES and QWEN3VL_DEVICE=0) and retry."
            ) from exc
        trimmed = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = self._processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        raw_output_path = os.environ.get("QWEN3VL_RAW_OUTPUT_PATH")
        if raw_output_path:
            Path(raw_output_path).write_text(response, encoding="utf-8")
        return normalize_analysis(extract_json_object(response))
