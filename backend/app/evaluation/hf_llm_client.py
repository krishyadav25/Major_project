"""HuggingFace Transformers LLM client for reproducible Kaggle GPU evaluation.

Implements :class:`app.reasoning.ollama_client.BaseLLMClient` so the entire
Adapted Reasoning RAG pipeline and all benchmark baselines run identically
across local Ollama inference and Kaggle GPU (Tesla T4 / L4 / A100) via
``Qwen/Qwen2.5-7B-Instruct``.

Design principles:
- Lazy ``torch`` and ``transformers`` imports so offline CPU CI tests run fast
  without GPU libraries or BitsAndBytes installed.
- Dependency-injectable ``model``, ``tokenizer``, and ``torch_module`` parameters
  for deterministic offline unit testing.
- Automatic hardware-aware quantization policy: 4-bit NF4 on <=18 GB VRAM GPUs
  (e.g., Kaggle Tesla T4 15 GB) and native BF16/FP16 on >=20 GB GPUs (L4/A100).
- Deterministic greedy decoding at ``temperature=0.0`` by default.
- Exact token and peak GPU memory telemetry matching ``MeteredLLMClient``.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import dataclass
from typing import Any

from app.reasoning.ollama_client import (
    BaseLLMClient,
    LLMGenerationResult,
    OllamaClientError,
    OllamaResponseError,
)

logger = logging.getLogger(__name__)

DEFAULT_HF_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

HF_MODEL_LICENSE_INFO: dict[str, str] = {
    "llm_model_id": "Qwen/Qwen2.5-7B-Instruct",
    "llm_license": "Apache-2.0",
    "llm_hf_url": "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct",
    "embedding_model_id": "BAAI/bge-m3",
    "embedding_license": "MIT",
    "embedding_hf_url": "https://huggingface.co/BAAI/bge-m3",
}

VALID_QUANTIZATION_MODES = frozenset({"auto", "4bit", "8bit", "fp16", "bf16", "fp32"})
_CODE_FENCE_SEARCH_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)


@dataclass(frozen=True)
class GPUProfile:
    """Detected hardware accelerator profile for Kaggle/local GPU selection."""

    cuda_available: bool
    device_name: str
    gpu_count: int
    total_vram_gb: float
    per_gpu_vram_gb: float
    bf16_supported: bool
    recommended_quantization: str


def detect_gpu_profile(torch_module: Any | None = None) -> GPUProfile:
    """Inspect CUDA devices and select an appropriate default quantization strategy."""
    if torch_module is None:
        import torch as torch_module  # type: ignore[no-redef]

    cuda = getattr(torch_module, "cuda", None)
    if cuda is None or not cuda.is_available():
        return GPUProfile(
            cuda_available=False,
            device_name="cpu",
            gpu_count=0,
            total_vram_gb=0.0,
            per_gpu_vram_gb=0.0,
            bf16_supported=False,
            recommended_quantization="fp32",
        )

    gpu_count = max(1, int(cuda.device_count()))
    props_list = [cuda.get_device_properties(i) for i in range(gpu_count)]
    vrams_gb = [float(p.total_memory) / (1024**3) for p in props_list]
    total_gb = round(sum(vrams_gb), 2)
    per_gpu_gb = round(min(vrams_gb), 2) if vrams_gb else 0.0
    device_name = str(cuda.get_device_name(0))
    raw_bf16 = bool(getattr(cuda, "is_bf16_supported", lambda: False)())
    cap_fn = getattr(cuda, "get_device_capability", None)
    major_cap = int(cap_fn(0)[0]) if callable(cap_fn) else (8 if raw_bf16 else 7)
    bf16_supported = raw_bf16 and major_cap >= 8

    # On 15-16 GB T4 GPUs, 4-bit NF4 leaves headroom for KV cache + BGE-M3 embeddings.
    if per_gpu_gb <= 18.0:
        rec_quant = "4bit"
    elif bf16_supported:
        rec_quant = "bf16"
    else:
        rec_quant = "fp16"

    return GPUProfile(
        cuda_available=True,
        device_name=device_name,
        gpu_count=gpu_count,
        total_vram_gb=total_gb,
        per_gpu_vram_gb=per_gpu_gb,
        bf16_supported=bf16_supported,
        recommended_quantization=rec_quant,
    )


def _extract_clean_json_text(raw_text: str) -> str:
    """Strip markdown fences or stray prose when valid JSON is cleanly identifiable."""
    candidate = raw_text.strip()
    if not candidate:
        return candidate

    # Prefer extracting fenced JSON body cleanly so standard json.loads always succeeds too.
    fence_match = _CODE_FENCE_SEARCH_RE.search(candidate)
    if fence_match is not None:
        inner = fence_match.group(1).strip()
        try:
            json.loads(inner)
            return inner
        except json.JSONDecodeError:
            pass

    try:
        json.loads(candidate)
        return candidate
    except json.JSONDecodeError:
        pass

    # Scan for outermost balanced {...} JSON object if leading/trailing prose appeared.
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        sliced = candidate[start : end + 1].strip()
        try:
            json.loads(sliced)
            return sliced
        except json.JSONDecodeError:
            pass

    return candidate


def _format_chat_prompt(tokenizer: Any, prompt: str, system_prompt: str | None) -> str:
    """Format prompt using tokenizer chat template, or Qwen ChatML fallback."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        try:
            rendered = apply_fn(messages, tokenize=False, add_generation_prompt=True)
            if isinstance(rendered, str) and rendered.strip():
                return rendered
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Chat template fallback used: %s", exc)

    parts: list[str] = []
    if system_prompt:
        parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>")
    parts.append(f"<|im_start|>user\n{prompt}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


class HuggingFaceTransformersClient(BaseLLMClient):
    """Transformers CausalLM client compatible with ``ReasoningPipeline`` & baselines."""

    def __init__(
        self,
        model_name: str = DEFAULT_HF_MODEL_ID,
        *,
        revision: str = "main",
        enforce_revision: bool = True,
        quantization: str = "auto",
        device_map: str = "auto",
        temperature: float = 0.0,
        num_ctx: int = 4096,
        num_predict: int = 1024,
        trust_remote_code: bool = False,
        model: Any | None = None,
        tokenizer: Any | None = None,
        torch_module: Any | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must not be empty.")
        q_norm = quantization.strip().lower()
        if q_norm not in VALID_QUANTIZATION_MODES:
            raise ValueError(
                f"quantization must be one of {sorted(VALID_QUANTIZATION_MODES)}, got {quantization!r}."
            )
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))
            or not (0.0 <= float(temperature) <= 2.0)
        ):
            raise ValueError(f"temperature must be finite in [0.0, 2.0], got {temperature!r}.")
        if isinstance(num_ctx, bool) or num_ctx < 1:
            raise ValueError(f"num_ctx must be a positive int, got {num_ctx!r}.")
        if isinstance(num_predict, bool) or num_predict < 1:
            raise ValueError(f"num_predict must be a positive int, got {num_predict!r}.")

        self._model_name = model_name.strip()
        self.revision = revision.strip() or "main"
        self.enforce_revision = enforce_revision
        self.requested_quantization = q_norm
        self.effective_quantization = q_norm
        self.device_map = device_map
        self.temperature = float(temperature)
        self.num_ctx = int(num_ctx)
        self.num_predict = int(num_predict)
        self.trust_remote_code = trust_remote_code
        self._model = model
        self._tokenizer = tokenizer
        self._torch = torch_module
        self.resolved_revision: str = self.revision

    @property
    def model_name(self) -> str:
        """Configured HuggingFace repository ID or local model identifier."""
        return self._model_name

    def resolve_model_revision(self) -> str:
        """Ensure model metadata is loaded and return the resolved immutable revision."""
        self._ensure_loaded()
        return self.resolved_revision

    def _get_torch(self) -> Any:
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def _ensure_loaded(self) -> None:
        """Lazily load tokenizer and causal LM when not injected for offline tests."""
        if self._model is not None and self._tokenizer is not None:
            if self.effective_quantization == "auto":
                self.effective_quantization = "injected"
            return

        torch = self._get_torch()
        profile = detect_gpu_profile(torch)
        quant = (
            profile.recommended_quantization
            if self.requested_quantization == "auto"
            else self.requested_quantization
        )

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise OllamaClientError(
                "transformers package is required for HuggingFaceTransformersClient."
            ) from exc

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_name,
                revision=self.revision,
                trust_remote_code=self.trust_remote_code,
            )
            if getattr(self._tokenizer, "pad_token_id", None) is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            model_kwargs: dict[str, Any] = {
                "revision": self.revision,
                "trust_remote_code": self.trust_remote_code,
            }
            if profile.cuda_available:
                model_kwargs["device_map"] = self.device_map

            if quant in {"4bit", "8bit"}:
                try:
                    from transformers import BitsAndBytesConfig
                except ImportError as exc:
                    if self.requested_quantization in {"4bit", "8bit"}:
                        raise OllamaClientError(
                            f"{quant} quantization requested but bitsandbytes/BitsAndBytesConfig is unavailable."
                        ) from exc
                    logger.warning(
                        "bitsandbytes unavailable for auto 4bit fallback; using fp16 instead."
                    )
                    quant = "fp16" if profile.cuda_available else "fp32"
                else:
                    compute_dtype = torch.bfloat16 if profile.bf16_supported else torch.float16
                    if quant == "4bit":
                        model_kwargs["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=compute_dtype,
                            bnb_4bit_use_double_quant=True,
                        )
                    else:
                        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

            if quant == "bf16":
                model_kwargs["torch_dtype"] = torch.bfloat16
            elif quant == "fp16":
                model_kwargs["torch_dtype"] = torch.float16
            elif quant == "fp32":
                model_kwargs["torch_dtype"] = torch.float32

            self.effective_quantization = quant
            self._model = AutoModelForCausalLM.from_pretrained(self._model_name, **model_kwargs)
            self._model.eval()
            gen_cfg = getattr(self._model, "generation_config", None)
            if gen_cfg is not None and self.temperature == 0.0:
                gen_cfg.do_sample = False
                for attr in ("temperature", "top_p", "top_k"):
                    if hasattr(gen_cfg, attr):
                        setattr(gen_cfg, attr, None)
            cfg = getattr(self._model, "config", None)
            commit_hash = getattr(cfg, "_commit_hash", None)
            if isinstance(commit_hash, str) and commit_hash.strip():
                self.resolved_revision = commit_hash.strip()
            if self.enforce_revision and _COMMIT_SHA_RE.fullmatch(self.revision):
                resolved = commit_hash.strip() if isinstance(commit_hash, str) else None
                if not resolved or resolved.lower() != self.revision.lower():
                    raise OllamaClientError(
                        f"Immutable revision enforcement failed for {self._model_name!r}: "
                        f"expected {self.revision}, resolved {resolved!r}."
                    )
        except OllamaClientError:
            raise
        except Exception as exc:
            raise OllamaClientError(
                f"Failed loading HuggingFace model {self._model_name!r} ({quant}): {exc}"
            ) from exc

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        json_mode: bool = True,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        **kwargs: Any,
    ) -> LLMGenerationResult:
        """Run CausalLM generation matching ``BaseLLMClient``.

        Uses prompt-enforced JSON schema directives plus post-generation JSON
        extraction and strict upstream Pydantic validation/retry (not token-level
        grammar/FSM constrained decoding). Detects input prompt truncation and
        records JSON parse diagnostics cleanly in ``raw_envelope``.
        """
        del kwargs  # Reserved for caller compatibility
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty.")

        self._ensure_loaded()
        torch = self._get_torch()
        tokenizer = self._tokenizer
        model = self._model

        eff_temp = self.temperature if temperature is None else float(temperature)
        eff_ctx = self.num_ctx if num_ctx is None else int(num_ctx)
        eff_predict = self.num_predict if num_predict is None else int(num_predict)

        effective_system = system_prompt or ""
        if json_schema is not None:
            compact_schema = json.dumps(json_schema, separators=(",", ":"), ensure_ascii=False)
            schema_directive = (
                "Return ONLY a single valid JSON object conforming strictly to this JSON Schema "
                "(no markdown fences, no commentary):\n"
                f"{compact_schema}"
            )
            if compact_schema not in effective_system and compact_schema not in prompt:
                effective_system = (
                    f"{effective_system}\n\n{schema_directive}"
                    if effective_system
                    else schema_directive
                )
        elif json_mode and "json" not in effective_system.lower() and "json" not in prompt.lower():
            effective_system = (
                f"{effective_system}\n\nReturn ONLY a single valid JSON object."
                if effective_system
                else "Return ONLY a single valid JSON object."
            )

        rendered_prompt = _format_chat_prompt(tokenizer, prompt, effective_system or None)

        cuda = getattr(torch, "cuda", None)
        cuda_active = bool(cuda is not None and cuda.is_available())
        if cuda_active and hasattr(cuda, "reset_peak_memory_stats"):
            try:
                for dev_i in range(max(1, int(cuda.device_count()))):
                    cuda.reset_peak_memory_stats(dev_i)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Ignoring peak memory reset failure: %s", exc)

        full_input_len: int | None = None
        prompt_truncated = False
        try:
            untrunc = tokenizer(rendered_prompt, truncation=False)
            raw_ids = untrunc.get("input_ids") if hasattr(untrunc, "get") else untrunc["input_ids"]
            if raw_ids is not None:
                if hasattr(raw_ids, "shape"):
                    full_input_len = int(raw_ids.shape[-1])
                elif (
                    isinstance(raw_ids, (list, tuple))
                    and raw_ids
                    and isinstance(raw_ids[0], (list, tuple))
                ):
                    full_input_len = len(raw_ids[0])
                elif hasattr(raw_ids, "__len__"):
                    full_input_len = len(raw_ids)
                if full_input_len is not None and full_input_len > eff_ctx:
                    prompt_truncated = True
                    logger.warning(
                        "HuggingFace prompt truncated from %d to %d tokens for model %r.",
                        full_input_len,
                        eff_ctx,
                        self._model_name,
                    )
        except (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Untruncated prompt length inspection skipped: %s", exc)
            full_input_len = None

        t_start = time.perf_counter()
        try:
            encoded = tokenizer(
                rendered_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=eff_ctx,
            )
            model_device = getattr(model, "device", None)
            if model_device is not None and hasattr(encoded, "to"):
                encoded = encoded.to(model_device)
            elif model_device is not None and isinstance(encoded, dict):
                encoded = {
                    k: (v.to(model_device) if hasattr(v, "to") else v) for k, v in encoded.items()
                }

            input_ids = encoded["input_ids"]
            input_len = int(input_ids.shape[-1])

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": eff_predict,
                "do_sample": eff_temp > 0.0,
            }
            if eff_temp > 0.0:
                gen_kwargs["temperature"] = eff_temp
            pad_id = getattr(tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(tokenizer, "eos_token_id", None)
            if pad_id is not None:
                gen_kwargs["pad_token_id"] = pad_id

            ctx_mgr = getattr(torch, "inference_mode", None)
            if callable(ctx_mgr):
                with ctx_mgr():
                    output_ids = model.generate(**encoded, **gen_kwargs)
            else:
                output_ids = model.generate(**encoded, **gen_kwargs)

            seq = output_ids[0]
            new_tokens = seq[input_len:] if len(seq) > input_len else seq[:0]
            gen_len = len(new_tokens)
            raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        except OllamaClientError:
            raise
        except Exception as exc:
            raise OllamaClientError(
                f"HuggingFace inference error for {self._model_name!r}: {exc}"
            ) from exc

        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        if not isinstance(raw_text, str):
            raw_text = str(raw_text)

        if not raw_text.strip():
            raise OllamaResponseError(f"Model {self._model_name!r} returned empty completion text.")

        expects_json = json_mode or json_schema is not None
        clean_text = _extract_clean_json_text(raw_text) if expects_json else raw_text.strip()
        json_parse_ok: bool | None = None
        json_parse_error: str | None = None
        if expects_json:
            try:
                json.loads(clean_text)
                json_parse_ok = True
            except json.JSONDecodeError as exc:
                json_parse_ok = False
                json_parse_error = f"{exc.msg} (pos {exc.pos})"
                logger.warning(
                    "HuggingFace structured JSON output failed pre-validation parse for %r: %s",
                    self._model_name,
                    json_parse_error,
                )

        peak_gpu_mb: float | None = None
        if cuda_active and hasattr(cuda, "max_memory_allocated"):
            try:
                peak_bytes = sum(
                    int(cuda.max_memory_allocated(dev_i))
                    for dev_i in range(max(1, int(cuda.device_count())))
                )
                if peak_bytes > 0:
                    peak_gpu_mb = round(peak_bytes / (1024 * 1024), 2)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Peak GPU memory query unavailable: %s", exc)
                peak_gpu_mb = None

        return LLMGenerationResult(
            text=clean_text,
            model=self._model_name,
            latency_ms=latency_ms,
            raw_envelope={
                "backend": "huggingface_transformers",
                "model_revision": self.resolved_revision,
                "quantization": self.effective_quantization,
                "structured_output_mode": (
                    "prompt_schema_and_post_parse"
                    if json_schema is not None
                    else ("prompt_json_and_post_parse" if json_mode else "free_text")
                ),
                "prompt_truncated": prompt_truncated,
                "prompt_token_count_full": (
                    full_input_len if full_input_len is not None else input_len
                ),
                "prompt_eval_count": input_len,
                "eval_count": gen_len,
                "json_parse_ok": json_parse_ok,
                "json_parse_error": json_parse_error,
                "peak_gpu_mb": peak_gpu_mb,
            },
        )
