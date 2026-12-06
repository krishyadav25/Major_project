"""Persistent, split-isolated exact-request deterministic inference cache.

Safely eliminates redundant LLM calls across identical deterministic requests
(e.g., repeated claim decomposition and Round-0 verification during DEV threshold
calibration) while enforcing strict cryptographic key equivalence and zero
cross-split (DEV -> TEST) reuse.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from app.evaluation.models import EvaluationSplit
from app.reasoning.ollama_client import BaseLLMClient, LLMGenerationResult

logger = logging.getLogger(__name__)

INFERENCE_CACHE_FORMAT_VERSION = "v1"


def _supports_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg_name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _atomic_write_json(target_path: Path, payload: dict[str, Any]) -> None:
    """Persist JSON atomically via temp file + fsync + replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.stem}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class ExactRequestInferenceCache:
    """Split-scoped disk cache keyed by SHA-256 over canonical inference inputs."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        split: EvaluationSplit,
    ) -> None:
        self.base_dir = cache_dir
        self.split = split
        self.namespace_dir = cache_dir / f"split_{split.value}"
        self.namespace_dir.mkdir(parents=True, exist_ok=True)

    def build_key_payload(
        self,
        *,
        backend: str,
        model_name: str,
        model_revision: str,
        quantization: str,
        prompt: str,
        system_prompt: str | None,
        json_mode: bool,
        json_schema: dict[str, Any] | None,
        temperature: float,
        num_ctx: int | None,
        num_predict: int | None,
        seed: int,
        execution_settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Construct the canonical key dictionary audited before hashing."""
        return {
            "cache_format_version": INFERENCE_CACHE_FORMAT_VERSION,
            "split_namespace": self.split.value,
            "backend": backend,
            "model_name": model_name,
            "model_revision": model_revision,
            "quantization": quantization,
            "system_prompt": system_prompt or "",
            "prompt": prompt,
            "json_mode": bool(json_mode),
            "json_schema": json_schema,
            "temperature": round(float(temperature), 6),
            "do_sample": bool(float(temperature) > 0.0),
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "seed": int(seed),
            "execution_settings": execution_settings or {},
        }

    def compute_key(self, key_payload: dict[str, Any]) -> str:
        """Compute deterministic SHA-256 digest for the canonical request payload."""
        canonical = json.dumps(
            key_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _entry_path(self, cache_key: str) -> Path:
        return self.namespace_dir / cache_key[:2] / f"{cache_key}.json"

    def get(self, cache_key: str) -> dict[str, Any] | None:
        """Return validated cached entry or ``None`` cleanly (never raises on corrupt files)."""
        path = self._entry_path(cache_key)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Corrupt inference cache entry removed (%s): %s", path.name, exc)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return None

        if not isinstance(data, dict):
            return None
        if data.get("cache_format_version") != INFERENCE_CACHE_FORMAT_VERSION:
            return None
        if data.get("split_namespace") != self.split.value:
            return None
        if data.get("cache_key") != cache_key:
            return None
        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            return None
        return data

    def put(self, cache_key: str, entry: dict[str, Any]) -> None:
        """Atomically persist one valid deterministic generation entry."""
        record = {
            **entry,
            "cache_format_version": INFERENCE_CACHE_FORMAT_VERSION,
            "split_namespace": self.split.value,
            "cache_key": cache_key,
        }
        _atomic_write_json(self._entry_path(cache_key), record)


class CachedLLMClient(BaseLLMClient):
    """Deterministic exact-request cache wrapper preserving uncached latency integrity.

    - Only caches ``temperature == 0.0`` calls.
    - Never caches transport errors, empty outputs, truncated prompts, or malformed
      JSON outputs when ``json_mode`` / ``json_schema`` is enabled.
    - Reports hits vs. misses honestly in ``raw_envelope`` with ``latency_ms=0.0``
      on cache hits so cached reads are never reported as real GPU inference speedups.
    """

    def __init__(
        self,
        inner: BaseLLMClient,
        *,
        cache: ExactRequestInferenceCache,
        backend: str,
        model_revision: str,
        quantization: str,
        seed: int = 42,
        execution_settings: dict[str, Any] | None = None,
    ) -> None:
        self._inner = inner
        self.cache = cache
        self.backend = backend
        self.model_revision = model_revision
        self.quantization = quantization
        self.seed = seed
        self.execution_settings = dict(execution_settings or {})
        self.hits = 0
        self.misses = 0

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    def _resolve_immutable_revision_and_quant(self) -> tuple[str, str]:
        """Resolve actual immutable commit revision and effective quantization from backend."""
        resolver = getattr(self._inner, "resolve_model_revision", None)
        if callable(resolver):
            rev = resolver()
        else:
            rev = getattr(self._inner, "resolved_revision", None) or self.model_revision
        quant = getattr(self._inner, "effective_quantization", None) or self.quantization
        if not quant or quant == "auto":
            quant = str(getattr(self._inner, "requested_quantization", self.quantization))
        return str(rev), str(quant)

    def _effective_limits(
        self,
        *,
        temperature: float | None,
        num_ctx: int | None,
        num_predict: int | None,
    ) -> tuple[float, int | None, int | None]:
        eff_temp = (
            float(temperature)
            if temperature is not None
            else float(getattr(self._inner, "temperature", 0.0))
        )
        eff_ctx = int(num_ctx) if num_ctx is not None else getattr(self._inner, "num_ctx", None)
        eff_predict = (
            int(num_predict)
            if num_predict is not None
            else getattr(self._inner, "num_predict", None)
        )
        return eff_temp, eff_ctx, eff_predict

    def _is_cacheable_response(
        self,
        result: LLMGenerationResult,
        *,
        eff_temp: float,
        json_mode: bool,
        json_schema: dict[str, Any] | None,
    ) -> bool:
        if abs(eff_temp) > 1e-9:
            return False
        if not result.text or not result.text.strip():
            return False
        env = result.raw_envelope or {}
        if env.get("prompt_truncated") is True:
            return False
        expects_json = bool(json_mode or json_schema is not None)
        if expects_json:
            if env.get("json_parse_ok") is False:
                return False
            try:
                json.loads(result.text)
            except json.JSONDecodeError:
                return False
        return True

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
        eff_temp, eff_ctx, eff_predict = self._effective_limits(
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=num_predict,
        )
        deterministic = abs(eff_temp) <= 1e-9

        if deterministic:
            imm_rev, eff_quant = self._resolve_immutable_revision_and_quant()
            key_payload = self.cache.build_key_payload(
                backend=self.backend,
                model_name=self.model_name,
                model_revision=imm_rev,
                quantization=eff_quant,
                prompt=prompt,
                system_prompt=system_prompt,
                json_mode=json_mode,
                json_schema=json_schema,
                temperature=eff_temp,
                num_ctx=eff_ctx,
                num_predict=eff_predict,
                seed=self.seed,
                execution_settings=self.execution_settings,
            )
            cache_key = self.cache.compute_key(key_payload)
            cached = self.cache.get(cache_key)
            if cached is not None:
                self.hits += 1
                return LLMGenerationResult(
                    text=cached["text"],
                    model=str(cached.get("model") or self.model_name),
                    latency_ms=0.0,
                    raw_envelope={
                        "backend": self.backend,
                        "model_revision": imm_rev,
                        "quantization": eff_quant,
                        "cache_hit": True,
                        "cache_key": cache_key,
                        "split_namespace": self.cache.split.value,
                        "actual_inference_calls": 0,
                        "uncached_latency_ms": float(cached.get("uncached_latency_ms", 0.0)),
                        "prompt_eval_count": cached.get("prompt_eval_count"),
                        "eval_count": cached.get("eval_count"),
                        "peak_gpu_mb": None,
                    },
                )
        else:
            cache_key = ""

        # Execute genuine uncached inference.
        call_kwargs: dict[str, Any] = {
            "system_prompt": system_prompt,
            "json_mode": json_mode,
            "temperature": temperature,
            **kwargs,
        }
        if json_schema is not None and _supports_kwarg(self._inner.generate, "json_schema"):
            call_kwargs["json_schema"] = json_schema
        if num_ctx is not None and _supports_kwarg(self._inner.generate, "num_ctx"):
            call_kwargs["num_ctx"] = num_ctx
        if num_predict is not None and _supports_kwarg(self._inner.generate, "num_predict"):
            call_kwargs["num_predict"] = num_predict

        res = self._inner.generate(prompt, **call_kwargs)
        self.misses += 1

        orig_env = dict(res.raw_envelope or {})
        miss_env = {
            **orig_env,
            "cache_hit": False,
            "cache_key": cache_key or None,
            "split_namespace": self.cache.split.value,
            "actual_inference_calls": 1,
            "uncached_latency_ms": float(res.latency_ms),
        }

        if deterministic and self._is_cacheable_response(
            res,
            eff_temp=eff_temp,
            json_mode=json_mode,
            json_schema=json_schema,
        ):
            imm_rev, eff_quant = self._resolve_immutable_revision_and_quant()
            # Recompute only if lazy model loading resolved a concrete commit hash on this first call.
            updated_payload = self.cache.build_key_payload(
                backend=self.backend,
                model_name=self.model_name,
                model_revision=imm_rev,
                quantization=eff_quant,
                prompt=prompt,
                system_prompt=system_prompt,
                json_mode=json_mode,
                json_schema=json_schema,
                temperature=eff_temp,
                num_ctx=eff_ctx,
                num_predict=eff_predict,
                seed=self.seed,
                execution_settings=self.execution_settings,
            )
            final_key = self.cache.compute_key(updated_payload)
            miss_env["cache_key"] = final_key
            miss_env["model_revision"] = imm_rev
            miss_env["quantization"] = eff_quant
            self.cache.put(
                final_key,
                {
                    "text": res.text,
                    "model": res.model,
                    "model_revision": imm_rev,
                    "quantization": eff_quant,
                    "uncached_latency_ms": float(res.latency_ms),
                    "prompt_eval_count": orig_env.get("prompt_eval_count"),
                    "eval_count": orig_env.get("eval_count"),
                },
            )

        return LLMGenerationResult(
            text=res.text,
            model=res.model,
            latency_ms=res.latency_ms,
            raw_envelope=miss_env,
        )
