"""Reusable lightweight HTTP client for local Ollama inference via httpx.

Design principles:
- Zero LangChain or heavy framework dependencies.
- Temperature 0.0 by default for deterministic research reproducibility.
- JSON output mode enabled by default via Ollama's ``format="json"`` parameter.
- Strict parsing of Ollama transport envelopes and model JSON outputs.
- Explicit exception hierarchy distinguishing connection errors, timeouts,
  and malformed HTTP/model responses.
- Dependency-injectable BaseLLMClient abstraction and httpx Client/Transport
  support for deterministic offline unit testing.
"""

import json
import math
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Self

import httpx

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b-instruct"
FALLBACK_OLLAMA_MODEL = "qwen2.5:3b-instruct"
DEFAULT_TIMEOUT_SECONDS = 30.0

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*([\s\S]*?)\s*```$", re.IGNORECASE)


class OllamaClientError(RuntimeError):
    """Base error raised by the Ollama HTTP client."""


class OllamaConnectionError(OllamaClientError):
    """Raised when the Ollama server cannot be reached or refuses connections."""


class OllamaTimeoutError(OllamaClientError):
    """Raised when an Ollama HTTP request exceeds the configured timeout."""


class OllamaResponseError(OllamaClientError):
    """Raised on non-2xx HTTP status or invalid/malformed JSON payloads."""


@dataclass(frozen=True)
class LLMGenerationResult:
    """Raw completion returned by an LLM backend with timing and model metadata."""

    text: str
    model: str
    latency_ms: float
    raw_envelope: dict[str, Any] = field(default_factory=dict)


def _reject_json_constant(value: str) -> Any:
    """Reject non-standard JSON constants (NaN, Infinity, -Infinity)."""
    raise ValueError(f"Non-standard JSON constant not allowed: {value}")


def parse_strict_json(raw_text: str) -> Any:
    """Strictly parse a model output string into a JSON object or array.

    Permits only exact whitespace-padded JSON or a single full-string Markdown
    ``json`` code fence enclosing valid JSON. Rejects conversational prose
    around JSON objects as well as non-standard ``NaN``/``Infinity`` literals.

    Args:
        raw_text: Text emitted by the LLM.

    Returns:
        Decoded Python structure (typically ``dict``).

    Raises:
        OllamaResponseError: When text is empty or cannot be decoded strictly.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise OllamaResponseError("LLM returned empty text instead of valid JSON.")

    candidate = raw_text.strip()
    fence_match = _CODE_FENCE_RE.fullmatch(candidate)
    if fence_match is not None:
        candidate = fence_match.group(1).strip()

    try:
        return json.loads(candidate, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise OllamaResponseError(f"Invalid JSON in LLM output: {exc}") from exc


class BaseLLMClient(ABC):
    """Abstract interface for single-turn text/JSON LLM generation."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Primary configured model identifier."""
        ...

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        json_mode: bool = True,
        temperature: float | None = None,
    ) -> LLMGenerationResult:
        """Generate a completion from the LLM."""
        ...


def _validate_optional_positive_int(value: int | None, field_name: str) -> int | None:
    """Validate optional positive integer generation bounds (rejecting booleans)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be a positive integer when set, got {value!r}.")
    return value


class OllamaClient(BaseLLMClient):
    """Synchronous Ollama ``/api/generate`` client built on ``httpx``."""

    def __init__(
        self,
        model_name: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        temperature: float = 0.0,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        http_client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Initialize the Ollama HTTP client.

        Args:
            model_name: Ollama model tag (e.g. ``qwen2.5:7b-instruct``).
            base_url: Root URL of the Ollama server.
            timeout_seconds: Per-request timeout in seconds (> 0).
            temperature: Sampling temperature in [0.0, 2.0] (default 0.0).
            num_ctx: Optional context window limit forwarded in Ollama ``options``.
            num_predict: Optional maximum generated token cap forwarded in ``options``.
            http_client: Optional pre-configured ``httpx.Client`` for injection/reuse.
            transport: Optional ``httpx.BaseTransport`` (e.g. ``httpx.MockTransport``)
                used when constructing an internal client.

        Raises:
            ValueError: If configuration values are empty, non-finite, or out of range.
        """
        if not model_name or not model_name.strip():
            raise ValueError("model_name must not be empty.")
        if not base_url or not base_url.strip():
            raise ValueError("base_url must not be empty.")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or float(timeout_seconds) <= 0.0
        ):
            raise ValueError(f"timeout_seconds must be finite and > 0, got {timeout_seconds!r}.")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))
            or float(temperature) < 0.0
            or float(temperature) > 2.0
        ):
            raise ValueError(
                f"temperature must be a finite float in [0.0, 2.0], got {temperature!r}."
            )

        self._model_name = model_name.strip()
        self.base_url = base_url.strip().rstrip("/")
        self.timeout_seconds = float(timeout_seconds)
        self.temperature = float(temperature)
        self.num_ctx = _validate_optional_positive_int(num_ctx, "num_ctx")
        self.num_predict = _validate_optional_positive_int(num_predict, "num_predict")
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                transport=transport,
            )
        )

    @property
    def model_name(self) -> str:
        """Configured Ollama model identifier."""
        return self._model_name

    def close(self) -> None:
        """Close the underlying httpx Client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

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
    ) -> LLMGenerationResult:
        """Call Ollama ``POST /api/generate`` and parse the response envelope strictly.

        Args:
            prompt: User/task prompt content.
            system_prompt: Optional trusted system instruction string.
            json_mode: When True and ``json_schema`` is None, sends ``"format": "json"``.
            json_schema: Optional JSON Schema object passed directly as Ollama's
                ``format`` parameter for constrained structured generation.
            temperature: Optional per-call override (defaults to client temperature).
            num_ctx: Optional per-call context window token limit.
            num_predict: Optional per-call output token limit.

        Returns:
            ``LLMGenerationResult`` with generated text, model name, and latency.

        Raises:
            ValueError: If prompt, temperature, bounds, or ``json_schema`` are invalid.
            OllamaTimeoutError: If the HTTP request times out.
            OllamaConnectionError: If the Ollama server cannot be reached.
            OllamaResponseError: If HTTP status is non-2xx or envelope JSON is malformed.
        """
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty.")

        effective_temp = self.temperature if temperature is None else float(temperature)
        if (
            isinstance(temperature, bool)
            or not math.isfinite(effective_temp)
            or effective_temp < 0.0
            or effective_temp > 2.0
        ):
            raise ValueError(
                f"temperature must be a finite float in [0.0, 2.0], got {temperature!r}."
            )

        effective_num_ctx = (
            self.num_ctx if num_ctx is None else _validate_optional_positive_int(num_ctx, "num_ctx")
        )
        effective_num_predict = (
            self.num_predict
            if num_predict is None
            else _validate_optional_positive_int(num_predict, "num_predict")
        )

        options: dict[str, Any] = {"temperature": effective_temp}
        if effective_num_ctx is not None:
            options["num_ctx"] = effective_num_ctx
        if effective_num_predict is not None:
            options["num_predict"] = effective_num_predict

        payload: dict[str, Any] = {
            "model": self._model_name,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
        if system_prompt:
            payload["system"] = system_prompt
        if json_schema is not None:
            if not isinstance(json_schema, dict) or not json_schema:
                raise ValueError("json_schema must be a non-empty dictionary.")
            payload["format"] = json_schema
        elif json_mode:
            payload["format"] = "json"

        endpoint = f"{self.base_url}/api/generate" if not self._client.base_url else "/api/generate"

        started = time.perf_counter()
        try:
            response = self._client.post(endpoint, json=payload, timeout=self.timeout_seconds)
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Ollama request to '{self.base_url}' timed out after {self.timeout_seconds:.1f}s."
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama at '{self.base_url}': {exc}"
            ) from exc
        latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)

        if response.status_code < 200 or response.status_code >= 300:
            body_preview = response.text[:300].strip()
            raise OllamaResponseError(
                f"Ollama HTTP {response.status_code} from '{self.base_url}': {body_preview}"
            )

        try:
            envelope = response.json()
        except ValueError as exc:
            raise OllamaResponseError(
                f"Ollama returned non-JSON HTTP response body: {exc}"
            ) from exc

        if not isinstance(envelope, dict):
            raise OllamaResponseError(
                f"Expected JSON object in Ollama envelope, got {type(envelope).__name__}."
            )

        if envelope.get("error"):
            raise OllamaResponseError(f"Ollama returned error field: {envelope['error']}")

        text = envelope.get("response")
        if not isinstance(text, str) or not text.strip():
            raise OllamaResponseError(
                "Malformed Ollama response envelope: missing non-empty string 'response' field."
            )

        actual_model = envelope.get("model")
        model_used = (
            actual_model.strip()
            if isinstance(actual_model, str) and actual_model.strip()
            else self._model_name
        )

        return LLMGenerationResult(
            text=text,
            model=model_used,
            latency_ms=latency_ms,
            raw_envelope=envelope,
        )
