"""LLM-backed evidence verification using Qwen2.5 via OllamaClient.

Evaluates individual (Claim, EvidenceUnit) pairs against RetrievedChunk passages,
emitting SUPPORTS, CONTRADICTS, NEUTRAL, or ERROR outcomes with strict JSON
parsing, latency/model tracking, and fail-closed validation posture.
"""

import inspect
import math
import time
from collections.abc import Sequence
from enum import Enum
from typing import Any

from pydantic import BaseModel, ValidationError, field_validator

from app.reasoning.models import (
    Claim,
    ClaimType,
    EvidenceUnit,
    RetrievedChunk,
    VerificationLabel,
    VerificationResult,
)
from app.reasoning.ollama_client import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    BaseLLMClient,
    OllamaClient,
    OllamaClientError,
    OllamaResponseError,
    parse_strict_json,
)
from app.reasoning.prompts import (
    DEFAULT_PROMPT_VERSION,
    get_verification_prompt,
    render_verification_prompt,
)


class _AllowedLLMVerificationLabel(str, Enum):
    """Labels the LLM verifier is permitted to output (never ERROR directly)."""

    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    NEUTRAL = "neutral"


class _RawVerificationPayload(BaseModel):
    """Strict schema checked against raw JSON emitted by the verifier model."""

    label: _AllowedLLMVerificationLabel
    confidence: float
    cited_span: str = ""
    reasoning: str = ""

    @field_validator("label", mode="before")
    @classmethod
    def normalize_label(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError(  # noqa: TRY004
                f"label must be a string, got {type(v).__name__}."
            )
        return v.strip().lower()

    @field_validator("confidence", mode="before")
    @classmethod
    def validate_strict_confidence(cls, v: Any) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(  # noqa: TRY004
                f"confidence must be a finite numeric float, got {v!r}."
            )
        numeric = float(v)
        if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
            raise ValueError(f"confidence must be finite and within [0.0, 1.0], got {v!r}.")
        return numeric

    @field_validator("cited_span", "reasoning", mode="before")
    @classmethod
    def require_string(cls, v: Any, info) -> str:
        if v is None:
            return ""
        if not isinstance(v, str):
            raise ValueError(  # noqa: TRY004
                f"{info.field_name} must be a string, got {type(v).__name__}."
            )
        return v


def get_verification_json_schema() -> dict[str, Any]:
    """Build a JSON Schema matching ``_RawVerificationPayload`` for structured verification."""
    return {
        "type": "object",
        "properties": {
            "label": {
                "type": "string",
                "enum": [lbl.value for lbl in _AllowedLLMVerificationLabel],
            },
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "cited_span": {"type": "string"},
            "reasoning": {"type": "string"},
        },
        "required": ["label", "confidence", "cited_span", "reasoning"],
        "additionalProperties": False,
    }


def _supports_kwarg(fn: Any, name: str) -> bool:
    """Return True if ``fn`` accepts keyword argument ``name``."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


class ClaimVerifier:
    """Verifies whether retrieved passages support, contradict, or are neutral to claims."""

    def __init__(
        self,
        llm_client: BaseLLMClient | None = None,
        model_name: str = DEFAULT_OLLAMA_MODEL,
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        *,
        use_structured_output: bool = True,
    ) -> None:
        """Initialize the claim verifier.

        Args:
            llm_client: Optional injected ``BaseLLMClient`` for testing/reuse.
            model_name: Ollama model tag used when creating a default client.
            ollama_base_url: Ollama base URL when creating a default client.
            timeout_seconds: HTTP timeout seconds when creating a default client.
            prompt_version: Registered version string in ``prompts.VERIFICATION_PROMPTS``.
            use_structured_output: When True and supported by ``llm_client``, pass
                ``get_verification_json_schema()`` to ``json_schema``.
        """
        get_verification_prompt(prompt_version)  # Validate eagerly.
        self.prompt_version = prompt_version
        self.use_structured_output = use_structured_output
        self.client: BaseLLMClient = (
            llm_client
            if llm_client is not None
            else OllamaClient(
                model_name=model_name,
                base_url=ollama_base_url,
                timeout_seconds=timeout_seconds,
                temperature=0.0,
            )
        )

    def _build_error_result(
        self,
        claim_id: str,
        evidence_id: str,
        chunk_id: str,
        reason: str,
        model_name: str,
        latency_ms: float,
    ) -> VerificationResult:
        """Create an auditable ERROR VerificationResult (distinct from NEUTRAL)."""
        return VerificationResult(
            claim_id=claim_id,
            evidence_id=evidence_id,
            chunk_id=chunk_id,
            label=VerificationLabel.ERROR,
            confidence=0.0,
            cited_span="",
            reasoning=reason,
            verification_model=model_name,
            verification_latency_ms=latency_ms,
            is_valid=False,
            validation_errors=[],
        )

    def verify(
        self,
        claim: Claim,
        evidence: EvidenceUnit,
        chunk_store: dict[str, RetrievedChunk],
    ) -> VerificationResult:
        """Verify one (claim, evidence) pair against the chunk store.

        Returns a ``VerificationResult`` with ``is_valid=False`` (fail-closed)
        ready for ``EvidenceValidator`` to validate cited spans and references.
        Never manufactures citations, and converts transport/parse/schema failures
        into ``VerificationLabel.ERROR`` rather than crashing or returning ``NEUTRAL``.

        Args:
            claim: Atomic ``Claim`` to check.
            evidence: Linked ``EvidenceUnit`` referencing a retrieved chunk.
            chunk_store: Global deduplicated chunk store.

        Returns:
            Typed ``VerificationResult``.
        """
        started = time.perf_counter()
        default_model = self.client.model_name

        if claim.claim_type == ClaimType.MISSING_INFO:
            return self._build_error_result(
                claim_id=claim.claim_id,
                evidence_id=evidence.evidence_id,
                chunk_id=evidence.chunk_id,
                reason="Cannot verify MISSING_INFO claim against documentary passages.",
                model_name=default_model,
                latency_ms=max(0.0, (time.perf_counter() - started) * 1000.0),
            )

        if evidence.claim_id != claim.claim_id:
            return self._build_error_result(
                claim_id=claim.claim_id,
                evidence_id=evidence.evidence_id,
                chunk_id=evidence.chunk_id,
                reason=(
                    f"Claim/evidence mismatch: claim='{claim.claim_id}' "
                    f"!= evidence.claim_id='{evidence.claim_id}'."
                ),
                model_name=default_model,
                latency_ms=max(0.0, (time.perf_counter() - started) * 1000.0),
            )

        chunk = chunk_store.get(evidence.chunk_id)
        if chunk is None:
            return self._build_error_result(
                claim_id=claim.claim_id,
                evidence_id=evidence.evidence_id,
                chunk_id=evidence.chunk_id,
                reason=f"chunk_id '{evidence.chunk_id}' not found in chunk_store.",
                model_name=default_model,
                latency_ms=max(0.0, (time.perf_counter() - started) * 1000.0),
            )

        system_prompt, user_prompt = render_verification_prompt(
            claim_text=claim.text,
            passage_text=chunk.passage_text,
            source_citation=chunk.source_citation,
            version=self.prompt_version,
            scheme_name=claim.scheme_name,
            target_entity=claim.target_entity,
            requested_attribute=claim.requested_attribute,
            requested_units=claim.requested_units,
            requested_cadence=claim.requested_cadence,
        )

        schema_arg = get_verification_json_schema() if self.use_structured_output else None
        try:
            if schema_arg is not None and _supports_kwarg(self.client.generate, "json_schema"):
                llm_result = self.client.generate(  # type: ignore[call-arg]
                    user_prompt,
                    system_prompt=system_prompt,
                    json_mode=True,
                    json_schema=schema_arg,
                    temperature=0.0,
                )
            else:
                llm_result = self.client.generate(
                    user_prompt,
                    system_prompt=system_prompt,
                    json_mode=True,
                    temperature=0.0,
                )
        except OllamaClientError as exc:
            return self._build_error_result(
                claim_id=claim.claim_id,
                evidence_id=evidence.evidence_id,
                chunk_id=evidence.chunk_id,
                reason=f"Verifier transport error: {exc}",
                model_name=default_model,
                latency_ms=max(0.0, (time.perf_counter() - started) * 1000.0),
            )

        latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        model_used = llm_result.model

        try:
            decoded = parse_strict_json(llm_result.text)
            if not isinstance(decoded, dict):
                raise OllamaResponseError(f"Expected JSON object, got {type(decoded).__name__}.")
            payload = _RawVerificationPayload.model_validate(decoded)
        except (OllamaClientError, ValidationError, ValueError) as exc:
            return self._build_error_result(
                claim_id=claim.claim_id,
                evidence_id=evidence.evidence_id,
                chunk_id=evidence.chunk_id,
                reason=f"Verifier JSON/schema error: {exc}",
                model_name=model_used,
                latency_ms=latency_ms,
            )

        mapped_label = VerificationLabel(payload.label.value)
        # Keep cited_span exact as emitted and leave is_valid=False for EvidenceValidator.
        return VerificationResult(
            claim_id=claim.claim_id,
            evidence_id=evidence.evidence_id,
            chunk_id=evidence.chunk_id,
            label=mapped_label,
            confidence=payload.confidence,
            cited_span=payload.cited_span,
            reasoning=payload.reasoning.strip(),
            verification_model=model_used,
            verification_latency_ms=latency_ms,
            is_valid=False,
            validation_errors=[],
        )

    def verify_batch(
        self,
        claims: Sequence[Claim] | dict[str, Claim],
        evidence_units: Sequence[EvidenceUnit],
        chunk_store: dict[str, RetrievedChunk],
    ) -> list[VerificationResult]:
        """Verify a sequence of evidence units against their owning claims.

        Args:
            claims: Claims list or mapping keyed by ``claim_id``.
            evidence_units: Ordered sequence of ``EvidenceUnit`` items to verify.
            chunk_store: Global deduplicated chunk store.

        Returns:
            List of ``VerificationResult`` objects matching the order of ``evidence_units``.
        """
        claim_map = claims if isinstance(claims, dict) else {c.claim_id: c for c in claims}
        results: list[VerificationResult] = []
        for eu in evidence_units:
            claim = claim_map.get(eu.claim_id)
            if claim is None:
                results.append(
                    self._build_error_result(
                        claim_id=eu.claim_id,
                        evidence_id=eu.evidence_id,
                        chunk_id=eu.chunk_id,
                        reason=f"claim_id '{eu.claim_id}' not found in claims collection.",
                        model_name=self.client.model_name,
                        latency_ms=0.0,
                    )
                )
                continue
            results.append(self.verify(claim=claim, evidence=eu, chunk_store=chunk_store))
        return results
