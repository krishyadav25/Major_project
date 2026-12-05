"""Targeted re-retrieval for missing core documentary claims (round 1 only).

When initial retrieval leaves any core FACTUAL or VERIFICATION claim in
``MISSING`` state, performs at most ONE additional retrieval round per missing
core claim using LLM-reformulated queries (with deterministic fallback), while
reusing the global chunk store and deduplicating on ``(claim_id, chunk_id)``.
"""

import re
from collections.abc import Sequence

from pydantic import BaseModel, ValidationError, field_validator

from app.core.logging import get_logger
from app.reasoning.extractor import (
    RetrieverProtocol,
    ValidatorLike,
    record_evidence_links,
    retrieval_scheme_filter,
    validate_single_verification,
    validate_top_k,
)
from app.reasoning.models import (
    Claim,
    ClaimImportance,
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
    get_reformulation_prompt,
    render_reformulation_prompt,
)
from app.reasoning.verifier import ClaimVerifier

logger = get_logger(__name__)

_MAX_REFORMULATED_QUERY_LEN = 300


def _normalize_query(text: str) -> str:
    """Normalize whitespace and casing for query equality comparison."""
    return re.sub(r"\s+", " ", text).strip().lower()


def _deterministic_fallback_query(claim: Claim, previous_query: str) -> str:
    """Build a conservative fallback query preserving original claim meaning.

    Never invents eligibility rules, applicant attributes, or thresholds.
    """
    claim_text = claim.text.strip()
    if claim.scheme_name and claim.scheme_name.strip():
        scheme = claim.scheme_name.strip()
        if scheme.lower() not in claim_text.lower():
            candidate = f"{scheme} {claim_text}"
        else:
            candidate = claim_text
    else:
        candidate = claim_text

    if _normalize_query(candidate) == _normalize_query(previous_query):
        suffix = (
            "official eligibility rules guidelines"
            if claim.claim_type == ClaimType.VERIFICATION
            else "official scheme guidelines details"
        )
        candidate = f"{candidate} {suffix}".strip()
    return candidate[:_MAX_REFORMULATED_QUERY_LEN].strip()


class _RawReformulationPayload(BaseModel):
    """Strict JSON contract expected from the query reformulation LLM call."""

    reformulated_query: str

    @field_validator("reformulated_query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError(  # noqa: TRY004
                f"reformulated_query must be a string, got {type(value).__name__}."
            )
        cleaned = re.sub(r"\s+", " ", value).strip()
        if not cleaned:
            raise ValueError("reformulated_query must not be empty.")
        if len(cleaned) > _MAX_REFORMULATED_QUERY_LEN:
            raise ValueError(
                f"reformulated_query exceeds {_MAX_REFORMULATED_QUERY_LEN} characters."
            )
        return cleaned


class TargetedRetriever:
    """Performs at most one targeted retrieval round for missing core claims."""

    def __init__(
        self,
        hybrid_retriever: RetrieverProtocol,
        verifier: ClaimVerifier,
        validator: ValidatorLike | None = None,
        llm_client: BaseLLMClient | None = None,
        model_name: str = DEFAULT_OLLAMA_MODEL,
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        top_k: int = 5,
    ) -> None:
        """Initialize the targeted re-retriever.

        Args:
            hybrid_retriever: Existing ``HybridRetriever`` (or compatible test fake).
            verifier: ``ClaimVerifier`` used to verify newly discovered evidence pairs.
            validator: Optional ``EvidenceValidator`` or request-scoped factory used
                statelessly against the active ``chunk_store``.
            llm_client: Optional injected ``BaseLLMClient`` for query reformulation.
            model_name: Ollama model tag when creating a default ``OllamaClient``.
            ollama_base_url: Ollama base URL when creating a default ``OllamaClient``.
            timeout_seconds: HTTP timeout seconds when creating a default ``OllamaClient``.
            prompt_version: Registered reformulation prompt version tag.
            top_k: Default candidate chunk limit per targeted retrieval call.

        Raises:
            ValueError: If retriever, verifier, prompt version, or ``top_k`` is invalid.
        """
        if hybrid_retriever is None or not callable(getattr(hybrid_retriever, "retrieve", None)):
            raise ValueError("hybrid_retriever must provide a callable retrieve() method.")
        if verifier is None or not callable(getattr(verifier, "verify", None)):
            raise ValueError("verifier must provide a callable verify() method.")
        get_reformulation_prompt(prompt_version)  # Validate eagerly.

        self.hybrid_retriever = hybrid_retriever
        self.verifier = verifier
        self.validator = validator
        self.prompt_version = prompt_version
        self.default_top_k = validate_top_k(top_k)
        self.llm_client: BaseLLMClient = (
            llm_client
            if llm_client is not None
            else OllamaClient(
                model_name=model_name,
                base_url=ollama_base_url,
                timeout_seconds=timeout_seconds,
                temperature=0.0,
            )
        )
        self.last_retrieval_calls: int = 0
        self.last_queries_used: dict[str, str] = {}

    def reformulate_query(self, claim: Claim) -> str:
        """Reformulate a retrieval query for ``claim`` with deterministic fallback.

        Never modifies the claim meaning or invents eligibility criteria. Any LLM
        error, invalid JSON, or unchanged query automatically falls back to a
        deterministic query derived strictly from ``claim``.
        """
        previous_query = (
            claim.search_query.strip()
            if claim.search_query and claim.search_query.strip()
            else claim.text.strip()
        )
        system_prompt, user_prompt = render_reformulation_prompt(
            claim_text=claim.text,
            previous_query=previous_query,
            scheme_name=claim.scheme_name,
            version=self.prompt_version,
        )

        try:
            llm_result = self.llm_client.generate(
                user_prompt,
                system_prompt=system_prompt,
                json_mode=True,
                temperature=0.0,
            )
            decoded = parse_strict_json(llm_result.text)
            if not isinstance(decoded, dict):
                raise OllamaResponseError(
                    f"Expected JSON object in reformulation output, got {type(decoded).__name__}."
                )
            payload = _RawReformulationPayload.model_validate(decoded)
            candidate = payload.reformulated_query
            if _normalize_query(candidate) == _normalize_query(previous_query):
                logger.info(
                    "LLM reformulation repeated previous query for claim '%s'; using fallback.",
                    claim.claim_id,
                )
                return _deterministic_fallback_query(claim, previous_query)
            return candidate
        except (OllamaClientError, ValidationError, ValueError) as exc:
            logger.warning(
                "Query reformulation failed for claim '%s' (%s); using deterministic fallback.",
                claim.claim_id,
                exc,
            )
            return _deterministic_fallback_query(claim, previous_query)

    def retrieve_for_missing(
        self,
        missing_claims: Sequence[Claim],
        chunk_store: dict[str, RetrievedChunk],
        existing_evidence: Sequence[EvidenceUnit],
        seen_pairs: set[tuple[str, str]],
        top_k: int | None = None,
    ) -> tuple[list[EvidenceUnit], list[VerificationResult]]:
        """Execute ONE targeted retrieval round for missing core documentary claims.

        Filters out ``MISSING_INFO`` and ``PERIPHERAL`` claims defensively,
        reuses ``chunk_store`` without overwriting earliest ``retrieval_round``,
        deduplicates on ``(claim_id, chunk_id)``, and verifies/validates only
        newly discovered pairs with ``retrieval_round=1``.

        Args:
            missing_claims: Candidate missing claims from round 0 gate output.
            chunk_store: Shared global deduplicated chunk store.
            existing_evidence: Round-0 ``EvidenceUnit`` items.
            seen_pairs: Shared ``(claim_id, chunk_id)`` deduplication set.
            top_k: Optional override for number of chunks retrieved per claim.

        Returns:
            Tuple ``(new_evidence, new_verifications)`` containing only newly
            created ``EvidenceUnit`` and validated ``VerificationResult`` objects.
        """
        effective_top_k = self.default_top_k if top_k is None else validate_top_k(top_k)
        self.last_retrieval_calls = 0
        self.last_queries_used = {}

        if not missing_claims:
            return [], []

        for existing_eu in existing_evidence:
            seen_pairs.add((existing_eu.claim_id, existing_eu.chunk_id))

        new_evidence: list[EvidenceUnit] = []
        new_verifications: list[VerificationResult] = []
        processed_claim_ids: set[str] = set()

        ordered_claims = sorted(missing_claims, key=lambda c: c.claim_id)
        for claim in ordered_claims:
            if claim.claim_id in processed_claim_ids:
                continue
            processed_claim_ids.add(claim.claim_id)

            # Enforce strict scope: core FACTUAL or VERIFICATION claims only.
            if claim.claim_type == ClaimType.MISSING_INFO:
                continue
            if claim.importance != ClaimImportance.CORE:
                continue

            follow_up_query = self.reformulate_query(claim)
            filter_scheme = retrieval_scheme_filter(claim.scheme_name)
            self.last_queries_used[claim.claim_id] = follow_up_query
            self.last_retrieval_calls += 1

            try:
                results = self.hybrid_retriever.retrieve(
                    query=follow_up_query,
                    top_k=effective_top_k,
                    scheme_name=filter_scheme,
                )
            except (RuntimeError, OSError, ValueError, LookupError) as exc:
                logger.warning(
                    "Targeted retrieval failed for claim '%s': %s",
                    claim.claim_id,
                    exc,
                )
                results = []

            if not results:
                continue

            created_for_claim = record_evidence_links(
                claim=claim,
                results=results,
                chunk_store=chunk_store,
                seen_pairs=seen_pairs,
                retrieval_round=1,
            )
            if not created_for_claim:
                continue

            new_evidence.extend(created_for_claim)
            for eu in created_for_claim:
                try:
                    vr = self.verifier.verify(
                        claim=claim,
                        evidence=eu,
                        chunk_store=chunk_store,
                    )
                except OllamaClientError as exc:
                    vr = VerificationResult(
                        claim_id=claim.claim_id,
                        evidence_id=eu.evidence_id,
                        chunk_id=eu.chunk_id,
                        label=VerificationLabel.ERROR,
                        confidence=0.0,
                        cited_span="",
                        reasoning=f"Verifier error during targeted round: {exc}",
                        verification_model=getattr(self.llm_client, "model_name", ""),
                        verification_latency_ms=0.0,
                        is_valid=False,
                        validation_errors=[],
                    )

                validated_vr = validate_single_verification(
                    validator=self.validator,
                    verification=vr,
                    evidence_unit=eu,
                    chunk_store=chunk_store,
                )
                new_verifications.append(validated_vr)

        return new_evidence, new_verifications
