"""Deterministic evidence extraction, scheme normalization, and global chunk store.

Retrieves candidate passages for FACTUAL and VERIFICATION claims using
``HybridRetriever`` while skipping ``MISSING_INFO`` items, canonicalizing
supported scheme aliases strictly for retrieval filtering (without altering
original scheme names or citations), maintaining a single global deduplicated
``chunk_store``, and emitting ``EvidenceUnit`` links keyed by
``(claim_id, chunk_id)``.
"""

import inspect
import math
import re
import unicodedata
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from app.core.logging import get_logger
from app.reasoning.models import (
    Claim,
    ClaimType,
    EvidenceUnit,
    RetrievedChunk,
    VerificationResult,
    make_evidence_id,
)
from app.reasoning.validator import EvidenceValidator
from app.retrieval.models import RetrievalQuery, SearchResult

logger = get_logger(__name__)

# Distinguishable sentinel returned when a PMAY reference is generic/ambiguous
# (could be PMAY-G rural or PMAY-U urban) so downstream dialogue can clarify.
UNRESOLVED_PMAY_SCHEME = "PMAY-AMBIGUOUS"

# Canonical scheme metadata tags mapped from common English/Hindi/Hinglish aliases
# for the supported welfare schemes. Used solely for retrieval pre-filtering;
# original scheme names and document source citations remain untouched.
CANONICAL_SCHEME_ALIASES: dict[str, str] = {
    # 1. PM-Kisan
    "pm kisan": "PM-Kisan",
    "pmkisan": "PM-Kisan",
    "pm kisan yojana": "PM-Kisan",
    "pm kisan samman nidhi": "PM-Kisan",
    "pm kisan samman nidhi yojana": "PM-Kisan",
    "pradhan mantri kisan samman nidhi": "PM-Kisan",
    "pradhan mantri kisan samman nidhi yojana": "PM-Kisan",
    "pradhan mantri kisan samman nidhi pm kisan": "PM-Kisan",
    "पीएम किसान": "PM-Kisan",
    "पीएम किसान योजना": "PM-Kisan",
    "पीएम किसान सम्मान निधि": "PM-Kisan",
    "प्रधानमंत्री किसान सम्मान निधि": "PM-Kisan",
    "प्रधानमंत्री किसान सम्मान निधि योजना": "PM-Kisan",
    # 2. Ayushman Bharat (PM-JAY)
    "ayushman bharat": "Ayushman Bharat",
    "ayushman bharat yojana": "Ayushman Bharat",
    "ayushman bharat pm jay": "Ayushman Bharat",
    "ayushman bharat pmjay": "Ayushman Bharat",
    "ab pm jay": "Ayushman Bharat",
    "ab pmjay": "Ayushman Bharat",
    "pm jay": "Ayushman Bharat",
    "pmjay": "Ayushman Bharat",
    "pradhan mantri jan arogya yojana": "Ayushman Bharat",
    "pradhan mantri jan arogya yojana pm jay": "Ayushman Bharat",
    "ayushman": "Ayushman Bharat",
    "आयुष्मान भारत": "Ayushman Bharat",
    "आयुष्मान भारत योजना": "Ayushman Bharat",
    "प्रधानमंत्री जन आरोग्य योजना": "Ayushman Bharat",
    # 3. PM Mudra Yojana
    "pm mudra yojana": "PM Mudra Yojana",
    "pm mudra": "PM Mudra Yojana",
    "mudra": "PM Mudra Yojana",
    "mudra yojana": "PM Mudra Yojana",
    "mudra loan": "PM Mudra Yojana",
    "pmmy": "PM Mudra Yojana",
    "pradhan mantri mudra yojana": "PM Mudra Yojana",
    "pradhan mantri mudra yojana pmmy": "PM Mudra Yojana",
    "पीएम मुद्रा योजना": "PM Mudra Yojana",
    "प्रधानमंत्री मुद्रा योजना": "PM Mudra Yojana",
    "मुद्रा योजना": "PM Mudra Yojana",
    # 4a. PMAY-G (Explicit Rural only)
    "pmay g": "PMAY-G",
    "pmayg": "PMAY-G",
    "pmay gramin": "PMAY-G",
    "pmay rural": "PMAY-G",
    "pmay g gramin": "PMAY-G",
    "pm awas gramin": "PMAY-G",
    "pm awaas gramin": "PMAY-G",
    "pm awas yojana gramin": "PMAY-G",
    "pm awas yojana rural": "PMAY-G",
    "pm awas yojana rural pmay g": "PMAY-G",
    "pm awaas yojana gramin": "PMAY-G",
    "pm awaas yojana rural": "PMAY-G",
    "pm awaas yojana gramin pmay g": "PMAY-G",
    "pradhan mantri awas yojana gramin": "PMAY-G",
    "pradhan mantri awas yojana rural": "PMAY-G",
    "pradhan mantri awas yojana gramin pmay g": "PMAY-G",
    "pradhan mantri awaas yojana gramin": "PMAY-G",
    "pradhan mantri awaas yojana rural": "PMAY-G",
    "pradhan mantri awaas yojana gramin pmay g": "PMAY-G",
    "पीएमएवाई जी": "PMAY-G",
    "पीएमएवाई ग्रामीण": "PMAY-G",
    "पीएम आवास योजना ग्रामीण": "PMAY-G",
    "प्रधानमंत्री आवास योजना ग्रामीण": "PMAY-G",
    "प्रधान मंत्री आवास योजना ग्रामीण": "PMAY-G",
    # 4b. PMAY-U (Explicit Urban only)
    "pmay u": "PMAY-U",
    "pmayu": "PMAY-U",
    "pmay urban": "PMAY-U",
    "pmay shahri": "PMAY-U",
    "pmay shehri": "PMAY-U",
    "pmay u urban": "PMAY-U",
    "pm awas urban": "PMAY-U",
    "pm awaas urban": "PMAY-U",
    "pm awas yojana urban": "PMAY-U",
    "pm awas yojana shahri": "PMAY-U",
    "pm awas yojana urban pmay u": "PMAY-U",
    "pm awaas yojana urban": "PMAY-U",
    "pm awaas yojana shahri": "PMAY-U",
    "pm awaas yojana urban pmay u": "PMAY-U",
    "pradhan mantri awas yojana urban": "PMAY-U",
    "pradhan mantri awas yojana shahri": "PMAY-U",
    "pradhan mantri awas yojana urban pmay u": "PMAY-U",
    "pradhan mantri awaas yojana urban": "PMAY-U",
    "pradhan mantri awaas yojana shahri": "PMAY-U",
    "pradhan mantri awaas yojana urban pmay u": "PMAY-U",
    "पीएमएवाई यू": "PMAY-U",
    "पीएमएवाई शहरी": "PMAY-U",
    "पीएम आवास योजना शहरी": "PMAY-U",
    "प्रधानमंत्री आवास योजना शहरी": "PMAY-U",
    "प्रधान मंत्री आवास योजना शहरी": "PMAY-U",
    # 4c. Ambiguous generic PMAY (must NOT silently default to PMAY-G or PMAY-U)
    "pmay": UNRESOLVED_PMAY_SCHEME,
    "pm awas": UNRESOLVED_PMAY_SCHEME,
    "pm awaas": UNRESOLVED_PMAY_SCHEME,
    "pm awas yojana": UNRESOLVED_PMAY_SCHEME,
    "pm awas yojana pmay": UNRESOLVED_PMAY_SCHEME,
    "pm awaas yojana": UNRESOLVED_PMAY_SCHEME,
    "pm awaas yojana pmay": UNRESOLVED_PMAY_SCHEME,
    "pradhan mantri awas yojana": UNRESOLVED_PMAY_SCHEME,
    "pradhan mantri awas yojana pmay": UNRESOLVED_PMAY_SCHEME,
    "pradhan mantri awaas yojana": UNRESOLVED_PMAY_SCHEME,
    "pradhan mantri awaas yojana pmay": UNRESOLVED_PMAY_SCHEME,
    "awas yojana": UNRESOLVED_PMAY_SCHEME,
    "awaas yojana": UNRESOLVED_PMAY_SCHEME,
    "पीएम आवास": UNRESOLVED_PMAY_SCHEME,
    "पीएम आवास योजना": UNRESOLVED_PMAY_SCHEME,
    "पीएमएवाई": UNRESOLVED_PMAY_SCHEME,
    "प्रधानमंत्री आवास योजना": UNRESOLVED_PMAY_SCHEME,
    "प्रधान मंत्री आवास योजना": UNRESOLVED_PMAY_SCHEME,
    "आवास योजना": UNRESOLVED_PMAY_SCHEME,
    # 5. Sukanya Samriddhi Yojana
    "sukanya samriddhi yojana": "Sukanya Samriddhi Yojana",
    "sukanya samriddhi": "Sukanya Samriddhi Yojana",
    "sukanya samriddhi account": "Sukanya Samriddhi Yojana",
    "sukanya yojana": "Sukanya Samriddhi Yojana",
    "ssy": "Sukanya Samriddhi Yojana",
    "सुकन्या समृद्धि योजना": "Sukanya Samriddhi Yojana",
    "सुकन्या समृद्धि": "Sukanya Samriddhi Yojana",
}


def _normalize_scheme_key(raw_name: str) -> str:
    """Normalize casing, punctuation, hyphens, and whitespace for alias matching."""
    composed = unicodedata.normalize("NFC", raw_name).lower()
    cleaned = re.sub(r"[-_/.,()\[\]:]+", " ", composed)
    return re.sub(r"\s+", " ", cleaned).strip()


def canonicalize_scheme_name(scheme_name: str | None) -> str | None:
    """Map supported scheme aliases to canonical identifiers or unresolved markers.

    Returns:
        - ``None`` for ``None`` or blank inputs.
        - Canonical tag (``PMAY-G``, ``PMAY-U``, ``PM-Kisan``, etc.) when unambiguous.
        - ``UNRESOLVED_PMAY_SCHEME`` (``"PMAY-AMBIGUOUS"``) for generic PMAY strings
          that omit rural/urban scope so callers can request clarification without
          guessing applicant location.
        - Original trimmed string unchanged for custom/unrecognized scheme names.
    """
    if scheme_name is None:
        return None
    stripped = scheme_name.strip()
    if not stripped:
        return None
    key = _normalize_scheme_key(stripped)
    return CANONICAL_SCHEME_ALIASES.get(key, stripped)


def retrieval_scheme_filter(scheme_name: str | None) -> str | None:
    """Return the metadata filter value to pass to ``HybridRetriever.retrieve()``.

    Converts ``UNRESOLVED_PMAY_SCHEME`` into ``None`` (unfiltered retrieval) so
    ambiguous PMAY queries can surface both ``PMAY-G`` and ``PMAY-U`` passages
    without silently guessing one scheme over the other.
    """
    canonical = canonicalize_scheme_name(scheme_name)
    if canonical == UNRESOLVED_PMAY_SCHEME:
        return None
    return canonical


@runtime_checkable
class RetrieverProtocol(Protocol):
    """Minimal retrieval contract compatible with ``HybridRetriever`` and test fakes."""

    def retrieve(
        self,
        query: str | RetrievalQuery,
        top_k: int | None = None,
        scheme_name: str | None = None,
    ) -> list[SearchResult]:
        """Execute hybrid retrieval and return ranked ``SearchResult`` items."""
        ...


def _safe_non_negative_score(raw_score: object) -> float:
    """Normalize retrieval scores into a finite non-negative float."""
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        return 0.0
    numeric = float(raw_score)
    if not math.isfinite(numeric) or numeric < 0.0:
        return 0.0
    return numeric


def _format_fallback_citation(result: SearchResult) -> str:
    """Build a human-readable source citation if ``SearchResult.source_citation`` is empty."""
    citation = (result.source_citation or "").strip()
    if citation:
        return citation
    prefix = f"[{result.scheme_name}] " if result.scheme_name else ""
    return f"{prefix}{result.filename} (Page {result.page_number})"


def upsert_retrieved_chunk(
    chunk_store: dict[str, RetrievedChunk],
    result: SearchResult,
    retrieval_round: int,
) -> RetrievedChunk:
    """Insert a chunk into ``chunk_store`` or update its best retrieval score.

    Preserves the earliest ``retrieval_round`` when an already-stored chunk is
    seen again in a later round, avoiding duplicate passage storage.
    """
    score = _safe_non_negative_score(result.score)
    existing = chunk_store.get(result.chunk_id)
    if existing is not None:
        existing.retrieval_score = max(existing.retrieval_score, score)
        return existing

    chunk = RetrievedChunk(
        chunk_id=result.chunk_id,
        doc_id=result.doc_id,
        filename=result.filename,
        page_number=result.page_number,
        scheme_name=result.scheme_name,
        passage_text=result.text,
        source_citation=_format_fallback_citation(result),
        retrieval_score=score,
        retrieval_round=retrieval_round,
        effective_date=getattr(result, "effective_date", None),
        last_verified_date=getattr(result, "last_verified_date", None),
    )
    chunk_store[result.chunk_id] = chunk
    return chunk


def record_evidence_links(
    claim: Claim,
    results: Sequence[SearchResult],
    chunk_store: dict[str, RetrievedChunk],
    seen_pairs: set[tuple[str, str]],
    retrieval_round: int,
) -> list[EvidenceUnit]:
    """Upsert search results into ``chunk_store`` and create new ``EvidenceUnit`` links.

    Deduplicates strictly by ``(claim.claim_id, result.chunk_id)`` so one chunk
    can support multiple distinct claims without duplicating verification of the
    same claim-chunk pair.
    """
    created: list[EvidenceUnit] = []
    for result in results:
        stored_chunk = upsert_retrieved_chunk(
            chunk_store=chunk_store,
            result=result,
            retrieval_round=retrieval_round,
        )
        dedup_key = (claim.claim_id, stored_chunk.chunk_id)
        if dedup_key in seen_pairs:
            continue

        evidence_unit = EvidenceUnit(
            evidence_id=make_evidence_id(claim.claim_id, stored_chunk.chunk_id),
            claim_id=claim.claim_id,
            chunk_id=stored_chunk.chunk_id,
            relevant_span=stored_chunk.passage_text,
            retrieval_round=retrieval_round,
        )
        seen_pairs.add(dedup_key)
        created.append(evidence_unit)
    return created


def validate_retrieval_round(retrieval_round: int) -> int:
    """Validate that retrieval round is an integer in ``{0, 1}``."""
    if (
        isinstance(retrieval_round, bool)
        or not isinstance(retrieval_round, int)
        or retrieval_round not in (0, 1)
    ):
        raise ValueError(f"retrieval_round must be 0 or 1, got {retrieval_round!r}.")
    return retrieval_round


def validate_top_k(top_k: int) -> int:
    """Validate that ``top_k`` is a positive integer."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")
    return top_k


ValidatorFactory = Callable[[dict[str, RetrievedChunk]], EvidenceValidator]
ValidatorLike = EvidenceValidator | ValidatorFactory


def _accepts_chunk_store_kwarg(fn: Any) -> bool:
    """Return True if callable ``fn`` accepts a ``chunk_store`` keyword argument."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "chunk_store" in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


def _is_validator_factory(candidate: Any) -> bool:
    """Return True if ``candidate`` is a factory callable creating request-scoped validators."""
    if isinstance(candidate, type):
        return True
    return callable(candidate) and not (
        hasattr(candidate, "validate") or hasattr(candidate, "validate_batch")
    )


def validate_single_verification(
    validator: ValidatorLike | None,
    verification: VerificationResult,
    evidence_unit: EvidenceUnit,
    chunk_store: dict[str, RetrievedChunk],
) -> VerificationResult:
    """Validate one ``VerificationResult`` without mutating shared state.

    Creates a fresh request-scoped ``EvidenceValidator(chunk_store)`` when
    ``validator`` is ``None`` or a factory callable, or invokes the stateless
    ``chunk_store=...`` interface when supported by an injected validator.
    """
    eu_map = {evidence_unit.evidence_id: evidence_unit}
    if validator is None:
        return EvidenceValidator(chunk_store).validate(verification, eu_map)
    if _is_validator_factory(validator):
        request_validator = validator(chunk_store)  # type: ignore[operator]
        return request_validator.validate(verification, eu_map)
    if _accepts_chunk_store_kwarg(validator.validate):
        return validator.validate(verification, eu_map, chunk_store=chunk_store)  # type: ignore[union-attr,call-arg]
    return validator.validate(verification, eu_map)  # type: ignore[union-attr]


def validate_batch_verifications(
    validator: ValidatorLike | None,
    verifications: Sequence[VerificationResult],
    evidence_units: Sequence[EvidenceUnit] | dict[str, EvidenceUnit],
    chunk_store: dict[str, RetrievedChunk],
) -> list[VerificationResult]:
    """Validate a batch of ``VerificationResult`` items without mutating shared state."""
    if validator is None:
        return EvidenceValidator(chunk_store).validate_batch(verifications, evidence_units)
    if _is_validator_factory(validator):
        request_validator = validator(chunk_store)  # type: ignore[operator]
        return request_validator.validate_batch(verifications, evidence_units)
    if _accepts_chunk_store_kwarg(validator.validate_batch):
        return validator.validate_batch(verifications, evidence_units, chunk_store=chunk_store)  # type: ignore[union-attr,call-arg]
    return validator.validate_batch(verifications, evidence_units)  # type: ignore[union-attr]


class EvidenceExtractor:
    """Retrieves documentary evidence for claims using ``HybridRetriever``."""

    def __init__(
        self,
        hybrid_retriever: RetrieverProtocol,
        top_k: int = 5,
    ) -> None:
        """Initialize the evidence extractor.

        Args:
            hybrid_retriever: Existing ``HybridRetriever`` (or compatible test fake).
            top_k: Default maximum candidate chunks retrieved per claim.

        Raises:
            ValueError: If ``hybrid_retriever`` lacks a callable ``retrieve`` method
                or ``top_k`` is invalid.
        """
        if hybrid_retriever is None or not callable(getattr(hybrid_retriever, "retrieve", None)):
            raise ValueError("hybrid_retriever must provide a callable retrieve() method.")
        self.hybrid_retriever = hybrid_retriever
        self.default_top_k = validate_top_k(top_k)
        self.last_call_count: int = 0

    def extract(
        self,
        claims: Sequence[Claim],
        chunk_store: dict[str, RetrievedChunk],
        seen_pairs: set[tuple[str, str]],
        retrieval_round: int = 0,
        top_k: int | None = None,
    ) -> list[EvidenceUnit]:
        """Retrieve passages for all non-``MISSING_INFO`` claims cleanly.

        Updates ``chunk_store`` and ``seen_pairs`` in place and returns only newly
        created ``EvidenceUnit`` links. Scheme aliases are canonicalized only for
        retrieval filtering while preserving original scheme names and citations.
        """
        validated_round = validate_retrieval_round(retrieval_round)
        effective_top_k = self.default_top_k if top_k is None else validate_top_k(top_k)
        self.last_call_count = 0

        if not claims:
            return []

        ordered_claims = sorted(claims, key=lambda c: c.claim_id)
        extracted: list[EvidenceUnit] = []

        for claim in ordered_claims:
            # MISSING_INFO items represent applicant gaps, never official documents.
            if claim.claim_type == ClaimType.MISSING_INFO:
                continue

            query_text = (
                claim.search_query.strip()
                if claim.search_query and claim.search_query.strip()
                else claim.text.strip()
            )
            if not query_text:
                continue

            filter_scheme = retrieval_scheme_filter(claim.scheme_name)
            self.last_call_count += 1
            try:
                results = self.hybrid_retriever.retrieve(
                    query=query_text,
                    top_k=effective_top_k,
                    scheme_name=filter_scheme,
                )
            except (RuntimeError, OSError, ValueError, LookupError) as exc:
                logger.warning(
                    "Retrieval failed during round %d for claim '%s': %s",
                    validated_round,
                    claim.claim_id,
                    exc,
                )
                results = []

            if not results:
                continue

            extracted.extend(
                record_evidence_links(
                    claim=claim,
                    results=results,
                    chunk_store=chunk_store,
                    seen_pairs=seen_pairs,
                    retrieval_round=validated_round,
                )
            )

        return extracted
