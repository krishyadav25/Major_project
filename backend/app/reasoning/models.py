"""Data models for Milestone 4: Claim-Level Evidence Sufficiency.

These Pydantic models define the typed contracts for:
- Claim decomposition items (FACTUAL, VERIFICATION, MISSING_INFO)
- Global deduplicated chunk storage and claim-linked evidence units
- Claim-evidence verification results with validation state
- Context-aware conflict records
- Deterministic per-claim sufficiency gate decisions
- Top-level ReasoningResult boundary (strictly separate from eligibility/generation)
"""

import hashlib
import math
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator


def _require_non_empty(value: str, field_name: str) -> str:
    """Validate that a string field contains non-whitespace characters."""
    if not value or not value.strip():
        raise ValueError(f"{field_name} must not be empty.")
    return value


def _validate_unit_interval(value: float, field_name: str) -> float:
    """Validate that a float is finite and within [0.0, 1.0] without clamping."""
    # Pydantic v2 only converts ValueError/AssertionError into ValidationError.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a numeric float, got {value!r}.")  # noqa: TRY004
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    if numeric < 0.0 or numeric > 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0, got {numeric}.")
    return numeric


def _validate_non_negative_finite(value: float, field_name: str) -> float:
    """Validate that a float is finite and >= 0.0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a numeric float, got {value!r}.")  # noqa: TRY004
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0.0, got {value!r}.")
    return numeric


def make_question_id(question: str) -> str:
    """Derive a deterministic 12-character hex question ID from question text."""
    cleaned = _require_non_empty(question, "question").strip()
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:12]


def make_claim_id(question_id: str, index: int) -> str:
    """Derive a deterministic claim ID scoped to a question."""
    qid = _require_non_empty(question_id, "question_id").strip()
    if index < 0:
        raise ValueError(f"claim index must be non-negative, got {index}.")
    return f"{qid}::claim::{index:02d}"


def make_evidence_id(claim_id: str, chunk_id: str) -> str:
    """Derive a deterministic evidence unit ID for a (claim_id, chunk_id) pair."""
    cid = _require_non_empty(claim_id, "claim_id").strip()
    chk = _require_non_empty(chunk_id, "chunk_id").strip()
    chunk_digest = hashlib.sha256(chk.encode("utf-8")).hexdigest()[:8]
    return f"{cid}::ev::{chunk_digest}"


def make_conflict_id(claim_id: str, evidence_a_id: str, evidence_b_id: str) -> str:
    """Derive an order-invariant deterministic conflict ID for two evidence items."""
    cid = _require_non_empty(claim_id, "claim_id").strip()
    ea = _require_non_empty(evidence_a_id, "evidence_a_id").strip()
    eb = _require_non_empty(evidence_b_id, "evidence_b_id").strip()
    ordered_pair = "|".join(sorted([ea, eb]))
    pair_digest = hashlib.sha256(ordered_pair.encode("utf-8")).hexdigest()[:8]
    return f"{cid}::conflict::{pair_digest}"


class ClaimType(str, Enum):
    """Semantic category of an atomic item produced during decomposition."""

    FACTUAL = "factual"
    VERIFICATION = "verification"
    MISSING_INFO = "missing_info"


class ClaimImportance(str, Enum):
    """Priority level determining whether missing evidence blocks sufficiency."""

    CORE = "core"
    PERIPHERAL = "peripheral"


class Claim(BaseModel):
    """An atomic, traceable item derived from a user question."""

    claim_id: str = Field(
        frozen=True,
        description="Deterministic identifier '{question_id}::claim::{index:02d}'.",
    )
    claim_type: ClaimType = Field(
        description="Whether factual, verification rule, or missing info."
    )
    importance: ClaimImportance = Field(description="Whether core or peripheral to the question.")
    text: str = Field(description="Internal English representation for retrieval/verification.")
    original_text: str = Field(description="Claim text preserved in the user's original language.")
    original_language: str = Field(description="Detected language code: 'en', 'hi', or 'hinglish'.")
    search_query: str | None = Field(
        default=None,
        description="Retrieval query for FACTUAL/VERIFICATION claims; None for MISSING_INFO.",
    )
    scheme_name: str | None = Field(
        default=None,
        description="Specific scheme name if the item relates to a single scheme.",
    )
    source_phrase: str | None = Field(
        default=None,
        description="Original question phrase from which this item was derived.",
    )
    target_entity: str | None = Field(
        default=None,
        description="Specific scheme, program, or entity targeted by the claim.",
    )
    requested_attribute: str | None = Field(
        default=None,
        description="Specific fact, rule, limit, document, or condition requested.",
    )
    requested_units: str | None = Field(
        default=None,
        description="Expected measurement unit (e.g. rupees, %, years, hectares) if applicable.",
    )
    requested_cadence: str | None = Field(
        default=None,
        description="Expected period or recurrence (e.g. per year, monthly, one-time) if applicable.",
    )

    @field_validator(
        "target_entity",
        "requested_attribute",
        "requested_units",
        "requested_cadence",
        mode="before",
    )
    @classmethod
    def _clean_optional_constraint(cls, v: object) -> str | None:
        if v is None:
            return None
        if isinstance(v, str):
            stripped = v.strip()
            return stripped or None
        return str(v).strip() or None

    @field_validator("claim_id")
    @classmethod
    def validate_claim_id(cls, v: str) -> str:
        return _require_non_empty(v, "claim_id")

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        return _require_non_empty(v, "text")

    @field_validator("original_text")
    @classmethod
    def validate_original_text(cls, v: str) -> str:
        return _require_non_empty(v, "original_text")

    @field_validator("original_language")
    @classmethod
    def validate_original_language(cls, v: str) -> str:
        return _require_non_empty(v, "original_language")

    @model_validator(mode="after")
    def validate_missing_info_query(self) -> "Claim":
        if self.claim_type == ClaimType.MISSING_INFO and self.search_query is not None:
            if not self.search_query.strip():
                self.search_query = None
            else:
                raise ValueError("MISSING_INFO claims must have search_query=None.")
        return self


class DecompositionStatus(str, Enum):
    """Outcome status of claim decomposition."""

    SUCCESS = "success"
    EMPTY = "empty"
    FAILED = "failed"


class DecompositionResult(BaseModel):
    """Structured output of question claim decomposition."""

    question_id: str = Field(
        frozen=True,
        description="Deterministic hash of the original question.",
    )
    original_question: str = Field(description="Unmodified user question.")
    language: str = Field(description="Detected input language ('en', 'hi', 'hinglish').")
    claims: list[Claim] = Field(
        default_factory=list,
        max_length=6,
        description="0 to 6 atomic items (0 indicates vague input or failed decomposition).",
    )
    status: DecompositionStatus = Field(
        default=DecompositionStatus.SUCCESS,
        description="Outcome distinguishing valid claims, empty vague input, and LLM failures.",
    )
    error_message: str | None = Field(
        default=None,
        description="Failure reason when status is FAILED.",
    )
    retry_count: int = Field(
        default=0,
        ge=0,
        le=1,
        description="Number of malformed-JSON retries attempted (maximum 1).",
    )
    factual_count: int | None = Field(default=None, ge=0)
    verification_count: int | None = Field(default=None, ge=0)
    missing_info_count: int | None = Field(default=None, ge=0)
    decomposition_model: str = Field(default="", description="Identifier of model used.")
    decomposition_latency_ms: float = Field(default=0.0)
    prompt_version: str = Field(default="v1", description="Version tag of decomposition prompt.")

    @field_validator("question_id")
    @classmethod
    def validate_question_id(cls, v: str) -> str:
        return _require_non_empty(v, "question_id")

    @field_validator("original_question")
    @classmethod
    def validate_original_question(cls, v: str) -> str:
        return _require_non_empty(v, "original_question")

    @field_validator("language")
    @classmethod
    def validate_language(cls, v: str) -> str:
        return _require_non_empty(v, "language")

    @field_validator("decomposition_latency_ms", mode="before")
    @classmethod
    def validate_latency(cls, v: float) -> float:
        return _validate_non_negative_finite(v, "decomposition_latency_ms")

    @model_validator(mode="after")
    def sync_and_validate_counts(self) -> "DecompositionResult":
        if self.status == DecompositionStatus.FAILED:
            if self.claims:
                raise ValueError("FAILED DecompositionResult must not contain claims.")
            if not self.error_message or not self.error_message.strip():
                raise ValueError(
                    "FAILED DecompositionResult must include a non-empty error_message."
                )
        if self.status == DecompositionStatus.EMPTY and self.claims:
            raise ValueError("EMPTY DecompositionResult must have empty claims.")

        actual_factual = sum(1 for c in self.claims if c.claim_type == ClaimType.FACTUAL)
        actual_verification = sum(1 for c in self.claims if c.claim_type == ClaimType.VERIFICATION)
        actual_missing = sum(1 for c in self.claims if c.claim_type == ClaimType.MISSING_INFO)

        if self.factual_count is None:
            self.factual_count = actual_factual
        elif self.factual_count != actual_factual:
            raise ValueError(
                f"factual_count ({self.factual_count}) does not match claims ({actual_factual})."
            )

        if self.verification_count is None:
            self.verification_count = actual_verification
        elif self.verification_count != actual_verification:
            raise ValueError(
                f"verification_count ({self.verification_count}) does not match claims "
                f"({actual_verification})."
            )

        if self.missing_info_count is None:
            self.missing_info_count = actual_missing
        elif self.missing_info_count != actual_missing:
            raise ValueError(
                f"missing_info_count ({self.missing_info_count}) does not match claims "
                f"({actual_missing})."
            )
        return self


class RetrievedChunk(BaseModel):
    """A unique retrieved passage stored once in the global chunk store."""

    chunk_id: str = Field(frozen=True, description="Unique chunk identifier from retrieval.")
    doc_id: str = Field(frozen=True, description="Source document identifier.")
    filename: str = Field(description="Source PDF filename.")
    page_number: int = Field(ge=1, description="1-based page number.")
    scheme_name: str | None = Field(default=None, description="Government scheme name if known.")
    passage_text: str = Field(description="Full cleaned passage text.")
    source_citation: str = Field(description="Formatted human-readable citation.")
    retrieval_score: float = Field(default=0.0, description="Best RRF/relevance score seen.")
    retrieval_round: int = Field(default=0, ge=0, le=1, description="Earliest round retrieved.")
    effective_date: str | None = Field(
        default=None,
        description="Optional source document effective date when explicitly present in metadata.",
    )
    last_verified_date: str | None = Field(
        default=None,
        description="Optional date document was verified when explicitly present in metadata.",
    )

    @field_validator("chunk_id", "doc_id", "filename", "passage_text", "source_citation")
    @classmethod
    def validate_required_strings(cls, v: str, info) -> str:
        return _require_non_empty(v, info.field_name)

    @field_validator("retrieval_score", mode="before")
    @classmethod
    def validate_retrieval_score(cls, v: float) -> float:
        return _validate_non_negative_finite(v, "retrieval_score")


class EvidenceUnit(BaseModel):
    """A link associating a specific claim with a chunk in the global chunk store."""

    evidence_id: str = Field(
        frozen=True,
        description="Deterministic ID for this (claim_id, chunk_id) link.",
    )
    claim_id: str = Field(frozen=True, description="Target claim identifier.")
    chunk_id: str = Field(frozen=True, description="Foreign key into global chunk store.")
    relevant_span: str = Field(description="Relevant sentence(s) or full passage initially.")
    retrieval_round: int = Field(default=0, ge=0, le=1, description="Round in which link arose.")

    @field_validator("evidence_id", "claim_id", "chunk_id", "relevant_span")
    @classmethod
    def validate_required_strings(cls, v: str, info) -> str:
        return _require_non_empty(v, info.field_name)


class VerificationLabel(str, Enum):
    """Classification of how an evidence passage relates to a claim."""

    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    NEUTRAL = "neutral"
    ERROR = "error"


class VerificationResult(BaseModel):
    """Output of verifying one (claim, evidence) pair, plus validator audit fields."""

    claim_id: str = Field(frozen=True, description="Identifier of verified claim.")
    evidence_id: str = Field(frozen=True, description="Identifier of linked EvidenceUnit.")
    chunk_id: str = Field(frozen=True, description="Identifier of referenced RetrievedChunk.")
    label: VerificationLabel = Field(description="SUPPORTS, CONTRADICTS, NEUTRAL, or ERROR.")
    confidence: float = Field(
        description="Uncalibrated verifier confidence score strictly in [0.0, 1.0]."
    )
    cited_span: str = Field(
        default="",
        description="Exact substring quoted from the referenced passage.",
    )
    reasoning: str = Field(
        default="",
        description="Brief explanation or error context for auditability.",
    )
    verification_model: str = Field(default="", description="Verifier model identifier.")
    verification_latency_ms: float = Field(default=0.0)
    is_valid: bool = Field(
        default=False,
        description="Set to True only after EvidenceValidator passes all deterministic checks.",
    )
    validation_errors: list[str] = Field(
        default_factory=list,
        description="Auditable list of structural/citation/confidence failures.",
    )

    @field_validator("claim_id", "evidence_id", "chunk_id")
    @classmethod
    def validate_ids(cls, v: str, info) -> str:
        return _require_non_empty(v, info.field_name)

    @field_validator("confidence", mode="before")
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        return _validate_unit_interval(v, "confidence")

    @field_validator("verification_latency_ms", mode="before")
    @classmethod
    def validate_latency(cls, v: float) -> float:
        return _validate_non_negative_finite(v, "verification_latency_ms")


class ConflictType(str, Enum):
    """Classification of detected disagreement between evidence passages."""

    DIRECT_CONTRADICTION = "direct_contradiction"
    VALUE_DISAGREEMENT = "value_disagreement"
    SUPERSEDED_DOCUMENT = "superseded_document"
    CATEGORY_SPECIFIC = "category_specific"
    UNRESOLVED = "unresolved"


class ConflictRecord(BaseModel):
    """Auditable record of a conflict between two evidence items for a claim."""

    conflict_id: str = Field(frozen=True, description="Deterministic conflict identifier.")
    claim_id: str = Field(frozen=True, description="Claim affected by this conflict.")
    evidence_a_id: str = Field(frozen=True, description="First evidence unit ID.")
    evidence_b_id: str = Field(frozen=True, description="Second evidence unit ID.")
    conflict_type: ConflictType = Field(description="Category of conflict.")
    description: str = Field(description="Human-readable explanation of the disagreement.")
    value_a: str | None = Field(default=None, description="Extracted value from evidence A.")
    value_b: str | None = Field(default=None, description="Extracted value from evidence B.")
    source_a_citation: str = Field(default="", description="Citation for evidence A.")
    source_b_citation: str = Field(default="", description="Citation for evidence B.")
    resolved: bool = Field(
        default=False,
        description="True only when difference is deterministically resolved.",
    )
    resolution: str | None = Field(default=None, description="Resolution explanation if resolved.")

    @field_validator("conflict_id", "claim_id", "evidence_a_id", "evidence_b_id", "description")
    @classmethod
    def validate_required_strings(cls, v: str, info) -> str:
        return _require_non_empty(v, info.field_name)


class ClaimStatus(str, Enum):
    """Per-claim outcome emitted by the deterministic sufficiency gate."""

    COVERED = "covered"
    CONFLICT = "conflict"
    MISSING = "missing"


class ClaimGateResult(BaseModel):
    """Gate evaluation outcome for a single claim."""

    claim_id: str = Field(frozen=True, description="Claim identifier.")
    claim_type: ClaimType
    importance: ClaimImportance
    status: ClaimStatus
    supporting_evidence: list[str] = Field(
        default_factory=list,
        description="Sorted evidence_ids with valid SUPPORTS >= threshold.",
    )
    contradicting_evidence: list[str] = Field(
        default_factory=list,
        description="Sorted evidence_ids with valid CONTRADICTS >= threshold.",
    )
    neutral_evidence: list[str] = Field(
        default_factory=list,
        description="Sorted evidence_ids with valid NEUTRAL.",
    )
    error_evidence: list[str] = Field(
        default_factory=list,
        description="Sorted evidence_ids where verifier returned ERROR.",
    )
    best_confidence: float = Field(default=0.0)
    best_citation: str | None = Field(default=None)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    invalid_evidence_count: int = Field(
        default=0,
        ge=0,
        description="Count of non-ERROR verifications that failed EvidenceValidator checks.",
    )
    status_reason: str = Field(
        default="",
        description="Deterministic audit reason explaining the assigned status.",
    )

    @field_validator("claim_id")
    @classmethod
    def validate_claim_id(cls, v: str) -> str:
        return _require_non_empty(v, "claim_id")

    @field_validator("best_confidence", mode="before")
    @classmethod
    def validate_best_confidence(cls, v: float) -> float:
        return _validate_unit_interval(v, "best_confidence")


class OverallSufficiency(str, Enum):
    """Aggregate sufficiency state across all core documentary claims."""

    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    CONFLICT = "conflict"


class GateDecision(BaseModel):
    """Aggregate output from SufficiencyGate.evaluate()."""

    per_claim: list[ClaimGateResult] = Field(default_factory=list)
    overall: OverallSufficiency
    missing_core_claims: list[str] = Field(
        default_factory=list,
        description="Core FACTUAL/VERIFICATION claim IDs lacking verified evidence.",
    )
    conflicting_core_claims: list[str] = Field(
        default_factory=list,
        description="Core claim IDs with unresolved contradictions.",
    )
    missing_info_claims: list[str] = Field(
        default_factory=list,
        description="Claim IDs representing missing applicant details (distinct from doc gaps).",
    )
    covered_count: int = Field(default=0, ge=0)
    total_core: int = Field(default=0, ge=0)
    total_peripheral: int = Field(default=0, ge=0)
    retrieval_round: int = Field(default=0, ge=0, le=1)
    validation_summary: str = Field(default="")


class ReasoningResult(BaseModel):
    """Complete output boundary of Milestone 4.

    Consumed by downstream eligibility/generation modules. Explicitly excludes
    applicant eligibility verdicts and generated answer text.
    """

    question_id: str = Field(frozen=True, description="Deterministic question identifier.")
    original_question: str = Field(description="Original user question.")
    language: str = Field(description="Detected input language.")

    decomposition: DecompositionResult
    chunk_store: dict[str, RetrievedChunk] = Field(default_factory=dict)
    evidence_units: list[EvidenceUnit] = Field(default_factory=list)
    verifications: list[VerificationResult] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    gate_decision: GateDecision

    total_retrieval_rounds: int = Field(default=1, ge=0, le=2)
    total_retrieval_calls: int = Field(default=0, ge=0)
    total_chunks_retrieved: int = Field(default=0, ge=0)
    total_verified_pairs: int = Field(default=0, ge=0)
    reasoning_latency_ms: float = Field(default=0.0)

    unverified_claims: list[Claim] = Field(default_factory=list)
    missing_info_claims: list[Claim] = Field(default_factory=list)
    all_citations: list[str] = Field(default_factory=list)
    validation_passed: bool = Field(default=False)

    @field_validator("question_id", "original_question", "language")
    @classmethod
    def validate_required_strings(cls, v: str, info) -> str:
        return _require_non_empty(v, info.field_name)

    @field_validator("reasoning_latency_ms", mode="before")
    @classmethod
    def validate_latency(cls, v: float) -> float:
        return _validate_non_negative_finite(v, "reasoning_latency_ms")
