"""Typed Pydantic models for Milestone 9A evaluation dataset, baselines, and metrics."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.eligibility.models import EligibilityOutcome


class EvaluationSplit(str, Enum):
    """Deterministic dataset split partitions (zero cross-split family leakage)."""

    DEV = "dev"
    TEST = "test"


class QuestionCategory(str, Enum):
    """Six evaluation categories aligned with research objectives."""

    FACTUAL_BENEFIT = "factual_benefit"
    ELIGIBILITY = "eligibility"
    MULTI_CLAIM = "multi_claim"
    UNANSWERABLE = "unanswerable"
    CONTRADICTORY_OUTDATED = "contradictory_outdated"
    AMBIGUOUS_INCOMPLETE = "ambiguous_incomplete"


class AnswerabilityStatus(str, Enum):
    """Explicit corpus-answerability vs. real-world/clarification status."""

    ANSWERABLE_CORPUS = "answerable_corpus"
    PARTIAL_CORPUS = "partial_corpus"
    UNANSWERABLE_CORPUS_MISSING = "unanswerable_corpus_missing"
    UNANSWERABLE_OUT_OF_SCOPE = "unanswerable_out_of_scope"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    NEEDS_CLARIFICATION = "needs_clarification"


class AnnotationStatus(str, Enum):
    """Human verification status; never claim AI-assisted annotations are human-approved."""

    PENDING_HUMAN_REVIEW = "pending_human_review"
    HUMAN_APPROVED = "human_approved"
    NEEDS_REVISION = "needs_revision"


class ExpectedAtomicClaim(BaseModel):
    """Gold expected atomic claim derived from an evaluation question."""

    claim_index: int = Field(ge=0)
    text: str
    importance: Literal["core", "peripheral"] = "core"
    claim_type: Literal["factual", "verification", "missing_info"] = "factual"
    gold_doc_ids: list[str] = Field(default_factory=list)
    gold_pages: list[int] = Field(default_factory=list)
    expected_supported: bool = True


class EvaluationQuestion(BaseModel):
    """Machine-readable record stored in ``data/evaluation/*.jsonl``."""

    question_id: str
    family_id: str
    original_question: str
    language: Literal["en", "hi", "hinglish"]
    scheme_id: str
    category: QuestionCategory
    split: EvaluationSplit
    expected_answer: str
    expected_claims: list[ExpectedAtomicClaim] = Field(default_factory=list)
    gold_evidence_doc_ids: list[str] = Field(default_factory=list)
    gold_evidence_pages: list[int] = Field(default_factory=list)
    gold_evidence_spans: list[str] = Field(default_factory=list)
    alternative_gold_doc_ids: list[str] = Field(default_factory=list)
    alternative_gold_pages: list[int] = Field(default_factory=list)
    alternative_evidence_review_note: str | None = None
    expected_eligibility_outcome: EligibilityOutcome | None = None
    expected_clarification_required: bool = False
    expected_clarification_topics: list[str] = Field(default_factory=list)
    answerability: AnswerabilityStatus
    corpus_answerable: bool
    real_world_answerable_note: str
    applicable_as_of: str = "2026-08-03"
    annotation_status: AnnotationStatus = AnnotationStatus.PENDING_HUMAN_REVIEW
    annotation_notes: str = ""


class QuestionRunResult(BaseModel):
    """Full per-question execution telemetry produced by an evaluation runner."""

    system_name: str
    ablation_name: str = "none"
    question_id: str
    family_id: str
    language: str
    scheme_id: str
    category: QuestionCategory
    split: EvaluationSplit

    retrieved_doc_ids: list[str] = Field(default_factory=list)
    retrieved_pages: list[int] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_contexts: list[str] = Field(default_factory=list)
    retrieved_tokens: int = Field(default=0, ge=0)
    retrieval_calls: int = Field(default=0, ge=0)
    unique_evidence_chunks: int = Field(default=0, ge=0)

    llm_calls: int = Field(default=0, ge=0)
    actual_inference_calls: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    cache_misses: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    retrieval_latency_ms: float = Field(default=0.0, ge=0.0)
    llm_latency_ms: float = Field(default=0.0, ge=0.0)
    actual_inference_latency_ms: float = Field(default=0.0, ge=0.0)
    e2e_latency_ms: float = Field(default=0.0, ge=0.0)
    peak_gpu_mb: float | None = Field(default=None, ge=0.0)

    generated_answer: str = ""
    generation_path: str = ""
    generation_used_fallback: bool = False
    generation_fallback_reason: str | None = None
    generation_model_name: str | None = None
    llm_draft_validation_passed: bool | None = None
    response_status: str = ""
    evidence_sufficiency: str = ""
    cited_doc_ids: list[str] = Field(default_factory=list)
    cited_pages: list[int] = Field(default_factory=list)
    cited_labels: list[str] = Field(default_factory=list)

    predicted_claim_count: int = Field(default=0, ge=0)
    covered_core_claims: int = Field(default=0, ge=0)
    missing_core_claims: int = Field(default=0, ge=0)
    conflicting_core_claims: int = Field(default=0, ge=0)
    false_covered_count: int = Field(default=0, ge=0)
    recovered_round1_claims: int = Field(default=0, ge=0)
    missing_round0_core_claims: int = Field(default=0, ge=0)

    unsupported_assertions_count: int = Field(default=0, ge=0)
    total_assertions_count: int = Field(default=0, ge=0)

    predicted_eligibility_outcome: EligibilityOutcome | None = None
    asked_clarification: bool = False
    abstained: bool = False
    detected_conflicts_count: int = Field(default=0, ge=0)
    verifier_pairs_total: int = Field(default=0, ge=0)
    verifier_pairs_valid: int = Field(default=0, ge=0)
    llm_judge_faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    llm_judge_correctness: float | None = Field(default=None, ge=0.0, le=1.0)
    error: str | None = None


class ExperimentRunManifest(BaseModel):
    """Reproducible metadata wrapper around a completed or partial run."""

    run_id: str
    system_name: str
    ablation_name: str = "none"
    split: EvaluationSplit
    seed: int = 42
    model_name: str
    model_revision: str = "unknown"
    quantization: str = "none"
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    retrieval_top_k: int = 5
    confidence_threshold: float = 0.6
    budget_config: dict[str, Any] = Field(default_factory=dict)
    started_at: str
    completed_at: str | None = None
    is_mocked_dry_run: bool = False
    approved_annotation_count: int = 0
    pending_annotation_count: int = 0
    benchmark_approval_status: str = "pending_human_review"
    config_fingerprint: str = ""
    cache_namespace: str | None = None
    cache_hits: int = Field(default=0, ge=0)
    cache_misses: int = Field(default=0, ge=0)
    results: list[QuestionRunResult] = Field(default_factory=list)
