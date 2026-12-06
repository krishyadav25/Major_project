"""Typed models for verified scheme rules and deterministic eligibility outputs."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class RuleOperator(str, Enum):
    """Deterministic comparison operators supported by the rule engine."""

    EQ = "eq"
    NEQ = "neq"
    LT = "lt"
    LTE = "lte"
    GT = "gt"
    GTE = "gte"
    IN = "in"
    NOT_IN = "not_in"
    IS_TRUE = "is_true"
    IS_FALSE = "is_false"


class RulePolarity(str, Enum):
    """Whether a rule establishes qualification (inclusion) or disqualification (exclusion)."""

    INCLUSION = "inclusion"
    EXCLUSION = "exclusion"


class RuleVerificationStatus(str, Enum):
    """Verification status tracking applicability and supersession risk."""

    VERIFIED_CURRENT = "verified_current"
    VERIFIED_FOUNDATIONAL = "verified_foundational"
    MODIFIED_PARTIALLY_UNVERIFIED = "modified_partially_unverified"
    BENEFIT_OR_PROCEDURAL = "benefit_or_procedural"


class EligibilityRule(BaseModel):
    """One verified machine-readable rule linked to an official government PDF."""

    rule_id: str
    scheme_id: str
    category: Literal[
        "applicant_eligibility", "exclusion", "account_rule", "institutional_pli", "benefit"
    ]
    description: str
    required_fields: list[str] = Field(default_factory=list)
    operator: RuleOperator
    expected_value: Any
    unit: str | None = None
    exempt_if_true: str | None = None
    polarity: RulePolarity
    mandatory: bool = True
    source_doc_id: str
    source_filename: str
    page_number: int = Field(ge=1)
    exact_supporting_text: str
    publication_date: str = "unknown"
    effective_date: str = "unknown"
    applicability_condition: str = ""
    verification_status: RuleVerificationStatus

    @property
    def citation(self) -> str:
        """Canonical source citation matching retrieval citation format."""
        return f"[{self.scheme_id}] {self.source_filename} (Page {self.page_number})"


class SchemeRuleSet(BaseModel):
    """Verified ruleset and declared completeness limits for one scheme."""

    scheme_id: str
    ruleset_completeness: Literal[
        "conditional_verified",
        "partial_verified",
        "incomplete_due_to_updates",
        "incomplete_lender_appraisal",
    ]
    coverage_gaps: list[str] = Field(default_factory=list)
    rules: list[EligibilityRule] = Field(default_factory=list)


class EligibilityRuleCatalog(BaseModel):
    """Root catalog parsed from ``configs/eligibility_rules.json``."""

    version: str
    informational_disclaimer: str
    schemes: list[SchemeRuleSet]


class RuleEvaluationStatus(str, Enum):
    """Deterministic per-rule evaluation outcome."""

    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"
    UNVERIFIED = "unverified"


class EligibilityOutcome(str, Enum):
    """Final aggregate eligibility assessment outcome (informational only)."""

    ELIGIBLE = "ELIGIBLE"
    NOT_ELIGIBLE = "NOT_ELIGIBLE"
    NEED_MORE_INFORMATION = "NEED_MORE_INFORMATION"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class RuleEvaluationRecord(BaseModel):
    """Auditable evaluation trace for a single verified rule."""

    rule_id: str
    scheme_id: str
    category: str
    description: str
    polarity: RulePolarity
    mandatory: bool
    status: RuleEvaluationStatus
    observed_value: Any = None
    expected_value: Any = None
    unit: str | None = None
    missing_fields: list[str] = Field(default_factory=list)
    source_doc_id: str
    source_citation: str
    page_number: int
    exact_supporting_text: str
    reason: str


class EligibilityAssessment(BaseModel):
    """Complete deterministic eligibility assessment integrated with ReasoningResult."""

    scheme_id: str
    outcome: EligibilityOutcome
    rule_evaluations: list[RuleEvaluationRecord] = Field(default_factory=list)
    passed_rules: list[str] = Field(default_factory=list)
    failed_rules: list[str] = Field(default_factory=list)
    missing_applicant_fields: list[str] = Field(default_factory=list)
    unverified_rules: list[str] = Field(default_factory=list)
    document_conflicts: list[str] = Field(default_factory=list)
    missing_documentary_claims: list[str] = Field(default_factory=list)
    ruleset_completeness: str = "unknown"
    coverage_gaps: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    disclaimer: str
    summary_reason: str
