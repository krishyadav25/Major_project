"""Typed contracts for Milestone 6 session dialogue management and orchestration."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from app.eligibility.models import EligibilityAssessment
from app.reasoning.models import ReasoningResult
from app.understanding.models import (
    ApplicantProfile,
    QueryIntent,
    QueryUnderstandingResult,
)


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class DialogueTurnSummary(BaseModel):
    """Privacy-safe turn audit entry stored in session memory."""

    turn_number: int = Field(ge=1)
    timestamp: datetime
    language: str
    intent: QueryIntent
    resolved_scheme: str | None = None
    updated_profile_fields: list[str] = Field(default_factory=list)
    clarifications_asked: list[str] = Field(default_factory=list)


class DialogueSessionState(BaseModel):
    """In-memory multi-turn conversation state."""

    session_id: str
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime
    active_scheme: str | None = None
    active_intent: QueryIntent | None = None
    preferred_language: str = "en"
    applicant_profile: ApplicantProfile = Field(default_factory=ApplicantProfile)
    pending_clarifications: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    turn_history: list[DialogueTurnSummary] = Field(default_factory=list)
    session_expired_reset: bool = False

    def snapshot_safe(self) -> dict[str, Any]:
        """Return diagnostic snapshot without exposing raw sensitive identifiers."""
        return {
            "session_id": self.session_id,
            "active_scheme": self.active_scheme,
            "active_intent": self.active_intent.value if self.active_intent else None,
            "pending_clarifications": list(self.pending_clarifications),
            "turns": len(self.turn_history),
            "profile_summary": self.applicant_profile.to_safe_log_summary(),
        }


class AssistantTurnResult(BaseModel):
    """Unified Milestone 6 orchestration output ready for Milestone 7 generation."""

    session_id: str
    turn_number: int = Field(ge=1)
    understanding: QueryUnderstandingResult
    dialogue_state: DialogueSessionState
    reasoning_result: ReasoningResult | None = None
    eligibility_assessment: EligibilityAssessment | None = None
    clarification_questions: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    scheme_switched: bool = False
    unsupported_notice: str | None = None
    citations: list[str] = Field(default_factory=list)
    safe_for_answer_generation: bool = True
