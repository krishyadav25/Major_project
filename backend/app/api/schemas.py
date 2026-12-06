"""Request and response schemas for the versioned FastAPI backend API."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.core.config import settings

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


class ChatRequest(BaseModel):
    """Incoming user query request for POST /api/v1/chat."""

    question: str = Field(
        ...,
        min_length=1,
        description="User query in English, Hindi (Devanagari), or Romanized Hinglish.",
        examples=["Am I eligible for Sukanya Samriddhi Yojana for my 7-year-old daughter?"],
    )
    session_id: str | None = Field(
        default=None,
        description="Optional existing conversation session identifier.",
        examples=["user_session_01"],
    )

    @field_validator("question")
    @classmethod
    def validate_question_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank.")
        max_len = settings.max_question_length
        if len(cleaned) > max_len:
            raise ValueError(
                f"question exceeds maximum length of {max_len} characters (got {len(cleaned)})."
            )
        return cleaned

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not _SESSION_ID_RE.match(cleaned):
            raise ValueError(
                "session_id must contain only letters, digits, hyphens, or underscores (max 128 chars)."
            )
        return cleaned


class SessionCreateRequest(BaseModel):
    """Optional request body for POST /api/v1/sessions."""

    session_id: str | None = Field(default=None)

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not _SESSION_ID_RE.match(cleaned):
            raise ValueError(
                "session_id must contain only letters, digits, hyphens, or underscores (max 128 chars)."
            )
        return cleaned


class SessionCreateResponse(BaseModel):
    """Created session confirmation payload."""

    session_id: str
    created_at: datetime
    expires_at: datetime
    ttl_seconds: int


class SessionStatusResponse(BaseModel):
    """Privacy-safe session snapshot payload (excludes sensitive PII)."""

    session_id: str
    active_scheme: str | None = None
    active_intent: str | None = None
    preferred_language: str
    pending_clarifications: list[str] = Field(default_factory=list)
    turn_count: int = Field(ge=0)
    profile_summary: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    expires_at: datetime


class SessionResetResponse(BaseModel):
    """Session reset confirmation payload."""

    session_id: str
    reset: bool = True
    existed_before: bool
    created_at: datetime
    expires_at: datetime


class SessionDeleteResponse(BaseModel):
    """Session deletion confirmation payload."""

    session_id: str
    deleted: bool


class SchemeSummary(BaseModel):
    """Metadata summary for a scheme entry exposed via GET /api/v1/schemes."""

    scheme_id: str
    display_name: str
    hindi_name: str = ""
    ministry: str = ""
    official_portal: str = ""
    corpus_supported: bool
    document_count: int = Field(ge=0)
    ruleset_completeness: str | None = None


class SchemeListResponse(BaseModel):
    """Collection of canonical schemes and verified KB coverage metadata."""

    supported_count: int = Field(ge=0)
    schemes: list[SchemeSummary]


class ReadinessResponse(BaseModel):
    """System readiness diagnostics covering knowledge-base indexes and Ollama."""

    status: str
    ready: bool
    knowledge_base_ready: bool
    knowledge_base_loaded: bool
    ollama_reachable: bool
    reasoning_model: str
    generation_model: str
    embedding_model: str
    max_concurrent_inferences: int
    active_inferences: int
    details: list[str] = Field(default_factory=list)
