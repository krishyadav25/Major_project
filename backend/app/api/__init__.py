"""Versioned backend API package."""

from app.api.routes import router as api_v1_router
from app.api.schemas import (
    ChatRequest,
    ReadinessResponse,
    SchemeListResponse,
    SchemeSummary,
    SessionCreateRequest,
    SessionCreateResponse,
    SessionDeleteResponse,
    SessionResetResponse,
    SessionStatusResponse,
)
from app.api.service import (
    BackendRuntime,
    InferenceOverloadError,
    KnowledgeBaseUnavailableError,
)

__all__ = [
    "BackendRuntime",
    "ChatRequest",
    "InferenceOverloadError",
    "KnowledgeBaseUnavailableError",
    "ReadinessResponse",
    "SchemeListResponse",
    "SchemeSummary",
    "SessionCreateRequest",
    "SessionCreateResponse",
    "SessionDeleteResponse",
    "SessionResetResponse",
    "SessionStatusResponse",
    "api_v1_router",
]
