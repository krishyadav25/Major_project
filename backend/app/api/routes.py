"""Versioned FastAPI routes (/api/v1) for chat, sessions, schemes, and readiness."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Request, Response, status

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
from app.core.routes import HealthResponse
from app.core.schemes import SCHEME_DEFINITIONS
from app.generation import ChatResponse

router = APIRouter()


def _runtime_from_request(request: Request) -> BackendRuntime:
    return request.app.state.runtime  # type: ignore[no-any-return]


@router.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Process Conversational Scheme Query",
    description=(
        "Executes multilingual understanding, dialogue management, verified reasoning "
        "retrieval, deterministic eligibility evaluation, and citation-verified answer generation."
    ),
)
async def chat_endpoint(payload: ChatRequest, request: Request) -> ChatResponse:
    """Process one user conversational turn safely."""
    runtime = _runtime_from_request(request)
    try:
        return await runtime.process_chat(
            question=payload.question,
            session_id=payload.session_id,
        )
    except InferenceOverloadError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": "5"},
        ) from exc
    except KnowledgeBaseUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post(
    "/sessions",
    response_model=SessionCreateResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Sessions"],
    summary="Create Conversation Session",
)
async def create_session_endpoint(
    request: Request,
    payload: SessionCreateRequest | None = None,
) -> SessionCreateResponse:
    """Allocate a new isolated session state with configured TTL."""
    runtime = _runtime_from_request(request)
    sid = payload.session_id if payload is not None else None
    state = runtime.session_store.create_session(session_id=sid)
    return SessionCreateResponse(
        session_id=state.session_id,
        created_at=state.created_at,
        expires_at=state.expires_at,
        ttl_seconds=runtime.settings.session_ttl_seconds,
    )


@router.get(
    "/sessions/{session_id}",
    response_model=SessionStatusResponse,
    tags=["Sessions"],
    summary="Inspect Session Summary (Redacted)",
)
async def get_session_endpoint(session_id: str, request: Request) -> SessionStatusResponse:
    """Return a non-PII diagnostic snapshot of an active session."""
    runtime = _runtime_from_request(request)
    state = runtime.session_store.get_session(session_id)
    if state is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id!r} not found or expired.",
        )
    return SessionStatusResponse(
        session_id=state.session_id,
        active_scheme=state.active_scheme,
        active_intent=state.active_intent.value if state.active_intent else None,
        preferred_language=state.preferred_language,
        pending_clarifications=list(state.pending_clarifications),
        turn_count=len(state.turn_history),
        profile_summary=state.applicant_profile.to_safe_log_summary(),
        created_at=state.created_at,
        updated_at=state.updated_at,
        expires_at=state.expires_at,
    )


@router.post(
    "/sessions/{session_id}/reset",
    response_model=SessionResetResponse,
    tags=["Sessions"],
    summary="Reset Conversation Session",
)
async def reset_session_endpoint(session_id: str, request: Request) -> SessionResetResponse:
    """Clear active scheme, clarifications, and applicant profile for a session."""
    runtime = _runtime_from_request(request)
    existed = runtime.session_store.get_session(session_id) is not None
    state = runtime.session_store.reset_session(session_id)
    return SessionResetResponse(
        session_id=state.session_id,
        reset=True,
        existed_before=existed,
        created_at=state.created_at,
        expires_at=state.expires_at,
    )


@router.delete(
    "/sessions/{session_id}",
    response_model=SessionDeleteResponse,
    tags=["Sessions"],
    summary="Delete Conversation Session",
)
async def delete_session_endpoint(session_id: str, request: Request) -> SessionDeleteResponse:
    """Permanently delete a session from memory."""
    runtime = _runtime_from_request(request)
    deleted = runtime.session_store.delete_session(session_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id!r} not found.",
        )
    return SessionDeleteResponse(session_id=session_id, deleted=True)


@router.get(
    "/schemes",
    response_model=SchemeListResponse,
    tags=["Schemes"],
    summary="List Supported Government Schemes",
)
async def list_schemes_endpoint(request: Request) -> SchemeListResponse:
    """Return canonical scheme metadata, corpus coverage, and ruleset completeness."""
    runtime = _runtime_from_request(request)
    doc_counts: dict[str, int] = {}
    if runtime.manifest is not None:
        for doc in runtime.manifest.documents:
            doc_counts[doc.scheme_id] = doc_counts.get(doc.scheme_id, 0) + 1

    completeness_by_scheme = {
        rs.scheme_id: rs.ruleset_completeness for rs in runtime.catalog.schemes
    }

    items: list[SchemeSummary] = []
    for cid, defn in SCHEME_DEFINITIONS.items():
        items.append(
            SchemeSummary(
                scheme_id=cid,
                display_name=defn.display_name,
                hindi_name=defn.hindi_name,
                ministry=defn.ministry,
                official_portal=defn.official_portal,
                corpus_supported=defn.corpus_supported,
                document_count=doc_counts.get(cid, 0),
                ruleset_completeness=completeness_by_scheme.get(cid),
            )
        )

    supported_count = sum(1 for item in items if item.corpus_supported)
    return SchemeListResponse(supported_count=supported_count, schemes=items)


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Versioned Service Health Check",
)
async def v1_health_check(request: Request) -> HealthResponse:
    """Return basic service liveness indicator under /api/v1."""
    runtime = _runtime_from_request(request)
    return HealthResponse(status="healthy", service=runtime.settings.app_name)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    tags=["Health"],
    summary="System Readiness Check",
    description="Checks persistent knowledge-base indexes and Ollama reachability.",
)
async def v1_readiness_check(request: Request, response: Response) -> ReadinessResponse:
    """Return readiness telemetry with HTTP 503 when KB indexes are unavailable."""
    runtime = _runtime_from_request(request)
    snap = await asyncio.to_thread(runtime.diagnostic_snapshot)
    if not snap["ready"]:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(**snap)
