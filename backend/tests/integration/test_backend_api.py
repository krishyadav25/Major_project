"""Offline FastAPI integration tests covering endpoints, safety, concurrency, and errors."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx
from app.api.service import BackendRuntime
from app.core.config import Settings
from app.dialogue import ConversationOrchestrator
from app.eligibility.models import EligibilityOutcome
from app.generation import GroundedAnswerGenerator, ResponseStatus
from app.main import create_app
from app.reasoning.models import (
    Claim,
    ClaimGateResult,
    ClaimImportance,
    ClaimStatus,
    ClaimType,
    DecompositionResult,
    DecompositionStatus,
    EvidenceUnit,
    GateDecision,
    OverallSufficiency,
    ReasoningResult,
    RetrievedChunk,
    VerificationLabel,
    VerificationResult,
    make_claim_id,
    make_evidence_id,
    make_question_id,
)
from app.reasoning.ollama_client import OllamaClient, OllamaConnectionError
from app.understanding import QueryIntent
from fastapi.testclient import TestClient


class _FakeReasoningPipeline:
    """Deterministic stub pipeline supporting artificial sleep & failure injection."""

    def __init__(
        self,
        *,
        delay_seconds: float = 0.0,
        raise_ollama_error: bool = False,
        insufficient_mode: bool = False,
    ) -> None:
        self.delay_seconds = delay_seconds
        self.raise_ollama_error = raise_ollama_error
        self.insufficient_mode = insufficient_mode
        self.calls: list[tuple[str, str | None]] = []

    def reason(self, question: str, scheme_hint: str | None = None) -> ReasoningResult:
        self.calls.append((question, scheme_hint))
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        if self.raise_ollama_error:
            raise OllamaConnectionError("Simulated offline Ollama")

        qid = make_question_id(question)
        cid = make_claim_id(qid, 0)
        if self.insufficient_mode:
            return ReasoningResult(
                question_id=qid,
                original_question=question,
                language="en",
                decomposition=DecompositionResult(
                    question_id=qid,
                    original_question=question,
                    language="en",
                    status=DecompositionStatus.SUCCESS,
                    prompt_version="v3",
                    claims=[
                        Claim(
                            claim_id=cid,
                            claim_type=ClaimType.VERIFICATION,
                            importance=ClaimImportance.CORE,
                            text="Official documents must verify condition X.",
                            original_text=question,
                            original_language="en",
                            search_query="PM-Kisan condition X",
                            scheme_name=scheme_hint,
                            source_phrase=question,
                        )
                    ],
                ),
                gate_decision=GateDecision(
                    per_claim=[
                        ClaimGateResult(
                            claim_id=cid,
                            claim_type=ClaimType.VERIFICATION,
                            importance=ClaimImportance.CORE,
                            status=ClaimStatus.MISSING,
                            status_reason="No verified supporting passage found.",
                        )
                    ],
                    overall=OverallSufficiency.INSUFFICIENT,
                    missing_core_claims=[cid],
                ),
                validation_passed=True,
            )

        chunk_id = "pm_kisan_pmkisan_operational_guidelines_2020_ae82cac8::chunk::0002"
        passage = (
            "Under the Scheme an amount of Rs.6000/- per year is released by the Central Government "
            "online directly into the bank accounts of the eligible farmers."
        )
        chunk = RetrievedChunk(
            chunk_id=chunk_id,
            doc_id="pm_kisan_pmkisan_operational_guidelines_2020_ae82cac8",
            filename="pmkisan_operational_guidelines_2020.pdf",
            page_number=2,
            scheme_name="PM-Kisan",
            passage_text=passage,
            source_citation="[PM-Kisan] pmkisan_operational_guidelines_2020.pdf (Page 2)",
        )
        ev_id = make_evidence_id(cid, chunk_id)
        return ReasoningResult(
            question_id=qid,
            original_question=question,
            language="en",
            decomposition=DecompositionResult(
                question_id=qid,
                original_question=question,
                language="en",
                status=DecompositionStatus.SUCCESS,
                prompt_version="v3",
                claims=[
                    Claim(
                        claim_id=cid,
                        claim_type=ClaimType.FACTUAL,
                        importance=ClaimImportance.CORE,
                        text="PM-Kisan provides Rs. 6000 per year via DBT.",
                        original_text=question,
                        original_language="en",
                        search_query="PM-Kisan Rs 6000 per year",
                        scheme_name=scheme_hint,
                        source_phrase=question,
                    )
                ],
            ),
            chunk_store={chunk_id: chunk},
            evidence_units=[
                EvidenceUnit(
                    evidence_id=ev_id,
                    claim_id=cid,
                    chunk_id=chunk_id,
                    relevant_span=passage,
                )
            ],
            verifications=[
                VerificationResult(
                    claim_id=cid,
                    evidence_id=ev_id,
                    chunk_id=chunk_id,
                    label=VerificationLabel.SUPPORTS,
                    confidence=0.95,
                    cited_span="amount of Rs.6000/- per year is released by the Central Government",
                    is_valid=True,
                )
            ],
            gate_decision=GateDecision(
                per_claim=[
                    ClaimGateResult(
                        claim_id=cid,
                        claim_type=ClaimType.FACTUAL,
                        importance=ClaimImportance.CORE,
                        status=ClaimStatus.COVERED,
                        supporting_evidence=[ev_id],
                        best_confidence=0.95,
                        best_citation=chunk.source_citation,
                    )
                ],
                overall=OverallSufficiency.SUFFICIENT,
                covered_count=1,
                total_core=1,
            ),
            all_citations=[chunk.source_citation],
            validation_passed=True,
        )


def _mock_generation_client() -> OllamaClient:
    def _handler(_request: httpx.Request) -> httpx.Response:
        payload = {
            "answer_text": "PM-Kisan provides Rs. 6000 per year directly to eligible farmer bank accounts [CIT-1].",
            "assertions": [
                {
                    "statement": "PM-Kisan provides Rs. 6000 per year directly via DBT.",
                    "citation_ids": ["CIT-1"],
                }
            ],
            "unresolved_note": "",
        }
        return httpx.Response(200, json={"response": json.dumps(payload)})

    return OllamaClient(transport=httpx.MockTransport(_handler))


def _build_test_runtime(
    *,
    delay_seconds: float = 0.0,
    raise_ollama_error: bool = False,
    insufficient_mode: bool = False,
    max_concurrent: int = 1,
    queue_timeout: float = 10.0,
    tmp_kb_dir: Path | None = None,
) -> BackendRuntime:
    cfg = Settings(
        max_concurrent_inferences=max_concurrent,
        inference_queue_timeout_seconds=queue_timeout,
        chroma_persist_dir=str(tmp_kb_dir / "missing_chroma")
        if tmp_kb_dir
        else "data/processed/chroma_db",
        bm25_index_path=str(tmp_kb_dir / "missing_bm25.json")
        if tmp_kb_dir
        else "data/processed/bm25_index.json",
    )
    stub_pipeline = (
        None
        if tmp_kb_dir is not None
        else _FakeReasoningPipeline(
            delay_seconds=delay_seconds,
            raise_ollama_error=raise_ollama_error,
            insufficient_mode=insufficient_mode,
        )
    )
    orch = ConversationOrchestrator(reasoning_pipeline=stub_pipeline)  # type: ignore[arg-type]
    gen_client = (
        OllamaClient(
            transport=httpx.MockTransport(
                lambda _req: (_ for _ in ()).throw(httpx.ConnectError("down"))
            )
        )
        if raise_ollama_error
        else _mock_generation_client()
    )
    gen = GroundedAnswerGenerator(llm_client=gen_client)
    return BackendRuntime(
        settings=cfg,
        orchestrator=orch,
        generator=gen,
        ollama_probe=lambda: not raise_ollama_error,
        disable_kb_autoload=tmp_kb_dir is not None,
    )


def test_chat_validation_and_grounded_response_contract() -> None:
    app = create_app(runtime=_build_test_runtime())
    with TestClient(app) as client:
        # Invalid requests -> HTTP 422
        assert client.post("/api/v1/chat", json={"question": "   "}).status_code == 422
        assert client.post("/api/v1/chat", json={"question": "a" * 1200}).status_code == 422
        assert (
            client.post(
                "/api/v1/chat",
                json={"question": "What is PM-Kisan?", "session_id": "../bad/id!"},
            ).status_code
            == 422
        )

        # Valid factual query returns full frontend contract with official citation + URL
        res = client.post(
            "/api/v1/chat", json={"question": "What is the annual benefit under PM-Kisan?"}
        )
        assert res.status_code == 200
        body = res.json()
        assert body["response_status"] == ResponseStatus.ANSWERED.value
        assert body["detected_intent"] == QueryIntent.BENEFITS.value
        assert body["primary_scheme"] == "PM-Kisan"
        assert "6000" in body["answer_text"]
        assert body["source_citations"]
        assert body["document_titles"]
        assert body["official_source_urls"]
        assert body["page_numbers"] == [2]
        assert body["processing_latency_ms"] >= 0.0
        assert "not an official government" in body["disclaimer"].lower()


def test_session_lifecycle_isolation_reset_delete_and_pii_redaction() -> None:
    app = create_app(runtime=_build_test_runtime())
    with TestClient(app) as client:
        s1 = client.post("/api/v1/sessions", json={}).json()["session_id"]
        s2 = client.post("/api/v1/sessions", json={"session_id": "custom_sess_2"}).json()[
            "session_id"
        ]
        assert s2 == "custom_sess_2"

        # Turn in s1 mentions Aadhaar & tax payment; response warns & never exposes Aadhaar digits
        r1 = client.post(
            "/api/v1/chat",
            json={
                "session_id": s1,
                "question": "My Aadhaar is 1234 5678 9012 and I own 1 hectare and paid income tax. PM-Kisan eligible?",
            },
        )
        assert r1.status_code == 200
        data1 = r1.json()
        assert data1["eligibility_assessment"]["outcome"] == EligibilityOutcome.NOT_ELIGIBLE.value
        assert "1234" not in json.dumps(data1)
        assert data1["warnings"]

        # s1 snapshot exposes safe metadata only (never Aadhaar number)
        snap1 = client.get(f"/api/v1/sessions/{s1}").json()
        assert snap1["active_scheme"] == "PM-Kisan"
        assert "1234" not in json.dumps(snap1)

        # s2 must be totally isolated from s1's tax / landholding attributes
        snap2 = client.get(f"/api/v1/sessions/{s2}").json()
        assert snap2["active_scheme"] is None
        assert snap2["turn_count"] == 0

        # Reset wipes s1 profile/scheme cleanly
        rst = client.post(f"/api/v1/sessions/{s1}/reset")
        assert rst.status_code == 200
        assert rst.json()["existed_before"] is True
        snap1_after = client.get(f"/api/v1/sessions/{s1}").json()
        assert snap1_after["active_scheme"] is None
        assert snap1_after["turn_count"] == 0

        # Delete session + subsequent 404
        d1 = client.delete(f"/api/v1/sessions/{s2}")
        assert d1.status_code == 200
        assert client.delete(f"/api/v1/sessions/{s2}").status_code == 404
        assert client.get(f"/api/v1/sessions/{s2}").status_code == 404


def test_schemes_endpoint_unsupported_pmay_and_degraded_ollama() -> None:
    app = create_app(runtime=_build_test_runtime())
    with TestClient(app) as client:
        schemes_res = client.get("/api/v1/schemes")
        assert schemes_res.status_code == 200
        s_body = schemes_res.json()
        assert s_body["supported_count"] == 5
        ids = {item["scheme_id"] for item in s_body["schemes"]}
        assert {
            "PM-Kisan",
            "Ayushman Bharat",
            "PM Mudra Yojana",
            "PMAY-G",
            "PMAY-U",
            "Sukanya Samriddhi Yojana",
        } <= ids

        # Unsupported scheme rejected safely
        u_res = client.post(
            "/api/v1/chat", json={"question": "Am I eligible for Laadli Behna Yojana?"}
        )
        assert u_res.status_code == 200
        assert u_res.json()["response_status"] == ResponseStatus.UNSUPPORTED_SCHEME.value

        # Ambiguous PMAY -> Rural vs Urban clarification -> Urban flagged unsupported
        p1 = client.post(
            "/api/v1/chat",
            json={"session_id": "pmay-api", "question": "Am I eligible for PM Awas Yojana?"},
        )
        assert p1.json()["response_status"] == ResponseStatus.AMBIGUOUS_SCHEME.value
        p2 = client.post(
            "/api/v1/chat",
            json={"session_id": "pmay-api", "question": "I live in an urban city."},
        )
        assert p2.json()["response_status"] == ResponseStatus.UNSUPPORTED_SCHEME.value

    # Unavailable Ollama falls back gracefully without 500 error
    app_down = create_app(runtime=_build_test_runtime(raise_ollama_error=True))
    with TestClient(app_down) as down_client:
        res_down = down_client.post(
            "/api/v1/chat",
            json={"question": "What is the annual benefit under PM-Kisan?"},
        )
        assert res_down.status_code == 200
        down_body = res_down.json()
        assert down_body["response_status"] == ResponseStatus.TECHNICAL_FALLBACK.value
        assert down_body["warnings"]


def test_missing_knowledge_base_returns_503_gracefully(tmp_path: Path) -> None:
    app_missing = create_app(runtime=_build_test_runtime(tmp_kb_dir=tmp_path))
    with TestClient(app_missing) as client:
        ready_res = client.get("/api/v1/ready")
        assert ready_res.status_code == 503
        assert ready_res.json()["ready"] is False
        assert ready_res.json()["knowledge_base_ready"] is False

        chat_res = client.post(
            "/api/v1/chat", json={"question": "What is the annual benefit under PM-Kisan?"}
        )
        assert chat_res.status_code == 503
        assert "knowledge base" in chat_res.json()["detail"].lower()


def test_concurrent_request_limits_and_nonblocking_event_loop() -> None:
    # 1. Verify max_concurrent_inferences=1 serializes heavy work cleanly while /api/v1/health stays fast
    runtime_serial = _build_test_runtime(delay_seconds=0.12, max_concurrent=1, queue_timeout=5.0)
    app_serial = create_app(runtime=runtime_serial)

    async def _run_concurrent_serial() -> tuple[list[int], int]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_serial),
            base_url="http://testserver",
        ) as ac:
            r_chat1, r_chat2, r_health = await asyncio.gather(
                ac.post("/api/v1/chat", json={"question": "What is PM-Kisan benefit?"}),
                ac.post("/api/v1/chat", json={"question": "What is PM-Kisan benefit?"}),
                ac.get("/api/v1/health"),
            )
            return [
                r_chat1.status_code,
                r_chat2.status_code,
                r_health.status_code,
            ], runtime_serial.peak_concurrent_inferences

    statuses, peak = asyncio.run(_run_concurrent_serial())
    assert statuses == [200, 200, 200]
    assert peak == 1

    # 2. Verify tiny queue timeout returns clean HTTP 429 overload instead of crashing or exceeding RAM
    runtime_busy = _build_test_runtime(delay_seconds=0.25, max_concurrent=1, queue_timeout=0.03)
    app_busy = create_app(runtime=runtime_busy)

    async def _run_overload() -> list[int]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_busy),
            base_url="http://testserver",
        ) as ac:
            responses = await asyncio.gather(
                ac.post("/api/v1/chat", json={"question": "What is PM-Kisan benefit?"}),
                ac.post("/api/v1/chat", json={"question": "What is PM-Kisan benefit?"}),
            )
            return sorted(r.status_code for r in responses)

    overload_statuses = asyncio.run(_run_overload())
    assert overload_statuses == [200, 429]
