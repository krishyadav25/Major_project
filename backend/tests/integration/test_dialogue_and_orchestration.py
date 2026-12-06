"""Offline integration tests for DialogueManager and ConversationOrchestrator."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from app.dialogue import ConversationOrchestrator, DialogueManager, SessionStore
from app.eligibility import EligibilityOutcome
from app.reasoning.models import (
    Claim,
    ClaimGateResult,
    ClaimImportance,
    ClaimStatus,
    ClaimType,
    DecompositionResult,
    DecompositionStatus,
    GateDecision,
    OverallSufficiency,
    ReasoningResult,
    make_claim_id,
    make_question_id,
)
from app.understanding import QueryIntent


def test_multiturn_clarification_scheme_switching_and_correction() -> None:
    orch = ConversationOrchestrator()

    # Turn 1: Incomplete Sukanya Samriddhi question asks focused missing clarifications
    t1 = orch.handle_turn(
        "Can I open a Sukanya Samriddhi account?", session_id="sess-1", run_reasoning=False
    )
    assert t1.needs_clarification is True
    assert t1.eligibility_assessment is not None
    assert t1.eligibility_assessment.outcome == EligibilityOutcome.NEED_MORE_INFORMATION
    assert "girl_child_age" in t1.dialogue_state.pending_clarifications

    # Turn 2: Provide girl child age & 0 existing accounts -> ELIGIBLE, no duplicate clarification
    t2 = orch.handle_turn(
        "My daughter is 6 years old and we have 0 Sukanya accounts.",
        session_id="sess-1",
        run_reasoning=False,
    )
    assert t2.eligibility_assessment is not None
    assert t2.eligibility_assessment.outcome == EligibilityOutcome.ELIGIBLE
    assert t2.needs_clarification is False
    assert t2.clarification_questions == []
    assert any("ssy_rules_2019_consolidated.pdf" in c for c in t2.citations)

    # Turn 3: Switch scheme to PM-Kisan cleanly (clears old SSY clarification queue)
    t3 = orch.handle_turn(
        "Now check if I am eligible for PM-Kisan. I own 1 hectare of land.",
        session_id="sess-1",
        run_reasoning=False,
    )
    assert t3.scheme_switched is True
    assert t3.dialogue_state.active_scheme == "PM-Kisan"
    assert t3.eligibility_assessment is not None
    assert t3.eligibility_assessment.outcome == EligibilityOutcome.NEED_MORE_INFORMATION

    # Turn 4: Provide tax exclusion status cleanly -> immediate NOT_ELIGIBLE
    t4 = orch.handle_turn(
        "Actually I paid income tax last year.",
        session_id="sess-1",
        run_reasoning=False,
    )
    assert t4.understanding.correction_detected is True
    assert t4.eligibility_assessment is not None
    assert t4.eligibility_assessment.outcome == EligibilityOutcome.NOT_ELIGIBLE


def test_session_isolation_reset_and_expiry() -> None:
    store = SessionStore(ttl_seconds=60)
    dm = DialogueManager(session_store=store)
    orch = ConversationOrchestrator(dialogue_manager=dm)

    t0 = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    state_a, _, _ = dm.update_state(
        "iso-a", orch.understander.understand("I am 75 years old for PM-JAY"), now=t0
    )
    state_b, _, _ = dm.update_state(
        "iso-b", orch.understander.understand("What is PM Mudra Yojana?"), now=t0
    )

    assert state_a.applicant_profile.age == 75
    assert state_b.applicant_profile.age is None
    assert state_b.active_scheme == "PM Mudra Yojana"

    # Reset clears profile and history for iso-a without touching iso-b
    reset_a = store.reset_session("iso-a", now=t0 + timedelta(seconds=10))
    assert reset_a.applicant_profile.age is None
    assert store.get_session("iso-b", now=t0 + timedelta(seconds=10)) is not None

    # Expiry triggers automatic cleanup past TTL
    assert store.get_session("iso-b", now=t0 + timedelta(seconds=120)) is None


def test_factual_queries_never_emit_applicant_clarification() -> None:
    orch = ConversationOrchestrator()

    for factual_q in (
        "What is the annual benefit amount under PM-Kisan?",
        "पीएम किसान योजना में कितना पैसा मिलता है?",
        "Compare PM-Kisan and Ayushman Bharat benefits.",
    ):
        turn = orch.handle_turn(factual_q, run_reasoning=False)
        assert turn.needs_clarification is False
        assert turn.clarification_questions == []
        assert turn.eligibility_assessment is None


def test_generic_pmay_asks_rural_vs_urban_and_pmay_u_is_unsupported() -> None:
    orch = ConversationOrchestrator()

    t1 = orch.handle_turn(
        "Am I eligible for PM Awas Yojana?", session_id="pmay-sess", run_reasoning=False
    )
    assert t1.needs_clarification is True
    assert t1.dialogue_state.pending_clarifications == ["pmay_rural_vs_urban_scope"]
    assert "rural" in t1.clarification_questions[0].lower()

    # Clarifying urban flags PMAY-U as outside current corpus
    t2 = orch.handle_turn("I live in an urban city.", session_id="pmay-sess", run_reasoning=False)
    assert t2.unsupported_notice is not None
    assert "PMAY-U" in t2.unsupported_notice or "Urban" in t2.unsupported_notice

    # Clarifying rural in a new session resolves to PMAY-G (returns INSUFFICIENT_EVIDENCE, never ELIGIBLE)
    t1_r = orch.handle_turn("Am I eligible for PMAY?", session_id="pmay-rural", run_reasoning=False)
    assert t1_r.needs_clarification is True
    t2_r = orch.handle_turn(
        "Rural village, no pucca house.", session_id="pmay-rural", run_reasoning=False
    )
    assert t2_r.dialogue_state.active_scheme == "PMAY-G"
    assert t2_r.eligibility_assessment is not None
    assert t2_r.eligibility_assessment.outcome == EligibilityOutcome.INSUFFICIENT_EVIDENCE


def test_unsupported_scheme_rejected_cleanly() -> None:
    orch = ConversationOrchestrator()
    turn = orch.handle_turn("Am I eligible for Laadli Behna Yojana?", run_reasoning=False)
    assert turn.understanding.intent == QueryIntent.UNSUPPORTED_OR_AMBIGUOUS
    assert turn.unsupported_notice is not None
    assert turn.safe_for_answer_generation is False


def test_orchestrator_integrates_reasoning_pipeline_with_eligibility() -> None:
    class _StubReasoningPipeline:
        def __init__(self, sufficient: bool = True) -> None:
            self.sufficient = sufficient
            self.calls: list[tuple[str, str | None]] = []

        def reason(self, question: str, scheme_hint: str | None = None) -> ReasoningResult:
            self.calls.append((question, scheme_hint))
            qid = make_question_id(question)
            cid = make_claim_id(qid, 0)
            core_claim = Claim(
                claim_id=cid,
                claim_type=ClaimType.VERIFICATION,
                importance=ClaimImportance.CORE,
                text="Girl child must be below 10 years of age under Sukanya Samriddhi Yojana.",
                original_text=question,
                original_language="en",
                search_query="Sukanya Samriddhi age limit below 10 years",
                scheme_name=scheme_hint,
                source_phrase=question,
            )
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
                    claims=[core_claim],
                ),
                gate_decision=GateDecision(
                    per_claim=[
                        ClaimGateResult(
                            claim_id=cid,
                            claim_type=ClaimType.VERIFICATION,
                            importance=ClaimImportance.CORE,
                            status=ClaimStatus.COVERED if self.sufficient else ClaimStatus.MISSING,
                        )
                    ],
                    overall=(
                        OverallSufficiency.SUFFICIENT
                        if self.sufficient
                        else OverallSufficiency.INSUFFICIENT
                    ),
                    missing_core_claims=[] if self.sufficient else [cid],
                ),
                all_citations=["[SSY] ssy_rules_2019_consolidated.pdf (Page 1)"],
                validation_passed=True,
            )

    # 1. Sufficient reasoning + satisfied profile -> ELIGIBLE + merged citations
    stub_ok = _StubReasoningPipeline(sufficient=True)
    orch_ok = ConversationOrchestrator(reasoning_pipeline=stub_ok)  # type: ignore[arg-type]
    turn_ok = orch_ok.handle_turn(
        "My daughter is 6 years old and we have 0 Sukanya accounts. Is she eligible for SSY?",
        run_reasoning=True,
    )
    assert stub_ok.calls and stub_ok.calls[0][1] == "Sukanya Samriddhi Yojana"
    assert turn_ok.eligibility_assessment is not None
    assert turn_ok.eligibility_assessment.outcome == EligibilityOutcome.ELIGIBLE
    assert "[SSY] ssy_rules_2019_consolidated.pdf (Page 1)" in turn_ok.citations
    assert turn_ok.safe_for_answer_generation is True

    # 2. Documentary INSUFFICIENT from reasoning blocks ELIGIBLE even when rules pass
    stub_gap = _StubReasoningPipeline(sufficient=False)
    orch_gap = ConversationOrchestrator(reasoning_pipeline=stub_gap)  # type: ignore[arg-type]
    turn_gap = orch_gap.handle_turn(
        "My daughter is 6 years old and we have 0 Sukanya accounts. Is she eligible for SSY?",
        run_reasoning=True,
    )
    assert turn_gap.eligibility_assessment is not None
    assert turn_gap.eligibility_assessment.outcome == EligibilityOutcome.INSUFFICIENT_EVIDENCE
    assert turn_gap.eligibility_assessment.missing_documentary_claims

    # 3. Unsupported schemes do not trigger unnecessary ReasoningPipeline calls
    stub_idle = _StubReasoningPipeline(sufficient=True)
    orch_idle = ConversationOrchestrator(reasoning_pipeline=stub_idle)  # type: ignore[arg-type]
    orch_idle.handle_turn("Am I eligible for PMAY-Urban scheme?", run_reasoning=True)
    orch_idle.handle_turn("Am I eligible for Laadli Behna Yojana?", run_reasoning=True)
    assert stub_idle.calls == []
