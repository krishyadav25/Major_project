"""End-to-end Milestone 6 Orchestrator integrating understanding, dialogue, reasoning, and eligibility."""

from __future__ import annotations

from app.core.schemes import SCHEME_DEFINITIONS, UNRESOLVED_PMAY_SCHEME
from app.dialogue.manager import DialogueManager
from app.dialogue.models import AssistantTurnResult
from app.eligibility.engine import DeterministicEligibilityEngine
from app.eligibility.models import EligibilityAssessment, EligibilityOutcome
from app.reasoning.models import ReasoningResult
from app.reasoning.pipeline import ReasoningPipeline
from app.understanding.models import QueryIntent
from app.understanding.understander import QueryUnderstander


class ConversationOrchestrator:
    """Coordinates query understanding, dialogue state, RAG sufficiency, and rule evaluation.

    Stops cleanly at structured ``AssistantTurnResult`` (answer text generation and
    frontend UI are intentionally deferred to subsequent milestones).
    """

    def __init__(
        self,
        understander: QueryUnderstander | None = None,
        dialogue_manager: DialogueManager | None = None,
        eligibility_engine: DeterministicEligibilityEngine | None = None,
        reasoning_pipeline: ReasoningPipeline | None = None,
    ) -> None:
        self.understander = understander or QueryUnderstander()
        self.dialogue_manager = dialogue_manager or DialogueManager()
        self.eligibility_engine = eligibility_engine or DeterministicEligibilityEngine()
        self.reasoning_pipeline = reasoning_pipeline

    def handle_turn(
        self,
        user_text: str,
        *,
        session_id: str | None = None,
        run_reasoning: bool = True,
    ) -> AssistantTurnResult:
        """Process one user turn end-to-end across understanding, dialogue, reasoning, and rules."""
        existing_session = (
            self.dialogue_manager.store.get_session(session_id) if session_id else None
        )
        has_active_clarif = bool(existing_session and existing_session.pending_clarifications)
        fallback_scheme = existing_session.active_scheme if existing_session else None

        understanding = self.understander.understand(
            user_text,
            fallback_scheme=fallback_scheme,
            has_active_clarification=has_active_clarif,
        )

        state, effective_intent, scheme_switched = self.dialogue_manager.update_state(
            session_id=session_id,
            understanding=understanding,
        )

        active_scheme = state.active_scheme
        is_pmay_ambiguous = active_scheme == UNRESOLVED_PMAY_SCHEME
        is_supported_scheme = bool(
            active_scheme
            and active_scheme in SCHEME_DEFINITIONS
            and SCHEME_DEFINITIONS[active_scheme].corpus_supported
        )

        # Run fast deterministic pre-evaluation so missing-info clarification turns
        # do not trigger unnecessary ReasoningPipeline LLM calls.
        assessment: EligibilityAssessment | None = None
        if effective_intent == QueryIntent.ELIGIBILITY and (
            is_supported_scheme or is_pmay_ambiguous or bool(active_scheme)
        ):
            assessment = self.eligibility_engine.evaluate(
                scheme_name=active_scheme,
                profile=state.applicant_profile,
                reasoning_result=None,
            )

        skip_reasoning_for_clarification = (
            assessment is not None
            and assessment.outcome == EligibilityOutcome.NEED_MORE_INFORMATION
        )

        # Invoke ReasoningPipeline only for supported, unambiguous schemes when needed.
        reasoning_result: ReasoningResult | None = None
        if (
            run_reasoning
            and not skip_reasoning_for_clarification
            and self.reasoning_pipeline is not None
            and is_supported_scheme
            and not is_pmay_ambiguous
            and effective_intent != QueryIntent.UNSUPPORTED_OR_AMBIGUOUS
        ):
            query_for_reasoning = (
                understanding.original_text
                if effective_intent != QueryIntent.FOLLOW_UP
                else f"{active_scheme}: {understanding.original_text}"
            )
            reasoning_result = self.reasoning_pipeline.reason(
                question=query_for_reasoning,
                scheme_hint=active_scheme,
            )

        # Re-evaluate deterministically with documentary ReasoningResult when executed.
        if (
            reasoning_result is not None
            and effective_intent == QueryIntent.ELIGIBILITY
            and (is_supported_scheme or is_pmay_ambiguous or bool(active_scheme))
        ):
            assessment = self.eligibility_engine.evaluate(
                scheme_name=active_scheme,
                profile=state.applicant_profile,
                reasoning_result=reasoning_result,
            )

        clarifications, unsupported_notice = self.dialogue_manager.finalize_clarifications(
            state=state,
            effective_intent=effective_intent,
            understanding=understanding,
            assessment=assessment,
        )

        # Aggregate deduplicated verifiable citations from both reasoning and rule evaluations.
        citations: set[str] = set()
        if reasoning_result is not None:
            citations.update(reasoning_result.all_citations)
        if assessment is not None:
            citations.update(assessment.citations)

        safe_for_answer = (
            unsupported_notice is None
            and not clarifications
            and (
                assessment is None
                or assessment.outcome
                in {
                    EligibilityOutcome.ELIGIBLE,
                    EligibilityOutcome.NOT_ELIGIBLE,
                    EligibilityOutcome.INSUFFICIENT_EVIDENCE,
                }
            )
        )

        return AssistantTurnResult(
            session_id=state.session_id,
            turn_number=len(state.turn_history),
            understanding=understanding,
            dialogue_state=state,
            reasoning_result=reasoning_result,
            eligibility_assessment=assessment,
            clarification_questions=clarifications,
            needs_clarification=bool(clarifications),
            scheme_switched=scheme_switched,
            unsupported_notice=unsupported_notice,
            citations=sorted(citations),
            safe_for_answer_generation=safe_for_answer,
        )
