"""In-memory multi-turn Dialogue Manager with expiry, scheme switching, and clarification."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta

from app.core.logging import get_logger
from app.core.schemes import SCHEME_DEFINITIONS, UNRESOLVED_PMAY_SCHEME
from app.dialogue.models import DialogueSessionState, DialogueTurnSummary, utc_now
from app.eligibility.models import EligibilityAssessment, EligibilityOutcome
from app.understanding.models import (
    IncomeCadence,
    QueryIntent,
    QueryUnderstandingResult,
)

logger = get_logger(__name__)

_FACTUAL_INTENTS = frozenset(
    {
        QueryIntent.GENERAL_INFO,
        QueryIntent.BENEFITS,
        QueryIntent.APPLICATION_PROCEDURE,
        QueryIntent.REQUIRED_DOCUMENTS,
        QueryIntent.SCHEME_COMPARISON,
    }
)

_FIELD_PROMPTS_EN: dict[str, str] = {
    "pmay_rural_vs_urban_scope": (
        "Are you asking about PMAY-Gramin (rural housing) or PMAY-Urban? "
        "(Note: only PMAY-Gramin is covered in the current verified knowledge base.)"
    ),
    "age": "What is the applicant's age in years?",
    "owns_cultivable_land": "Does the farmer family own cultivable land as per State/UT land records?",
    "is_institutional_landholder": "Is the land held as an institutional landholding (rather than an individual family)?",
    "holds_constitutional_post": "Does any member of the family currently hold or previously held a constitutional or elected post (e.g., Minister, MP, MLA, Mayor, District Panchayat Chairperson)?",
    "is_govt_employee": "Is any family member a serving or retired government/PSE/local-body employee (other than MTS/Class IV/Group D)?",
    "monthly_pension_inr": "If any member is a retired pensioner, is their monthly pension Rs. 10,000 or more (excluding MTS/Group D)?",
    "pays_income_tax": "Did any family member pay Income Tax in the last assessment year?",
    "is_registered_professional": "Is any family member a practicing registered Doctor, Engineer, Lawyer, Chartered Accountant, or Architect?",
    "is_nri": "Is the applicant or landholding farmer family classified as a Non-Resident Indian (NRI)?",
    "secc_deprivation_or_occupational_match": "Under AB PM-JAY (for applicants under 70), is the household included under SECC-2011 rural deprivation (D1-D5/D7), listed urban occupational categories, or prior RSBY enrollment?",
    "is_non_corporate_enterprise": "Is the loan for an individual/non-corporate small or micro income-generating business (manufacturing, trading, services, or allied agriculture)?",
    "loan_amount_inr": "What loan amount (in INR) is required under PMMY?",
    "previous_tarun_loan_repaid": "For loans above Rs. 10 lakh (Tarun Plus up to Rs. 20 lakh), have you previously availed and successfully repaid a Tarun category loan?",
    "residence_type": "Is the household located in a rural (village/Gram Panchayat) or urban area?",
    "has_pucca_house": "Does the household currently live in a kutcha house / is houseless, or does it already own a pucca house?",
    "is_girl_child": "Is the Sukanya Samriddhi account being opened in the name of a girl child?",
    "girl_child_age": "What is the girl child's current age in years?",
    "existing_ssy_accounts_in_family": "How many Sukanya Samriddhi accounts already exist for girl children in the family?",
    "is_multiple_birth_first_two_orders": "Were the girl children born as twins or triplets in the first or second order of birth?",
    "income_cadence": "Is the stated income amount monthly or annual?",
}

_FIELD_PROMPTS_HI: dict[str, str] = {
    "pmay_rural_vs_urban_scope": (
        "क्या आप प्रधानमंत्री आवास योजना - ग्रामीण (PMAY-G) के बारे में पूछ रहे हैं या शहरी (PMAY-U) के बारे में? "
        "(ध्यान दें: वर्तमान सत्यापित ज्ञानकोश में केवल PMAY-G शामिल है।)"
    ),
    "age": "आवेदक की आयु (साल में) कितनी है?",
    "owns_cultivable_land": "क्या किसान परिवार के पास राज्य/केंद्र शासित प्रदेश के भूमि रिकॉर्ड के अनुसार खेती योग्य भूमि है?",
    "pays_income_tax": "क्या परिवार के किसी सदस्य ने पिछले मूल्यांकन वर्ष में आयकर (Income Tax) का भुगतान किया है?",
    "residence_type": "क्या परिवार ग्रामीण क्षेत्र में रहता है या शहरी क्षेत्र में?",
    "has_pucca_house": "क्या परिवार कच्चे मकान में रहता है / बेघर है, या पहले से पक्का मकान है?",
    "girl_child_age": "बालिका की वर्तमान आयु (वर्षों में) कितनी है?",
    "is_girl_child": "क्या सुकन्या समृद्धि खाता किसी बालिका के नाम पर खोला जा रहा है?",
    "existing_ssy_accounts_in_family": "परिवार में पहले से कितने सुकन्या समृद्धि खाते खुले हैं?",
    "income_cadence": "कृपया स्पष्ट करें कि बताई गई आय मासिक (per month) है या वार्षिक (per year)?",
}


class SessionStore:
    """In-memory session store with configurable TTL eviction."""

    def __init__(self, ttl_seconds: int = 1800) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        self.ttl_seconds = ttl_seconds
        self._sessions: dict[str, DialogueSessionState] = {}

    def _is_expired(self, session: DialogueSessionState, now: datetime) -> bool:
        return now >= session.expires_at

    def evict_expired(self, now: datetime | None = None) -> int:
        ref = now or utc_now()
        expired_ids = [sid for sid, sess in self._sessions.items() if self._is_expired(sess, ref)]
        for sid in expired_ids:
            del self._sessions[sid]
        return len(expired_ids)

    def create_session(
        self, session_id: str | None = None, now: datetime | None = None
    ) -> DialogueSessionState:
        ref = now or utc_now()
        sid = session_id or uuid.uuid4().hex
        state = DialogueSessionState(
            session_id=sid,
            created_at=ref,
            updated_at=ref,
            expires_at=ref + timedelta(seconds=self.ttl_seconds),
        )
        self._sessions[sid] = state
        return state

    def get_session(
        self, session_id: str, now: datetime | None = None
    ) -> DialogueSessionState | None:
        ref = now or utc_now()
        state = self._sessions.get(session_id)
        if state is None:
            return None
        if self._is_expired(state, ref):
            del self._sessions[session_id]
            return None
        return state

    def get_or_create(
        self,
        session_id: str | None = None,
        now: datetime | None = None,
    ) -> tuple[DialogueSessionState, bool]:
        """Return active session or create fresh one; boolean indicates expiry-triggered reset."""
        ref = now or utc_now()
        if session_id is not None and session_id in self._sessions:
            existing = self._sessions[session_id]
            if self._is_expired(existing, ref):
                del self._sessions[session_id]
                fresh = self.create_session(session_id=session_id, now=ref)
                fresh.session_expired_reset = True
                return fresh, True
            return existing, False
        return self.create_session(session_id=session_id, now=ref), False

    def touch(self, state: DialogueSessionState, now: datetime | None = None) -> None:
        ref = now or utc_now()
        state.updated_at = ref
        state.expires_at = ref + timedelta(seconds=self.ttl_seconds)

    def reset_session(self, session_id: str, now: datetime | None = None) -> DialogueSessionState:
        ref = now or utc_now()
        if session_id in self._sessions:
            del self._sessions[session_id]
        return self.create_session(session_id=session_id, now=ref)

    def delete_session(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None


class DialogueManager:
    """Coordinates multi-turn session state, scheme switching, and focused clarifications."""

    def __init__(self, session_store: SessionStore | None = None, ttl_seconds: int = 1800) -> None:
        self.store = session_store or SessionStore(ttl_seconds=ttl_seconds)

    def format_clarification_questions(
        self,
        missing_fields: list[str],
        language: str,
        max_questions: int = 4,
    ) -> list[str]:
        """Build focused clarification questions never exceeding ``max_questions``."""
        table = _FIELD_PROMPTS_HI if language == "hi" else _FIELD_PROMPTS_EN
        questions: list[str] = []
        for fname in missing_fields:
            if fname in {
                "is_institutional_landholder",
                "holds_constitutional_post",
                "is_govt_employee",
                "is_registered_professional",
                "is_nri",
            }:
                continue
            q = table.get(fname) or _FIELD_PROMPTS_EN.get(fname)
            if q and q not in questions:
                questions.append(q)
            if len(questions) >= max_questions:
                break

        # Bundle PM-Kisan higher-economic exclusion categories concisely when multiple are missing.
        pmk_exclusions = [
            f
            for f in (
                "is_institutional_landholder",
                "holds_constitutional_post",
                "is_govt_employee",
                "is_registered_professional",
                "is_nri",
            )
            if f in missing_fields
        ]
        if pmk_exclusions and len(questions) < max_questions:
            if language == "hi":
                questions.append(
                    "क्या परिवार में कोई संस्थागत भूमिधारक, संवैधानिक/निर्वाचित पद धारक, सरकारी कर्मचारी (Group D/MTS को छोड़कर), पंजीकृत डॉक्टर/इंजीनियर/वकील/CA/आर्किटेक्ट या NRI है?"
                )
            else:
                questions.append(
                    "Does the family have any institutional landholder, constitutional/elected post holder, government/PSE employee (other than MTS/Group D), practicing Doctor/Engineer/Lawyer/CA/Architect, or NRI?"
                )
        return questions

    def update_state(
        self,
        session_id: str | None,
        understanding: QueryUnderstandingResult,
        now: datetime | None = None,
    ) -> tuple[DialogueSessionState, QueryIntent, bool]:
        """Update session profile, active scheme, and scheme-switching context cleanly."""
        state, expired_reset = self.store.get_or_create(session_id=session_id, now=now)
        state.session_expired_reset = expired_reset
        state.preferred_language = understanding.language

        prior_scheme = state.active_scheme
        prior_intent = state.active_intent

        # Determine effective intent cleanly (follow-up continues prior eligibility track!)
        effective_intent = understanding.intent
        if understanding.intent == QueryIntent.FOLLOW_UP and prior_intent in {
            QueryIntent.ELIGIBILITY,
            QueryIntent.FOLLOW_UP,
        }:
            effective_intent = QueryIntent.ELIGIBILITY

        scheme_switched = False
        new_scheme = understanding.primary_scheme

        # Detect explicit PMAY clarification answer ("rural" / "urban") when prior was PMAY-AMBIGUOUS
        if (
            prior_scheme == UNRESOLVED_PMAY_SCHEME
            and new_scheme in {None, UNRESOLVED_PMAY_SCHEME}
            and "pmay_rural_vs_urban_scope" in state.pending_clarifications
        ):
            res_type = understanding.extracted_profile.residence_type.value
            if res_type == "rural":
                new_scheme = "PMAY-G"
            elif res_type == "urban":
                new_scheme = "PMAY-U"

        if new_scheme and new_scheme != prior_scheme:
            # Explicit scheme change cleanly clears old pending clarifications.
            if prior_scheme is not None:
                scheme_switched = True
                state.pending_clarifications = []
                state.clarification_questions = []
            state.active_scheme = new_scheme
        elif understanding.unsupported_schemes and not new_scheme:
            state.active_scheme = understanding.unsupported_schemes[0]
            if prior_scheme and state.active_scheme != prior_scheme:
                scheme_switched = True
                state.pending_clarifications = []
                state.clarification_questions = []

        state.active_intent = effective_intent

        # Merge newly extracted applicant attributes without wiping prior fields.
        correction_fields = set(understanding.corrected_fields)
        updated_fields = state.applicant_profile.merge_from(
            understanding.extracted_profile,
            correction_fields=correction_fields,
        )

        self.store.touch(state, now=now)
        logger.info(
            "Dialogue turn session=%s intent=%s scheme=%s switched=%s profile=%s",
            state.session_id,
            effective_intent.value,
            state.active_scheme,
            scheme_switched,
            state.applicant_profile.to_safe_log_summary(),
        )
        state.turn_history.append(
            DialogueTurnSummary(
                turn_number=len(state.turn_history) + 1,
                timestamp=state.updated_at,
                language=understanding.language,
                intent=effective_intent,
                resolved_scheme=state.active_scheme,
                updated_profile_fields=updated_fields,
            )
        )
        return state, effective_intent, scheme_switched

    def finalize_clarifications(
        self,
        state: DialogueSessionState,
        effective_intent: QueryIntent,
        understanding: QueryUnderstandingResult,
        assessment: EligibilityAssessment | None,
    ) -> tuple[list[str], str | None]:
        """Compute focused clarification prompts and optional unsupported notices cleanly."""
        unsupported_notice: str | None = None

        active_scheme = state.active_scheme
        if active_scheme:
            defn = SCHEME_DEFINITIONS.get(active_scheme)
            if active_scheme in understanding.unsupported_schemes or (
                defn is not None and not defn.corpus_supported
            ):
                if active_scheme == "PMAY-U":
                    unsupported_notice = (
                        "PMAY-Urban (PMAY-U) is outside the current Milestone 5/6 verified knowledge base; "
                        "only PMAY-Gramin (rural housing) is covered."
                    )
                else:
                    unsupported_notice = f"Scheme {active_scheme!r} is outside the five currently supported verified schemes."
                state.pending_clarifications = []
                state.clarification_questions = []
                return [], unsupported_notice
            if defn is None and active_scheme != UNRESOLVED_PMAY_SCHEME:
                unsupported_notice = f"Scheme {active_scheme!r} is not present in the verified official rules catalog."
                state.pending_clarifications = []
                state.clarification_questions = []
                return [], unsupported_notice

        # Handle ambiguous PMAY before performing eligibility verdict or retrieval.
        if active_scheme == UNRESOLVED_PMAY_SCHEME or (
            understanding.has_ambiguous_pmay and active_scheme == UNRESOLVED_PMAY_SCHEME
        ):
            missing = ["pmay_rural_vs_urban_scope"]
            questions = self.format_clarification_questions(missing, state.preferred_language)
            state.pending_clarifications = missing
            state.clarification_questions = questions
            if state.turn_history:
                state.turn_history[-1].clarifications_asked = list(missing)
            return questions, unsupported_notice

        # Do NOT generate applicant clarification questions for ordinary factual queries!
        if effective_intent in _FACTUAL_INTENTS:
            state.pending_clarifications = []
            state.clarification_questions = []
            return [], unsupported_notice

        if (
            effective_intent == QueryIntent.ELIGIBILITY
            and assessment is not None
            and assessment.outcome == EligibilityOutcome.NEED_MORE_INFORMATION
        ):
            already_populated = set(state.applicant_profile.populated_fields())
            needed = [f for f in assessment.missing_applicant_fields if f not in already_populated]
            # Also ask cadence ONLY if user provided an income amount with UNKNOWN cadence
            # for a scheme/case where income ambiguity might matter (or note period uncertainty).
            if (
                state.applicant_profile.income_amount is not None
                and state.applicant_profile.income_cadence == IncomeCadence.UNKNOWN
                and "income_cadence" not in needed
                and active_scheme == "PMAY-G"
            ):
                needed.append("income_cadence")

            questions = self.format_clarification_questions(needed, state.preferred_language)
            state.pending_clarifications = needed
            state.clarification_questions = questions
            if state.turn_history:
                state.turn_history[-1].clarifications_asked = list(needed)
            return questions, unsupported_notice

        state.pending_clarifications = []
        state.clarification_questions = []
        return [], unsupported_notice
