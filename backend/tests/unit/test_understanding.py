"""Offline tests for Milestone 6 Query Understanding and Applicant Profiling."""

from __future__ import annotations

import json

import httpx
from app.reasoning.ollama_client import OllamaClient
from app.understanding import (
    IncomeCadence,
    LandUnit,
    QueryIntent,
    QueryUnderstander,
    ResidenceType,
    extract_applicant_profile,
)


def test_multilingual_language_and_intent_classification() -> None:
    u = QueryUnderstander()

    r_gen = u.understand("What is Pradhan Mantri Mudra Yojana?")
    assert r_gen.language == "en"
    assert r_gen.intent == QueryIntent.GENERAL_INFO
    assert r_gen.canonical_schemes == ["PM Mudra Yojana"]

    r_ben = u.understand("पीएम किसान योजना में कितना पैसा मिलता है?")
    assert r_ben.language == "hi"
    assert r_ben.intent == QueryIntent.BENEFITS
    assert r_ben.canonical_schemes == ["PM-Kisan"]
    assert r_ben.original_text == "पीएम किसान योजना में कितना पैसा मिलता है?"

    r_elig = u.understand("Kya meri 7 saal ki beti ke liye SSY account mil sakta hai?")
    assert r_elig.language == "hinglish"
    assert r_elig.intent == QueryIntent.ELIGIBILITY
    assert r_elig.canonical_schemes == ["Sukanya Samriddhi Yojana"]

    r_proc = u.understand("How to apply online for PMAY-G?")
    assert r_proc.intent == QueryIntent.APPLICATION_PROCEDURE
    assert r_proc.canonical_schemes == ["PMAY-G"]

    r_docs = u.understand("Which documents are required for Sukanya Samriddhi Yojana?")
    assert r_docs.intent == QueryIntent.REQUIRED_DOCUMENTS

    r_cmp = u.understand("Compare PM-Kisan and Ayushman Bharat benefits.")
    assert r_cmp.intent == QueryIntent.SCHEME_COMPARISON
    assert r_cmp.has_multiple_schemes is True
    assert set(r_cmp.canonical_schemes) == {"PM-Kisan", "Ayushman Bharat"}

    r_ambig = u.understand("help")
    assert r_ambig.intent == QueryIntent.UNSUPPORTED_OR_AMBIGUOUS


def test_explicit_vs_ambiguous_pmay_and_unsupported_schemes() -> None:
    u = QueryUnderstander()

    rural = u.understand("Am I eligible for PMAY-Gramin housing?")
    assert rural.canonical_schemes == ["PMAY-G"]
    assert rural.has_ambiguous_pmay is False

    urban = u.understand("Am I eligible for PMAY-Urban scheme?")
    assert urban.canonical_schemes == ["PMAY-U"]
    assert urban.unsupported_schemes == ["PMAY-U"]

    generic = u.understand("क्या मुझे प्रधानमंत्री आवास योजना मिलेगी?")
    assert generic.has_ambiguous_pmay is True
    assert generic.canonical_schemes == ["PMAY-AMBIGUOUS"]

    external = u.understand("Am I eligible for Laadli Behna Yojana?")
    assert external.intent == QueryIntent.UNSUPPORTED_OR_AMBIGUOUS
    assert "Laadli Behna Yojana" in external.unsupported_schemes


def test_llm_fallback_never_overrides_greeting_or_invalid_output() -> None:
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        # Simulate misbehaving LLM claiming unsupported text is invalid JSON or eligibility
        body = json.loads(request.content.decode("utf-8"))
        prompt = body.get("prompt", "")
        if "broken" in prompt:
            return httpx.Response(200, json={"response": "not json"})
        return httpx.Response(200, json={"response": '{"intent": "benefits"}'})

    client = OllamaClient(transport=httpx.MockTransport(_mock_handler))
    try:
        u = QueryUnderstander(llm_client=client)
        # Greeting must stay UNSUPPORTED_OR_AMBIGUOUS deterministically without calling/trusting LLM
        greeting = u.understand("hello")
        assert greeting.intent == QueryIntent.UNSUPPORTED_OR_AMBIGUOUS
        assert greeting.intent_source == "deterministic_rules"

        # Broken LLM fallback degrades safely to UNSUPPORTED_OR_AMBIGUOUS
        broken = u.understand("broken unknown utterance without keywords")
        assert broken.intent == QueryIntent.UNSUPPORTED_OR_AMBIGUOUS
    finally:
        client.close()


def test_applicant_profile_unknown_income_period_and_unit_normalization() -> None:
    # Unstated cadence -> NEVER invent monthly or annual
    p_unknown, _, _ = extract_applicant_profile("Meri income ₹1,00,000 hai.")
    assert p_unknown.income_amount == 100000.0
    assert p_unknown.income_cadence == IncomeCadence.UNKNOWN
    assert p_unknown.income_monthly_inr is None
    assert p_unknown.income_annual_inr is None
    assert "income_amount" in p_unknown.provenance

    # Explicit monthly -> derives annual consistently
    p_month, _, _ = extract_applicant_profile("My income is Rs 12,000 per month.")
    assert p_month.income_cadence == IncomeCadence.MONTHLY
    assert p_month.income_monthly_inr == 12000.0
    assert p_month.income_annual_inr == 144000.0

    # Explicit annual
    p_year, _, _ = extract_applicant_profile("Annual income ₹90,000 per year.")
    assert p_year.income_cadence == IncomeCadence.ANNUAL
    assert p_year.income_annual_inr == 90000.0

    # Land unit normalization: acres convert cleanly, bigha does NOT guess region conversion
    p_acre, _, _ = extract_applicant_profile("I own 2.5 acres of cultivable land.")
    assert p_acre.landholding_value == 2.5
    assert p_acre.landholding_unit == LandUnit.ACRE
    assert p_acre.landholding_hectares == round(2.5 * 0.40468564224, 6)
    assert p_acre.owns_cultivable_land is True

    p_bigha, _, _ = extract_applicant_profile("Mere paas 3 bigha zameen hai.")
    assert p_bigha.landholding_value == 3.0
    assert p_bigha.landholding_unit == LandUnit.BIGHA
    assert p_bigha.landholding_hectares is None


def test_profile_distinguishes_zero_and_false_and_ignores_sensitive_ids() -> None:
    p_zero, _, _ = extract_applicant_profile(
        "I own 0 hectares and have 0 existing Sukanya Samriddhi accounts. I do not pay income tax and am not a govt employee."
    )
    assert p_zero.landholding_value == 0.0
    assert p_zero.owns_cultivable_land is False
    assert p_zero.existing_ssy_accounts_in_family == 0
    assert p_zero.pays_income_tax is False
    assert p_zero.is_govt_employee is False
    assert "landholding_value" in p_zero.populated_fields()
    assert "pays_income_tax" in p_zero.populated_fields()

    p_hg, _, _ = extract_applicant_profile(
        "Meri 7 saal ki beti hai aur parivar mein 0 Sukanya accounts hain."
    )
    assert p_hg.is_girl_child is True
    assert p_hg.girl_child_age == 7
    assert p_hg.existing_ssy_accounts_in_family == 0

    p_priv, _, warnings = extract_applicant_profile(
        "My Aadhaar number is 1234 5678 9012 and age is 72 years."
    )
    assert p_priv.age == 72
    assert p_priv.is_senior_citizen_70_plus is True
    assert warnings
    # Sensitive summary never exposes numbers or PII tokens
    safe = p_priv.to_safe_log_summary()
    assert "1234" not in str(safe)
    assert ResidenceType.UNKNOWN.value == safe["residence_type"]


def test_profile_extractor_handles_punctuation_after_financial_keywords() -> None:
    """Comma/punctuation immediately following financial keywords must not fail numeric scaling."""
    for text in (
        "Under Mudra loan, what is the collateral requirement?",
        "Sukanya deposit, income, and pension, what are the rules?",
        "मुद्रा ऋण, क्या बिना गारंटी लोन मिलता है?",
    ):
        prof, _, _ = extract_applicant_profile(text)
        assert prof.loan_amount_inr is None
        assert prof.deposit_amount_fy_inr is None
        assert prof.monthly_pension_inr is None
