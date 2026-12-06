"""Offline unit tests for verified eligibility rules and DeterministicEligibilityEngine."""

from __future__ import annotations

from app.eligibility import (
    DeterministicEligibilityEngine,
    EligibilityOutcome,
    RuleEvaluationStatus,
    load_eligibility_catalog,
)
from app.ingestion.manifest import load_corpus_manifest
from app.reasoning.models import (
    ClaimGateResult,
    ClaimImportance,
    ClaimStatus,
    ClaimType,
    ConflictRecord,
    ConflictType,
    DecompositionResult,
    DecompositionStatus,
    GateDecision,
    OverallSufficiency,
    ReasoningResult,
    make_claim_id,
    make_conflict_id,
    make_question_id,
)
from app.understanding.models import ApplicantProfile, ResidenceType


def test_every_encoded_rule_matches_manifest_document_provenance() -> None:
    manifest = load_corpus_manifest()
    doc_ids = {doc.doc_id for doc in manifest.documents}
    catalog = load_eligibility_catalog()

    assert len(catalog.schemes) == 5
    for scheme_set in catalog.schemes:
        assert scheme_set.rules
        for rule in scheme_set.rules:
            assert rule.source_doc_id in doc_ids
            assert rule.page_number >= 1
            assert len(rule.exact_supporting_text) >= 15
            assert rule.citation.startswith(f"[{scheme_set.scheme_id}]")


def test_sukanya_samriddhi_boundary_conditions_and_twins_proviso() -> None:
    engine = DeterministicEligibilityEngine()

    # Girl child age 9 (< 10), 1 existing account -> ELIGIBLE
    p_eligible = ApplicantProfile(
        is_girl_child=True,
        girl_child_age=9,
        existing_ssy_accounts_in_family=1,
    )
    res_ok = engine.evaluate("Sukanya Samriddhi Yojana", p_eligible)
    assert res_ok.outcome == EligibilityOutcome.ELIGIBLE
    assert "ssy_inc_age_under_10" in res_ok.passed_rules
    assert any("ssy_rules_2019_consolidated.pdf (Page 1)" in c for c in res_ok.citations)

    # Boundary age == 10 -> NOT_ELIGIBLE ("has not attained the age of ten years")
    p_age10 = ApplicantProfile(
        is_girl_child=True,
        girl_child_age=10,
        existing_ssy_accounts_in_family=0,
    )
    res_age10 = engine.evaluate("SSY", p_age10)
    assert res_age10.outcome == EligibilityOutcome.NOT_ELIGIBLE
    assert "ssy_inc_age_under_10" in res_age10.failed_rules

    # 2 existing accounts without twins proviso -> NOT_ELIGIBLE; with twins proviso -> ELIGIBLE
    p_two = ApplicantProfile(
        is_girl_child=True,
        girl_child_age=5,
        existing_ssy_accounts_in_family=2,
        is_multiple_birth_first_two_orders=False,
    )
    assert (
        engine.evaluate("Sukanya Samriddhi Yojana", p_two).outcome
        == EligibilityOutcome.NOT_ELIGIBLE
    )

    p_twins = p_two.model_copy(update={"is_multiple_birth_first_two_orders": True})
    assert (
        engine.evaluate("Sukanya Samriddhi Yojana", p_twins).outcome == EligibilityOutcome.ELIGIBLE
    )

    # Account deposit ceiling check (> 1,50,000 fails account rule cleanly)
    p_over_dep = p_eligible.model_copy(update={"deposit_amount_fy_inr": 200000.0})
    assert (
        engine.evaluate("Sukanya Samriddhi Yojana", p_over_dep).outcome
        == EligibilityOutcome.NOT_ELIGIBLE
    )


def test_pm_kisan_inclusion_exclusions_and_mts_exemption() -> None:
    engine = DeterministicEligibilityEngine()

    base_clean = ApplicantProfile(
        owns_cultivable_land=True,
        is_institutional_landholder=False,
        holds_constitutional_post=False,
        is_govt_employee=False,
        pays_income_tax=False,
        is_registered_professional=False,
        is_nri=False,
    )
    res_ok = engine.evaluate("PM-Kisan", base_clean)
    assert res_ok.outcome == EligibilityOutcome.ELIGIBLE
    assert "[PM-Kisan] pmkisan_operational_guidelines_2020.pdf (Page 2)" in res_ok.citations

    # Income tax payer -> immediate NOT_ELIGIBLE
    taxpayer = base_clean.model_copy(update={"pays_income_tax": True})
    res_tax = engine.evaluate("PM Kisan Samman Nidhi", taxpayer)
    assert res_tax.outcome == EligibilityOutcome.NOT_ELIGIBLE
    assert "pmk_exc_income_tax" in res_tax.failed_rules

    # Pension >= 10,000 fails unless MTS/Group D exempt
    pensioner = base_clean.model_copy(update={"monthly_pension_inr": 12000.0})
    assert engine.evaluate("PM-Kisan", pensioner).outcome == EligibilityOutcome.NOT_ELIGIBLE
    mts_pensioner = pensioner.model_copy(update={"is_mts_or_group_d_employee": True})
    assert engine.evaluate("PM-Kisan", mts_pensioner).outcome == EligibilityOutcome.ELIGIBLE

    # Missing exclusion fields -> NEED_MORE_INFORMATION
    partial = ApplicantProfile(owns_cultivable_land=True)
    res_missing = engine.evaluate("PM-Kisan", partial)
    assert res_missing.outcome == EligibilityOutcome.NEED_MORE_INFORMATION
    assert "pays_income_tax" in res_missing.missing_applicant_fields


def test_ayushman_bharat_dual_track_and_mudra_borrower_vs_pli_separation() -> None:
    engine = DeterministicEligibilityEngine()

    # Age 72 triggers Vay Vandana universal track -> ELIGIBLE
    senior = ApplicantProfile(age=72)
    res_72 = engine.evaluate("PM-JAY", senior)
    assert res_72.outcome == EligibilityOutcome.ELIGIBLE
    assert "[Ayushman Bharat] pmjay_rs_q1711_2024.pdf (Page 1)" in res_72.citations

    # Age 40 uses SECC-2011 BIS track: False -> NOT_ELIGIBLE; True -> INSUFFICIENT_EVIDENCE
    adult_no_secc = ApplicantProfile(age=40, secc_deprivation_or_occupational_match=False)
    assert (
        engine.evaluate("Ayushman Bharat", adult_no_secc).outcome == EligibilityOutcome.NOT_ELIGIBLE
    )

    adult_with_secc = ApplicantProfile(age=40, secc_deprivation_or_occupational_match=True)
    assert (
        engine.evaluate("Ayushman Bharat", adult_with_secc).outcome
        == EligibilityOutcome.INSUFFICIENT_EVIDENCE
    )

    # MUDRA: Tarun Plus (15 lakh) without repaid Tarun -> NOT_ELIGIBLE
    tarun_fail = ApplicantProfile(
        is_non_corporate_enterprise=True,
        loan_amount_inr=1_500_000.0,
        previous_tarun_loan_repaid=False,
    )
    res_tp_fail = engine.evaluate("PMMY", tarun_fail)
    assert res_tp_fail.outcome == EligibilityOutcome.NOT_ELIGIBLE
    assert "pmmy_inc_tarun_plus_prior_repaid" in res_tp_fail.failed_rules

    # MUDRA: valid borrower scope still requires bank appraisal -> never unsupported ELIGIBLE
    mudra_partial = ApplicantProfile(
        is_non_corporate_enterprise=True,
        loan_amount_inr=500_000.0,
    )
    res_mudra = engine.evaluate("PM Mudra Yojana", mudra_partial)
    assert res_mudra.outcome == EligibilityOutcome.INSUFFICIENT_EVIDENCE
    assert all(r.category != "institutional_pli" for r in res_mudra.rule_evaluations)


def test_pmay_g_prevents_unsupported_eligible_when_2022_rules_modified() -> None:
    engine = DeterministicEligibilityEngine()

    # Explicit urban household fails rural PMAY-G -> NOT_ELIGIBLE
    urban = ApplicantProfile(residence_type=ResidenceType.URBAN, has_pucca_house=False)
    res_urb = engine.evaluate("PMAY-G", urban)
    assert res_urb.outcome == EligibilityOutcome.NOT_ELIGIBLE
    assert "pmayg_inc_rural_residence" in res_urb.failed_rules

    # Rural + no pucca house passes positive checks, yet 2024 modified exclusion matrix unverified
    # -> MUST return INSUFFICIENT_EVIDENCE rather than unsupported ELIGIBLE!
    rural_kutcha = ApplicantProfile(residence_type=ResidenceType.RURAL, has_pucca_house=False)
    res_rur = engine.evaluate("PMAY-G", rural_kutcha)
    assert res_rur.outcome == EligibilityOutcome.INSUFFICIENT_EVIDENCE
    assert "pmayg_exc_modified_2024_awaas_exclusions" in res_rur.unverified_rules
    assert any(r.status == RuleEvaluationStatus.UNVERIFIED for r in res_rur.rule_evaluations)


def test_reasoning_conflicts_and_missing_docs_block_eligible() -> None:
    engine = DeterministicEligibilityEngine()
    profile = ApplicantProfile(
        is_girl_child=True,
        girl_child_age=6,
        existing_ssy_accounts_in_family=0,
    )
    qid = make_question_id("ssy-conflict-test")
    cid = make_claim_id(qid, 0)
    conflict = ConflictRecord(
        conflict_id=make_conflict_id(cid, "ev_a", "ev_b"),
        claim_id=cid,
        evidence_a_id="ev_a",
        evidence_b_id="ev_b",
        conflict_type=ConflictType.VALUE_DISAGREEMENT,
        description="Conflicting age threshold cited in test fixture.",
        resolved=False,
    )
    reasoning_conflict = ReasoningResult(
        question_id=qid,
        original_question="Is my 6 year old eligible?",
        language="en",
        decomposition=DecompositionResult(
            question_id=qid,
            original_question="Is my 6 year old eligible?",
            language="en",
            status=DecompositionStatus.SUCCESS,
            prompt_version="v3",
        ),
        gate_decision=GateDecision(
            per_claim=[
                ClaimGateResult(
                    claim_id=cid,
                    claim_type=ClaimType.VERIFICATION,
                    importance=ClaimImportance.CORE,
                    status=ClaimStatus.CONFLICT,
                )
            ],
            overall=OverallSufficiency.CONFLICT,
            conflicting_core_claims=[cid],
            missing_core_claims=[],
        ),
        conflicts=[conflict],
        validation_passed=True,
    )
    res = engine.evaluate("SSY", profile, reasoning_result=reasoning_conflict)
    assert res.outcome == EligibilityOutcome.INSUFFICIENT_EVIDENCE
    assert res.document_conflicts == ["Conflicting age threshold cited in test fixture."]
    assert res.missing_documentary_claims == []
