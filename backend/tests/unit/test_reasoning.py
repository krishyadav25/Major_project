"""Unit tests for Milestone 4A: Deterministic Claim-Level Reasoning Foundation.

All passages and claims in these tests are synthetic and self-contained.
No LLM/Ollama calls, network calls, or real scheme rules are used.

Covers:
1. Model validation, immutable identifiers, and JSON serialization.
2. Deterministic IDs and source/claim cross-references.
3. Valid and fabricated citation spans across labels.
4. Rejection of invalid and non-finite confidence values (NaN, +/-inf, out-of-bounds).
5. Missing evidence IDs and missing chunk IDs.
6. Mismatched claim IDs and chunk IDs.
7. SUPPORTS / CONTRADICTS / NEUTRAL / ERROR handling and separation.
8. Threshold boundary conditions and invalid threshold configurations.
9. Mixed valid supporting evidence with verifier errors / invalid evidence.
10. Genuine contradictions (direct opposition, same-attribute value conflicts, dates).
11. Non-contradictory numerical differences (attributes, annual vs installment, categories).
12. MISSING_INFO separation from documentary evidence gaps.
13. Core versus peripheral claim evaluation.
14. Deterministic, permutation-invariant ordering.
15. Empty evidence and empty claim collections.
"""

import math
import random

import pytest
from app.reasoning import (
    Claim,
    ClaimImportance,
    ClaimStatus,
    ClaimType,
    ConflictDetector,
    ConflictRecord,
    ConflictType,
    DecompositionResult,
    EvidenceUnit,
    EvidenceValidator,
    GateDecision,
    OverallSufficiency,
    ReasoningResult,
    RetrievedChunk,
    SufficiencyGate,
    VerificationLabel,
    VerificationResult,
    make_claim_id,
    make_conflict_id,
    make_evidence_id,
    make_question_id,
)
from pydantic import ValidationError

# ==============================================================================
# Synthetic Test Fixtures
# ==============================================================================


def _make_chunk(
    chunk_id: str = "scheme_a::chunk::0001",
    doc_id: str = "scheme_a",
    filename: str = "scheme_a_rules.pdf",
    page_number: int = 1,
    passage_text: str = (
        "Synthetic Scheme A provides ₹6,000 per year in three equal instalments of ₹2,000. "
        "Eligible applicants must hold up to 2 hectares of land."
    ),
    scheme_name: str = "Scheme-A",
    effective_date: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        filename=filename,
        page_number=page_number,
        scheme_name=scheme_name,
        passage_text=passage_text,
        source_citation=f"[{scheme_name}] {filename} (Page {page_number})",
        retrieval_score=0.032,
        retrieval_round=0,
        effective_date=effective_date,
    )


def _make_claim(
    claim_id: str = "q123::claim::00",
    claim_type: ClaimType = ClaimType.FACTUAL,
    importance: ClaimImportance = ClaimImportance.CORE,
    text: str = "Scheme A provides annual support of ₹6,000.",
    search_query: str | None = "Scheme A annual support amount",
) -> Claim:
    return Claim(
        claim_id=claim_id,
        claim_type=claim_type,
        importance=importance,
        text=text,
        original_text=text,
        original_language="en",
        search_query=None if claim_type == ClaimType.MISSING_INFO else search_query,
        scheme_name="Scheme-A",
        source_phrase="how much money in Scheme A",
    )


def _make_evidence(
    claim_id: str = "q123::claim::00",
    chunk: RetrievedChunk | None = None,
) -> EvidenceUnit:
    target_chunk = chunk or _make_chunk()
    return EvidenceUnit(
        evidence_id=make_evidence_id(claim_id, target_chunk.chunk_id),
        claim_id=claim_id,
        chunk_id=target_chunk.chunk_id,
        relevant_span=target_chunk.passage_text,
        retrieval_round=0,
    )


def _make_verification(
    claim_id: str = "q123::claim::00",
    evidence: EvidenceUnit | None = None,
    chunk_id: str | None = None,
    label: VerificationLabel = VerificationLabel.SUPPORTS,
    confidence: float = 0.85,
    cited_span: str = "provides ₹6,000 per year",
    reasoning: str = "Passage directly states the annual benefit.",
    is_valid: bool = False,
) -> VerificationResult:
    ev_id = (
        evidence.evidence_id if evidence else make_evidence_id(claim_id, "scheme_a::chunk::0001")
    )
    chk_id = chunk_id or (evidence.chunk_id if evidence else "scheme_a::chunk::0001")
    return VerificationResult(
        claim_id=claim_id,
        evidence_id=ev_id,
        chunk_id=chk_id,
        label=label,
        confidence=confidence,
        cited_span=cited_span,
        reasoning=reasoning,
        verification_model="qwen2.5:7b-instruct",
        verification_latency_ms=120.0,
        is_valid=is_valid,
    )


# ==============================================================================
# 1. Model Validation, Immutability & JSON Serialization
# ==============================================================================


def test_models_json_roundtrip():
    qid = make_question_id("Does Scheme A give ₹6,000 per year?")
    claim = _make_claim(claim_id=make_claim_id(qid, 0))
    decomp = DecompositionResult(
        question_id=qid,
        original_question="Does Scheme A give ₹6,000 per year?",
        language="en",
        claims=[claim],
        decomposition_model="qwen2.5:7b-instruct",
        decomposition_latency_ms=45.5,
        prompt_version="v1",
    )
    assert decomp.factual_count == 1
    assert decomp.verification_count == 0
    assert decomp.missing_info_count == 0

    chunk = _make_chunk()
    eu = _make_evidence(claim_id=claim.claim_id, chunk=chunk)
    vr = _make_verification(claim_id=claim.claim_id, evidence=eu, is_valid=True)

    gate = SufficiencyGate(threshold=0.6)
    decision = gate.evaluate(
        claims=[claim],
        verifications=[vr],
        conflicts=[],
        round=0,
        chunk_store={chunk.chunk_id: chunk},
    )

    result = ReasoningResult(
        question_id=qid,
        original_question=decomp.original_question,
        language="en",
        decomposition=decomp,
        chunk_store={chunk.chunk_id: chunk},
        evidence_units=[eu],
        verifications=[vr],
        conflicts=[],
        gate_decision=decision,
        total_retrieval_rounds=1,
        total_retrieval_calls=1,
        total_chunks_retrieved=1,
        total_verified_pairs=1,
        reasoning_latency_ms=200.0,
        unverified_claims=[],
        missing_info_claims=[],
        all_citations=[chunk.source_citation],
        validation_passed=True,
    )

    serialized = result.model_dump_json()
    restored = ReasoningResult.model_validate_json(serialized)
    assert restored == result
    assert restored.gate_decision.overall == OverallSufficiency.SUFFICIENT


def test_immutable_identifiers_cannot_be_mutated():
    claim = _make_claim()
    chunk = _make_chunk()
    eu = _make_evidence(claim_id=claim.claim_id, chunk=chunk)
    vr = _make_verification(claim_id=claim.claim_id, evidence=eu)

    with pytest.raises(ValidationError):
        claim.claim_id = "tampered"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        chunk.chunk_id = "tampered"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        chunk.doc_id = "tampered"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        eu.evidence_id = "tampered"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        vr.claim_id = "tampered"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        vr.evidence_id = "tampered"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        vr.chunk_id = "tampered"  # type: ignore[misc]


def test_decomposition_rejects_mismatched_counts_and_exceeding_max_claims():
    qid = make_question_id("test question")
    claims = [_make_claim(claim_id=make_claim_id(qid, i)) for i in range(7)]
    with pytest.raises(ValidationError):
        DecompositionResult(
            question_id=qid,
            original_question="test question",
            language="en",
            claims=claims,
        )

    with pytest.raises(ValidationError):
        DecompositionResult(
            question_id=qid,
            original_question="test question",
            language="en",
            claims=[claims[0]],
            factual_count=2,
            verification_count=0,
            missing_info_count=0,
        )


def test_missing_info_claim_rejects_non_empty_search_query():
    with pytest.raises(ValidationError):
        Claim(
            claim_id="q1::claim::00",
            claim_type=ClaimType.MISSING_INFO,
            importance=ClaimImportance.CORE,
            text="Applicant landholding is not stated.",
            original_text="Applicant landholding is not stated.",
            original_language="en",
            search_query="landholding rule",
        )


# ==============================================================================
# 2. Deterministic IDs & Source/Claim References
# ==============================================================================


def test_deterministic_ids_and_order_invariant_conflict_id():
    q1 = make_question_id("  What is Scheme A? ")
    q2 = make_question_id("What is Scheme A?")
    assert q1 == q2

    c_id = make_claim_id(q1, 0)
    assert c_id == f"{q1}::claim::00"

    e1 = make_evidence_id(c_id, "doc1::chunk::0001")
    e2 = make_evidence_id(c_id, "doc1::chunk::0002")
    assert e1 != e2
    assert e1 == make_evidence_id(c_id, "doc1::chunk::0001")

    assert make_conflict_id(c_id, e1, e2) == make_conflict_id(c_id, e2, e1)


# ==============================================================================
# 3 & 4 & 5 & 6. EvidenceValidator Integrity & Confidence Rejection Tests
# ==============================================================================


def test_validator_accepts_exact_citation_span():
    chunk = _make_chunk()
    eu = _make_evidence(chunk=chunk)
    vr = _make_verification(evidence=eu, cited_span="₹6,000 per year")

    validator = EvidenceValidator({chunk.chunk_id: chunk})
    checked = validator.validate(vr, {eu.evidence_id: eu})
    assert checked.is_valid is True
    assert checked.validation_errors == []


def test_validator_rejects_fabricated_citation_span():
    chunk = _make_chunk()
    eu = _make_evidence(chunk=chunk)
    vr = _make_verification(
        evidence=eu,
        cited_span="Scheme A provides ₹12,000 per year",  # Fabricated
    )

    validator = EvidenceValidator({chunk.chunk_id: chunk})
    checked = validator.validate(vr, {eu.evidence_id: eu})
    assert checked.is_valid is False
    assert any("cited_span not found" in err for err in checked.validation_errors)


def test_validator_rejects_empty_span_or_missing_reasoning_for_assertive_labels():
    chunk = _make_chunk()
    eu = _make_evidence(chunk=chunk)
    validator = EvidenceValidator({chunk.chunk_id: chunk})

    empty_span_vr = _make_verification(evidence=eu, cited_span="   ")
    checked_span = validator.validate(empty_span_vr, {eu.evidence_id: eu})
    assert checked_span.is_valid is False
    assert any("cited_span must not be empty" in err for err in checked_span.validation_errors)

    empty_reason_vr = _make_verification(evidence=eu, cited_span="₹6,000 per year", reasoning="")
    checked_reason = validator.validate(empty_reason_vr, {eu.evidence_id: eu})
    assert checked_reason.is_valid is False
    assert any("reasoning must not be empty" in err for err in checked_reason.validation_errors)


def test_validator_allows_empty_reasoning_and_empty_span_for_neutral_but_checks_nonempty_span():
    chunk = _make_chunk()
    eu = _make_evidence(chunk=chunk)
    validator = EvidenceValidator({chunk.chunk_id: chunk})

    neutral_ok = _make_verification(
        evidence=eu,
        label=VerificationLabel.NEUTRAL,
        confidence=0.7,
        cited_span="",
        reasoning="",
    )
    assert validator.validate(neutral_ok, {eu.evidence_id: eu}).is_valid is True

    neutral_fabricated_span = _make_verification(
        evidence=eu,
        label=VerificationLabel.NEUTRAL,
        confidence=0.7,
        cited_span="hallucinated span not in passage",
        reasoning="",
    )
    checked_bad = validator.validate(neutral_fabricated_span, {eu.evidence_id: eu})
    assert checked_bad.is_valid is False
    assert any("cited_span not found" in err for err in checked_bad.validation_errors)


@pytest.mark.parametrize(
    "bad_confidence",
    [-0.01, 1.01, 1.5, float("nan"), float("inf"), float("-inf"), True, False],
)
def test_confidence_rejected_by_model_and_validator_without_clamping(bad_confidence):
    # 1. Model-level rejection at construction time.
    with pytest.raises(ValidationError):
        VerificationResult(
            claim_id="q123::claim::00",
            evidence_id="q123::claim::00::ev::12345678",
            chunk_id="scheme_a::chunk::0001",
            label=VerificationLabel.SUPPORTS,
            confidence=bad_confidence,
            cited_span="₹6,000 per year",
            reasoning="test",
        )

    # 2. Validator rejection on unvalidated instances (e.g. model_construct), without clamping.
    chunk = _make_chunk()
    eu = _make_evidence(chunk=chunk)
    unvalidated = VerificationResult.model_construct(
        claim_id="q123::claim::00",
        evidence_id=eu.evidence_id,
        chunk_id=chunk.chunk_id,
        label=VerificationLabel.SUPPORTS,
        confidence=bad_confidence,
        cited_span="₹6,000 per year",
        reasoning="test",
        verification_model="test",
        verification_latency_ms=10.0,
        is_valid=False,
        validation_errors=[],
    )
    validator = EvidenceValidator({chunk.chunk_id: chunk})
    checked = validator.validate(unvalidated, {eu.evidence_id: eu})
    assert checked.is_valid is False
    assert any("invalid confidence value" in err for err in checked.validation_errors)
    # Confirm confidence was NOT clamped to 0.0 or 1.0.
    if isinstance(bad_confidence, float) and math.isnan(bad_confidence):
        assert math.isnan(checked.confidence)
    else:
        assert checked.confidence == bad_confidence


def test_validator_rejects_missing_evidence_and_chunk_ids_and_mismatched_ownership():
    chunk = _make_chunk()
    eu = _make_evidence(claim_id="q123::claim::00", chunk=chunk)
    validator = EvidenceValidator({chunk.chunk_id: chunk})

    # Missing evidence_id
    missing_ev = _make_verification(
        claim_id="q123::claim::00",
        chunk_id=chunk.chunk_id,
        cited_span="₹6,000 per year",
    )
    missing_ev = missing_ev.model_copy(update={"evidence_id": "nonexistent::ev::0000"})
    checked_missing_ev = validator.validate(missing_ev, {eu.evidence_id: eu})
    assert checked_missing_ev.is_valid is False
    assert any("evidence_id not found" in e for e in checked_missing_ev.validation_errors)

    # Missing chunk_id in chunk_store
    missing_chk = VerificationResult(
        claim_id="q123::claim::00",
        evidence_id=eu.evidence_id,
        chunk_id="missing::chunk::9999",
        label=VerificationLabel.SUPPORTS,
        confidence=0.9,
        cited_span="anything",
        reasoning="test",
    )
    checked_missing_chk = validator.validate(missing_chk, {eu.evidence_id: eu})
    assert checked_missing_chk.is_valid is False
    assert any("chunk_id not found" in e for e in checked_missing_chk.validation_errors)
    assert any("chunk_id mismatch" in e for e in checked_missing_chk.validation_errors)

    # Mismatched claim_id between verification and evidence_unit
    wrong_claim = VerificationResult(
        claim_id="q123::claim::01",
        evidence_id=eu.evidence_id,
        chunk_id=chunk.chunk_id,
        label=VerificationLabel.SUPPORTS,
        confidence=0.9,
        cited_span="₹6,000 per year",
        reasoning="test",
    )
    checked_wrong_claim = validator.validate(wrong_claim, {eu.evidence_id: eu})
    assert checked_wrong_claim.is_valid is False
    assert any("claim_id mismatch" in e for e in checked_wrong_claim.validation_errors)


def test_validator_keeps_error_invalid_and_separable_from_neutral():
    chunk = _make_chunk()
    eu = _make_evidence(chunk=chunk)
    validator = EvidenceValidator({chunk.chunk_id: chunk})

    err_vr = _make_verification(
        evidence=eu,
        label=VerificationLabel.ERROR,
        confidence=0.0,
        cited_span="",
        reasoning="Ollama HTTP 500 timeout",
        is_valid=True,  # Even if mistakenly initialized True, validator forces False.
    )
    checked = validator.validate(err_vr, {eu.evidence_id: eu})
    assert checked.is_valid is False
    assert checked.validation_errors == []  # No structural/citation error; verifier failed.


# ==============================================================================
# 7, 8, 9. Gate Decisions: Labels, Threshold Boundaries & Mixed Valid + Error
# ==============================================================================


def test_gate_invalid_threshold_and_round_rejected():
    for bad in (-0.1, 1.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            SufficiencyGate(threshold=bad)  # type: ignore[arg-type]

    gate = SufficiencyGate(threshold=0.6)
    with pytest.raises(ValueError):
        gate.evaluate(claims=[], verifications=[], conflicts=[], round=2)
    with pytest.raises(ValueError):
        gate.evaluate(claims=[], verifications=[], conflicts=[], round=True)  # type: ignore[arg-type]


def test_gate_threshold_boundaries():
    chunk = _make_chunk()
    claim = _make_claim()
    eu = _make_evidence(claim_id=claim.claim_id, chunk=chunk)
    gate = SufficiencyGate(threshold=0.6)

    exact = _make_verification(claim_id=claim.claim_id, evidence=eu, confidence=0.6, is_valid=True)
    res_exact = gate.evaluate([claim], [exact], [], chunk_store={chunk.chunk_id: chunk})
    assert res_exact.per_claim[0].status == ClaimStatus.COVERED
    assert res_exact.overall == OverallSufficiency.SUFFICIENT

    just_below = _make_verification(
        claim_id=claim.claim_id, evidence=eu, confidence=0.5999, is_valid=True
    )
    res_below = gate.evaluate([claim], [just_below], [], chunk_store={chunk.chunk_id: chunk})
    assert res_below.per_claim[0].status == ClaimStatus.MISSING
    assert res_below.per_claim[0].status_reason == "below_confidence_threshold"
    assert res_below.overall == OverallSufficiency.INSUFFICIENT


def test_gate_separates_neutral_error_and_invalid_and_preserves_valid_support():
    c1 = _make_chunk(chunk_id="scheme_a::chunk::0001")
    c2 = _make_chunk(
        chunk_id="scheme_a::chunk::0002",
        passage_text="Applicants must submit Aadhaar verification at registration.",
    )
    c3 = _make_chunk(
        chunk_id="scheme_a::chunk::0003",
        passage_text="General background text about portal layout.",
    )
    c4 = _make_chunk(
        chunk_id="scheme_a::chunk::0004",
        passage_text="Another passage that mentions financial aid.",
    )
    chunk_store = {c.chunk_id: c for c in (c1, c2, c3, c4)}
    claim = _make_claim()

    eu1 = _make_evidence(claim.claim_id, c1)
    eu2 = _make_evidence(claim.claim_id, c2)
    eu3 = _make_evidence(claim.claim_id, c3)
    eu4 = _make_evidence(claim.claim_id, c4)

    vr_valid_sup = _make_verification(
        claim_id=claim.claim_id,
        evidence=eu1,
        label=VerificationLabel.SUPPORTS,
        confidence=0.88,
        cited_span="₹6,000 per year",
        is_valid=True,
    )
    vr_error = _make_verification(
        claim_id=claim.claim_id,
        evidence=eu2,
        label=VerificationLabel.ERROR,
        confidence=0.0,
        cited_span="",
        reasoning="LLM timeout",
        is_valid=False,
    )
    vr_neutral = _make_verification(
        claim_id=claim.claim_id,
        evidence=eu3,
        label=VerificationLabel.NEUTRAL,
        confidence=0.75,
        cited_span="",
        reasoning="",
        is_valid=True,
    )
    vr_invalid = _make_verification(
        claim_id=claim.claim_id,
        evidence=eu4,
        label=VerificationLabel.SUPPORTS,
        confidence=0.99,
        cited_span="fabricated span",
        is_valid=False,
    )

    gate = SufficiencyGate(threshold=0.6)
    decision = gate.evaluate(
        claims=[claim],
        verifications=[vr_valid_sup, vr_error, vr_neutral, vr_invalid],
        conflicts=[],
        chunk_store=chunk_store,
    )

    item = decision.per_claim[0]
    assert item.status == ClaimStatus.COVERED
    assert item.supporting_evidence == [eu1.evidence_id]
    assert item.error_evidence == [eu2.evidence_id]
    assert item.neutral_evidence == [eu3.evidence_id]
    assert item.invalid_evidence_count == 1
    assert item.best_citation == c1.source_citation
    assert decision.overall == OverallSufficiency.SUFFICIENT


def test_gate_all_invalid_or_all_error_or_neutral_only_are_missing_with_distinct_reasons():
    chunk = _make_chunk()
    claim = _make_claim()
    eu = _make_evidence(claim.claim_id, chunk)
    gate = SufficiencyGate(threshold=0.6)

    # All invalid SUPPORTS cannot satisfy gate -> MISSING (validation_failure)
    vr_invalid = _make_verification(claim.claim_id, eu, confidence=0.95, is_valid=False)
    d_invalid = gate.evaluate([claim], [vr_invalid], [])
    assert d_invalid.per_claim[0].status == ClaimStatus.MISSING
    assert d_invalid.per_claim[0].status_reason == "validation_failure"
    assert d_invalid.overall == OverallSufficiency.INSUFFICIENT

    # All ERROR -> MISSING (verifier_error)
    vr_err = _make_verification(
        claim.claim_id, eu, label=VerificationLabel.ERROR, confidence=0.0, is_valid=False
    )
    d_err = gate.evaluate([claim], [vr_err], [])
    assert d_err.per_claim[0].status == ClaimStatus.MISSING
    assert d_err.per_claim[0].status_reason == "verifier_error"

    # Only NEUTRAL -> MISSING (neutral_evidence_only)
    vr_neu = _make_verification(
        claim.claim_id,
        eu,
        label=VerificationLabel.NEUTRAL,
        confidence=0.9,
        cited_span="",
        is_valid=True,
    )
    d_neu = gate.evaluate([claim], [vr_neu], [])
    assert d_neu.per_claim[0].status == ClaimStatus.MISSING
    assert d_neu.per_claim[0].status_reason == "neutral_evidence_only"


# ==============================================================================
# 10 & 11. Conflict Detection: True Conflicts vs Non-Contradictory Differences
# ==============================================================================


def test_conflict_detector_flags_direct_contradiction_and_blocks_covered():
    c1 = _make_chunk(
        chunk_id="doc1::chunk::0001",
        doc_id="doc1",
        passage_text="All rural households qualify automatically regardless of tax filing.",
        effective_date="2020-01-01",
    )
    c2 = _make_chunk(
        chunk_id="doc2::chunk::0001",
        doc_id="doc2",
        passage_text="Income tax payers are strictly excluded from receiving benefits.",
        effective_date="2024-06-01",
    )
    chunk_store = {c1.chunk_id: c1, c2.chunk_id: c2}
    claim = _make_claim(text="Income tax payers qualify for Scheme A.")
    eu1 = _make_evidence(claim.claim_id, c1)
    eu2 = _make_evidence(claim.claim_id, c2)

    vr1 = _make_verification(
        claim.claim_id,
        eu1,
        label=VerificationLabel.SUPPORTS,
        confidence=0.85,
        cited_span="All rural households qualify automatically regardless of tax filing.",
        is_valid=True,
    )
    vr2 = _make_verification(
        claim.claim_id,
        eu2,
        label=VerificationLabel.CONTRADICTS,
        confidence=0.92,
        cited_span="Income tax payers are strictly excluded from receiving benefits.",
        is_valid=True,
    )

    detector = ConflictDetector()
    conflicts = detector.detect(claim, [vr1, vr2], chunk_store)
    assert len(conflicts) == 1
    assert conflicts[0].conflict_type == ConflictType.DIRECT_CONTRADICTION
    # Different effective dates must NOT auto-supersede or resolve the conflict.
    assert conflicts[0].resolved is False
    assert "2020-01-01" in conflicts[0].description
    assert "2024-06-01" in conflicts[0].description

    gate = SufficiencyGate(threshold=0.6)
    decision = gate.evaluate([claim], [vr1, vr2], conflicts, chunk_store=chunk_store)
    assert decision.per_claim[0].status == ClaimStatus.CONFLICT
    assert decision.overall == OverallSufficiency.CONFLICT


def test_conflict_detector_flags_same_attribute_value_disagreement():
    c1 = _make_chunk(
        chunk_id="doc1::chunk::0001",
        doc_id="doc1",
        passage_text="Scheme A provides annual benefit of ₹6,000 per year to enrolled beneficiaries.",
    )
    c2 = _make_chunk(
        chunk_id="doc2::chunk::0001",
        doc_id="doc2",
        passage_text="Scheme A provides annual benefit of ₹8,000 per year to enrolled beneficiaries.",
    )
    chunk_store = {c1.chunk_id: c1, c2.chunk_id: c2}
    claim = _make_claim()
    eu1 = _make_evidence(claim.claim_id, c1)
    eu2 = _make_evidence(claim.claim_id, c2)

    vr1 = _make_verification(
        claim.claim_id,
        eu1,
        confidence=0.9,
        cited_span="annual benefit of ₹6,000 per year",
        is_valid=True,
    )
    vr2 = _make_verification(
        claim.claim_id,
        eu2,
        confidence=0.85,
        cited_span="annual benefit of ₹8,000 per year",
        is_valid=True,
    )

    detector = ConflictDetector()
    conflicts = detector.detect(claim, [vr1, vr2], chunk_store)
    assert len(conflicts) == 1
    assert conflicts[0].conflict_type == ConflictType.VALUE_DISAGREEMENT
    assert conflicts[0].resolved is False

    gate = SufficiencyGate(threshold=0.6)
    decision = gate.evaluate([claim], [vr1, vr2], conflicts, chunk_store=chunk_store)
    assert decision.per_claim[0].status == ClaimStatus.CONFLICT
    assert decision.overall == OverallSufficiency.CONFLICT


def test_conflict_detector_ignores_annual_total_vs_installment_and_equivalent_formats():
    c1 = _make_chunk(
        chunk_id="doc1::chunk::0001",
        doc_id="doc1",
        passage_text="Eligible farmers receive ₹6,000 per year under the programme.",
    )
    c2 = _make_chunk(
        chunk_id="doc1::chunk::0002",
        doc_id="doc1",
        passage_text="Assistance of ₹2,000 per instalment is credited in 3 equal instalments.",
    )
    c3 = _make_chunk(
        chunk_id="doc2::chunk::0001",
        doc_id="doc2",
        passage_text="Annual support is Rs. 6000 per year via direct benefit transfer.",
    )
    chunk_store = {c1.chunk_id: c1, c2.chunk_id: c2, c3.chunk_id: c3}
    claim = _make_claim()
    eu1 = _make_evidence(claim.claim_id, c1)
    eu2 = _make_evidence(claim.claim_id, c2)
    eu3 = _make_evidence(claim.claim_id, c3)

    vr1 = _make_verification(
        claim.claim_id, eu1, confidence=0.9, cited_span="₹6,000 per year", is_valid=True
    )
    vr2 = _make_verification(
        claim.claim_id,
        eu2,
        confidence=0.88,
        cited_span="₹2,000 per instalment is credited in 3 equal instalments",
        is_valid=True,
    )
    vr3 = _make_verification(
        claim.claim_id, eu3, confidence=0.87, cited_span="Rs. 6000 per year", is_valid=True
    )

    detector = ConflictDetector()
    conflicts = detector.detect(claim, [vr1, vr2, vr3], chunk_store)
    assert conflicts == []

    decision = SufficiencyGate().evaluate([claim], [vr1, vr2, vr3], conflicts)
    assert decision.per_claim[0].status == ClaimStatus.COVERED


def test_conflict_detector_ignores_different_attributes_and_distinct_categories():
    # Different attributes: landholding (2 ha), income ceiling (₹2,00,000), age (18 years), benefit (₹6,000)
    c_land = _make_chunk(
        chunk_id="doc1::chunk::0001",
        passage_text="Cultivable landholding must not exceed 2 hectares.",
    )
    c_income = _make_chunk(
        chunk_id="doc1::chunk::0002",
        passage_text="Annual household income must be below ₹2,00,000.",
    )
    c_age = _make_chunk(
        chunk_id="doc1::chunk::0003",
        passage_text="Applicant age must be at least 18 years.",
    )
    # Different explicit categories: rural vs urban, plain vs hilly
    c_rural = _make_chunk(
        chunk_id="doc2::chunk::0001",
        passage_text="In plain areas, housing assistance of ₹1.20 lakh is provided.",
    )
    c_hilly = _make_chunk(
        chunk_id="doc2::chunk::0002",
        passage_text="In hilly areas, housing assistance of ₹1.30 lakh is provided.",
    )
    chunk_store = {c.chunk_id: c for c in (c_land, c_income, c_age, c_rural, c_hilly)}
    claim = _make_claim(text="Scheme provides tiered benefits and has eligibility limits.")

    vrs = []
    spans = [
        (c_land, "2 hectares"),
        (c_income, "Annual household income must be below ₹2,00,000"),
        (c_age, "age must be at least 18 years"),
        (c_rural, "In plain areas, housing assistance of ₹1.20 lakh"),
        (c_hilly, "In hilly areas, housing assistance of ₹1.30 lakh"),
    ]
    for ch, span in spans:
        eu = _make_evidence(claim.claim_id, ch)
        vrs.append(
            _make_verification(claim.claim_id, eu, confidence=0.85, cited_span=span, is_valid=True)
        )

    conflicts = ConflictDetector().detect(claim, vrs, chunk_store)
    assert conflicts == []


def test_gate_resolved_conflict_does_not_block_covered():
    chunk = _make_chunk()
    claim = _make_claim()
    eu1 = _make_evidence(claim.claim_id, chunk)
    vr1 = _make_verification(claim.claim_id, eu1, confidence=0.9, is_valid=True)

    resolved_conflict = ConflictRecord(
        conflict_id="q123::claim::00::conflict::abcd1234",
        claim_id=claim.claim_id,
        evidence_a_id=eu1.evidence_id,
        evidence_b_id="q123::claim::00::ev::other",
        conflict_type=ConflictType.CATEGORY_SPECIFIC,
        description="Different rates for plain vs hilly regions.",
        resolved=True,
        resolution="Applies to separate geographic categories.",
    )

    decision = SufficiencyGate().evaluate([claim], [vr1], [resolved_conflict])
    assert decision.per_claim[0].status == ClaimStatus.COVERED
    assert decision.overall == OverallSufficiency.SUFFICIENT


# ==============================================================================
# 12 & 13. MISSING_INFO Separation & Core vs Peripheral Claims
# ==============================================================================


def test_missing_info_stays_separate_from_documentary_gaps():
    qid = make_question_id("Am I eligible for Scheme A?")
    core_rule = _make_claim(
        claim_id=make_claim_id(qid, 0),
        claim_type=ClaimType.VERIFICATION,
        importance=ClaimImportance.CORE,
        text="Beneficiary must hold less than 2 hectares of land.",
        search_query="Scheme A landholding limit",
    )
    missing_applicant_attr = _make_claim(
        claim_id=make_claim_id(qid, 1),
        claim_type=ClaimType.MISSING_INFO,
        importance=ClaimImportance.CORE,
        text="Applicant landholding is not stated in the question.",
        search_query=None,
    )

    chunk = _make_chunk()
    eu = _make_evidence(core_rule.claim_id, chunk)
    vr = _make_verification(
        core_rule.claim_id,
        eu,
        confidence=0.9,
        cited_span="up to 2 hectares of land",
        is_valid=True,
    )

    decision = SufficiencyGate().evaluate(
        claims=[core_rule, missing_applicant_attr],
        verifications=[vr],
        conflicts=[],
        chunk_store={chunk.chunk_id: chunk},
    )

    assert decision.overall == OverallSufficiency.SUFFICIENT
    assert decision.missing_core_claims == []
    assert decision.missing_info_claims == [missing_applicant_attr.claim_id]
    assert decision.total_core == 1
    assert decision.covered_count == 1
    assert decision.per_claim[1].status == ClaimStatus.MISSING
    assert decision.per_claim[1].status_reason == "missing_applicant_information"


def test_core_and_peripheral_claims_evaluated_independently():
    qid = make_question_id("Scheme A amount and online portal?")
    core_claim = _make_claim(
        claim_id=make_claim_id(qid, 0),
        importance=ClaimImportance.CORE,
        text="Scheme A provides ₹6,000 per year.",
    )
    peripheral_claim = _make_claim(
        claim_id=make_claim_id(qid, 1),
        importance=ClaimImportance.PERIPHERAL,
        text="Application can be submitted online.",
        search_query="Scheme A online portal",
    )
    chunk = _make_chunk()
    eu = _make_evidence(core_claim.claim_id, chunk)
    vr = _make_verification(core_claim.claim_id, eu, confidence=0.85, is_valid=True)

    decision = SufficiencyGate().evaluate([core_claim, peripheral_claim], [vr], [])
    assert decision.overall == OverallSufficiency.SUFFICIENT
    assert decision.total_core == 1
    assert decision.total_peripheral == 1
    assert decision.missing_core_claims == []
    assert decision.per_claim[0].status == ClaimStatus.COVERED
    assert decision.per_claim[1].status == ClaimStatus.MISSING

    # Flip: peripheral covered, core missing -> INSUFFICIENT
    eu_p = _make_evidence(peripheral_claim.claim_id, chunk)
    vr_p = _make_verification(peripheral_claim.claim_id, eu_p, confidence=0.85, is_valid=True)
    decision_flipped = SufficiencyGate().evaluate([core_claim, peripheral_claim], [vr_p], [])
    assert decision_flipped.overall == OverallSufficiency.INSUFFICIENT
    assert decision_flipped.missing_core_claims == [core_claim.claim_id]


# ==============================================================================
# 14 & 15. Deterministic Ordering & Empty Collections
# ==============================================================================


def test_deterministic_ordering_under_input_permutations():
    qid = make_question_id("Multi-claim ordering test")
    claims = [
        _make_claim(claim_id=make_claim_id(qid, 0), text="Claim 0"),
        _make_claim(claim_id=make_claim_id(qid, 1), text="Claim 1"),
        _make_claim(
            claim_id=make_claim_id(qid, 2),
            claim_type=ClaimType.MISSING_INFO,
            text="Claim 2 missing",
        ),
    ]
    c1 = _make_chunk(
        chunk_id="doc1::chunk::0001",
        doc_id="doc1",
        passage_text="Provides ₹6,000 per year and ₹2,000 per instalment.",
    )
    c2 = _make_chunk(
        chunk_id="doc2::chunk::0001",
        doc_id="doc2",
        passage_text="Provides ₹8,000 per year to farmers.",
    )
    c3 = _make_chunk(
        chunk_id="doc3::chunk::0001",
        doc_id="doc3",
        passage_text="Confirmed benefit amount is ₹6,000 per year.",
    )
    chunk_store = {c1.chunk_id: c1, c2.chunk_id: c2, c3.chunk_id: c3}

    eu_0_1 = _make_evidence(claims[0].claim_id, c1)
    eu_0_2 = _make_evidence(claims[0].claim_id, c2)
    eu_1_3 = _make_evidence(claims[1].claim_id, c3)

    vrs = [
        _make_verification(
            claims[0].claim_id, eu_0_1, confidence=0.9, cited_span="₹6,000 per year", is_valid=True
        ),
        _make_verification(
            claims[0].claim_id, eu_0_2, confidence=0.85, cited_span="₹8,000 per year", is_valid=True
        ),
        _make_verification(
            claims[1].claim_id, eu_1_3, confidence=0.82, cited_span="₹6,000 per year", is_valid=True
        ),
    ]

    detector = ConflictDetector()
    gate = SufficiencyGate()

    baseline_conflicts = detector.detect_all(claims, vrs, chunk_store)
    baseline_gate = gate.evaluate(claims, vrs, baseline_conflicts, chunk_store=chunk_store)

    rng = random.Random(42)
    for _ in range(5):
        shuffled_claims = list(claims)
        shuffled_vrs = list(vrs)
        rng.shuffle(shuffled_claims)
        rng.shuffle(shuffled_vrs)

        c_out = detector.detect_all(shuffled_claims, shuffled_vrs, chunk_store)
        g_out = gate.evaluate(shuffled_claims, shuffled_vrs, c_out, chunk_store=chunk_store)

        assert c_out == baseline_conflicts
        assert g_out == baseline_gate


def test_empty_collections_handled_safely():
    validator = EvidenceValidator({})
    assert validator.validate_batch([], []) == []

    detector = ConflictDetector()
    assert detector.detect_all([], [], {}) == []
    claim = _make_claim()
    assert detector.detect(claim, [], {}) == []

    gate = SufficiencyGate()
    empty_claims_decision = gate.evaluate([], [], [])
    assert isinstance(empty_claims_decision, GateDecision)
    assert empty_claims_decision.overall == OverallSufficiency.INSUFFICIENT
    assert empty_claims_decision.per_claim == []

    no_evidence_decision = gate.evaluate([claim], [], [])
    assert no_evidence_decision.overall == OverallSufficiency.INSUFFICIENT
    assert no_evidence_decision.per_claim[0].status == ClaimStatus.MISSING
    assert no_evidence_decision.per_claim[0].status_reason == "no_retrieved_evidence"


def test_shared_chunk_across_multiple_claims_and_conflict_min_confidence_validation():
    for bad in (-0.1, 1.5, float("nan"), True):
        with pytest.raises(ValueError):
            ConflictDetector(min_confidence=bad)  # type: ignore[arg-type]

    shared_chunk = _make_chunk(
        chunk_id="scheme_a::chunk::0001",
        passage_text="Scheme A gives ₹6,000 per year. Eligible farmers must hold up to 2 hectares.",
    )
    qid = make_question_id("What is benefit and land limit?")
    claim_0 = _make_claim(claim_id=make_claim_id(qid, 0), text="Scheme A gives ₹6,000 per year.")
    claim_1 = _make_claim(
        claim_id=make_claim_id(qid, 1),
        claim_type=ClaimType.VERIFICATION,
        text="Applicant must hold up to 2 hectares.",
    )

    eu_0 = _make_evidence(claim_0.claim_id, shared_chunk)
    eu_1 = _make_evidence(claim_1.claim_id, shared_chunk)
    assert eu_0.evidence_id != eu_1.evidence_id
    assert eu_0.chunk_id == eu_1.chunk_id == shared_chunk.chunk_id

    vr_0 = _make_verification(claim_0.claim_id, eu_0, confidence=0.9, cited_span="₹6,000 per year")
    vr_1 = _make_verification(
        claim_1.claim_id, eu_1, confidence=0.85, cited_span="hold up to 2 hectares"
    )

    validator = EvidenceValidator({shared_chunk.chunk_id: shared_chunk})
    validated = validator.validate_batch([vr_0, vr_1], [eu_0, eu_1])
    assert all(v.is_valid for v in validated)

    conflicts = ConflictDetector().detect_all(
        [claim_0, claim_1], validated, {shared_chunk.chunk_id: shared_chunk}
    )
    assert conflicts == []

    decision = SufficiencyGate().evaluate(
        [claim_0, claim_1], validated, conflicts, chunk_store={shared_chunk.chunk_id: shared_chunk}
    )
    assert decision.overall == OverallSufficiency.SUFFICIENT
    assert decision.covered_count == 2
