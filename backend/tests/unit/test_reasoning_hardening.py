"""Comprehensive regression tests for the Milestone 9 reasoning hardening pass.

Strictly validates ONLY independent synthetic scenarios and ``eval_dev.jsonl``
development records (never inspecting or tuning on held-out ``eval_test.jsonl``).
"""

from __future__ import annotations

import json
import logging
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.core.config import Settings
from app.dialogue.models import AssistantTurnResult, DialogueSessionState, utc_now
from app.evaluation.baselines import AdaptedReasoningRAGRunner
from app.evaluation.dataset import DEFAULT_DEV_PATH, load_evaluation_dataset
from app.evaluation.hf_llm_client import HuggingFaceTransformersClient
from app.evaluation.models import EvaluationSplit
from app.generation.generator import GroundedAnswerGenerator
from app.generation.models import ResponseStatus
from app.ingestion.manifest import CorpusManifest
from app.reasoning.decomposer import (
    ClaimDecomposer,
    detect_question_language,
    get_decomposition_json_schema,
)
from app.reasoning.models import (
    Claim,
    ClaimImportance,
    ClaimStatus,
    ClaimType,
    EvidenceUnit,
    OverallSufficiency,
    RetrievedChunk,
    VerificationLabel,
    VerificationResult,
    make_claim_id,
    make_evidence_id,
    make_question_id,
)
from app.reasoning.ollama_client import BaseLLMClient, LLMGenerationResult, OllamaClient
from app.reasoning.pipeline import ReasoningPipeline
from app.reasoning.prompts import (
    DECOMPOSITION_PROMPTS,
    VERIFICATION_PROMPTS,
    get_decomposition_prompt,
    get_verification_prompt,
    render_decomposition_prompt,
    render_verification_prompt,
)
from app.reasoning.validator import EvidenceValidator
from app.reasoning.verifier import ClaimVerifier, get_verification_json_schema
from app.retrieval.models import RetrievalQuery, SearchResult
from app.understanding import QueryIntent, QueryUnderstander, QueryUnderstandingResult

ROOT_DIR = Path(__file__).resolve().parents[3]


class _RoutingFakeLLM(BaseLLMClient):
    """Deterministic router dispatching decomposition, verification, and reformulation."""

    def __init__(
        self,
        *,
        decomp_payload: dict[str, Any],
        verify_fn: Any,
        reformulate_query: str = "official scheme guidelines annual benefit eligibility",
    ) -> None:
        self._decomp_payload = decomp_payload
        self._verify_fn = verify_fn
        self._reformulate_query = reformulate_query
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return "mock-hardening-llm"

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        json_mode: bool = True,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> LLMGenerationResult:
        del json_mode, temperature, kwargs
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt or "",
                "json_schema": json_schema,
            }
        )
        if "<<<USER_QUESTION>>>" in prompt:
            out = self._decomp_payload
        elif "<<<UNTRUSTED_DOCUMENT_PASSAGE>>>" in prompt:
            passage = (
                prompt.split("<<<UNTRUSTED_DOCUMENT_PASSAGE>>>", 1)[1]
                .split("<<<END_UNTRUSTED_DOCUMENT_PASSAGE>>>", 1)[0]
                .strip()
            )
            claim_txt = (
                prompt.split("<<<CLAIM_TEXT>>>", 1)[1].split("<<<END_CLAIM_TEXT>>>", 1)[0].strip()
            )
            out = self._verify_fn(claim_txt, passage, prompt)
        elif "<<<TARGET_CLAIM>>>" in prompt:
            out = {"reformulated_query": self._reformulate_query}
        else:
            out = {"error": "unrecognized prompt"}
        return LLMGenerationResult(text=json.dumps(out), model=self.model_name, latency_ms=1.0)


class _StubRetriever:
    """Minimal query-routed fake retriever matching ``HybridRetriever.retrieve``."""

    def __init__(self, by_query: dict[str, list[SearchResult]]) -> None:
        self.by_query = {k.lower().strip(): list(v) for k, v in by_query.items()}
        self.queries_seen: list[str] = []

    def retrieve(
        self,
        query: str | RetrievalQuery,
        top_k: int | None = None,
        scheme_name: str | None = None,
    ) -> list[SearchResult]:
        q_str = query.query if isinstance(query, RetrievalQuery) else str(query)
        self.queries_seen.append(q_str)
        k = top_k if top_k is not None else 5
        hits = self.by_query.get(q_str.lower().strip(), [])
        if scheme_name:
            hits = [h for h in hits if h.scheme_name == scheme_name]
        return hits[:k]


def _sr(
    chunk_id: str,
    scheme: str,
    text: str,
    *,
    filename: str = "synthetic_guideline.pdf",
    page: int = 1,
    score: float = 0.88,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        filename=filename,
        page_number=page,
        chunk_index=0,
        scheme_name=scheme,
        text=text,
        score=score,
        source_citation=f"[{scheme}] {filename} (Page {page})",
    )


def test_deterministic_language_detection_and_script_invariant() -> None:
    """English queries with scheme names stay 'en'; Romanized Hinglish never becomes 'hi'."""
    english_samples = [
        "What is the annual financial benefit released under PM-Kisan?",
        "What are the loan categories under Mudra Yojana?",
        "Tell me about Sukanya Samriddhi Yojana deposit rules.",
        "Does Beti Bachao or Sukanya Samriddhi Yojana require Aadhaar e-KYC?",
        "Check SECC and KYC rules under PMAY-G.",
    ]
    understander = QueryUnderstander()
    for q in english_samples:
        assert detect_question_language(q) == "en", f"Failed detect on: {q}"
        assert understander.understand(q).language == "en", f"Failed understander on: {q}"

    hinglish_samples = [
        "PM-Kisan yojana ke tahat har saal kitni financial sahayata milti hai?",
        "Mudra loan ke liye kya documents chahiye hote hain?",
        "Kya meri 7 saal ki beti ke liye SSY account mil sakta hai?",
    ]
    for q in hinglish_samples:
        assert detect_question_language(q) == "hinglish"
        assert understander.understand(q).language == "hinglish"

    hindi_q = "पीएम-किसान योजना के तहत प्रति वर्ष कितनी वित्तीय सहायता राशि दी जाती है?"
    assert detect_question_language(hindi_q) == "hi"
    assert understander.understand(hindi_q).language == "hi"

    # LLM erroneously classifying English scheme query as Hinglish gets corrected deterministically.
    en_q = "What is the annual financial benefit released under PM-Kisan?"
    rec_en = _RoutingFakeLLM(
        decomp_payload={
            "language": "hinglish",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "State the exact annual financial benefit amount in rupees per year under PM-Kisan.",
                    "original_text": en_q,
                    "search_query": "PM-Kisan annual financial benefit rupees per year",
                    "scheme_name": "PM-Kisan",
                    "source_phrase": "annual financial benefit released under PM-Kisan",
                }
            ],
        },
        verify_fn=lambda *_args: {},
    )
    res_en = ClaimDecomposer(llm_client=rec_en, prompt_version="v4").decompose(en_q)
    assert res_en.language == "en"
    assert res_en.original_question == en_q
    assert res_en.claims[0].original_language == "en"

    # LLM erroneously labeling pure Latin Romanized Hinglish as "hi" gets corrected to "hinglish".
    hg_q = "PM-Kisan yojana ke tahat har saal kitni financial sahayata milti hai?"
    rec_hg = _RoutingFakeLLM(
        decomp_payload={
            "language": "hi",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "State the annual financial assistance amount per year under PM-Kisan.",
                    "original_text": hg_q,
                    "search_query": "PM-Kisan annual financial assistance",
                    "scheme_name": "PM-Kisan",
                    "source_phrase": "har saal kitni financial sahayata",
                }
            ],
        },
        verify_fn=lambda *_args: {},
    )
    res_hg = ClaimDecomposer(llm_client=rec_hg, prompt_version="v4").decompose(hg_q)
    assert res_hg.language == "hinglish"
    assert res_hg.original_question == hg_q
    assert res_hg.claims[0].original_language == "hinglish"


def test_eval_dev_language_labels_all_match_deterministically() -> None:
    """Verify all 45 DEV questions match language detection cleanly without reading TEST."""
    dev_questions = load_evaluation_dataset(DEFAULT_DEV_PATH)
    assert len(dev_questions) == 45
    assert all(q.split == EvaluationSplit.DEV for q in dev_questions)

    understander = QueryUnderstander()
    for q in dev_questions:
        assert detect_question_language(q.original_question) == q.language
        assert understander.understand(q.original_question).language == q.language


def test_decomposition_v4_prompt_schema_and_atomic_multipart_splitting() -> None:
    """Prompt v4 preserves v1-v3, adds structured constraint fields, and splits multipart queries."""
    assert {"v1", "v2", "v3", "v4"}.issubset(DECOMPOSITION_PROMPTS.keys())
    assert {"v1", "v2"}.issubset(VERIFICATION_PROMPTS.keys())
    assert (
        get_decomposition_prompt("v3").system_prompt != get_decomposition_prompt("v4").system_prompt
    )
    assert (
        get_verification_prompt("v1").system_prompt != get_verification_prompt("v2").system_prompt
    )

    # Legacy schema unchanged; v4 schema exposes optional structured constraints.
    legacy_schema = get_decomposition_json_schema()
    assert "target_entity" not in legacy_schema["properties"]["claims"]["items"]["properties"]
    v4_schema = get_decomposition_json_schema("v4")
    v4_props = v4_schema["properties"]["claims"]["items"]["properties"]
    for field_name in (
        "target_entity",
        "requested_attribute",
        "requested_units",
        "requested_cadence",
    ):
        assert field_name in v4_props

    sys_v4, usr_v4 = render_decomposition_prompt(
        "What is the annual Krishi Sahayata benefit?", "Krishi-Sahayata", version="v4"
    )
    assert "Forbid Vague Meta-Claims" in sys_v4
    assert "Atomic Splitting" in sys_v4
    assert "<<<USER_QUESTION>>>" in usr_v4

    # Multi-part question split into 3 independent atomic claims + structured constraints propagated.
    multi_q = (
        "What is the annual Krishi Sahayata payout, are NRIs excluded, "
        "and is biometric e-KYC mandatory for payment?"
    )
    llm = _RoutingFakeLLM(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "State the exact annual Krishi Sahayata payout amount in rupees per year.",
                    "original_text": "What is the annual Krishi Sahayata payout",
                    "search_query": "Krishi Sahayata annual payout rupees per year",
                    "scheme_name": "Krishi-Sahayata",
                    "source_phrase": "annual Krishi Sahayata payout",
                    "target_entity": "Krishi Sahayata",
                    "requested_attribute": "annual payout amount",
                    "requested_units": "rupees",
                    "requested_cadence": "per year",
                },
                {
                    "claim_type": "verification",
                    "importance": "core",
                    "text": "Determine whether Non-Resident Indians (NRIs) are excluded under Krishi Sahayata.",
                    "original_text": "are NRIs excluded",
                    "search_query": "Krishi Sahayata NRI exclusion rule",
                    "scheme_name": "Krishi-Sahayata",
                    "source_phrase": "are NRIs excluded",
                    "target_entity": "Krishi Sahayata",
                    "requested_attribute": "NRI exclusion eligibility",
                    "requested_units": None,
                    "requested_cadence": None,
                },
                {
                    "claim_type": "verification",
                    "importance": "core",
                    "text": "Verify whether biometric e-KYC is mandatory for receiving Krishi Sahayata payment.",
                    "original_text": "is biometric e-KYC mandatory for payment",
                    "search_query": "Krishi Sahayata biometric e-KYC mandatory payment",
                    "scheme_name": "Krishi-Sahayata",
                    "source_phrase": "is biometric e-KYC mandatory for payment",
                    "target_entity": "Krishi Sahayata",
                    "requested_attribute": "biometric e-KYC requirement",
                    "requested_units": None,
                    "requested_cadence": None,
                },
            ],
        },
        verify_fn=lambda *_args: {},
    )
    decomposer = ClaimDecomposer(llm_client=llm, prompt_version="v4", use_structured_output=True)
    result = decomposer.decompose(multi_q, scheme_hint="Krishi-Sahayata")

    assert len(result.claims) == 3
    assert result.claims[0].target_entity == "Krishi Sahayata"
    assert result.claims[0].requested_attribute == "annual payout amount"
    assert result.claims[0].requested_units == "rupees"
    assert result.claims[0].requested_cadence == "per year"
    assert all(c.claim_type != ClaimType.MISSING_INFO for c in result.claims)
    assert llm.calls[0]["json_schema"] == v4_schema


def test_verification_v2_blocks_wrong_scheme_wrong_cadence_and_background_claims() -> None:
    """Wrong scheme, parliamentary quote, wrong cadence, and vague mission stay NEUTRAL -> MISSING."""
    sys_v2, usr_v2 = render_verification_prompt(
        claim_text="State annual financial benefit per year under Alpha-Scheme.",
        passage_text="Under Beta-Scheme, an amount of Rs. 12,000 per year is released.",
        source_citation="[Beta-Scheme] beta.pdf (Page 1)",
        version="v2",
        scheme_name="Alpha-Scheme",
        target_entity="Alpha-Scheme",
        requested_attribute="annual financial benefit amount",
        requested_units="rupees",
        requested_cadence="per year",
    )
    assert "Target Entity & Scheme Attribution Match" in sys_v2
    assert "Unit, Cadence & Scope Match" in sys_v2
    assert "Expected entity: Alpha-Scheme" in usr_v2
    assert "Expected cadence: per year" in usr_v2

    # ClaimVerifier passes JSON schema cleanly to clients accepting json_schema
    assert set(get_verification_json_schema()["required"]) == {
        "label",
        "confidence",
        "cited_span",
        "reasoning",
    }

    # Test 3 anti-hallucination failure scenarios through ReasoningPipeline:
    # (1) Another scheme's Rs. X/year; (2) Cumulative 5-year parliamentary reply; (3) General objectives.
    passages = [
        _sr(
            "wrong_scheme",
            "Alpha-Scheme",
            "In a Lok Sabha reply, Beta Yojana released Rs. 15,000 per year to enrolled beneficiaries.",
        ),
        _sr(
            "wrong_cadence",
            "Alpha-Scheme",
            "Cumulative disbursement under Alpha-Scheme over five years exceeded Rs. 2.8 lakh crore nationwide.",
        ),
        _sr(
            "background_only",
            "Alpha-Scheme",
            "Alpha-Scheme aims to promote inclusive income security for rural smallholders across India.",
        ),
    ]
    llm = _RoutingFakeLLM(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "State the exact annual per-beneficiary rupee benefit under Alpha-Scheme.",
                    "original_text": "What is the annual per-beneficiary benefit under Alpha-Scheme?",
                    "search_query": "Alpha-Scheme annual benefit per year",
                    "scheme_name": "Alpha-Scheme",
                    "source_phrase": "annual per-beneficiary benefit under Alpha-Scheme",
                    "target_entity": "Alpha-Scheme",
                    "requested_attribute": "annual per-beneficiary rupee benefit",
                    "requested_units": "rupees",
                    "requested_cadence": "per year",
                }
            ],
        },
        verify_fn=lambda _c, _p, _full: {
            "label": "neutral",
            "confidence": 0.2,
            "cited_span": "",
            "reasoning": (
                "Passage either describes Beta Yojana, cumulative 5-year totals, "
                "or high-level objectives rather than Alpha-Scheme's annual per-beneficiary figure."
            ),
        },
    )
    retriever = _StubRetriever(
        by_query={
            "alpha-scheme annual benefit per year": passages,
            "official scheme guidelines annual benefit eligibility": passages,
        }
    )
    pipeline = ReasoningPipeline(
        hybrid_retriever=retriever,
        llm_client=llm,
        decomposition_prompt_version="v4",
        verification_prompt_version="v2",
        confidence_threshold=0.6,
        top_k=3,
    )
    res = pipeline.reason(
        "What is the annual per-beneficiary benefit under Alpha-Scheme?",
        scheme_hint="Alpha-Scheme",
    )

    assert res.gate_decision.overall == OverallSufficiency.INSUFFICIENT
    assert res.gate_decision.per_claim[0].status == ClaimStatus.MISSING
    assert res.gate_decision.per_claim[0].supporting_evidence == []
    assert res.gate_decision.per_claim[0].contradicting_evidence == []
    assert res.conflicts == []


def test_genuine_contradiction_vs_missing_info_distinction() -> None:
    """Genuine incompatible rules yield CONFLICT; absent attribute yields MISSING (never CONFLICT)."""
    q = "What is the annual subsidy under Scheme Delta?"
    c_6000 = _sr(
        "delta_1", "Delta", "Eligible families under Scheme Delta receive ₹6,000 per year."
    )
    c_9000 = _sr(
        "delta_2", "Delta", "Eligible families under Scheme Delta receive ₹9,000 per year.", page=2
    )

    llm_conflict = _RoutingFakeLLM(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "State the annual subsidy amount under Scheme Delta.",
                    "original_text": q,
                    "search_query": "Scheme Delta annual subsidy",
                    "scheme_name": "Delta",
                    "source_phrase": "annual subsidy under Scheme Delta",
                }
            ],
        },
        verify_fn=lambda _c, p, _f: {
            "label": "supports",
            "confidence": 0.92,
            "cited_span": (
                "receive ₹6,000 per year" if "6,000" in p else "receive ₹9,000 per year"
            ),
            "reasoning": "States explicit annual subsidy amount under Scheme Delta.",
        },
    )
    res_conflict = ReasoningPipeline(
        hybrid_retriever=_StubRetriever({"scheme delta annual subsidy": [c_6000, c_9000]}),
        llm_client=llm_conflict,
        decomposition_prompt_version="v4",
        verification_prompt_version="v2",
    ).reason(q, scheme_hint="Delta")

    assert res_conflict.gate_decision.overall == OverallSufficiency.CONFLICT
    assert len(res_conflict.conflicts) == 1

    # Missing attribute passage must yield INSUFFICIENT, not CONFLICT
    c_missing = _sr("delta_3", "Delta", "Applications are accepted at village CSC centers.")
    llm_missing = _RoutingFakeLLM(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "State the annual subsidy amount under Scheme Delta.",
                    "original_text": q,
                    "search_query": "Scheme Delta annual subsidy",
                    "scheme_name": "Delta",
                    "source_phrase": "annual subsidy under Scheme Delta",
                }
            ],
        },
        verify_fn=lambda *_args: {
            "label": "neutral",
            "confidence": 0.15,
            "cited_span": "",
            "reasoning": "Passage only covers CSC application submission, not annual subsidy amount.",
        },
    )
    res_missing = ReasoningPipeline(
        hybrid_retriever=_StubRetriever({"scheme delta annual subsidy": [c_missing]}),
        llm_client=llm_missing,
        decomposition_prompt_version="v4",
        verification_prompt_version="v2",
    ).reason(q, scheme_hint="Delta")

    assert res_missing.gate_decision.overall == OverallSufficiency.INSUFFICIENT
    assert res_missing.conflicts == []


def test_evidence_validator_conservative_normalization_recovers_exact_span_and_rejects_mutations() -> (
    None
):
    """Whitespace/line-break/Unicode/currency-spacing recover exact slice; number/word edits fail."""
    passage = (
        "Under the\u00a0Scheme\nan amount of   Rs.6000/- per\u200b year "
        "in “three equal instalments” is transferred for 2024\u201325."
    )
    chunk = RetrievedChunk(
        chunk_id="chk_norm::1",
        doc_id="doc_norm",
        filename="norm.pdf",
        page_number=2,
        scheme_name="PM-Kisan",
        passage_text=passage,
        source_citation="[PM-Kisan] norm.pdf (Page 2)",
    )
    claim_id = "q_norm::claim::00"
    eu = EvidenceUnit(
        evidence_id=make_evidence_id(claim_id, chunk.chunk_id),
        claim_id=claim_id,
        chunk_id=chunk.chunk_id,
        relevant_span=passage,
    )
    validator = EvidenceValidator({chunk.chunk_id: chunk})

    # 1. Valid formatting differences (newline -> space, multi-space, \u00a0, \u200b, curly quotes, en-dash, Rs. 6000)
    ok_quote = (
        'Under the Scheme an amount of Rs. 6000/- per year in "three equal instalments" '
        "is transferred for 2024-25."
    )
    vr_ok = VerificationResult(
        claim_id=claim_id,
        evidence_id=eu.evidence_id,
        chunk_id=chunk.chunk_id,
        label=VerificationLabel.SUPPORTS,
        confidence=0.9,
        cited_span=ok_quote,
        reasoning="Exact rule confirmed across PDF line wraps.",
    )
    validated_ok = validator.validate(vr_ok, {eu.evidence_id: eu})
    assert validated_ok.is_valid is True
    assert validated_ok.validation_errors == []
    assert validated_ok.cited_span in passage
    assert validated_ok.cited_span == passage

    # 2. Numeric alteration MUST FAIL (zero numeric repair)
    vr_bad_num = VerificationResult(
        claim_id=claim_id,
        evidence_id=eu.evidence_id,
        chunk_id=chunk.chunk_id,
        label=VerificationLabel.SUPPORTS,
        confidence=0.9,
        cited_span="an amount of Rs. 5000/- per year",
        reasoning="Wrong numeric value.",
    )
    assert validator.validate(vr_bad_num, {eu.evidence_id: eu}).is_valid is False

    # 3. Paraphrase / stitched non-contiguous text MUST FAIL
    vr_paraphrase = VerificationResult(
        claim_id=claim_id,
        evidence_id=eu.evidence_id,
        chunk_id=chunk.chunk_id,
        label=VerificationLabel.SUPPORTS,
        confidence=0.9,
        cited_span="Under the Scheme is transferred for 2024-25",
        reasoning="Stitched non-contiguous span.",
    )
    assert validator.validate(vr_paraphrase, {eu.evidence_id: eu}).is_valid is False

    # 4. Devanagari NFD vs NFC canonical match recovers exact source substring
    dev_nfd_passage = "कृ\u0937ि सहायता ₹6,000 प्रति वर्ष।"
    dev_nfc_quote = "कृषि सहायता ₹6,000"
    chunk_hi = RetrievedChunk(
        chunk_id="chk_hi::1",
        doc_id="doc_hi",
        filename="hi.pdf",
        page_number=1,
        scheme_name="PM-Kisan",
        passage_text=dev_nfd_passage,
        source_citation="[PM-Kisan] hi.pdf (Page 1)",
    )
    eu_hi = EvidenceUnit(
        evidence_id=make_evidence_id(claim_id, chunk_hi.chunk_id),
        claim_id=claim_id,
        chunk_id=chunk_hi.chunk_id,
        relevant_span=dev_nfd_passage,
    )
    vr_hi = VerificationResult(
        claim_id=claim_id,
        evidence_id=eu_hi.evidence_id,
        chunk_id=chunk_hi.chunk_id,
        label=VerificationLabel.SUPPORTS,
        confidence=0.88,
        cited_span=dev_nfc_quote,
        reasoning="Confirmed in Hindi text.",
    )
    out_hi = EvidenceValidator({chunk_hi.chunk_id: chunk_hi}).validate(
        vr_hi, {eu_hi.evidence_id: eu_hi}
    )
    assert out_hi.is_valid is True
    assert out_hi.cited_span in dev_nfd_passage


def test_targeted_retrieval_activates_on_missing_and_recovers_within_one_round() -> None:
    """Missing round-0 core claim activates 1 targeted round and recovers SUFFICIENT cleanly."""
    q = "What is the maternity assistance amount under Scheme Matru?"
    c_irrel = _sr("matru_0", "Matru", "District offices review applications on working days.")
    c_gold = _sr(
        "matru_1",
        "Matru",
        "Under Scheme Matru, beneficiaries receive ₹5,000 in three instalments.",
        page=4,
    )
    llm = _RoutingFakeLLM(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "State the maternity assistance amount under Scheme Matru.",
                    "original_text": q,
                    "search_query": "Scheme Matru assistance",
                    "scheme_name": "Matru",
                    "source_phrase": "maternity assistance amount under Scheme Matru",
                }
            ],
        },
        verify_fn=lambda _c, p, _f: (
            {
                "label": "supports",
                "confidence": 0.91,
                "cited_span": "beneficiaries receive ₹5,000 in three instalments",
                "reasoning": "Provides exact Scheme Matru benefit.",
            }
            if "₹5,000" in p
            else {
                "label": "neutral",
                "confidence": 0.2,
                "cited_span": "",
                "reasoning": "Does not state benefit amount.",
            }
        ),
        reformulate_query="Scheme Matru 5000 instalments benefit amount",
    )
    retriever = _StubRetriever(
        by_query={
            "scheme matru assistance": [c_irrel],
            "scheme matru 5000 instalments benefit amount": [c_gold],
        }
    )
    res = ReasoningPipeline(
        hybrid_retriever=retriever,
        llm_client=llm,
        decomposition_prompt_version="v4",
        verification_prompt_version="v2",
        confidence_threshold=0.6,
        top_k=1,
    ).reason(q, scheme_hint="Matru")

    assert res.total_retrieval_rounds == 2
    assert res.total_retrieval_calls == 2
    assert res.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert res.all_citations == ["[Matru] synthetic_guideline.pdf (Page 4)"]


def test_downstream_generation_rejects_unvalidated_and_subthreshold_evidence() -> None:
    """Sub-threshold or validation-failed evidence must never yield ANSWERED/PARTIAL_ANSWER."""
    q = "What is the annual benefit under Synthetic Scheme?"
    chunk = _sr(
        "sub_1",
        "Synthetic",
        "Synthetic Scheme is governed by State authorities.",
    )
    llm = _RoutingFakeLLM(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "State the annual benefit amount under Synthetic Scheme.",
                    "original_text": q,
                    "search_query": "Synthetic Scheme annual benefit",
                    "scheme_name": "Synthetic",
                    "source_phrase": "annual benefit under Synthetic Scheme",
                }
            ],
        },
        # Confidences < 0.6 or bad cited_span must NOT become verified facts downstream
        verify_fn=lambda *_args: {
            "label": "supports",
            "confidence": 0.42,
            "cited_span": "governed by State authorities",
            "reasoning": "Weak tangential mention only.",
        },
    )
    res = ReasoningPipeline(
        hybrid_retriever=_StubRetriever({"synthetic scheme annual benefit": [chunk]}),
        llm_client=llm,
        decomposition_prompt_version="v4",
        verification_prompt_version="v2",
        confidence_threshold=0.6,
        top_k=1,
    ).reason(q, scheme_hint="Synthetic")

    assert res.gate_decision.overall == OverallSufficiency.INSUFFICIENT
    now = utc_now()
    turn = AssistantTurnResult(
        session_id="sess_hardening",
        turn_number=1,
        understanding=QueryUnderstandingResult(
            original_text=q,
            language="en",
            intent=QueryIntent.BENEFITS,
            canonical_schemes=["Synthetic"],
            primary_scheme="Synthetic",
            rewritten_query=q,
        ),
        dialogue_state=DialogueSessionState(
            session_id="sess_hardening",
            created_at=now,
            updated_at=now,
            expires_at=now,
            active_scheme="Synthetic",
            active_intent=QueryIntent.BENEFITS,
            preferred_language="en",
        ),
        reasoning_result=res,
        citations=res.all_citations,
    )
    empty_manifest = CorpusManifest(
        manifest_version="1.0",
        generated_at="2026-01-01T00:00:00Z",
        supported_schemes=[],
        documents=[],
    )
    ans = GroundedAnswerGenerator(llm_client=None, manifest=empty_manifest).generate(turn)
    assert ans.response_status == ResponseStatus.INSUFFICIENT_EVIDENCE
    assert ans.citations == []

    # Fabricated citation validation failure also triggers Insufficient Evidence + explicit warning
    llm_bad_span = _RoutingFakeLLM(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "State the annual benefit amount under Synthetic Scheme.",
                    "original_text": q,
                    "search_query": "Synthetic Scheme annual benefit",
                    "scheme_name": "Synthetic",
                    "source_phrase": "annual benefit under Synthetic Scheme",
                }
            ],
        },
        verify_fn=lambda *_args: {
            "label": "supports",
            "confidence": 0.95,
            "cited_span": "provides ₹99,999 bonus every month",
            "reasoning": "Hallucinated span.",
        },
    )
    res_bad = ReasoningPipeline(
        hybrid_retriever=_StubRetriever({"synthetic scheme annual benefit": [chunk]}),
        llm_client=llm_bad_span,
        decomposition_prompt_version="v4",
        verification_prompt_version="v2",
        confidence_threshold=0.6,
        top_k=1,
    ).reason(q, scheme_hint="Synthetic")
    assert res_bad.validation_passed is False
    turn_bad = turn.model_copy(
        update={"reasoning_result": res_bad, "citations": res_bad.all_citations}
    )
    ans_bad = GroundedAnswerGenerator(llm_client=None, manifest=empty_manifest).generate(turn_bad)
    assert ans_bad.response_status == ResponseStatus.INSUFFICIENT_EVIDENCE
    assert any("failed strict validation" in w for w in ans_bad.warnings)


def test_hf_client_communicates_schema_detects_truncation_and_tracks_json_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """HF client embeds compact JSON schema, detects prompt truncation, and flags bad JSON."""
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.inference_mode = None

    class _FakeTensor:
        def __init__(self, data: list[int], ndim: int = 2) -> None:
            self._data = data
            self.shape = (1, len(data)) if ndim == 2 else (len(data),)

        def __len__(self) -> int:
            return len(self._data)

        def __getitem__(self, item: slice) -> _FakeTensor:
            return _FakeTensor(self._data[item], ndim=1)

        def to(self, _dev: object) -> _FakeTensor:
            return self

    class _RecordingTokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def __init__(self, decoded_output: str, untrunc_len: int) -> None:
            self.decoded_output = decoded_output
            self.untrunc_len = untrunc_len
            self.rendered_prompts: list[str] = []

        def apply_chat_template(self, messages: list[dict[str, str]], **_kwargs: object) -> str:
            rendered = "\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)
            self.rendered_prompts.append(rendered)
            return rendered

        def __call__(self, _text: str, **kwargs: object) -> dict[str, Any]:
            if kwargs.get("truncation") is False:
                return {"input_ids": list(range(self.untrunc_len))}
            max_len = int(kwargs.get("max_length", self.untrunc_len))
            kept = min(self.untrunc_len, max_len)
            return {"input_ids": _FakeTensor(list(range(kept)))}

        def decode(self, _tokens: object, **_kwargs: object) -> str:
            return self.decoded_output

    class _FakeModel:
        device = "cpu"

        def generate(self, **kwargs: object) -> list[_FakeTensor]:
            in_ids = kwargs["input_ids"]._data
            return [_FakeTensor(list(in_ids) + [99, 100], ndim=1)]

    schema = {"type": "object", "required": ["label"], "properties": {"label": {"type": "string"}}}
    tok_trunc = _RecordingTokenizer(decoded_output="not valid json at all", untrunc_len=80)
    client = HuggingFaceTransformersClient(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        num_ctx=32,
        model=_FakeModel(),
        tokenizer=tok_trunc,
        torch_module=fake_torch,
    )

    with caplog.at_level(logging.WARNING):
        res = client.generate(
            "Verify JSON claim",
            system_prompt="System rules.",
            json_mode=True,
            json_schema=schema,
        )

    assert '"required":["label"]' in tok_trunc.rendered_prompts[0]
    assert res.raw_envelope["structured_output_mode"] == "prompt_schema_and_post_parse"
    assert res.raw_envelope["prompt_truncated"] is True
    assert res.raw_envelope["prompt_token_count_full"] == 80
    assert res.raw_envelope["prompt_eval_count"] == 32
    assert res.raw_envelope["json_parse_ok"] is False
    assert res.raw_envelope["json_parse_error"] is not None
    assert "truncated" in caplog.text.lower()


def test_default_prompt_versions_and_hardened_runner_config() -> None:
    """Application settings and System D runner default to decomposition v4 & verification v2."""
    s = Settings(_env_file=None)
    assert s.decomposition_prompt_version == "v4"
    assert s.verification_prompt_version == "v2"

    # Backward compatibility check for ClaimVerifier accepting Ollama/json_mode
    rec: list[dict[str, Any]] = []

    def _mock_ollama(req: httpx.Request) -> httpx.Response:
        rec.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "response": json.dumps(
                    {
                        "label": "supports",
                        "confidence": 0.9,
                        "cited_span": "₹6,000 per year",
                        "reasoning": "Direct quote confirmed.",
                    }
                )
            },
        )

    chunk = RetrievedChunk(
        chunk_id="c_cfg::1",
        doc_id="d_cfg",
        filename="cfg.pdf",
        page_number=1,
        scheme_name="PM-Kisan",
        passage_text="Provides ₹6,000 per year.",
        source_citation="[PM-Kisan] cfg.pdf (Page 1)",
    )
    claim = Claim(
        claim_id=make_claim_id(make_question_id("test"), 0),
        claim_type=ClaimType.FACTUAL,
        importance=ClaimImportance.CORE,
        text="State PM-Kisan benefit.",
        original_text="State PM-Kisan benefit.",
        original_language="en",
        search_query="PM-Kisan benefit",
        scheme_name="PM-Kisan",
        source_phrase="PM-Kisan benefit",
        target_entity="PM-Kisan",
        requested_attribute="annual benefit",
        requested_units="rupees",
        requested_cadence="per year",
    )
    eu = EvidenceUnit(
        evidence_id=make_evidence_id(claim.claim_id, chunk.chunk_id),
        claim_id=claim.claim_id,
        chunk_id=chunk.chunk_id,
        relevant_span=chunk.passage_text,
    )
    client = OllamaClient(transport=httpx.MockTransport(_mock_ollama))
    try:
        vr = ClaimVerifier(llm_client=client, prompt_version="v2").verify(
            claim=claim, evidence=eu, chunk_store={chunk.chunk_id: chunk}
        )
    finally:
        client.close()

    assert vr.label == VerificationLabel.SUPPORTS
    assert isinstance(rec[0]["format"], dict)
    assert "Target Entity & Scheme Attribution Match" in rec[0]["system"]

    # AdaptedReasoningRAGRunner exposes hardened prompt versions by default
    empty_manifest = CorpusManifest(
        manifest_version="1.0",
        generated_at="2026-01-01T00:00:00Z",
        supported_schemes=[],
        documents=[],
    )
    runner = AdaptedReasoningRAGRunner(
        hybrid_retriever=_StubRetriever({}),  # type: ignore[arg-type]
        llm_client=_RoutingFakeLLM(
            decomp_payload={"language": "en", "claims": []}, verify_fn=lambda *_: {}
        ),
        manifest=empty_manifest,
    )
    assert runner.pipeline.decomposer.prompt_version == "v4"
    assert runner.pipeline.verifier.prompt_version == "v2"


def test_personalized_eligibility_separates_rules_from_missing_info_and_cross_chunk_guard() -> None:
    """Personalized queries separate documentary rules and MISSING_INFO; cross-chunk spans fail."""
    q_personal = "I live in a 1-room kutcha house. Do I qualify under Housing Scheme?"
    llm = _RoutingFakeLLM(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "verification",
                    "importance": "core",
                    "text": "Verify Housing Scheme eligibility rule for households living in a 1-room kutcha house.",
                    "original_text": "1-room kutcha house",
                    "search_query": "Housing Scheme kutcha house eligibility criteria",
                    "scheme_name": "Housing-Scheme",
                    "source_phrase": "1-room kutcha house",
                    "target_entity": "Housing Scheme",
                    "requested_attribute": "kutcha house eligibility",
                    "requested_units": None,
                    "requested_cadence": None,
                },
                {
                    "claim_type": "missing_info",
                    "importance": "core",
                    "text": "Other statutory household exclusion parameters are not stated.",
                    "original_text": "Other applicant household exclusion parameters are not specified.",
                    "search_query": None,
                    "scheme_name": "Housing-Scheme",
                    "source_phrase": None,
                    "target_entity": "Housing Scheme",
                    "requested_attribute": "applicant exclusion profile",
                    "requested_units": None,
                    "requested_cadence": None,
                },
            ],
        },
        verify_fn=lambda *_args: {},
    )
    res = ClaimDecomposer(llm_client=llm, prompt_version="v4").decompose(
        q_personal, scheme_hint="Housing-Scheme"
    )
    assert len(res.claims) == 2
    assert res.claims[0].claim_type == ClaimType.VERIFICATION
    assert res.claims[1].claim_type == ClaimType.MISSING_INFO
    assert res.claims[1].search_query is None

    # Cross-chunk ownership mismatch still strictly fails EvidenceValidator even if span matches chunk_b.
    chunk_a = RetrievedChunk(
        chunk_id="chk_a",
        doc_id="d_a",
        filename="a.pdf",
        page_number=1,
        scheme_name="PM-Kisan",
        passage_text="Generic header line.",
        source_citation="[PM-Kisan] a.pdf (Page 1)",
    )
    chunk_b = RetrievedChunk(
        chunk_id="chk_b",
        doc_id="d_b",
        filename="b.pdf",
        page_number=2,
        scheme_name="PM-Kisan",
        passage_text="Under the scheme, Rs. 6,000 per year is provided.",
        source_citation="[PM-Kisan] b.pdf (Page 2)",
    )
    eu_a = EvidenceUnit(
        evidence_id=make_evidence_id("q1::claim::00", "chk_a"),
        claim_id="q1::claim::00",
        chunk_id="chk_a",
        relevant_span=chunk_a.passage_text,
    )
    vr_cross = VerificationResult(
        claim_id="q1::claim::00",
        evidence_id=eu_a.evidence_id,
        chunk_id="chk_b",  # Mismatched against eu_a.chunk_id!
        label=VerificationLabel.SUPPORTS,
        confidence=0.95,
        cited_span="Rs. 6,000 per year is provided.",
        reasoning="Belongs to chunk B, not evidence unit chunk A.",
    )
    checked = EvidenceValidator({"chk_a": chunk_a, "chk_b": chunk_b}).validate(
        vr_cross, {eu_a.evidence_id: eu_a}
    )
    assert checked.is_valid is False
    assert any("chunk_id mismatch" in err for err in checked.validation_errors)
