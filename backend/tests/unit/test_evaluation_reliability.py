"""Regression tests for Milestone 9 evaluation metrics, generation fixes, and inference cache."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from app.core.schemes import SCHEME_DEFINITIONS
from app.dialogue.models import AssistantTurnResult, DialogueSessionState, utc_now
from app.evaluation.ablations import STANDARD_ABLATIONS
from app.evaluation.baselines import (
    AdaptedReasoningRAGRunner,
    MeteredLLMClient,
    _aligned_cited_ids_and_pages,
    _compute_false_covered_count,
)
from app.evaluation.cache import CachedLLMClient, ExactRequestInferenceCache
from app.evaluation.calibration import calibrate_threshold_on_dev
from app.evaluation.hf_llm_client import HuggingFaceTransformersClient
from app.evaluation.metrics import (
    METRIC_DEFINITIONS,
    _token_f1,
    compute_all_metrics,
)
from app.evaluation.models import (
    AnnotationStatus,
    AnswerabilityStatus,
    EvaluationQuestion,
    EvaluationSplit,
    ExpectedAtomicClaim,
    QuestionCategory,
    QuestionRunResult,
)
from app.evaluation.runner import ExperimentExecutor
from app.generation.generator import GroundedAnswerGenerator
from app.generation.models import SourceCitation, VerifiedFact
from app.generation.prompts import format_verified_facts_block, get_generation_json_schema
from app.generation.validator import ResponseGroundingValidator
from app.ingestion.manifest import CorpusManifest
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
from app.reasoning.ollama_client import (
    BaseLLMClient,
    LLMGenerationResult,
    OllamaClientError,
    OllamaResponseError,
)
from app.retrieval.embeddings import BGEEmbedder
from app.retrieval.models import SearchResult
from app.understanding.models import QueryIntent, QueryUnderstandingResult

ROOT_DIR = Path(__file__).resolve().parents[3]


def _make_q(
    qid: str,
    *,
    split: EvaluationSplit = EvaluationSplit.DEV,
    lang: str = "en",
    gold_doc: str = "doc_gold",
    gold_page: int = 2,
    alt_doc: str | None = None,
    alt_page: int | None = None,
    answerability: AnswerabilityStatus = AnswerabilityStatus.ANSWERABLE_CORPUS,
    expected_claims: list[ExpectedAtomicClaim] | None = None,
) -> EvaluationQuestion:
    claims = expected_claims or [
        ExpectedAtomicClaim(
            claim_index=0,
            text="Synthetic scheme pays Rs. 6,000 per year.",
            importance="core",
            claim_type="factual",
            gold_doc_ids=[gold_doc],
            gold_pages=[gold_page],
            expected_supported=True,
        )
    ]
    return EvaluationQuestion(
        question_id=qid,
        family_id=qid.rsplit("_", 1)[0],
        original_question="What is the annual benefit under Synthetic Scheme?",
        language=lang,  # type: ignore[arg-type]
        scheme_id="PM-Kisan",
        category=QuestionCategory.FACTUAL_BENEFIT,
        split=split,
        expected_answer="Under Synthetic Scheme, eligible farmers receive Rs. 6,000 per year.",
        expected_claims=claims,
        gold_evidence_doc_ids=[gold_doc],
        gold_evidence_pages=[gold_page],
        gold_evidence_spans=["Rs.6000/- per year"],
        alternative_gold_doc_ids=[alt_doc] if alt_doc else [],
        alternative_gold_pages=[alt_page] if alt_page is not None else [],
        answerability=answerability,
        corpus_answerable=(
            answerability
            in {
                AnswerabilityStatus.ANSWERABLE_CORPUS,
                AnswerabilityStatus.PARTIAL_CORPUS,
                AnswerabilityStatus.CONFLICTING_EVIDENCE,
            }
        ),
        real_world_answerable_note="Synthetic evaluation fixture.",
    )


def _make_r(
    q: EvaluationQuestion,
    *,
    ret_docs: list[str],
    ret_pages: list[int],
    cited_docs: list[str],
    cited_pages: list[int],
    answer: str = "Eligible farmers receive Rs. 6,000 per year [CIT-1].",
    covered_core: int = 1,
    cache_hits: int = 0,
    cache_misses: int = 1,
    llm_calls: int = 1,
    actual_inf_calls: int = 1,
    llm_ms: float = 100.0,
    actual_ms: float = 100.0,
    draft_valid: bool | None = True,
    used_fallback: bool = False,
    gen_path: str = "llm_grounded",
) -> QuestionRunResult:
    return QuestionRunResult(
        system_name="system_d_adapted_reasoning",
        ablation_name="full",
        question_id=q.question_id,
        family_id=q.family_id,
        language=q.language,
        scheme_id=q.scheme_id,
        category=q.category,
        split=q.split,
        retrieved_doc_ids=ret_docs,
        retrieved_pages=ret_pages,
        cited_doc_ids=cited_docs,
        cited_pages=cited_pages,
        generated_answer=answer,
        covered_core_claims=covered_core,
        verifier_pairs_total=2,
        verifier_pairs_valid=2,
        llm_calls=llm_calls,
        actual_inference_calls=actual_inf_calls,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        llm_latency_ms=llm_ms,
        actual_inference_latency_ms=actual_ms,
        e2e_latency_ms=actual_ms + 10.0,
        generation_path=gen_path,
        generation_used_fallback=used_fallback,
        llm_draft_validation_passed=draft_valid,
    )


def test_citation_alignment_and_alternative_evidence_strict_separation() -> None:
    """Strict gold metrics never inflate; alternative valid evidence reports cleanly separately."""
    # Aligned citations preserve pairing when one source lacks page_number
    cits = [
        SourceCitation(
            citation_id="CIT-1", citation_label="[A]", doc_id="doc_no_page", page_number=None
        ),
        SourceCitation(citation_id="CIT-2", citation_label="[B]", doc_id="doc_alt", page_number=1),
    ]
    d_ids, p_nums = _aligned_cited_ids_and_pages(cits)
    assert d_ids == ["doc_alt"]
    assert p_nums == [1]

    q_strict_miss = _make_q(
        "fam_1_en",
        gold_doc="doc_guidelines",
        gold_page=2,
        alt_doc="doc_parliament_2025",
        alt_page=1,
    )
    r_alt = _make_r(
        q_strict_miss,
        ret_docs=["doc_parliament_2025"],
        ret_pages=[1],
        cited_docs=["doc_parliament_2025"],
        cited_pages=[1],
    )
    m = compute_all_metrics([q_strict_miss], [r_alt], k=3)
    # Strict metrics remain 0.0 against un-retrieved gold page
    assert m["retrieval"]["recall_at_k"] == 0.0
    assert m["answer"]["citation_accuracy"] == 0.0
    assert m["answer"]["citation_completeness"] == 0.0
    assert m["reasoning"]["gold_evidence_backed_coverage"] == 0.0
    # Separate reviewed-alternative metrics accurately reflect alternative evidence hit
    assert m["retrieval"]["recall_at_k_with_reviewed_alternatives"] == 0.5
    assert m["retrieval"]["precision_at_k_with_reviewed_alternatives"] == 1.0
    assert m["answer"]["citation_accuracy_with_reviewed_alternatives"] == 1.0
    assert (
        m["answer"]["citation_completeness_with_reviewed_alternatives"] == 0.5
    )  # 1 of 2 total reviewed pairs

    # When zero alternative evidence is annotated, alternative metrics remain None
    q_plain = _make_q("fam_2_en", gold_doc="doc_guidelines", gold_page=2)
    m_plain = compute_all_metrics(
        [q_plain],
        [
            _make_r(
                q_plain,
                ret_docs=["doc_guidelines"],
                ret_pages=[2],
                cited_docs=["doc_guidelines"],
                cited_pages=[2],
            )
        ],
    )
    assert m_plain["retrieval"]["recall_at_k_with_reviewed_alternatives"] is None
    assert m_plain["answer"]["citation_accuracy_with_reviewed_alternatives"] is None


def test_multilingual_numeric_token_f1_and_metric_spec_clarity() -> None:
    """Devanagari numerals & Indian comma numbers match accurately; MetricSpec clarifies aliases."""
    f1_hi = _token_f1(
        "पात्र किसानों को प्रति वर्ष ₹६,००० मिलते हैं।", "Farmers receive Rs. 6,000 per year."
    )
    f1_ind = _token_f1("Assistance is Rs. 1,20,000.", "Grant equals 120000 rupees.")
    assert f1_hi >= 0.4  # Number 6000 normalized cleanly despite Devanagari script numerals
    assert f1_ind >= 0.4  # 1,20,000 matches 120000 cleanly

    by_name = {spec.name: spec for spec in METRIC_DEFINITIONS}
    assert "NOT semantic gold label accuracy" in by_name["claim_verification_accuracy"].formula
    assert "Deprecated legacy alias of lexical_answer_f1" in by_name["answer_correctness"].formula
    assert "verifier_structural_validity_rate" in by_name
    assert "gold_evidence_backed_coverage" in by_name


def test_chunk_ranking_order_and_partial_corpus_overcoverage() -> None:
    """Runner keeps highest retrieval_score chunks within top_k and tracks partial false coverage."""
    scheme_key = "PM-Kisan"
    assert SCHEME_DEFINITIONS[scheme_key].corpus_supported is True
    q = _make_q(
        "fam_partial_en",
        answerability=AnswerabilityStatus.PARTIAL_CORPUS,
        expected_claims=[
            ExpectedAtomicClaim(
                claim_index=0,
                text="Supported claim.",
                importance="core",
                gold_doc_ids=["doc_z"],
                gold_pages=[2],
                expected_supported=True,
            ),
            ExpectedAtomicClaim(
                claim_index=1,
                text="Unsupported bonus claim.",
                importance="core",
                gold_doc_ids=[],
                gold_pages=[],
                expected_supported=False,
            ),
        ],
    )
    q = q.model_copy(
        update={
            "scheme_id": scheme_key,
            "original_question": "What is the annual benefit and bonus under PM-Kisan?",
        }
    )

    # Notice doc_a sorts alphabetically BEFORE doc_z, yet doc_z has higher retrieval_score (0.95 > 0.40).
    sr_gold = SearchResult(
        chunk_id="z_gold::0",
        doc_id="doc_z",
        filename="z.pdf",
        page_number=2,
        chunk_index=0,
        scheme_name=scheme_key,
        text="Under the scheme Rs.6000/- per year is provided.",
        score=0.95,
        source_citation=f"[{scheme_key}] z.pdf (Page 2)",
    )
    sr_noise = SearchResult(
        chunk_id="a_noise::0",
        doc_id="doc_a",
        filename="a.pdf",
        page_number=1,
        chunk_index=0,
        scheme_name=scheme_key,
        text="Bonus claim Rs. 999 is also provided.",
        score=0.40,
        source_citation=f"[{scheme_key}] a.pdf (Page 1)",
    )

    class _FakeHybrid:
        def retrieve(self, query: Any, **_kwargs: Any) -> list[SearchResult]:
            del query
            return [sr_gold, sr_noise]

    class _FakeLLM(BaseLLMClient):
        @property
        def model_name(self) -> str:
            return "fake-eval-llm"

        def generate(self, prompt: str, **_kwargs: Any) -> LLMGenerationResult:
            if "<<<VERIFIED_FACTS>>>" in prompt:
                payload = {
                    "answer_text": "Rs. 6000 per year and bonus Rs. 999 are stated [CIT-1][CIT-2].",
                    "assertions": [
                        {"statement": "Rs. 6000 per year is provided.", "citation_ids": ["CIT-1"]},
                        {"statement": "Bonus is Rs. 999.", "citation_ids": ["CIT-2"]},
                    ],
                    "unresolved_note": "",
                }
            elif "<<<USER_QUESTION>>>" in prompt:
                payload = {
                    "language": "en",
                    "claims": [
                        {
                            "claim_type": "factual",
                            "importance": "core",
                            "text": "Benefit is Rs. 6000 per year.",
                            "original_text": "Benefit?",
                            "search_query": "benefit",
                            "scheme_name": scheme_key,
                            "source_phrase": "annual benefit",
                        },
                        {
                            "claim_type": "factual",
                            "importance": "core",
                            "text": "Bonus is Rs. 999.",
                            "original_text": "Bonus?",
                            "search_query": "bonus",
                            "scheme_name": scheme_key,
                            "source_phrase": "bonus under PM-Kisan",
                        },
                    ],
                }
            elif "<<<UNTRUSTED_DOCUMENT_PASSAGE>>>" in prompt:
                passage = (
                    prompt.split("<<<UNTRUSTED_DOCUMENT_PASSAGE>>>", 1)[1]
                    .split("<<<END_UNTRUSTED_DOCUMENT_PASSAGE>>>", 1)[0]
                    .strip()
                )
                claim_txt = (
                    prompt.split("<<<CLAIM_TEXT>>>", 1)[1]
                    .split("<<<END_CLAIM_TEXT>>>", 1)[0]
                    .strip()
                )
                if "6000" in claim_txt and "6000" in passage:
                    payload = {
                        "label": "supports",
                        "confidence": 0.9,
                        "cited_span": "Rs.6000/- per year",
                        "reasoning": "Matched Rs.6000/- per year.",
                    }
                elif "999" in claim_txt and "999" in passage:
                    payload = {
                        "label": "supports",
                        "confidence": 0.9,
                        "cited_span": "Bonus claim Rs. 999 is also provided.",
                        "reasoning": "Matched Rs. 999 bonus.",
                    }
                else:
                    payload = {
                        "label": "neutral",
                        "confidence": 0.2,
                        "cited_span": "",
                        "reasoning": "Passage discusses a different attribute.",
                    }
            else:
                payload = {"reformulated_query": "PM-Kisan benefit bonus"}
            return LLMGenerationResult(
                text=json.dumps(payload), model="fake-eval-llm", latency_ms=2.0
            )

    runner = AdaptedReasoningRAGRunner(
        hybrid_retriever=_FakeHybrid(),  # type: ignore[arg-type]
        llm_client=_FakeLLM(),
        manifest=CorpusManifest(
            manifest_version="1.0.0",
            generated_at="2026-01-01T00:00:00Z",
            supported_schemes=[scheme_key],
            documents=[],
        ),
    )
    res = runner.evaluate_question(q)
    # Highest-scored doc_z appears FIRST ahead of lexicographically earlier doc_a
    assert res.retrieved_doc_ids[0] == "doc_z"
    # Covered 2 core claims when only 1 expected_supported -> 1 false covered detected on PARTIAL_CORPUS!
    assert res.covered_core_claims == 2
    assert res.false_covered_count == 1


def test_generation_avoids_imperative_requirements_and_passes_schema() -> None:
    """Imperative v4 claims are never repeated as facts in direct LLM or fallback answers."""
    qid = make_question_id("What is the annual benefit?")
    cid = make_claim_id(qid, 0)
    passage = (
        "Under the Scheme an amount of Rs.6000/- per year is released directly to eligible "
        "smallholder farmer families."
    )
    chunk = RetrievedChunk(
        chunk_id="pmk::2",
        doc_id="pmk_doc",
        filename="pmk.pdf",
        page_number=2,
        scheme_name="PM-Kisan",
        passage_text=passage,
        source_citation="[PM-Kisan] pmk.pdf (Page 2)",
    )
    ev_id = make_evidence_id(cid, chunk.chunk_id)
    v4_imperative_claim = (
        "State the exact annual financial benefit amount (in Rs. per year per eligible "
        "farmer family) released under PM-Kisan."
    )

    facts_block = format_verified_facts_block(
        [
            VerifiedFact(
                citation_id="CIT-1",
                source_citation=chunk.source_citation,
                claim_text=v4_imperative_claim,
                evidence_quote=passage,
                scheme_id="PM-Kisan",
            )
        ]
    )
    assert "Query Topic (do NOT copy as fact)" in facts_block
    assert "Claim/Rule:" not in facts_block

    rr = ReasoningResult(
        question_id=qid,
        original_question="PM-Kisan mein kitne paise milte hain?",
        language="hinglish",
        decomposition=DecompositionResult(
            question_id=qid,
            original_question="PM-Kisan mein kitne paise milte hain?",
            language="hinglish",
            status=DecompositionStatus.SUCCESS,
            prompt_version="v4",
            claims=[
                Claim(
                    claim_id=cid,
                    claim_type=ClaimType.FACTUAL,
                    importance=ClaimImportance.CORE,
                    text=v4_imperative_claim,
                    original_text="PM-Kisan mein har saal kitne paise milte hain?",
                    original_language="hinglish",
                    search_query="PM-Kisan annual benefit",
                    scheme_name="PM-Kisan",
                    source_phrase="kitne paise",
                )
            ],
        ),
        chunk_store={chunk.chunk_id: chunk},
        evidence_units=[
            EvidenceUnit(
                evidence_id=ev_id, claim_id=cid, chunk_id=chunk.chunk_id, relevant_span=passage
            )
        ],
        verifications=[
            VerificationResult(
                claim_id=cid,
                evidence_id=ev_id,
                chunk_id=chunk.chunk_id,
                label=VerificationLabel.SUPPORTS,
                confidence=0.95,
                cited_span=passage,
                reasoning="States annual payout and eligibility scope.",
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

    # 1. Deterministic fallback in en, hi, and hinglish must NOT copy "State the exact..."
    empty_manifest = CorpusManifest(
        manifest_version="1.0.0",
        generated_at="2026-01-01T00:00:00Z",
        supported_schemes=["PM-Kisan"],
        documents=[],
    )
    now = utc_now()
    for lang in ("en", "hi", "hinglish"):
        turn = AssistantTurnResult(
            session_id="s_gen",
            turn_number=1,
            understanding=QueryUnderstandingResult(
                original_text="What is the annual benefit?",
                language=lang,
                intent=QueryIntent.BENEFITS,
                canonical_schemes=["PM-Kisan"],
                primary_scheme="PM-Kisan",
                rewritten_query="PM-Kisan annual benefit",
            ),
            dialogue_state=DialogueSessionState(
                session_id="s_gen",
                created_at=now,
                updated_at=now,
                expires_at=now,
                active_scheme="PM-Kisan",
                active_intent=QueryIntent.BENEFITS,
                preferred_language=lang,
            ),
            reasoning_result=rr,
        )
        ans_det = GroundedAnswerGenerator(llm_client=None, manifest=empty_manifest).generate(turn)
        assert "State the exact" not in ans_det.answer_text
        assert "Rs.6000/- per year" in ans_det.answer_text
        assert "eligible" in ans_det.answer_text.lower()
        assert "[CIT-1]" in ans_det.answer_text
        if lang == "hinglish":
            assert not any("\u0900" <= ch <= "\u097f" for ch in ans_det.answer_text)

    # 2. Grounded LLM path receives json_schema and records generation_path="llm_grounded"
    captured_schemas: list[dict[str, Any] | None] = []

    class _SchemaAwareGenLLM(BaseLLMClient):
        @property
        def model_name(self) -> str:
            return "mock-gen-llm"

        def generate(
            self,
            prompt: str,
            *,
            system_prompt: str | None = None,
            json_mode: bool = True,
            json_schema: dict[str, Any] | None = None,
            temperature: float | None = None,
            **_kwargs: Any,
        ) -> LLMGenerationResult:
            del prompt, system_prompt, json_mode, temperature
            captured_schemas.append(json_schema)
            return LLMGenerationResult(
                text=json.dumps(
                    {
                        "answer_text": "Under PM-Kisan, eligible farmer families receive Rs. 6000 annually [CIT-1].",
                        "assertions": [
                            {
                                "statement": "Eligible farmer families receive Rs. 6000 annually.",
                                "citation_ids": ["CIT-1"],
                            }
                        ],
                        "unresolved_note": "",
                    }
                ),
                model=self.model_name,
                latency_ms=5.0,
            )

    turn_en = AssistantTurnResult(
        session_id="s_gen_llm",
        turn_number=1,
        understanding=QueryUnderstandingResult(
            original_text="What is the annual benefit?",
            language="en",
            intent=QueryIntent.BENEFITS,
            canonical_schemes=["PM-Kisan"],
            primary_scheme="PM-Kisan",
            rewritten_query="PM-Kisan benefit",
        ),
        dialogue_state=DialogueSessionState(
            session_id="s_gen_llm",
            created_at=now,
            updated_at=now,
            expires_at=now,
            active_scheme="PM-Kisan",
            active_intent=QueryIntent.BENEFITS,
            preferred_language="en",
        ),
        reasoning_result=rr,
    )
    ans_llm = GroundedAnswerGenerator(
        llm_client=_SchemaAwareGenLLM(),
        manifest=empty_manifest,
    ).generate(turn_en)
    assert captured_schemas[0] == get_generation_json_schema()
    assert ans_llm.used_fallback is False
    assert ans_llm.generation_path == "llm_grounded"

    # 3. Per-assertion error attribution separates bad assertion #1 cleanly from valid assertion #0
    v_res = ResponseGroundingValidator().validate(
        json.dumps(
            {
                "answer_text": "Eligible farmers receive Rs. 6000 per year [CIT-1].",
                "assertions": [
                    {
                        "statement": "Eligible farmers receive Rs. 6000 per year.",
                        "citation_ids": ["CIT-1"],
                    },
                    {
                        "statement": "Extra free solar pumps cost Rs. 99999.",
                        "citation_ids": ["CIT-1"],
                    },
                ],
                "unresolved_note": "",
            }
        ),
        language="en",
        verified_facts=[
            VerifiedFact(
                citation_id="CIT-1",
                source_citation=chunk.source_citation,
                claim_text="PM-Kisan provides Rs. 6000 per year.",
                evidence_quote=passage,
            )
        ],
        citations=[SourceCitation(citation_id="CIT-1", citation_label=chunk.source_citation)],
    )
    assert v_res.is_valid is False
    assert v_res.unsupported_assertion_indices == [1]

    # 4. Fallback telemetry metrics track raw LLM draft rejection rate separately from served faithfulness
    q_fb = _make_q("fam_fb_en")
    r_fb = _make_r(
        q_fb,
        ret_docs=["doc_gold"],
        ret_pages=[2],
        cited_docs=["doc_gold"],
        cited_pages=[2],
        used_fallback=True,
        draft_valid=False,
        gen_path="deterministic_fallback",
    )
    m_fb = compute_all_metrics([q_fb], [r_fb])
    assert m_fb["answer"]["llm_draft_validation_pass_rate"] == 0.0
    assert m_fb["answer"]["generation_fallback_rate"] == 1.0


def test_exact_request_inference_cache_equivalence_invalidation_and_split_isolation(
    tmp_path: Path,
) -> None:
    """Cache reuses identical deterministic calls, invalidates on diffs, and isolates DEV/TEST."""
    calls: list[dict[str, Any]] = []

    class _BackendLLM(BaseLLMClient):
        def __init__(self, revision: str = "rev_abc123", mode: str = "valid") -> None:
            self.resolved_revision = revision
            self.effective_quantization = "4bit"
            self.temperature = 0.0
            self.num_ctx = 4096
            self.num_predict = 512
            self.mode = mode

        @property
        def model_name(self) -> str:
            return "Qwen/Qwen2.5-7B-Instruct"

        def resolve_model_revision(self) -> str:
            return self.resolved_revision

        def generate(
            self,
            prompt: str,
            *,
            system_prompt: str | None = None,
            json_mode: bool = True,
            json_schema: dict[str, Any] | None = None,
            temperature: float | None = None,
            num_ctx: int | None = None,
            num_predict: int | None = None,
            **_kwargs: Any,
        ) -> LLMGenerationResult:
            calls.append({"prompt": prompt, "temp": temperature, "schema": json_schema})
            if self.mode == "error":
                raise OllamaResponseError("Simulated transient failure")
            if self.mode == "truncated":
                return LLMGenerationResult(
                    text='{"ok": true}',
                    model=self.model_name,
                    latency_ms=40.0,
                    raw_envelope={"prompt_truncated": True, "json_parse_ok": True},
                )
            if self.mode == "bad_json":
                return LLMGenerationResult(
                    text="not valid json",
                    model=self.model_name,
                    latency_ms=40.0,
                    raw_envelope={"prompt_truncated": False, "json_parse_ok": False},
                )
            return LLMGenerationResult(
                text=json.dumps({"reply": f"ans:{prompt}"}),
                model=self.model_name,
                latency_ms=50.0,
                raw_envelope={
                    "prompt_truncated": False,
                    "json_parse_ok": True,
                    "prompt_eval_count": 20,
                    "eval_count": 10,
                },
            )

    backend = _BackendLLM()
    dev_cache = ExactRequestInferenceCache(cache_dir=tmp_path / "cache", split=EvaluationSplit.DEV)
    test_cache = ExactRequestInferenceCache(
        cache_dir=tmp_path / "cache", split=EvaluationSplit.TEST
    )

    dev_client = CachedLLMClient(
        backend,
        cache=dev_cache,
        backend="hf",
        model_revision="main",
        quantization="4bit",
        seed=42,
        execution_settings={"prompt_versions": {"decomposition": "v4"}},
    )
    metered = MeteredLLMClient(dev_client)

    # 1. First deterministic request -> cache MISS (calls=1, actual=1, actual_latency=50ms)
    r1 = metered.generate("p1", system_prompt="sys", json_mode=True, json_schema={"type": "object"})
    assert r1.raw_envelope["cache_hit"] is False
    assert r1.raw_envelope["actual_inference_calls"] == 1
    assert len(calls) == 1

    # 2. Exact identical request -> cache HIT (actual=0, latency_ms=0.0, inner NOT invoked)
    r2 = metered.generate("p1", system_prompt="sys", json_mode=True, json_schema={"type": "object"})
    assert r2.raw_envelope["cache_hit"] is True
    assert r2.raw_envelope["actual_inference_calls"] == 0
    assert r2.latency_ms == 0.0
    assert r2.text == r1.text
    assert len(calls) == 1
    assert metered.calls == 2
    assert metered.actual_inference_calls == 1
    assert metered.cache_hits == 1
    assert metered.cache_misses == 1
    assert metered.actual_inference_latency_ms == 50.0

    # 3. Changing revision, schema, num_ctx, prompt_versions, or temperature > 0 forces MISS
    metered.generate(
        "p1", system_prompt="sys", json_mode=True, json_schema={"type": "object", "required": ["x"]}
    )
    assert len(calls) == 2

    backend.resolved_revision = "rev_xyz999"
    metered.generate("p1", system_prompt="sys", json_mode=True, json_schema={"type": "object"})
    assert len(calls) == 3
    backend.resolved_revision = "rev_abc123"

    metered.generate(
        "p1", system_prompt="sys", json_mode=True, json_schema={"type": "object"}, num_ctx=2048
    )
    assert len(calls) == 4

    # Non-deterministic temperature > 0.0 NEVER hits or writes cache
    metered.generate(
        "p1", system_prompt="sys", json_mode=True, json_schema={"type": "object"}, temperature=0.3
    )
    metered.generate(
        "p1", system_prompt="sys", json_mode=True, json_schema={"type": "object"}, temperature=0.3
    )
    assert len(calls) == 6

    # 4. Split isolation: TEST namespace NEVER reuses DEV cached result for identical prompt!
    test_client = CachedLLMClient(
        backend,
        cache=test_cache,
        backend="hf",
        model_revision="main",
        quantization="4bit",
        seed=42,
        execution_settings={"prompt_versions": {"decomposition": "v4"}},
    )
    t_res = test_client.generate(
        "p1", system_prompt="sys", json_mode=True, json_schema={"type": "object"}
    )
    assert t_res.raw_envelope["cache_hit"] is False
    assert t_res.raw_envelope["split_namespace"] == "test"
    assert len(calls) == 7

    # 5. Errors, truncated prompts, and malformed JSON outputs are NEVER cached
    for bad_mode in ("truncated", "bad_json"):
        bad_backend = _BackendLLM(mode=bad_mode)
        bad_cached = CachedLLMClient(
            bad_backend,
            cache=dev_cache,
            backend="hf",
            model_revision="rev_abc123",
            quantization="4bit",
        )
        bad_cached.generate(f"bad_{bad_mode}", json_mode=True)
        bad_cached.generate(f"bad_{bad_mode}", json_mode=True)
        assert bad_cached.hits == 0
        assert bad_cached.misses == 2

    # 6. Corrupt disk cache file is handled safely and overwritten cleanly
    target_key = dev_cache.compute_key(
        dev_cache.build_key_payload(
            backend="hf",
            model_name="Qwen/Qwen2.5-7B-Instruct",
            model_revision="rev_abc123",
            quantization="4bit",
            prompt="corrupt_test",
            system_prompt="",
            json_mode=True,
            json_schema=None,
            temperature=0.0,
            num_ctx=4096,
            num_predict=512,
            seed=42,
            execution_settings={},
        )
    )
    cpath = dev_cache._entry_path(target_key)
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text("{corrupt json", encoding="utf-8")
    recovered_client = CachedLLMClient(
        backend,
        cache=dev_cache,
        backend="hf",
        model_revision="rev_abc123",
        quantization="4bit",
        seed=42,
    )
    rec_res = recovered_client.generate("corrupt_test", json_mode=True)
    assert rec_res.raw_envelope["cache_hit"] is False
    rec_res2 = recovered_client.generate("corrupt_test", json_mode=True)
    assert rec_res2.raw_envelope["cache_hit"] is True


def test_dev_calibration_cache_reuse_checkpoint_resume_and_dry_run_cli(tmp_path: Path) -> None:
    """Calibration reuses identical calls cleanly; cache latency never distorts uncached metrics."""
    q1 = _make_q("dev_c_1_en", split=EvaluationSplit.DEV)
    q2 = _make_q("dev_c_2_en", split=EvaluationSplit.DEV)

    r_hit_metrics = compute_all_metrics(
        [q1, q2],
        [
            _make_r(
                q1,
                ret_docs=["doc_gold"],
                ret_pages=[2],
                cited_docs=["doc_gold"],
                cited_pages=[2],
                cache_hits=0,
                cache_misses=3,
                llm_calls=3,
                actual_inf_calls=3,
                llm_ms=300.0,
                actual_ms=300.0,
            ),
            _make_r(
                q2,
                ret_docs=["doc_gold"],
                ret_pages=[2],
                cited_docs=["doc_gold"],
                cited_pages=[2],
                cache_hits=3,
                cache_misses=0,
                llm_calls=3,
                actual_inf_calls=0,
                llm_ms=0.0,
                actual_ms=0.0,
            ),
        ],
    )
    perf = r_hit_metrics["performance"]
    assert perf["total_cache_hits"] == 3
    assert perf["total_cache_misses"] == 3
    assert perf["mean_llm_calls"] == 3.0
    assert perf["mean_actual_inference_calls"] == 1.5
    # Uncached mean latency (300ms) is NOT shrunk to 150ms by cached 0ms question!
    assert perf["mean_actual_llm_latency_ms"] == 150.0
    assert perf["uncached_question_mean_llm_latency_ms"] == 300.0

    # Mock calibration threshold stability with CachedLLMClient
    report = calibrate_threshold_on_dev(
        [q1],
        {
            0.4: [
                _make_r(
                    q1,
                    ret_docs=["doc_gold"],
                    ret_pages=[2],
                    cited_docs=["doc_gold"],
                    cited_pages=[2],
                )
            ],
            0.6: [
                _make_r(
                    q1,
                    ret_docs=["doc_gold"],
                    ret_pages=[2],
                    cited_docs=["doc_gold"],
                    cited_pages=[2],
                    cache_hits=3,
                    cache_misses=0,
                    actual_inf_calls=0,
                    llm_ms=0.0,
                    actual_ms=0.0,
                )
            ],
        },
    )
    assert report.selected_threshold in {0.4, 0.6}

    # Checkpoint resume preserves completed results without re-calling runner
    seen_ids: list[str] = []

    class _PartialFailRunner:
        system_name = "system_d_adapted_reasoning"
        ablation_name = "full"

        def __init__(self, fail_second: bool) -> None:
            self.fail_second = fail_second

        def evaluate_question(self, question: EvaluationQuestion) -> QuestionRunResult:
            seen_ids.append(question.question_id)
            if self.fail_second and question.question_id == q2.question_id:
                raise RuntimeError("Simulated interruption")
            return _make_r(
                question,
                ret_docs=["doc_gold"],
                ret_pages=[2],
                cited_docs=["doc_gold"],
                cited_pages=[2],
            )

    ex = ExperimentExecutor(
        output_dir=tmp_path / "runs",
        model_name="mock-eval",
        model_revision="rev1",
        quantization="none",
        prompt_versions={"decomposition": "v4", "verification": "v2"},
        is_mocked_dry_run=True,
    )
    try:
        ex.run_experiment(
            run_id="resume_test",
            runner=_PartialFailRunner(fail_second=True),
            questions=[q1, q2],
            split=EvaluationSplit.DEV,
            resume=True,
        )
    except RuntimeError:
        pass
    assert seen_ids == [q1.question_id, q2.question_id]

    seen_ids.clear()
    manifest, _ = ex.run_experiment(
        run_id="resume_test",
        runner=_PartialFailRunner(fail_second=False),
        questions=[q1, q2],
        split=EvaluationSplit.DEV,
        resume=True,
    )
    # q1 resumed cleanly from checkpoint.jsonl; only q2 ran!
    assert seen_ids == [q2.question_id]
    assert manifest.cache_namespace == "split_dev"

    # Mocked end-to-end evaluation script test preserving DEV/TEST split isolation and pending status
    script_path = ROOT_DIR / "scripts" / "run_evaluation_experiment.py"
    spec = importlib.util.spec_from_file_location("run_evaluation_experiment_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_evaluation_experiment_mod"] = mod
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "cli_dry_run"
    rc = mod.main(
        [
            "--stage",
            "dry_run",
            "--backend",
            "mock",
            "--max-questions",
            "1",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "experiment_summary.json").read_text(encoding="utf-8"))
    assert summary["cache_enabled"] is True
    assert (
        summary["dev_cache_stats"]["hits"] > 0
    )  # Threshold calibration reused identical DEV calls!
    assert (out_dir / "inference_cache" / "split_dev").is_dir()
    assert (out_dir / "inference_cache" / "split_test").is_dir()
    assert all(
        q.annotation_status == AnnotationStatus.HUMAN_APPROVED
        for q in mod.load_evaluation_dataset(mod.DEFAULT_DEV_PATH)
    )


def test_false_covered_rate_audit_fixes_partial_and_multiclaim_units() -> None:
    """Audit regression: partial supported claims, multi-claim splits, and DEV threshold 0.8."""
    # 1. PARTIAL_CORPUS with corpus_answerable=False yet 1 supported claim (pmayg_fam_04 pattern):
    q_partial_sup = _make_q(
        "pmayg_partial_sup",
        answerability=AnswerabilityStatus.PARTIAL_CORPUS,
        expected_claims=[
            ExpectedAtomicClaim(
                claim_index=0,
                text="Supported PMAY-G rule.",
                importance="core",
                gold_doc_ids=["doc1"],
                gold_pages=[1],
                expected_supported=True,
            )
        ],
    ).model_copy(update={"corpus_answerable": False})
    assert _compute_false_covered_count(q_partial_sup, covered_core=1, active=True) == 0

    # 2. PARTIAL_CORPUS with 1 supported + 1 unsupported claim (ssy_fam_07 pattern):
    q_partial_mix = _make_q(
        "ssy_partial_mix",
        answerability=AnswerabilityStatus.PARTIAL_CORPUS,
        expected_claims=[
            ExpectedAtomicClaim(
                claim_index=0,
                text="Min deposit is Rs. 250.",
                importance="core",
                gold_doc_ids=["doc1"],
                gold_pages=[2],
                expected_supported=True,
            ),
            ExpectedAtomicClaim(
                claim_index=1,
                text="Revised 2026 quarterly rate missing.",
                importance="core",
                gold_doc_ids=[],
                gold_pages=[],
                expected_supported=False,
            ),
        ],
    ).model_copy(update={"corpus_answerable": False})
    # Covering only supported claim -> 0 false covered; covering both (PassThroughGate) -> 1:
    assert _compute_false_covered_count(q_partial_mix, covered_core=1, active=True) == 0
    assert _compute_false_covered_count(q_partial_mix, covered_core=2, active=True) == 1

    # 3. ANSWERABLE_CORPUS decomposed into 2 supported sub-claims must never flag false_covered:
    q_ans_split = _make_q(
        "ans_split",
        answerability=AnswerabilityStatus.ANSWERABLE_CORPUS,
        expected_claims=[
            ExpectedAtomicClaim(
                claim_index=0,
                text="Single gold fact.",
                importance="core",
                gold_doc_ids=["doc1"],
                gold_pages=[1],
                expected_supported=True,
            )
        ],
    )
    assert _compute_false_covered_count(q_ans_split, covered_core=2, active=True) == 0

    # 4. Multi-claim decomposition on UNANSWERABLE under without_sufficiency_gate (2 covered, 1 gold unsup):
    q_unans = _make_q(
        "unans_multi",
        answerability=AnswerabilityStatus.UNANSWERABLE_CORPUS_MISSING,
        expected_claims=[
            ExpectedAtomicClaim(
                claim_index=0,
                text="Unanswerable fact.",
                importance="core",
                gold_doc_ids=[],
                gold_pages=[],
                expected_supported=False,
            )
        ],
    )
    false_cov_unans = _compute_false_covered_count(q_unans, covered_core=2, active=True)
    assert false_cov_unans == 2
    r_unans = _make_r(
        q_unans,
        ret_docs=["doc1"],
        ret_pages=[1],
        cited_docs=["doc1"],
        cited_pages=[1],
    ).model_copy(
        update={
            "ablation_name": STANDARD_ABLATIONS["without_sufficiency_gate"].name,
            "predicted_claim_count": 2,
            "covered_core_claims": 2,
            "false_covered_count": false_cov_unans,
        }
    )
    r_partial_sup = _make_r(
        q_partial_sup,
        ret_docs=["doc1"],
        ret_pages=[1],
        cited_docs=["doc1"],
        cited_pages=[1],
    ).model_copy(
        update={"predicted_claim_count": 1, "covered_core_claims": 1, "false_covered_count": 0}
    )

    m = compute_all_metrics([q_partial_sup, q_unans], [r_partial_sup, r_unans])
    # Without clamping, unit-aligned denominator bounds false_covered_rate to 1.0 instead of 2.0 (200%)!
    assert m["reasoning"]["false_covered_rate"] == 1.0
    assert m["reasoning"]["false_covered_question_rate"] == 1.0
    assert m["reasoning"]["false_covered_gold_claim_ratio"] == 2.0

    # 5. Threshold sweep tie-breaker still deterministically selects 0.8 when all 5 configs tie:
    r_unans_safe = r_unans.model_copy(
        update={
            "covered_core_claims": 0,
            "missing_core_claims": 1,
            "false_covered_count": 0,
            "abstained": True,
        }
    )
    sweep = {
        tau: [
            _make_r(
                q_ans_split, ret_docs=["doc1"], ret_pages=[1], cited_docs=["doc1"], cited_pages=[1]
            ).model_copy(update={"covered_core_claims": 1}),
            r_unans_safe,
        ]
        for tau in (0.4, 0.5, 0.6, 0.7, 0.8)
    }
    report = calibrate_threshold_on_dev([q_ans_split, q_unans], sweep)
    assert report.selected_threshold == 0.8


def test_frozen_config_and_final_notebook_readiness(tmp_path: Path) -> None:
    """Validate frozen experiment config hashes, CLI loading, and reproducible Kaggle notebook."""
    root = Path(__file__).resolve().parents[3]
    cfg_path = root / "configs" / "final_evaluation_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["approval"]["status"] == "APPROVED"
    assert cfg["approval"]["reviewer"] == "Pranjal"
    assert cfg["approval"]["date"] == "2026-12-07"
    assert cfg["approval"]["approved_items"] == 150
    assert cfg["models"]["llm"]["revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
    assert cfg["models"]["embedding"]["revision"] == "5617a9f61b028005a4858fdac845db406aefb181"
    assert cfg["prompt_versions"] == {
        "decomposition": "v4",
        "verification": "v2",
        "generation": "v1",
    }
    assert cfg["frozen_calibration"]["selected_threshold"] == 0.8
    assert cfg["frozen_calibration"]["matched_top_k"] == 3
    assert cfg["frozen_calibration"]["matched_max_context_tokens"] == 400
    assert cfg["execution_policy"]["auto_export_private_zip"] is True
    assert cfg["execution_policy"]["skip_repeated_dev_calibration"] is True
    assert cfg["execution_policy"]["skip_repeated_dev_ablations"] is True

    # Verify CLI --config validation & summary output in offline mock dry-run
    script_path = root / "scripts" / "run_evaluation_experiment.py"
    spec = importlib.util.spec_from_file_location("run_evaluation_experiment_cfg_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_evaluation_experiment_cfg_mod"] = mod
    spec.loader.exec_module(mod)

    # Confirm bad config SHA fails closed
    bad_cfg_path = tmp_path / "bad_cfg.json"
    bad_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    bad_cfg["dataset_and_manifest_sha256"]["data/evaluation/eval_test.jsonl"] = "0" * 64
    bad_cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mod.main(
            [
                "--stage",
                "run_test",
                "--backend",
                "mock",
                "--config",
                str(bad_cfg_path),
                "--output-dir",
                str(tmp_path / "fail_out"),
            ]
        )

    out_dir = tmp_path / "frozen_dry_run"
    rc = mod.main(
        [
            "--stage",
            "run_baselines",
            "--split",
            "dev",
            "--backend",
            "mock",
            "--config",
            str(cfg_path),
            "--max-questions",
            "1",
            "--bootstrap-samples",
            "10",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "experiment_summary.json").read_text(encoding="utf-8"))
    assert summary["selected_threshold"] == 0.8
    assert summary["matched_budget"] == {"top_k": 3, "max_context_tokens": 400}
    assert summary["model_revision_requested"] == "mock-v1"
    assert summary["embedding_revision_requested"] == "5617a9f61b028005a4858fdac845db406aefb181"
    hf_args = mod.parse_args(["--stage", "run_test", "--backend", "hf", "--config", str(cfg_path)])
    hf_frozen = mod.load_and_verify_frozen_config(cfg_path, hf_args)
    hf_args.model = str(hf_frozen["models"]["llm"]["model_id"])
    hf_args.model_revision = str(hf_frozen["models"]["llm"]["revision"])
    hf_client, hf_rev, _ = mod.build_llm_client(hf_args, [])
    assert hf_client.model_name == "Qwen/Qwen2.5-7B-Instruct"
    assert hf_rev == "a09a35458c702b33eeacc393d103063234e8bc28"
    assert summary["prompt_versions"] == {
        "decomposition": "v4",
        "verification": "v2",
        "generation": "v1",
    }
    assert (out_dir / "matched_budget.json").is_file()

    # Validate final Kaggle notebook JSON, pure Python AST cells, safeguards, and default auto-ZIP
    nb_path = root / "notebooks" / "kaggle_final_evaluation.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_sources) >= 5
    for idx, src in enumerate(code_sources):
        ast.parse(src, filename=f"{nb_path.name}::cell_{idx}")
    joined_code = "\n".join(code_sources)
    assert "APPROVE_HELD_OUT_TEST = True" in joined_code
    assert "ALLOW_PENDING_ANNOTATIONS = False" in joined_code
    assert "AUTO_EXPORT_ZIP = True" in joined_code
    assert 'PINNED_GIT_COMMIT = ""' in joined_code
    assert "validate_all_human_approved(all_eval)" in joined_code
    assert "export_verified_private_zip" in joined_code
    assert "latency_cache_report.json" in joined_code
    assert "sensitivity_non_adjacent_n84" in joined_code
    assert "sensitivity_untouched_core_n54" in joined_code
    assert "calibrate_dev" not in joined_code
    assert "run_ablations" not in joined_code


def test_immutable_model_revision_enforcement(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify both Qwen2.5-7B-Instruct and BGE-M3 reject mismatched commit hashes."""
    import types

    # 1) BGEEmbedder immutable revision enforcement
    st_mod = types.ModuleType("sentence_transformers")

    class _FakeST:
        def __init__(self, model_name: str, **_kwargs: Any) -> None:
            self.model_name = model_name
            self._commit = "5617a9f61b028005a4858fdac845db406aefb181"

        def _first_module(self) -> Any:
            return types.SimpleNamespace(
                auto_model=types.SimpleNamespace(
                    config=types.SimpleNamespace(_commit_hash=self._commit)
                )
            )

        def encode(self, texts: Any, **_kw: Any) -> Any:
            import numpy as np

            if isinstance(texts, str):
                return np.zeros(4)
            return [np.zeros(4) for _ in texts]

    st_mod.SentenceTransformer = _FakeST  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)

    good_bge = BGEEmbedder(
        revision="5617a9f61b028005a4858fdac845db406aefb181",
        enforce_revision=True,
    )
    assert good_bge.embed_query("test") == [0.0, 0.0, 0.0, 0.0]
    assert good_bge.resolved_revision == "5617a9f61b028005a4858fdac845db406aefb181"

    bad_bge = BGEEmbedder(revision="a" * 40, enforce_revision=True)
    with pytest.raises(ValueError, match="Immutable revision enforcement failed"):
        bad_bge.embed_query("test")

    # 2) HuggingFaceTransformersClient immutable revision enforcement
    tf_mod = types.ModuleType("transformers")

    class _FakeTok:
        pad_token_id = 1
        eos_token = "</s>"

        @classmethod
        def from_pretrained(cls, *_a: Any, **_kw: Any) -> Any:
            return cls()

    class _FakeHFModel:
        def __init__(self, commit: str) -> None:
            self.config = types.SimpleNamespace(_commit_hash=commit)
            self.generation_config = None

        def eval(self) -> None:
            return None

        @classmethod
        def from_pretrained(cls, *_a: Any, **_kw: Any) -> Any:
            return cls("a09a35458c702b33eeacc393d103063234e8bc28")

    tf_mod.AutoTokenizer = _FakeTok  # type: ignore[attr-defined]
    tf_mod.AutoModelForCausalLM = _FakeHFModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", tf_mod)

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        float32="float32",
    )
    good_hf = HuggingFaceTransformersClient(
        revision="a09a35458c702b33eeacc393d103063234e8bc28",
        quantization="fp32",
        enforce_revision=True,
        torch_module=fake_torch,
    )
    assert good_hf.resolve_model_revision() == "a09a35458c702b33eeacc393d103063234e8bc28"

    bad_hf = HuggingFaceTransformersClient(
        revision="b" * 40,
        quantization="fp32",
        enforce_revision=True,
        torch_module=fake_torch,
    )
    with pytest.raises(OllamaClientError, match="Immutable revision enforcement failed"):
        bad_hf.resolve_model_revision()
