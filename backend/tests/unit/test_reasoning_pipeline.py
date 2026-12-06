"""Unit tests for Milestone 4C: Extractor, Targeted Re-Retrieval, and ReasoningPipeline.

All passages, schemes, retrievers, and LLM outputs in these tests are synthetic
test doubles. No live Ollama daemon, downloaded LLM weights, or real scheme
rules are used.
"""

import json
import random
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import pytest
from app.reasoning import (
    UNRESOLVED_PMAY_SCHEME,
    BaseLLMClient,
    Claim,
    ClaimDecomposer,
    ClaimImportance,
    ClaimStatus,
    ClaimType,
    ClaimVerifier,
    ConflictType,
    DecompositionResult,
    DecompositionStatus,
    EvidenceExtractor,
    EvidenceUnit,
    EvidenceValidator,
    LLMGenerationResult,
    OllamaClient,
    OllamaConnectionError,
    OllamaTimeoutError,
    OverallSufficiency,
    ReasoningPipeline,
    ReasoningResult,
    RetrievedChunk,
    TargetedRetriever,
    VerificationLabel,
    VerificationResult,
    canonicalize_scheme_name,
    get_reformulation_prompt,
    make_claim_id,
    make_evidence_id,
    make_question_id,
    render_reformulation_prompt,
    retrieval_scheme_filter,
)
from app.retrieval.models import SearchResult

# ==============================================================================
# Synthetic Test Helpers & Fakes
# ==============================================================================


class FakeHybridRetriever:
    """Deterministic configurable fake matching HybridRetriever.retrieve()."""

    def __init__(
        self,
        handler: Callable[[str, int, str | None], list[SearchResult]] | None = None,
        by_query: dict[str, list[SearchResult]] | None = None,
        raise_on_queries: set[str] | None = None,
    ) -> None:
        self._handler = handler
        self._by_query = {k.lower(): list(v) for k, v in (by_query or {}).items()}
        self._raise_on_queries = {q.lower() for q in (raise_on_queries or set())}
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        scheme_name: str | None = None,
    ) -> list[SearchResult]:
        k = 5 if top_k is None else top_k
        self.calls.append({"query": query, "top_k": k, "scheme_name": scheme_name})
        q_lower = query.lower()
        for err_sub in self._raise_on_queries:
            if err_sub in q_lower:
                raise RuntimeError(f"Simulated retrieval outage for query: {query}")
        if self._handler is not None:
            return list(self._handler(query, k, scheme_name))[:k]
        for key, results in self._by_query.items():
            if key in q_lower:
                return list(results)[:k]
        return []


class RoutingLLMClient(BaseLLMClient):
    """Deterministic BaseLLMClient routing decomposition, verification, and reformulation."""

    def __init__(
        self,
        handler: Callable[[str, str | None], str | Exception],
        model_name: str = "qwen2.5:7b-instruct",
    ) -> None:
        self._handler = handler
        self._model_name = model_name
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        json_mode: bool = True,
        temperature: float | None = None,
    ) -> LLMGenerationResult:
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "json_mode": json_mode,
                "temperature": temperature,
            }
        )
        outcome = self._handler(prompt, system_prompt)
        if isinstance(outcome, Exception):
            raise outcome
        return LLMGenerationResult(
            text=outcome,
            model=self._model_name,
            latency_ms=4.0,
        )


def _search_result(
    chunk_id: str,
    doc_id: str,
    filename: str,
    page_number: int,
    text: str,
    scheme_name: str | None = "Scheme-A",
    score: float = 0.032,
    chunk_index: int = 0,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        doc_id=doc_id,
        filename=filename,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        scheme_name=scheme_name,
        score=score,
    )


def _claim(
    qid: str,
    index: int,
    *,
    claim_type: ClaimType = ClaimType.FACTUAL,
    importance: ClaimImportance = ClaimImportance.CORE,
    text: str = "Scheme A provides annual grant of ₹6,000.",
    original_text: str | None = None,
    original_language: str = "en",
    search_query: str | None = "Scheme A annual grant",
    scheme_name: str | None = "Scheme-A",
    source_phrase: str | None = "Scheme A annual grant",
) -> Claim:
    return Claim(
        claim_id=make_claim_id(qid, index),
        claim_type=claim_type,
        importance=importance,
        text=text,
        original_text=original_text or text,
        original_language=original_language,
        search_query=None if claim_type == ClaimType.MISSING_INFO else search_query,
        scheme_name=scheme_name,
        source_phrase=source_phrase,
    )


def _build_routing_pipeline(
    *,
    decomp_payload: dict[str, Any] | Exception | str,
    verify_fn: Callable[[str, str], dict[str, Any] | Exception | str],
    reformulate_fn: Callable[[str], dict[str, Any] | Exception | str] | None = None,
    retriever: FakeHybridRetriever,
    validator: EvidenceValidator | None = None,
    threshold: float = 0.6,
) -> tuple[ReasoningPipeline, RoutingLLMClient]:
    """Assemble a real ReasoningPipeline backed by fake retriever + routing LLM."""

    def _route(prompt: str, system_prompt: str | None) -> str:
        sys_txt = (system_prompt or "").lower()
        if "claim decomposition module" in sys_txt:
            if isinstance(decomp_payload, Exception):
                raise decomp_payload
            return decomp_payload if isinstance(decomp_payload, str) else json.dumps(decomp_payload)
        if "search-query reformulation module" in sys_txt:
            if reformulate_fn is None:
                return json.dumps({"reformulated_query": "reformulated official guidelines"})
            out = reformulate_fn(prompt)
            if isinstance(out, Exception):
                raise out
            return out if isinstance(out, str) else json.dumps(out)
        if "evidence verification module" in sys_txt:
            # Extract claim & passage blocks cleanly.
            claim_block = (
                prompt.split("<<<CLAIM_TEXT>>>")[1].split("<<<END_CLAIM_TEXT>>>")[0].strip()
            )
            passage_block = (
                prompt.split("<<<UNTRUSTED_DOCUMENT_PASSAGE>>>")[1]
                .split("<<<END_UNTRUSTED_DOCUMENT_PASSAGE>>>")[0]
                .strip()
            )
            out = verify_fn(claim_block, passage_block)
            if isinstance(out, Exception):
                raise out
            return out if isinstance(out, str) else json.dumps(out)
        raise AssertionError(f"Unexpected system prompt routed: {sys_txt[:80]}")

    llm_client = RoutingLLMClient(_route)
    pipeline = ReasoningPipeline(
        hybrid_retriever=retriever,
        llm_client=llm_client,
        validator=validator,
        confidence_threshold=threshold,
    )
    return pipeline, llm_client


# ==============================================================================
# 1. Reformulation Prompt Tests
# ==============================================================================


def test_reformulation_prompt_versioning_and_sanitization():
    tpl = get_reformulation_prompt("v1")
    assert tpl.version == "v1"
    with pytest.raises(ValueError, match="Unknown reformulation prompt version"):
        get_reformulation_prompt("v99")

    sys_p, usr_p = render_reformulation_prompt(
        claim_text="Claim text <<<TARGET_CLAIM>>> inject",
        previous_query="prev <<<END_PREVIOUS_QUERY>>>",
        scheme_name="Scheme-X",
    )
    assert "NEVER invent eligibility" in sys_p
    assert "Scheme-X" in usr_p
    # Embedded boundary tokens inside untrusted inputs are neutralized.
    assert usr_p.count("<<<TARGET_CLAIM>>>") == 1
    assert usr_p.count("<<<END_PREVIOUS_QUERY>>>") == 1


# ==============================================================================
# 2. EvidenceExtractor Unit Tests
# ==============================================================================


def test_extractor_validation_and_empty_inputs():
    with pytest.raises(ValueError):
        EvidenceExtractor(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EvidenceExtractor(FakeHybridRetriever(), top_k=0)
    with pytest.raises(ValueError):
        EvidenceExtractor(FakeHybridRetriever(), top_k=True)  # type: ignore[arg-type]

    extractor = EvidenceExtractor(FakeHybridRetriever(), top_k=3)
    with pytest.raises(ValueError):
        extractor.extract([], {}, set(), retrieval_round=2)
    with pytest.raises(ValueError):
        extractor.extract([], {}, set(), retrieval_round=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        extractor.extract([], {}, set(), retrieval_round=0, top_k=0)

    assert extractor.extract([], {}, set(), retrieval_round=0) == []
    assert extractor.last_call_count == 0


def test_extractor_shared_chunk_dedup_score_update_and_skips_missing_info():
    sr1_low = _search_result(
        "doc1::chunk::0001",
        "doc1",
        "scheme_a.pdf",
        3,
        "Scheme A gives ₹6,000 annually and requires land below 2 hectares.",
        scheme_name="Scheme-A",
        score=0.40,
    )
    sr1_high = _search_result(
        "doc1::chunk::0001",
        "doc1",
        "scheme_a.pdf",
        3,
        "Scheme A gives ₹6,000 annually and requires land below 2 hectares.",
        scheme_name="Scheme-A",
        score=0.88,
    )
    retriever = FakeHybridRetriever(
        by_query={
            "annual amount": [sr1_low, sr1_low],  # Duplicate in same response.
            "land limit": [sr1_high],  # Higher score for same chunk under different claim.
        }
    )
    qid = make_question_id("test")
    c0 = _claim(qid, 0, text="Benefit is ₹6,000.", search_query="annual amount")
    c1 = _claim(
        qid,
        1,
        claim_type=ClaimType.VERIFICATION,
        text="Land must be under 2 hectares.",
        search_query="land limit",
    )
    c2 = _claim(
        qid,
        2,
        claim_type=ClaimType.MISSING_INFO,
        text="Applicant landholding is not stated.",
        search_query=None,
    )

    extractor = EvidenceExtractor(retriever, top_k=5)
    chunk_store: dict[str, RetrievedChunk] = {}
    seen_pairs: set[tuple[str, str]] = set()

    # Pass claims out of order to verify canonical ordering.
    evidence = extractor.extract([c2, c1, c0], chunk_store, seen_pairs, retrieval_round=0)

    assert extractor.last_call_count == 2  # MISSING_INFO skipped completely.
    assert len(retriever.calls) == 2
    assert len(chunk_store) == 1
    assert chunk_store["doc1::chunk::0001"].retrieval_score == pytest.approx(0.88)
    assert chunk_store["doc1::chunk::0001"].source_citation == "[Scheme-A] scheme_a.pdf (Page 3)"
    assert chunk_store["doc1::chunk::0001"].retrieval_round == 0

    assert len(evidence) == 2
    assert evidence[0].claim_id == c0.claim_id
    assert evidence[1].claim_id == c1.claim_id
    assert evidence[0].evidence_id != evidence[1].evidence_id
    assert seen_pairs == {
        (c0.claim_id, "doc1::chunk::0001"),
        (c1.claim_id, "doc1::chunk::0001"),
    }


def test_extractor_handles_empty_results_and_retriever_errors():
    retriever = FakeHybridRetriever(
        by_query={"ok query": []},
        raise_on_queries={"failing query"},
    )
    qid = make_question_id("err")
    c0 = _claim(qid, 0, text="Claim failing", search_query="failing query")
    c1 = _claim(qid, 1, text="Claim empty", search_query="ok query")

    extractor = EvidenceExtractor(retriever)
    chunk_store: dict[str, RetrievedChunk] = {}
    seen_pairs: set[tuple[str, str]] = set()

    evidence = extractor.extract([c0, c1], chunk_store, seen_pairs, retrieval_round=0)
    assert extractor.last_call_count == 2
    assert evidence == []
    assert chunk_store == {}
    assert seen_pairs == set()


# ==============================================================================
# 3. TargetedRetriever Unit Tests
# ==============================================================================


def test_targeted_retriever_validation_and_strict_claim_filtering():
    verifier = ClaimVerifier(
        llm_client=RoutingLLMClient(
            lambda _p, _s: json.dumps({"label": "neutral", "confidence": 0.5})
        )
    )
    with pytest.raises(ValueError):
        TargetedRetriever(None, verifier)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TargetedRetriever(FakeHybridRetriever(), None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TargetedRetriever(FakeHybridRetriever(), verifier, top_k=0)

    retriever = FakeHybridRetriever()
    reform_llm = RoutingLLMClient(
        lambda _p, _s: json.dumps({"reformulated_query": "reformulated query"})
    )
    targeted = TargetedRetriever(
        hybrid_retriever=retriever,
        verifier=verifier,
        llm_client=reform_llm,
    )

    qid = make_question_id("filtering")
    periph = _claim(qid, 0, importance=ClaimImportance.PERIPHERAL, search_query="portal url")
    missing_info = _claim(
        qid,
        1,
        claim_type=ClaimType.MISSING_INFO,
        importance=ClaimImportance.CORE,
        search_query=None,
    )

    new_ev, new_vr = targeted.retrieve_for_missing([periph, missing_info], {}, [], set())
    assert new_ev == []
    assert new_vr == []
    assert retriever.calls == []
    assert reform_llm.calls == []


def test_targeted_retriever_reformulation_fallback_on_failures():
    qid = make_question_id("fallback")
    core_claim = _claim(
        qid,
        0,
        claim_type=ClaimType.VERIFICATION,
        text="Applicants must own less than 2 hectares of land.",
        search_query="Scheme-A Applicants must own less than 2 hectares of land.",
        scheme_name="Scheme-A",
    )
    verifier = ClaimVerifier(
        llm_client=RoutingLLMClient(
            lambda _p, _s: json.dumps({"label": "neutral", "confidence": 0.4})
        )
    )

    # 1. Timeout / connection error -> safe deterministic fallback preserving claim meaning.
    timeout_llm = RoutingLLMClient(lambda _p, _s: OllamaTimeoutError("timeout"))
    targeted_timeout = TargetedRetriever(FakeHybridRetriever(), verifier, llm_client=timeout_llm)
    fallback_q = targeted_timeout.reformulate_query(core_claim)
    assert "2 hectares" in fallback_q
    assert "official eligibility rules guidelines" in fallback_q

    # 2. Invalid JSON -> deterministic fallback.
    bad_json_llm = RoutingLLMClient(lambda _p, _s: "not valid json")
    targeted_bad = TargetedRetriever(FakeHybridRetriever(), verifier, llm_client=bad_json_llm)
    assert "2 hectares" in targeted_bad.reformulate_query(core_claim)

    # 3. Repeated identical query -> deterministic fallback modifies query cleanly.
    repeat_llm = RoutingLLMClient(
        lambda _p, _s: json.dumps({"reformulated_query": core_claim.search_query})
    )
    targeted_repeat = TargetedRetriever(FakeHybridRetriever(), verifier, llm_client=repeat_llm)
    diff_q = targeted_repeat.reformulate_query(core_claim)
    assert diff_q != core_claim.search_query
    assert "2 hectares" in diff_q


def test_targeted_retriever_dedup_round_metadata_and_retriever_error_recovery():
    qid = make_question_id("dedup round")
    c0 = _claim(qid, 0, text="Benefit amount is ₹6,000.", search_query="benefit query")
    c1 = _claim(qid, 1, text="Land limit is 2 hectares.", search_query="broken query")

    old_chunk = RetrievedChunk(
        chunk_id="doc1::chunk::0001",
        doc_id="doc1",
        filename="rules.pdf",
        page_number=1,
        scheme_name="Scheme-A",
        passage_text="Scheme-A provides ₹6,000 per year to eligible farmers.",
        source_citation="[Scheme-A] rules.pdf (Page 1)",
        retrieval_score=0.5,
        retrieval_round=0,
    )
    chunk_store = {old_chunk.chunk_id: old_chunk}
    old_eu = EvidenceUnit(
        evidence_id=make_evidence_id(c0.claim_id, old_chunk.chunk_id),
        claim_id=c0.claim_id,
        chunk_id=old_chunk.chunk_id,
        relevant_span=old_chunk.passage_text,
        retrieval_round=0,
    )
    seen_pairs = {(c0.claim_id, old_chunk.chunk_id)}

    new_sr = _search_result(
        "doc1::chunk::0002",
        "doc1",
        "rules.pdf",
        4,
        "Eligible farmers hold less than ₹6,000 grant rules and ₹6,000 per year.",
        score=0.72,
    )
    dup_sr = _search_result(
        "doc1::chunk::0001",
        "doc1",
        "rules.pdf",
        1,
        old_chunk.passage_text,
        score=0.91,
    )

    retriever = FakeHybridRetriever(
        by_query={"expanded benefit": [dup_sr, new_sr]},
        raise_on_queries={"expanded broken"},
    )
    verify_calls: list[str] = []

    def _verify_route(prompt: str, system_prompt: str | None) -> str:
        sys_txt = (system_prompt or "").lower()
        if "reformulation" in sys_txt:
            if "Benefit amount" in prompt:
                return json.dumps({"reformulated_query": "expanded benefit"})
            return json.dumps({"reformulated_query": "expanded broken"})
        verify_calls.append(prompt)
        return json.dumps(
            {
                "label": "supports",
                "confidence": 0.9,
                "cited_span": "₹6,000 per year",
                "reasoning": "States the annual amount directly.",
            }
        )

    llm = RoutingLLMClient(_verify_route)
    verifier = ClaimVerifier(llm_client=llm)
    targeted = TargetedRetriever(
        retriever, verifier, validator=EvidenceValidator({}), llm_client=llm
    )

    # Pass duplicate c0 entries + failing c1; should process c0 once, recover on c1 error.
    new_ev, new_vr = targeted.retrieve_for_missing(
        missing_claims=[c0, c0, c1],
        chunk_store=chunk_store,
        existing_evidence=[old_eu],
        seen_pairs=seen_pairs,
    )

    assert targeted.last_retrieval_calls == 2
    assert len(verify_calls) == 1  # dup_sr skipped for c0, ONLY new_sr verified!
    assert len(new_ev) == 1
    assert new_ev[0].chunk_id == "doc1::chunk::0002"
    assert new_ev[0].retrieval_round == 1
    assert len(new_vr) == 1
    assert new_vr[0].is_valid is True
    assert new_vr[0].label == VerificationLabel.SUPPORTS
    # Old chunk preserved round=0 and updated higher score.
    assert chunk_store["doc1::chunk::0001"].retrieval_round == 0
    assert chunk_store["doc1::chunk::0001"].retrieval_score == pytest.approx(0.91)
    assert chunk_store["doc1::chunk::0002"].retrieval_round == 1


# ==============================================================================
# 4. ReasoningPipeline Integration Scenarios (Fake Retriever + Mocked LLM)
# ==============================================================================


def test_pipeline_constructor_validation():
    class _OpaqueExtractor:
        def extract(self, *args, **kwargs):
            return []

    with pytest.raises(ValueError):
        ReasoningPipeline()
    with pytest.raises(ValueError):
        ReasoningPipeline(extractor=_OpaqueExtractor())  # type: ignore[arg-type]
    # OK when extractor supplied without explicit hybrid_retriever if targeted also supplied:
    r = FakeHybridRetriever()
    c = RoutingLLMClient(lambda _p, _s: "{}")
    v = ClaimVerifier(llm_client=c)
    p = ReasoningPipeline(
        decomposer=ClaimDecomposer(llm_client=c),
        extractor=EvidenceExtractor(r),
        verifier=v,
        targeted_retriever=TargetedRetriever(r, v, llm_client=c),
    )
    with pytest.raises(ValueError):
        p.reason("   ")


def test_pipeline_single_and_multi_claim_shared_chunk_success():
    question = "What is Scheme Alpha's benefit amount and land ceiling?"
    qid = make_question_id(question)
    shared_chunk = _search_result(
        "alpha::chunk::0001",
        "alpha_doc",
        "alpha_guidelines.pdf",
        2,
        "Scheme Alpha provides ₹6,000 per year to households owning less than 2 hectares of land.",
        scheme_name="Scheme-Alpha",
        score=0.045,
    )
    retriever = FakeHybridRetriever(
        by_query={
            "benefit amount": [shared_chunk],
            "land ceiling": [shared_chunk],
        }
    )

    decomp_payload = {
        "language": "en",
        "claims": [
            {
                "claim_type": "factual",
                "importance": "core",
                "text": "Scheme Alpha provides ₹6,000 per year.",
                "original_text": "Scheme Alpha provides ₹6,000 per year.",
                "search_query": "Scheme Alpha benefit amount",
                "scheme_name": "Scheme-Alpha",
                "source_phrase": "benefit amount",
            },
            {
                "claim_type": "verification",
                "importance": "core",
                "text": "Eligible households must own less than 2 hectares of land.",
                "original_text": "Eligible households must own less than 2 hectares of land.",
                "search_query": "Scheme Alpha land ceiling",
                "scheme_name": "Scheme-Alpha",
                "source_phrase": "land ceiling",
            },
        ],
    }

    def _verify(claim_txt: str, _passage: str) -> dict[str, Any]:
        if "₹6,000" in claim_txt:
            return {
                "label": "supports",
                "confidence": 0.94,
                "cited_span": "provides ₹6,000 per year",
                "reasoning": "Directly confirms annual benefit amount.",
            }
        return {
            "label": "supports",
            "confidence": 0.89,
            "cited_span": "owning less than 2 hectares of land",
            "reasoning": "Directly states the land ceiling requirement.",
        }

    pipeline, _ = _build_routing_pipeline(
        decomp_payload=decomp_payload,
        verify_fn=_verify,
        retriever=retriever,
    )

    result = pipeline.reason(question)
    assert isinstance(result, ReasoningResult)
    assert result.question_id == qid
    assert result.language == "en"
    assert result.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert result.gate_decision.covered_count == 2
    assert result.gate_decision.total_core == 2
    assert result.gate_decision.retrieval_round == 0
    assert result.total_retrieval_rounds == 1
    assert result.total_retrieval_calls == 2
    assert result.total_chunks_retrieved == 1  # Deduplicated shared chunk!
    assert result.total_verified_pairs == 2  # Two distinct (claim_id, chunk_id) verifications!
    assert len(result.evidence_units) == 2
    assert result.unverified_claims == []
    assert result.missing_info_claims == []
    assert result.all_citations == ["[Scheme-Alpha] alpha_guidelines.pdf (Page 2)"]
    assert result.validation_passed is True
    assert result.reasoning_latency_ms >= 0.0

    # Full JSON serialization roundtrip intact.
    restored = ReasoningResult.model_validate_json(result.model_dump_json())
    assert restored == result

    # Also test single-claim simple question.
    single_q = "What is Scheme Alpha's benefit amount?"
    single_pipeline, _ = _build_routing_pipeline(
        decomp_payload={"language": "en", "claims": [decomp_payload["claims"][0]]},
        verify_fn=_verify,
        retriever=FakeHybridRetriever(by_query={"benefit amount": [shared_chunk]}),
    )
    single_res = single_pipeline.reason(single_q)
    assert single_res.gate_decision.total_core == 1
    assert single_res.gate_decision.covered_count == 1
    assert single_res.total_verified_pairs == 1


def test_pipeline_targeted_retrieval_discovers_new_evidence_in_one_round():
    question = "Does Scheme Beta require income under ₹1,50,000?"
    wrong_chunk = _search_result(
        "beta::chunk::0001",
        "beta_doc",
        "beta_faq.pdf",
        1,
        "Scheme Beta applications are submitted at community centers.",
        scheme_name="Scheme-Beta",
        score=0.25,
    )
    target_chunk = _search_result(
        "beta::chunk::0002",
        "beta_doc",
        "beta_rules.pdf",
        4,
        "Household income ceiling for Scheme Beta is strictly below ₹1,50,000 per annum.",
        scheme_name="Scheme-Beta",
        score=0.92,
    )
    retriever = FakeHybridRetriever(
        by_query={
            "initial beta query": [wrong_chunk],
            "household income ceiling rule": [wrong_chunk, target_chunk],
        }
    )

    decomp_payload = {
        "language": "en",
        "claims": [
            {
                "claim_type": "verification",
                "importance": "core",
                "text": "Scheme Beta requires household income below ₹1,50,000.",
                "original_text": "Scheme Beta requires household income below ₹1,50,000.",
                "search_query": "initial beta query",
                "scheme_name": "Scheme-Beta",
                "source_phrase": "income under ₹1,50,000",
            }
        ],
    }

    def _verify(_claim: str, passage: str) -> dict[str, Any]:
        if "₹1,50,000" in passage:
            return {
                "label": "supports",
                "confidence": 0.95,
                "cited_span": "strictly below ₹1,50,000 per annum",
                "reasoning": "States income ceiling directly.",
            }
        return {
            "label": "neutral",
            "confidence": 0.7,
            "cited_span": "",
            "reasoning": "Only mentions application location.",
        }

    pipeline, llm = _build_routing_pipeline(
        decomp_payload=decomp_payload,
        verify_fn=_verify,
        reformulate_fn=lambda _p: {
            "reformulated_query": "Scheme-Beta household income ceiling rule"
        },
        retriever=retriever,
    )

    result = pipeline.reason(question)
    assert result.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert result.gate_decision.retrieval_round == 1
    assert result.total_retrieval_rounds == 2
    assert result.total_retrieval_calls == 2
    assert result.total_chunks_retrieved == 2
    # wrong_chunk must NOT be re-verified in round 1! Total = 1 (round 0) + 1 (round 1) = 2.
    assert result.total_verified_pairs == 2
    assert result.chunk_store["beta::chunk::0001"].retrieval_round == 0
    assert result.chunk_store["beta::chunk::0002"].retrieval_round == 1
    assert (
        result.gate_decision.per_claim[0].best_citation == "[Scheme-Beta] beta_rules.pdf (Page 4)"
    )
    assert result.all_citations == ["[Scheme-Beta] beta_rules.pdf (Page 4)"]

    # Count verifier LLM calls: must be exactly 2 (never 3 for duplicate wrong_chunk).
    verify_llm_calls = [
        c for c in llm.calls if "evidence verification module" in (c["system_prompt"] or "").lower()
    ]
    assert len(verify_llm_calls) == 2


def test_pipeline_peripheral_missing_and_missing_info_do_not_trigger_retrieval():
    # Scenario A: Core covered + Peripheral missing -> SUFFICIENT in 1 round (no targeted call).
    q_periph = "What is Scheme Gamma's annual aid and portal link?"
    core_chunk = _search_result(
        "gamma::chunk::0001",
        "gamma",
        "gamma.pdf",
        1,
        "Scheme Gamma grants ₹5,000 annually.",
        scheme_name="Scheme-Gamma",
    )
    ret_periph = FakeHybridRetriever(by_query={"annual aid": [core_chunk], "portal link": []})
    pipeline_periph, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Scheme Gamma grants ₹5,000 annually.",
                    "original_text": "Scheme Gamma grants ₹5,000 annually.",
                    "search_query": "annual aid",
                    "scheme_name": "Scheme-Gamma",
                    "source_phrase": "annual aid",
                },
                {
                    "claim_type": "factual",
                    "importance": "peripheral",
                    "text": "Scheme Gamma has an online portal.",
                    "original_text": "Scheme Gamma has an online portal.",
                    "search_query": "portal link",
                    "scheme_name": "Scheme-Gamma",
                    "source_phrase": "portal link",
                },
            ],
        },
        verify_fn=lambda _c, _p: {
            "label": "supports",
            "confidence": 0.9,
            "cited_span": "grants ₹5,000 annually",
            "reasoning": "Confirms grant.",
        },
        retriever=ret_periph,
    )
    res_periph = pipeline_periph.reason(q_periph)
    assert res_periph.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert res_periph.total_retrieval_rounds == 1
    assert res_periph.total_retrieval_calls == 2  # Only round 0 calls, no targeted call!
    assert len(ret_periph.calls) == 2

    # Scenario B: Question yielding ONLY MISSING_INFO -> zero retrieval calls!
    q_missing_only = "Check if my details qualify."
    ret_missing = FakeHybridRetriever()
    pipeline_missing, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "missing_info",
                    "importance": "core",
                    "text": "Applicant age and income are not stated in the question.",
                    "original_text": "Applicant age and income are not stated in the question.",
                    "search_query": None,
                    "scheme_name": None,
                    "source_phrase": "my details",
                }
            ],
        },
        verify_fn=lambda _c, _p: {"label": "neutral", "confidence": 0.0},
        retriever=ret_missing,
    )
    res_missing = pipeline_missing.reason(q_missing_only)
    assert res_missing.total_retrieval_calls == 0
    assert res_missing.total_retrieval_rounds == 0
    assert len(ret_missing.calls) == 0
    assert len(res_missing.missing_info_claims) == 1
    assert res_missing.unverified_claims == []
    assert res_missing.gate_decision.overall == OverallSufficiency.SUFFICIENT


def test_pipeline_targeted_duplicate_only_and_nothing_found_stops_after_one_round():
    # Targeted returns exact same chunk or nothing -> capped at round 1 (total_retrieval_rounds=2).
    q = "What is the interest subsidy rate in Scheme Delta?"
    dup_chunk = _search_result(
        "delta::chunk::0001",
        "delta",
        "delta.pdf",
        2,
        "Scheme Delta overview brochure.",
        scheme_name="Scheme-Delta",
        score=0.5,
    )
    retriever = FakeHybridRetriever(
        by_query={
            "delta initial": [dup_chunk],
            "delta reformulated": [dup_chunk],  # Same chunk returned again!
        }
    )
    pipeline, _llm = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Scheme Delta offers interest subsidy.",
                    "original_text": "Scheme Delta offers interest subsidy.",
                    "search_query": "delta initial",
                    "scheme_name": "Scheme-Delta",
                    "source_phrase": "interest subsidy rate",
                }
            ],
        },
        verify_fn=lambda _c, _p: {
            "label": "neutral",
            "confidence": 0.6,
            "cited_span": "",
            "reasoning": "Brochure lacks subsidy rate.",
        },
        reformulate_fn=lambda _p: {"reformulated_query": "delta reformulated"},
        retriever=retriever,
    )

    result = pipeline.reason(q)
    assert result.gate_decision.overall == OverallSufficiency.INSUFFICIENT
    assert result.gate_decision.retrieval_round == 1
    assert result.total_retrieval_rounds == 2
    assert result.total_retrieval_calls == 2  # Never enters a 3rd retrieval round!
    assert result.total_chunks_retrieved == 1
    assert result.total_verified_pairs == 1  # Duplicate in round 1 was NOT re-verified!
    assert len(result.unverified_claims) == 1

    # Also check case where targeted round finds 0 chunks at all.
    empty_targeted_ret = FakeHybridRetriever(
        by_query={"delta initial": [], "delta reformulated": []}
    )
    pipeline_empty, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Scheme Delta offers interest subsidy.",
                    "original_text": "Scheme Delta offers interest subsidy.",
                    "search_query": "delta initial",
                    "scheme_name": "Scheme-Delta",
                    "source_phrase": "interest subsidy rate",
                }
            ],
        },
        verify_fn=lambda _c, _p: {"label": "neutral", "confidence": 0.0},
        reformulate_fn=lambda _p: {"reformulated_query": "delta reformulated"},
        retriever=empty_targeted_ret,
    )
    res_empty = pipeline_empty.reason(q)
    assert res_empty.gate_decision.overall == OverallSufficiency.INSUFFICIENT
    assert res_empty.total_retrieval_rounds == 2
    assert res_empty.total_chunks_retrieved == 0
    assert len(res_empty.unverified_claims) == 1


def test_pipeline_conflicting_official_evidence_and_unresolved_provenance():
    q = "What is the annual assistance in Scheme Epsilon?"
    c_old = _search_result(
        "eps1::chunk::0001",
        "eps1",
        "eps_2022.pdf",
        1,
        "Scheme Epsilon provides ₹6,000 per year to registered households.",
        scheme_name="Scheme-Epsilon",
        score=0.9,
    )
    c_new = _search_result(
        "eps2::chunk::0001",
        "eps2",
        "eps_2025.pdf",
        3,
        "Scheme Epsilon provides ₹8,000 per year to registered households.",
        scheme_name="Scheme-Epsilon",
        score=0.88,
    )
    retriever = FakeHybridRetriever(by_query={"epsilon assistance": [c_old, c_new]})

    def _verify(_claim: str, passage: str) -> dict[str, Any]:
        if "₹6,000" in passage:
            return {
                "label": "supports",
                "confidence": 0.91,
                "cited_span": "provides ₹6,000 per year",
                "reasoning": "States ₹6,000 annual benefit.",
            }
        return {
            "label": "supports",
            "confidence": 0.90,
            "cited_span": "provides ₹8,000 per year",
            "reasoning": "States ₹8,000 annual benefit.",
        }

    pipeline, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Scheme Epsilon provides annual financial assistance.",
                    "original_text": "Scheme Epsilon provides annual financial assistance.",
                    "search_query": "epsilon assistance",
                    "scheme_name": "Scheme-Epsilon",
                    "source_phrase": "annual assistance",
                }
            ],
        },
        verify_fn=_verify,
        retriever=retriever,
    )

    result = pipeline.reason(q)
    assert result.gate_decision.overall == OverallSufficiency.CONFLICT
    assert result.gate_decision.per_claim[0].status == ClaimStatus.CONFLICT
    assert len(result.conflicts) == 1
    assert result.conflicts[0].conflict_type == ConflictType.VALUE_DISAGREEMENT
    assert result.conflicts[0].resolved is False
    assert len(result.unverified_claims) == 1
    assert result.all_citations == [
        "[Scheme-Epsilon] eps_2022.pdf (Page 1)",
        "[Scheme-Epsilon] eps_2025.pdf (Page 3)",
    ]
    assert result.total_retrieval_rounds == 1  # No MISSING core claims -> no targeted round.


def test_pipeline_fabricated_citation_rejected_and_mixed_valid_support_preserved():
    q = "What benefit does Scheme Zeta offer?"
    bad_chunk = _search_result(
        "zeta::chunk::0001",
        "zeta",
        "zeta.pdf",
        1,
        "Scheme Zeta supports small artisans with toolkits.",
        scheme_name="Scheme-Zeta",
        score=0.9,
    )
    good_chunk = _search_result(
        "zeta::chunk::0002",
        "zeta",
        "zeta.pdf",
        2,
        "Scheme Zeta provides ₹15,000 toolkit voucher for artisans.",
        scheme_name="Scheme-Zeta",
        score=0.8,
    )

    # Case 1: Only fabricated citation -> must remain MISSING (never false COVERED!).
    p_bad_only, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Scheme Zeta provides ₹15,000 voucher.",
                    "original_text": "Scheme Zeta provides ₹15,000 voucher.",
                    "search_query": "zeta benefit",
                    "scheme_name": "Scheme-Zeta",
                    "source_phrase": "benefit",
                }
            ],
        },
        verify_fn=lambda _c, _p: {
            "label": "supports",
            "confidence": 0.99,
            "cited_span": "provides ₹15,000 toolkit voucher",  # NOT in bad_chunk!
            "reasoning": "Hallucinated span.",
        },
        reformulate_fn=lambda _p: {"reformulated_query": "zeta reformulated"},
        retriever=FakeHybridRetriever(
            by_query={"zeta benefit": [bad_chunk], "zeta reformulated": []}
        ),
    )
    res_bad = p_bad_only.reason(q)
    assert res_bad.gate_decision.overall == OverallSufficiency.INSUFFICIENT
    assert res_bad.gate_decision.per_claim[0].status == ClaimStatus.MISSING
    assert res_bad.gate_decision.per_claim[0].status_reason == "validation_failure"
    assert res_bad.gate_decision.per_claim[0].invalid_evidence_count == 1
    assert res_bad.validation_passed is False
    assert res_bad.all_citations == []

    # Case 2: One fabricated citation + one valid citation -> valid support still satisfies COVERED!
    p_mixed, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Scheme Zeta provides ₹15,000 voucher.",
                    "original_text": "Scheme Zeta provides ₹15,000 voucher.",
                    "search_query": "zeta benefit",
                    "scheme_name": "Scheme-Zeta",
                    "source_phrase": "benefit",
                }
            ],
        },
        verify_fn=lambda _c, passage: {
            "label": "supports",
            "confidence": 0.92,
            "cited_span": "provides ₹15,000 toolkit voucher",  # Valid only in good_chunk!
            "reasoning": "Confirms voucher amount.",
        },
        retriever=FakeHybridRetriever(by_query={"zeta benefit": [bad_chunk, good_chunk]}),
    )
    res_mixed = p_mixed.reason(q)
    assert res_mixed.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert res_mixed.gate_decision.per_claim[0].status == ClaimStatus.COVERED
    assert res_mixed.gate_decision.per_claim[0].invalid_evidence_count == 1
    assert res_mixed.validation_passed is False  # One sibling failed validation.
    assert res_mixed.all_citations == ["[Scheme-Zeta] zeta.pdf (Page 2)"]


def test_pipeline_verifier_error_and_timeout_distinct_from_neutral():
    q = "What is Scheme Theta's coverage limit?"
    chunk = _search_result(
        "theta::chunk::0001",
        "theta",
        "theta.pdf",
        1,
        "Scheme Theta provides ₹5,00,000 annual health coverage.",
        scheme_name="Scheme-Theta",
    )
    retriever = FakeHybridRetriever(by_query={"theta coverage": [chunk]})

    pipeline, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Scheme Theta offers ₹5,00,000 health coverage.",
                    "original_text": "Scheme Theta offers ₹5,00,000 health coverage.",
                    "search_query": "theta coverage",
                    "scheme_name": "Scheme-Theta",
                    "source_phrase": "coverage limit",
                }
            ],
        },
        verify_fn=lambda _c, _p: OllamaTimeoutError("Read timeout during verification"),
        retriever=retriever,
    )

    result = pipeline.reason(q)
    assert result.gate_decision.overall == OverallSufficiency.INSUFFICIENT
    assert result.gate_decision.per_claim[0].status == ClaimStatus.MISSING
    assert result.gate_decision.per_claim[0].status_reason == "verifier_error"
    assert len(result.gate_decision.per_claim[0].error_evidence) == 1
    assert result.gate_decision.per_claim[0].neutral_evidence == []
    assert result.verifications[0].label == VerificationLabel.ERROR
    assert result.validation_passed is False


def test_pipeline_empty_and_failed_decomposition_abstain_safely():
    retriever = FakeHybridRetriever(by_query={"": [_search_result("x::0", "x", "x.pdf", 1, "x")]})

    # Empty decomposition (vague user prompt like "help")
    p_empty, _ = _build_routing_pipeline(
        decomp_payload={"language": "en", "claims": []},
        verify_fn=lambda _c, _p: {},
        retriever=retriever,
    )
    res_empty = p_empty.reason("help")
    assert res_empty.decomposition.status == DecompositionStatus.EMPTY
    assert res_empty.gate_decision.overall == OverallSufficiency.INSUFFICIENT
    assert res_empty.total_retrieval_rounds == 0
    assert res_empty.total_retrieval_calls == 0
    assert res_empty.chunk_store == {}
    assert retriever.calls == []

    # Failed decomposition (Ollama unreachable / connection error)
    p_failed, _ = _build_routing_pipeline(
        decomp_payload=OllamaConnectionError("Connection refused at localhost:11434"),
        verify_fn=lambda _c, _p: {},
        retriever=retriever,
    )
    res_failed = p_failed.reason("What is Scheme A?")
    assert res_failed.decomposition.status == DecompositionStatus.FAILED
    assert "Connection refused" in (res_failed.decomposition.error_message or "")
    assert res_failed.gate_decision.overall == OverallSufficiency.INSUFFICIENT
    assert res_failed.total_retrieval_rounds == 0
    assert res_failed.total_retrieval_calls == 0
    assert res_failed.validation_passed is False
    assert retriever.calls == []


def test_pipeline_stable_ordering_across_shuffled_claims():
    question = "Scheme Omega amount, age limit, and my income?"
    qid = make_question_id(question)
    base_claims = [
        _claim(
            qid,
            0,
            claim_type=ClaimType.FACTUAL,
            text="Scheme Omega provides ₹10,000.",
            search_query="omega amount",
        ),
        _claim(
            qid,
            1,
            claim_type=ClaimType.VERIFICATION,
            text="Minimum age is 21 years.",
            search_query="omega age",
        ),
        _claim(
            qid,
            2,
            claim_type=ClaimType.MISSING_INFO,
            text="Applicant income is not stated.",
            search_query=None,
        ),
    ]
    c_amt = _search_result("z_doc::0", "z_doc", "omega.pdf", 2, "Provides ₹10,000 per year.")
    c_age = _search_result("a_doc::0", "a_doc", "omega.pdf", 1, "Minimum age is 21 years.")
    retriever = FakeHybridRetriever(by_query={"omega amount": [c_amt], "omega age": [c_age]})

    def _run_with_order(ordered: list[Claim]) -> ReasoningResult:
        class _StaticDecomposer:
            def decompose(self, q: str, scheme_hint: str | None = None) -> DecompositionResult:
                return DecompositionResult(
                    question_id=qid,
                    original_question=q,
                    language="en",
                    claims=ordered,
                    status=DecompositionStatus.SUCCESS,
                )

        def _verify_route(prompt: str, _sys: str | None) -> str:
            if "₹10,000" in prompt:
                return json.dumps(
                    {
                        "label": "supports",
                        "confidence": 0.9,
                        "cited_span": "Provides ₹10,000 per year",
                        "reasoning": "Confirms amount.",
                    }
                )
            return json.dumps(
                {
                    "label": "supports",
                    "confidence": 0.9,
                    "cited_span": "Minimum age is 21 years",
                    "reasoning": "Confirms age.",
                }
            )

        llm = RoutingLLMClient(_verify_route)
        pipeline = ReasoningPipeline(
            decomposer=_StaticDecomposer(),  # type: ignore[arg-type]
            hybrid_retriever=retriever,
            llm_client=llm,
        )
        return pipeline.reason(question)

    baseline = _run_with_order(list(base_claims))
    rng = random.Random(123)
    for _ in range(4):
        shuffled = list(base_claims)
        rng.shuffle(shuffled)
        trial = _run_with_order(shuffled)
        assert list(trial.chunk_store.keys()) == sorted(trial.chunk_store.keys())
        assert trial.gate_decision == baseline.gate_decision
        assert trial.evidence_units == baseline.evidence_units
        assert [
            (
                v.claim_id,
                v.evidence_id,
                v.chunk_id,
                v.label,
                v.confidence,
                v.cited_span,
                v.reasoning,
                v.is_valid,
                v.validation_errors,
            )
            for v in trial.verifications
        ] == [
            (
                v.claim_id,
                v.evidence_id,
                v.chunk_id,
                v.label,
                v.confidence,
                v.cited_span,
                v.reasoning,
                v.is_valid,
                v.validation_errors,
            )
            for v in baseline.verifications
        ]
        assert trial.all_citations == baseline.all_citations
        assert trial.missing_info_claims == baseline.missing_info_claims


@pytest.mark.parametrize(
    ("lang", "question", "source_phrase", "orig_text", "en_text", "search_q", "passage", "span"),
    [
        (
            "hi",
            "कृषि सहायता योजना में प्रति वर्ष कितना पैसा मिलता है?",
            "प्रति वर्ष कितना पैसा",
            "कृषि सहायता योजना में प्रति वर्ष ₹6,000 मिलते हैं।",
            "Krishi Sahayata scheme provides ₹6,000 per year.",
            "Krishi Sahayata annual benefit amount",
            "कृषि सहायता योजना के अंतर्गत पात्र किसानों को प्रति वर्ष ₹6,000 दिए जाते हैं।",
            "प्रति वर्ष ₹6,000 दिए जाते हैं",
        ),
        (
            "hinglish",
            "Kya Krishi Sahayata yojana me 2 hectare zameen ki limit hai aur mai eligible hu?",
            "2 hectare zameen ki limit",
            "Krishi Sahayata yojana me 2 hectare tak cultivable zameen honi chahiye.",
            "Krishi Sahayata scheme requires cultivable land up to 2 hectares.",
            "Krishi Sahayata 2 hectare land limit",
            "Eligibility criterion: Farmers must hold cultivable land up to 2 hectares.",
            "cultivable land up to 2 hectares",
        ),
        (
            "en",
            "What is the annual assistance under Synthetic Krishi Sahayata?",
            "annual assistance",
            "Synthetic Krishi Sahayata provides ₹6,000 annually.",
            "Synthetic Krishi Sahayata provides ₹6,000 annually.",
            "Synthetic Krishi Sahayata annual assistance",
            "Under Synthetic Krishi Sahayata, eligible households receive ₹6,000 per year.",
            "receive ₹6,000 per year",
        ),
    ],
)
def test_pipeline_multilingual_hindi_english_hinglish(
    lang: str,
    question: str,
    source_phrase: str,
    orig_text: str,
    en_text: str,
    search_q: str,
    passage: str,
    span: str,
):
    chunk = _search_result(
        "multi::chunk::0001",
        "multi_doc",
        "krishi_guidelines.pdf",
        3,
        passage,
        scheme_name="Krishi-Sahayata",
    )
    claims_payload: list[dict[str, Any]] = [
        {
            "claim_type": "verification" if lang == "hinglish" else "factual",
            "importance": "core",
            "text": en_text,
            "original_text": orig_text,
            "search_query": search_q,
            "scheme_name": "Krishi-Sahayata",
            "source_phrase": source_phrase,
        }
    ]
    if lang == "hinglish":
        claims_payload.append(
            {
                "claim_type": "missing_info",
                "importance": "core",
                "text": "Applicant's actual landholding is not stated.",
                "original_text": "Aavedak ki zameen ka area question me nahi diya hai.",
                "search_query": None,
                "scheme_name": "Krishi-Sahayata",
                "source_phrase": "mai eligible hu",
            }
        )

    pipeline, _ = _build_routing_pipeline(
        decomp_payload={"language": lang, "claims": claims_payload},
        verify_fn=lambda _c, _p: {
            "label": "supports",
            "confidence": 0.91,
            "cited_span": span,
            "reasoning": "Directly confirms the rule in official passage.",
        },
        retriever=FakeHybridRetriever(by_query={search_q: [chunk]}),
    )

    result = pipeline.reason(question)
    assert result.language == lang
    assert result.decomposition.claims[0].original_text == orig_text
    assert result.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert result.all_citations == ["[Krishi-Sahayata] krishi_guidelines.pdf (Page 3)"]
    if lang == "hinglish":
        assert len(result.missing_info_claims) == 1
        assert result.total_retrieval_calls == 1  # MISSING_INFO skipped!
    else:
        assert result.missing_info_claims == []


def test_pipeline_conflict_plus_missing_triggers_targeted_for_missing_only():
    q = "What is Scheme Iota's annual benefit and upper age limit?"
    c_ben_a = _search_result("iota1::0", "iota1", "iota_a.pdf", 1, "Benefit is ₹5,000 per year.")
    c_ben_b = _search_result("iota2::0", "iota2", "iota_b.pdf", 1, "Benefit is ₹9,000 per year.")
    c_age = _search_result(
        "iota3::0", "iota3", "iota_age.pdf", 2, "Maximum applicant age is 60 years."
    )

    retriever = FakeHybridRetriever(
        by_query={
            "iota benefit": [c_ben_a, c_ben_b],
            "iota age init": [],
            "iota age reformulated": [c_age],
        }
    )

    def _verify(_claim: str, passage: str) -> dict[str, Any]:
        if "₹5,000" in passage:
            return {
                "label": "supports",
                "confidence": 0.9,
                "cited_span": "Benefit is ₹5,000 per year.",
                "reasoning": "States ₹5,000.",
            }
        if "₹9,000" in passage:
            return {
                "label": "supports",
                "confidence": 0.9,
                "cited_span": "Benefit is ₹9,000 per year.",
                "reasoning": "States ₹9,000.",
            }
        return {
            "label": "supports",
            "confidence": 0.93,
            "cited_span": "Maximum applicant age is 60 years.",
            "reasoning": "Confirms upper age limit.",
        }

    pipeline, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Scheme Iota provides an annual benefit.",
                    "original_text": "Scheme Iota provides an annual benefit.",
                    "search_query": "iota benefit",
                    "scheme_name": "Scheme-A",
                    "source_phrase": "annual benefit",
                },
                {
                    "claim_type": "verification",
                    "importance": "core",
                    "text": "Upper age limit is 60 years.",
                    "original_text": "Upper age limit is 60 years.",
                    "search_query": "iota age init",
                    "scheme_name": "Scheme-A",
                    "source_phrase": "upper age limit",
                },
            ],
        },
        verify_fn=_verify,
        reformulate_fn=lambda _p: {"reformulated_query": "iota age reformulated"},
        retriever=retriever,
    )

    result = pipeline.reason(q)
    assert result.total_retrieval_rounds == 2
    assert result.total_retrieval_calls == 3  # 2 initial + 1 targeted ONLY for missing age claim.
    assert result.gate_decision.per_claim[0].status == ClaimStatus.CONFLICT
    assert result.gate_decision.per_claim[1].status == ClaimStatus.COVERED
    assert result.gate_decision.overall == OverallSufficiency.CONFLICT
    assert len(result.unverified_claims) == 1
    assert result.unverified_claims[0].claim_id == result.decomposition.claims[0].claim_id


def test_ollama_client_direct_http_mock_integration():
    """Verify ReasoningPipeline works end-to-end with real OllamaClient HTTP envelope parsing."""
    q = "What is Scheme K's benefit?"
    chunk = _search_result(
        "k::chunk::0001",
        "k_doc",
        "k_scheme.pdf",
        1,
        "Scheme K pays ₹3,000 per quarter.",
        scheme_name="Scheme-K",
    )

    def _http_handler(_req: httpx.Request) -> httpx.Response:
        body = json.loads(_req.content.decode("utf-8"))
        sys_txt = body.get("system", "").lower()
        if "claim decomposition" in sys_txt:
            inner = {
                "language": "en",
                "claims": [
                    {
                        "claim_type": "factual",
                        "importance": "core",
                        "text": "Scheme K pays ₹3,000 per quarter.",
                        "original_text": "Scheme K pays ₹3,000 per quarter.",
                        "search_query": "Scheme K benefit",
                        "scheme_name": "Scheme-K",
                        "source_phrase": "Scheme K's benefit",
                    }
                ],
            }
        else:
            inner = {
                "label": "supports",
                "confidence": 0.96,
                "cited_span": "pays ₹3,000 per quarter",
                "reasoning": "Directly confirms quarterly benefit.",
            }
        return httpx.Response(
            200,
            json={"model": "qwen2.5:7b-instruct", "response": json.dumps(inner), "done": True},
        )

    client = OllamaClient(transport=httpx.MockTransport(_http_handler))
    pipeline = ReasoningPipeline(
        hybrid_retriever=FakeHybridRetriever(by_query={"scheme k benefit": [chunk]}),
        llm_client=client,
    )
    res = pipeline.reason(q)
    assert res.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert res.all_citations == ["[Scheme-K] k_scheme.pdf (Page 1)"]


# ==============================================================================
# 5. Stateless / Request-Scoped Validator & Canonical Scheme Alias Tests
# ==============================================================================


def test_shared_validator_does_not_mutate_or_contaminate_across_requests():
    """Verify two sequential requests with shared EvidenceValidator cannot cross-contaminate."""
    foreign_chunk = RetrievedChunk(
        chunk_id="foreign::chunk::0001",
        doc_id="foreign",
        filename="foreign_rules.pdf",
        page_number=1,
        scheme_name="Foreign-Scheme",
        passage_text="Foreign passage text providing ₹99,000 benefit.",
        source_citation="[Foreign-Scheme] foreign_rules.pdf (Page 1)",
        retrieval_score=0.9,
        retrieval_round=0,
    )
    initial_store = {foreign_chunk.chunk_id: foreign_chunk}
    shared_validator = EvidenceValidator(initial_store)

    chunk_r1 = _search_result(
        "r1::chunk::0001",
        "r1_doc",
        "r1.pdf",
        1,
        "Request one synthetic benefit is ₹4,000 per year.",
        scheme_name="Scheme-R1",
    )
    chunk_r2_r0 = _search_result(
        "r2::chunk::0000",
        "r2_doc",
        "r2_overview.pdf",
        1,
        "Request two general overview page.",
        scheme_name="Scheme-R2",
    )
    chunk_r2_r1 = _search_result(
        "r2::chunk::0001",
        "r2_doc",
        "r2.pdf",
        2,
        "Request two synthetic benefit is ₹7,000 per year.",
        scheme_name="Scheme-R2",
    )

    retriever = FakeHybridRetriever(
        by_query={
            "request one query": [chunk_r1],
            "request two initial": [chunk_r2_r0],
            "request two targeted": [chunk_r2_r1],
        }
    )

    class _CrossContaminatingVerifier(ClaimVerifier):
        """Returns valid verifications normally, or spoofs a wrong-request chunk_id."""

        def verify_batch(self, claims, evidence_units, chunk_store):
            results: list[VerificationResult] = []
            for eu in evidence_units:
                if "cross_foreign" in eu.claim_id or claims[0].text.startswith("Spoof"):
                    # Attempt to validate against foreign_chunk which is ONLY in initial_store!
                    results.append(
                        VerificationResult(
                            claim_id=eu.claim_id,
                            evidence_id=eu.evidence_id,
                            chunk_id=foreign_chunk.chunk_id,
                            label=VerificationLabel.SUPPORTS,
                            confidence=0.95,
                            cited_span="providing ₹99,000 benefit",
                            reasoning="Attempted cross-store validation.",
                        )
                    )
                elif eu.chunk_id == "r1::chunk::0001":
                    results.append(
                        VerificationResult(
                            claim_id=eu.claim_id,
                            evidence_id=eu.evidence_id,
                            chunk_id=eu.chunk_id,
                            label=VerificationLabel.SUPPORTS,
                            confidence=0.9,
                            cited_span="benefit is ₹4,000 per year",
                            reasoning="Confirmed in request 1.",
                        )
                    )
                else:
                    results.append(
                        VerificationResult(
                            claim_id=eu.claim_id,
                            evidence_id=eu.evidence_id,
                            chunk_id=eu.chunk_id,
                            label=VerificationLabel.NEUTRAL,
                            confidence=0.6,
                            cited_span="",
                            reasoning="Overview only.",
                        )
                    )
            return results

        def verify(self, claim, evidence, chunk_store):
            if claim.text.startswith("Spoof"):
                return VerificationResult(
                    claim_id=claim.claim_id,
                    evidence_id=evidence.evidence_id,
                    chunk_id=foreign_chunk.chunk_id,
                    label=VerificationLabel.SUPPORTS,
                    confidence=0.95,
                    cited_span="providing ₹99,000 benefit",
                    reasoning="Attempted cross-store validation in round 1.",
                )
            return VerificationResult(
                claim_id=claim.claim_id,
                evidence_id=evidence.evidence_id,
                chunk_id=evidence.chunk_id,
                label=VerificationLabel.SUPPORTS,
                confidence=0.92,
                cited_span="benefit is ₹7,000 per year",
                reasoning="Confirmed in request 2 targeted round.",
            )

    def _route(prompt: str, sys_prompt: str | None) -> str:
        sys_txt = (sys_prompt or "").lower()
        if "claim decomposition" in sys_txt:
            if "question one" in prompt:
                return json.dumps(
                    {
                        "language": "en",
                        "claims": [
                            {
                                "claim_type": "factual",
                                "importance": "core",
                                "text": "Request one benefit is ₹4,000.",
                                "original_text": "Request one benefit is ₹4,000.",
                                "search_query": "request one query",
                                "scheme_name": "Scheme-R1",
                                "source_phrase": "question one",
                            }
                        ],
                    }
                )
            if "spoof check" in prompt:
                return json.dumps(
                    {
                        "language": "en",
                        "claims": [
                            {
                                "claim_type": "factual",
                                "importance": "core",
                                "text": "Spoof foreign store check.",
                                "original_text": "Spoof foreign store check.",
                                "search_query": "request one query",
                                "scheme_name": "Scheme-R1",
                                "source_phrase": "spoof check",
                            }
                        ],
                    }
                )
            return json.dumps(
                {
                    "language": "en",
                    "claims": [
                        {
                            "claim_type": "factual",
                            "importance": "core",
                            "text": "Request two benefit is ₹7,000.",
                            "original_text": "Request two benefit is ₹7,000.",
                            "search_query": "request two initial",
                            "scheme_name": "Scheme-R2",
                            "source_phrase": "question two",
                        }
                    ],
                }
            )
        if "reformulation" in sys_txt:
            return json.dumps({"reformulated_query": "request two targeted"})
        return json.dumps(
            {"label": "neutral", "confidence": 0.5, "cited_span": "", "reasoning": "ok"}
        )

    llm = RoutingLLMClient(_route)
    verifier = _CrossContaminatingVerifier(llm_client=llm)
    pipeline = ReasoningPipeline(
        hybrid_retriever=retriever,
        verifier=verifier,
        validator=shared_validator,
        llm_client=llm,
    )

    res1 = pipeline.reason("What is question one?")
    assert res1.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert res1.all_citations == ["[Scheme-R1] r1.pdf (Page 1)"]

    # Request 2 uses a totally separate store and targeted round 1 without seeing r1 or foreign chunks.
    res2 = pipeline.reason("What is question two?")
    assert res2.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert res2.total_retrieval_rounds == 2
    assert res2.all_citations == ["[Scheme-R2] r2.pdf (Page 2)"]
    assert set(res2.chunk_store.keys()) == {"r2::chunk::0000", "r2::chunk::0001"}

    # Spoof check: even though shared_validator._chunk_store held foreign_chunk, request store rejects it.
    res_spoof = pipeline.reason("Run spoof check")
    assert res_spoof.gate_decision.overall == OverallSufficiency.INSUFFICIENT
    assert res_spoof.verifications[0].is_valid is False

    # Shared validator's own chunk_store reference & contents were NEVER mutated!
    assert shared_validator.chunk_store is initial_store
    assert list(shared_validator.chunk_store.keys()) == ["foreign::chunk::0001"]


def test_concurrent_requests_on_shared_pipeline_with_shared_validator():
    """Verify concurrent threads sharing one pipeline/validator never leak chunk stores."""
    initial_store: dict[str, RetrievedChunk] = {}
    shared_validator = EvidenceValidator(initial_store)

    chunk_a = _search_result(
        "conc_a::chunk::0001",
        "conc_a",
        "alpha_doc.pdf",
        1,
        "Alpha synthetic allowance is ₹5,000 annually.",
        scheme_name="Scheme-A",
    )
    chunk_b = _search_result(
        "conc_b::chunk::0001",
        "conc_b",
        "beta_doc.pdf",
        1,
        "Beta synthetic allowance is ₹9,000 annually.",
        scheme_name="Scheme-B",
    )

    def _delayed_retrieve(query: str, _top_k: int, _scheme: str | None) -> list[SearchResult]:
        time.sleep(0.01)
        if "alpha" in query.lower():
            return [chunk_a]
        return [chunk_b]

    def _route(prompt: str, sys_prompt: str | None) -> str:
        sys_txt = (sys_prompt or "").lower()
        time.sleep(0.005)
        if "claim decomposition" in sys_txt:
            if "alpha" in prompt.lower():
                return json.dumps(
                    {
                        "language": "en",
                        "claims": [
                            {
                                "claim_type": "factual",
                                "importance": "core",
                                "text": "Alpha allowance is ₹5,000.",
                                "original_text": "Alpha allowance is ₹5,000.",
                                "search_query": "alpha query",
                                "scheme_name": "Scheme-A",
                                "source_phrase": "Alpha question",
                            }
                        ],
                    }
                )
            return json.dumps(
                {
                    "language": "en",
                    "claims": [
                        {
                            "claim_type": "factual",
                            "importance": "core",
                            "text": "Beta allowance is ₹9,000.",
                            "original_text": "Beta allowance is ₹9,000.",
                            "search_query": "beta query",
                            "scheme_name": "Scheme-B",
                            "source_phrase": "Beta question",
                        }
                    ],
                }
            )
        if "₹5,000" in prompt:
            return json.dumps(
                {
                    "label": "supports",
                    "confidence": 0.9,
                    "cited_span": "Alpha synthetic allowance is ₹5,000 annually.",
                    "reasoning": "Confirms Alpha.",
                }
            )
        return json.dumps(
            {
                "label": "supports",
                "confidence": 0.9,
                "cited_span": "Beta synthetic allowance is ₹9,000 annually.",
                "reasoning": "Confirms Beta.",
            }
        )

    pipeline = ReasoningPipeline(
        hybrid_retriever=FakeHybridRetriever(handler=_delayed_retrieve),
        llm_client=RoutingLLMClient(_route),
        validator=shared_validator,
    )

    questions = ["Alpha question" if idx % 2 == 0 else "Beta question" for idx in range(8)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(pipeline.reason, questions))

    for q, res in zip(questions, results, strict=True):
        assert res.gate_decision.overall == OverallSufficiency.SUFFICIENT
        if q == "Alpha question":
            assert list(res.chunk_store.keys()) == ["conc_a::chunk::0001"]
            assert res.all_citations == ["[Scheme-A] alpha_doc.pdf (Page 1)"]
        else:
            assert list(res.chunk_store.keys()) == ["conc_b::chunk::0001"]
            assert res.all_citations == ["[Scheme-B] beta_doc.pdf (Page 1)"]

    assert shared_validator.chunk_store is initial_store
    assert shared_validator.chunk_store == {}


def test_request_scoped_validator_factory_injection():
    """Passing EvidenceValidator class or factory creates fresh validators per request."""
    created_stores: list[set[str]] = []

    def _factory(chunk_store: dict[str, RetrievedChunk]) -> EvidenceValidator:
        created_stores.append(set(chunk_store.keys()))
        return EvidenceValidator(chunk_store)

    chunk = _search_result(
        "fac::chunk::0001",
        "fac",
        "fac.pdf",
        1,
        "Factory synthetic scheme offers ₹1,000.",
        scheme_name="Factory-Scheme",
    )
    pipeline, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Factory scheme offers ₹1,000.",
                    "original_text": "Factory scheme offers ₹1,000.",
                    "search_query": "factory query",
                    "scheme_name": "Factory-Scheme",
                    "source_phrase": "Factory",
                }
            ],
        },
        verify_fn=lambda _c, _p: {
            "label": "supports",
            "confidence": 0.9,
            "cited_span": "offers ₹1,000.",
            "reasoning": "Confirms amount.",
        },
        retriever=FakeHybridRetriever(by_query={"factory query": [chunk]}),
        validator=_factory,  # type: ignore[arg-type]
    )

    res1 = pipeline.reason("Factory benefit question 1")
    res2 = pipeline.reason("Factory benefit question 2")
    assert res1.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert res2.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert created_stores == [{"fac::chunk::0001"}, {"fac::chunk::0001"}]

    # Passing EvidenceValidator class directly also acts as a request-scoped factory.
    pipeline_cls, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Factory scheme offers ₹1,000.",
                    "original_text": "Factory scheme offers ₹1,000.",
                    "search_query": "factory query",
                    "scheme_name": "Factory-Scheme",
                    "source_phrase": "Factory",
                }
            ],
        },
        verify_fn=lambda _c, _p: {
            "label": "supports",
            "confidence": 0.9,
            "cited_span": "offers ₹1,000.",
            "reasoning": "Confirms amount.",
        },
        retriever=FakeHybridRetriever(by_query={"factory query": [chunk]}),
        validator=EvidenceValidator,  # type: ignore[arg-type]
    )
    res_cls = pipeline_cls.reason("Factory class check")
    assert res_cls.gate_decision.overall == OverallSufficiency.SUFFICIENT


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        # 1. PM-Kisan aliases
        ("PM-Kisan", "PM-Kisan"),
        ("PM Kisan", "PM-Kisan"),
        ("PM KISAN", "PM-Kisan"),
        ("Pradhan Mantri Kisan Samman Nidhi", "PM-Kisan"),
        ("Pradhan Mantri Kisan Samman Nidhi (PM-KISAN)", "PM-Kisan"),
        ("पीएम-किसान", "PM-Kisan"),
        ("प्रधानमंत्री किसान सम्मान निधि", "PM-Kisan"),
        # 2. Ayushman Bharat aliases
        ("Ayushman Bharat", "Ayushman Bharat"),
        ("Ayushman Bharat (PM-JAY)", "Ayushman Bharat"),
        ("AB PM-JAY", "Ayushman Bharat"),
        ("PMJAY", "Ayushman Bharat"),
        ("Pradhan Mantri Jan Arogya Yojana", "Ayushman Bharat"),
        ("आयुष्मान भारत", "Ayushman Bharat"),
        # 3. PM Mudra Yojana aliases
        ("PM Mudra Yojana", "PM Mudra Yojana"),
        ("PM-MUDRA", "PM Mudra Yojana"),
        ("PMMY", "PM Mudra Yojana"),
        ("Pradhan Mantri Mudra Yojana", "PM Mudra Yojana"),
        # 4a. Explicit PMAY-G (Rural) aliases
        ("PMAY-G", "PMAY-G"),
        ("PMAY-Gramin", "PMAY-G"),
        ("PMAY Rural", "PMAY-G"),
        ("PM Awas Yojana Gramin", "PMAY-G"),
        ("Pradhan Mantri Awaas Yojana - Gramin", "PMAY-G"),
        ("पीएमएवाई ग्रामीण", "PMAY-G"),
        ("प्रधानमंत्री आवास योजना ग्रामीण", "PMAY-G"),
        # 4b. Explicit PMAY-U (Urban) aliases
        ("PMAY-U", "PMAY-U"),
        ("PMAY-Urban", "PMAY-U"),
        ("PMAY Urban", "PMAY-U"),
        ("PM Awas Yojana Urban", "PMAY-U"),
        ("Pradhan Mantri Awas Yojana - Urban", "PMAY-U"),
        ("पीएमएवाई शहरी", "PMAY-U"),
        ("प्रधानमंत्री आवास योजना शहरी", "PMAY-U"),
        # 4c. Ambiguous generic PMAY aliases (must NOT resolve to PMAY-G)
        ("PMAY", UNRESOLVED_PMAY_SCHEME),
        ("PM Awas Yojana", UNRESOLVED_PMAY_SCHEME),
        ("PM Awas Yojana (PMAY)", UNRESOLVED_PMAY_SCHEME),
        ("Pradhan Mantri Awas Yojana", UNRESOLVED_PMAY_SCHEME),
        ("पीएम आवास योजना", UNRESOLVED_PMAY_SCHEME),
        ("प्रधानमंत्री आवास योजना", UNRESOLVED_PMAY_SCHEME),
        # 5. Sukanya Samriddhi Yojana aliases
        ("Sukanya Samriddhi Yojana", "Sukanya Samriddhi Yojana"),
        ("SSY", "Sukanya Samriddhi Yojana"),
        ("Sukanya Samriddhi Account", "Sukanya Samriddhi Yojana"),
        # Pass-through & empty values
        ("Synthetic-Custom-Scheme", "Synthetic-Custom-Scheme"),
        ("   ", None),
        (None, None),
    ],
)
def test_canonicalize_scheme_name_aliases_and_passthrough(
    raw_name: str | None, expected: str | None
):
    assert canonicalize_scheme_name(raw_name) == expected


def test_pipeline_scheme_alias_filters_retrieval_while_preserving_original_citations():
    """Verify retriever gets canonical filter while Claim.scheme_name & citations stay intact."""
    chunk_r0 = _search_result(
        "pmk::chunk::0001",
        "pmk_doc",
        "pmk_overview.pdf",
        1,
        "Overview note with synthetic doc citation.",
        scheme_name="PM Kisan Samman Nidhi Doc",
    )
    chunk_r1 = _search_result(
        "pmk::chunk::0002",
        "pmk_doc",
        "pmk_circular.pdf",
        2,
        "Synthetic test passage: benefit is ₹6,000 yearly under circular rules.",
        scheme_name="Pradhan Mantri Kisan Samman Nidhi Doc",
    )

    def _filter_checking_handler(query: str, _top_k: int, scheme: str | None) -> list[SearchResult]:
        if scheme != "PM-Kisan":
            return []
        if "targeted" in query.lower():
            return [chunk_r1]
        return [chunk_r0]

    retriever = FakeHybridRetriever(handler=_filter_checking_handler)
    pipeline, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Benefit is ₹6,000 yearly.",
                    "original_text": "Benefit is ₹6,000 yearly.",
                    "search_query": "initial benefit query",
                    "scheme_name": "Pradhan Mantri Kisan Samman Nidhi",
                    "source_phrase": "Pradhan Mantri Kisan Samman Nidhi",
                }
            ],
        },
        verify_fn=lambda _c, passage: (
            {
                "label": "supports",
                "confidence": 0.94,
                "cited_span": "benefit is ₹6,000 yearly",
                "reasoning": "Confirms amount.",
            }
            if "₹6,000" in passage
            else {
                "label": "neutral",
                "confidence": 0.6,
                "cited_span": "",
                "reasoning": "Overview only.",
            }
        ),
        reformulate_fn=lambda _p: {"reformulated_query": "targeted circular yearly amount"},
        retriever=retriever,
    )

    res = pipeline.reason("What is benefit under Pradhan Mantri Kisan Samman Nidhi?")
    assert len(retriever.calls) == 2
    assert all(call["scheme_name"] == "PM-Kisan" for call in retriever.calls)
    # Claim retains its decomposed scheme_name alias; citations retain document's original name.
    assert res.decomposition.claims[0].scheme_name == "Pradhan Mantri Kisan Samman Nidhi"
    assert res.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert (
        res.chunk_store["pmk::chunk::0002"].scheme_name == "Pradhan Mantri Kisan Samman Nidhi Doc"
    )
    assert res.all_citations == [
        "[Pradhan Mantri Kisan Samman Nidhi Doc] pmk_circular.pdf (Page 2)"
    ]


def test_pmay_explicit_rural_urban_and_ambiguous_generic_behavior():
    """Verify PMAY-G, PMAY-U, and ambiguous generic PMAY never silently assume rural/urban."""
    assert retrieval_scheme_filter("PMAY-Gramin") == "PMAY-G"
    assert retrieval_scheme_filter("PMAY-Urban") == "PMAY-U"
    assert retrieval_scheme_filter("PMAY") is None
    assert retrieval_scheme_filter("PM Awas Yojana") is None
    assert retrieval_scheme_filter("प्रधानमंत्री आवास योजना") is None

    rural_chunk = _search_result(
        "pmayg::chunk::0001",
        "pmayg",
        "pmayg_rules.pdf",
        1,
        "Synthetic rural housing assistance provides ₹1,20,000 in plain areas.",
        scheme_name="PMAY-G",
    )
    urban_chunk = _search_result(
        "pmayu::chunk::0001",
        "pmayu",
        "pmayu_rules.pdf",
        2,
        "Synthetic urban housing credit-linked subsidy applies to EWS households.",
        scheme_name="PMAY-U",
    )

    def _pmay_filter_handler(_query: str, _top_k: int, scheme: str | None) -> list[SearchResult]:
        if scheme == "PMAY-G":
            return [rural_chunk]
        if scheme == "PMAY-U":
            return [urban_chunk]
        if scheme is None:
            return [rural_chunk, urban_chunk]
        return []

    # 1. Explicit rural query ("PMAY-Gramin") filters strictly to PMAY-G.
    ret_rural = FakeHybridRetriever(handler=_pmay_filter_handler)
    p_rural, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Rural housing assistance provides ₹1,20,000 in plain areas.",
                    "original_text": "Rural housing assistance provides ₹1,20,000 in plain areas.",
                    "search_query": "rural housing assistance plain areas",
                    "scheme_name": "PMAY-Gramin",
                    "source_phrase": "PMAY-Gramin assistance",
                }
            ],
        },
        verify_fn=lambda _c, _p: {
            "label": "supports",
            "confidence": 0.92,
            "cited_span": "provides ₹1,20,000 in plain areas",
            "reasoning": "Matches rural passage.",
        },
        retriever=ret_rural,
    )
    res_rural = p_rural.reason("What is PMAY-Gramin assistance?")
    assert [c["scheme_name"] for c in ret_rural.calls] == ["PMAY-G"]
    assert res_rural.decomposition.claims[0].scheme_name == "PMAY-Gramin"
    assert res_rural.all_citations == ["[PMAY-G] pmayg_rules.pdf (Page 1)"]

    # 2. Explicit urban query ("PMAY-Urban") filters strictly to PMAY-U.
    ret_urban = FakeHybridRetriever(handler=_pmay_filter_handler)
    p_urban, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "en",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Urban housing credit-linked subsidy applies to EWS households.",
                    "original_text": "Urban housing credit-linked subsidy applies to EWS households.",
                    "search_query": "urban housing subsidy EWS",
                    "scheme_name": "PMAY-Urban",
                    "source_phrase": "PMAY-Urban subsidy",
                }
            ],
        },
        verify_fn=lambda _c, _p: {
            "label": "supports",
            "confidence": 0.91,
            "cited_span": "credit-linked subsidy applies to EWS households",
            "reasoning": "Matches urban passage.",
        },
        retriever=ret_urban,
    )
    res_urban = p_urban.reason("What is PMAY-Urban subsidy?")
    assert [c["scheme_name"] for c in ret_urban.calls] == ["PMAY-U"]
    assert res_urban.decomposition.claims[0].scheme_name == "PMAY-Urban"
    assert res_urban.all_citations == ["[PMAY-U] pmayu_rules.pdf (Page 2)"]

    # 3. Ambiguous generic query ("प्रधानमंत्री आवास योजना") passes scheme_name=None,
    # never assumes PMAY-G, keeps original claim scheme_name for dialogue clarification.
    ret_ambig = FakeHybridRetriever(handler=_pmay_filter_handler)
    p_ambig, _ = _build_routing_pipeline(
        decomp_payload={
            "language": "hi",
            "claims": [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "PM Awas Yojana provides housing assistance.",
                    "original_text": "प्रधानमंत्री आवास योजना आवास सहायता प्रदान करती है।",
                    "search_query": "housing assistance rules",
                    "scheme_name": "प्रधानमंत्री आवास योजना",
                    "source_phrase": "प्रधानमंत्री आवास योजना",
                }
            ],
        },
        verify_fn=lambda _c, passage: (
            {
                "label": "neutral",
                "confidence": 0.65,
                "cited_span": "",
                "reasoning": "Applies only to an unspecified subset; scope requires rural/urban clarity.",
            }
        ),
        reformulate_fn=lambda _p: {"reformulated_query": "housing assistance rural or urban rules"},
        retriever=ret_ambig,
    )
    res_ambig = p_ambig.reason("प्रधानमंत्री आवास योजना में क्या लाभ मिलता है?")
    assert len(ret_ambig.calls) == 2  # Round 0 + exactly one targeted Round 1.
    assert all(call["scheme_name"] is None for call in ret_ambig.calls)
    assert res_ambig.total_retrieval_rounds == 2
    assert res_ambig.decomposition.claims[0].scheme_name == "प्रधानमंत्री आवास योजना"
    assert (
        canonicalize_scheme_name(res_ambig.decomposition.claims[0].scheme_name)
        == UNRESOLVED_PMAY_SCHEME
    )
    assert set(res_ambig.chunk_store.keys()) == {"pmayg::chunk::0001", "pmayu::chunk::0001"}


def test_pipeline_explicit_prompt_version_wiring():
    """Verify ReasoningPipeline passes v3 decomposition prompt explicitly without falling back to v1."""
    chunk = _search_result(
        "v3::chunk::0001",
        "v3_doc",
        "v3_rules.pdf",
        1,
        "Synthetic V3 Scheme sets a benefit amount of ₹2,500 per semester.",
        scheme_name="Synthetic-V3",
    )
    retriever = FakeHybridRetriever(by_query={"synthetic v3 benefit": [chunk]})
    captured_systems: list[str] = []

    def _route(prompt: str, sys_prompt: str | None) -> str:
        captured_systems.append(sys_prompt or "")
        sys_txt = (sys_prompt or "").lower()
        if "claim decomposition module" in sys_txt:
            return json.dumps(
                {
                    "language": "en",
                    "claims": [
                        {
                            "claim_type": "factual",
                            "importance": "core",
                            "text": "Synthetic V3 Scheme provides ₹2,500 per semester.",
                            "original_text": "Synthetic V3 Scheme provides ₹2,500 per semester.",
                            "search_query": "synthetic v3 benefit",
                            "scheme_name": "Synthetic-V3",
                            "source_phrase": "Synthetic V3 benefit",
                        }
                    ],
                }
            )
        return json.dumps(
            {
                "label": "supports",
                "confidence": 0.92,
                "cited_span": "sets a benefit amount of ₹2,500 per semester",
                "reasoning": "Direct match.",
            }
        )

    llm = RoutingLLMClient(_route)
    pipeline = ReasoningPipeline(
        hybrid_retriever=retriever,
        llm_client=llm,
        prompt_version="v3",
    )
    res = pipeline.reason("What is Synthetic V3 benefit?")
    assert res.decomposition.prompt_version == "v3"
    assert any("Zero Fabrication & Period Neutrality" in s for s in captured_systems)
    assert res.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert res.all_citations == ["[Synthetic-V3] v3_rules.pdf (Page 1)"]

    # Explicit decomposition_prompt_version override also propagates cleanly.
    pipeline_explicit = ReasoningPipeline(
        hybrid_retriever=retriever,
        llm_client=llm,
        decomposition_prompt_version="v3",
    )
    res2 = pipeline_explicit.reason("What is Synthetic V3 benefit?")
    assert res2.decomposition.prompt_version == "v3"
