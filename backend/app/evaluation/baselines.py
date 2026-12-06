"""Reproducible evaluation runners for Systems A, B, C, and Proposed System D."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from app.core.schemes import retrieval_scheme_filter
from app.dialogue import ConversationOrchestrator
from app.dialogue.models import AssistantTurnResult, DialogueSessionState, utc_now
from app.eligibility import DeterministicEligibilityEngine, EligibilityOutcome
from app.evaluation.ablations import AblationConfig
from app.evaluation.models import EvaluationQuestion, QuestionRunResult
from app.generation import (
    EvidenceSufficiencyStatus,
    GeneratedAnswer,
    GroundedAnswerGenerator,
    ResponseGroundingValidator,
    ResponseStatus,
    build_chat_response,
)
from app.ingestion.manifest import DEFAULT_MANIFEST_PATH, CorpusManifest, load_corpus_manifest
from app.reasoning import (
    BaseLLMClient,
    Claim,
    ClaimDecomposer,
    ClaimImportance,
    ClaimType,
    ClaimVerifier,
    ConflictDetector,
    DecompositionResult,
    DecompositionStatus,
    EvidenceExtractor,
    EvidenceUnit,
    EvidenceValidator,
    GateDecision,
    LLMGenerationResult,
    OverallSufficiency,
    ReasoningPipeline,
    ReasoningResult,
    RetrievedChunk,
    SufficiencyGate,
    TargetedRetriever,
    VerificationLabel,
    VerificationResult,
    make_evidence_id,
    make_question_id,
)
from app.reasoning.models import ClaimGateResult, ClaimStatus, make_claim_id
from app.reasoning.ollama_client import OllamaClientError
from app.retrieval.dense import ChromaDenseRetriever
from app.retrieval.models import RetrievalQuery, SearchResult
from app.retrieval.pipeline import HybridRetriever
from app.understanding import QueryIntent, QueryUnderstander


def _approx_tokens(text: str) -> int:
    if not text.strip():
        return 0
    return max(1, round(len(text.split()) * 1.35))


class MeteredLLMClient(BaseLLMClient):
    """Thread/loop-safe wrapper counting LLM calls, tokens, latency, and peak GPU MB."""

    def __init__(self, inner: BaseLLMClient) -> None:
        self._inner = inner
        self.reset_counters()

    def reset_counters(self) -> None:
        self.calls = 0
        self.actual_inference_calls = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.latency_ms = 0.0
        self.actual_inference_latency_ms = 0.0
        self.peak_gpu_mb: float | None = None
        self.raw_outputs: list[str] = []

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        json_mode: bool = True,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> LLMGenerationResult:
        res = self._inner.generate(
            prompt,
            system_prompt=system_prompt,
            json_mode=json_mode,
            temperature=temperature,
            **kwargs,
        )
        self.calls += 1
        env = res.raw_envelope or {}
        if "cache_hit" in env:
            if env.get("cache_hit"):
                self.cache_hits += 1
            else:
                self.cache_misses += 1
                self.actual_inference_calls += 1
                self.actual_inference_latency_ms += float(res.latency_ms)
        else:
            self.actual_inference_calls += 1
            self.actual_inference_latency_ms += float(res.latency_ms)
        in_tok = int(
            env.get("prompt_eval_count") or _approx_tokens(f"{system_prompt or ''} {prompt}")
        )
        out_tok = int(env.get("eval_count") or _approx_tokens(res.text))
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.latency_ms += float(res.latency_ms)
        gpu_val = env.get("peak_gpu_mb")
        if isinstance(gpu_val, (int, float)):
            self.peak_gpu_mb = (
                float(gpu_val)
                if self.peak_gpu_mb is None
                else max(self.peak_gpu_mb, float(gpu_val))
            )
        self.raw_outputs.append(res.text)
        return res


class _DenseOnlyAdapter:
    """Adapter exposing ``HybridRetriever.retrieve`` interface on ChromaDenseRetriever only."""

    def __init__(self, dense_retriever: ChromaDenseRetriever) -> None:
        self.dense_retriever = dense_retriever

    def retrieve(
        self,
        query: str | RetrievalQuery,
        top_k: int | None = None,
        scheme_name: str | None = None,
    ) -> list[SearchResult]:
        if isinstance(query, RetrievalQuery):
            q_str = query.query
            target_k = top_k if top_k is not None else query.top_k
            target_scheme = scheme_name if scheme_name is not None else query.scheme_name
        else:
            q_str = str(query)
            target_k = top_k if top_k is not None else 5
            target_scheme = scheme_name
        return self.dense_retriever.search(query=q_str, top_k=target_k, scheme_name=target_scheme)


class _SingleWholeQuestionDecomposer:
    """Ablation decomposer emitting 1 single whole-question FACTUAL claim (no decomposition)."""

    def __init__(self) -> None:
        self.client = None

    def decompose(self, question: str, scheme_hint: str | None = None) -> DecompositionResult:
        qid = make_question_id(question)
        cid = make_claim_id(qid, 0)
        return DecompositionResult(
            question_id=qid,
            original_question=question,
            language="en",
            status=DecompositionStatus.SUCCESS,
            prompt_version="ablation_no_decomposition",
            claims=[
                Claim(
                    claim_id=cid,
                    claim_type=ClaimType.FACTUAL,
                    importance=ClaimImportance.CORE,
                    text=question,
                    original_text=question,
                    original_language="en",
                    search_query=question,
                    scheme_name=scheme_hint,
                    source_phrase=question,
                )
            ],
        )


class _NoOpTargetedRetriever:
    """Ablation targeted retriever performing zero Round-1 retrieval calls."""

    def __init__(self, hybrid_retriever: Any) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.default_top_k = 0
        self.last_retrieval_calls = 0

    def retrieve_for_missing(self, **_kwargs: Any) -> tuple[list[Any], list[VerificationResult]]:
        self.last_retrieval_calls = 0
        return [], []


class _PermissiveValidator:
    """Ablation validator accepting non-empty verifications without strict quote checks."""

    def validate(
        self, verification: VerificationResult, _chunk: RetrievedChunk
    ) -> VerificationResult:
        return verification.model_copy(update={"is_valid": True, "validation_errors": []})


class _PassThroughGate(SufficiencyGate):
    """Ablation gate marking query SUFFICIENT whenever any valid chunk exists (no conservative block)."""

    def evaluate(
        self,
        claims: Sequence[Claim],
        verifications: Sequence[VerificationResult],
        conflicts: Sequence[Any],
        round: int = 0,
        chunk_store: dict[str, RetrievedChunk] | None = None,
    ) -> GateDecision:
        base = super().evaluate(
            claims=claims,
            verifications=verifications,
            conflicts=conflicts,
            round=round,
            chunk_store=chunk_store,
        )
        per_claim: list[ClaimGateResult] = []
        covered = 0
        for item in base.per_claim:
            if item.claim_type != ClaimType.MISSING_INFO and chunk_store:
                covered += 1
                per_claim.append(
                    item.model_copy(
                        update={
                            "status": ClaimStatus.COVERED,
                            "status_reason": "Ablation pass-through gate (no sufficiency block).",
                        }
                    )
                )
            else:
                per_claim.append(item)
        return base.model_copy(
            update={
                "per_claim": per_claim,
                "overall": OverallSufficiency.SUFFICIENT
                if chunk_store
                else OverallSufficiency.INSUFFICIENT,
                "missing_core_claims": [] if chunk_store else base.missing_core_claims,
                "covered_count": covered,
            }
        )


def _baseline_reasoning_from_chunks(
    *,
    question: EvaluationQuestion,
    chunks: Sequence[SearchResult],
    scheme_hint: str | None,
) -> ReasoningResult:
    """Wrap raw baseline retrieved chunks cleanly for shared GroundedAnswerGenerator."""
    qid = make_question_id(question.original_question)
    cid = make_claim_id(qid, 0)
    claim = Claim(
        claim_id=cid,
        claim_type=ClaimType.FACTUAL,
        importance=ClaimImportance.CORE,
        text=question.original_question,
        original_text=question.original_question,
        original_language=question.language,
        search_query=question.original_question,
        scheme_name=scheme_hint,
        source_phrase=question.original_question,
    )
    chunk_store: dict[str, RetrievedChunk] = {}
    evs: list[Any] = []
    verifs: list[VerificationResult] = []
    cit_labels: list[str] = []

    for sr in chunks:
        rc = RetrievedChunk(
            chunk_id=sr.chunk_id,
            doc_id=sr.doc_id,
            filename=sr.filename,
            page_number=sr.page_number,
            scheme_name=sr.scheme_name,
            passage_text=sr.text,
            source_citation=sr.source_citation,
            retrieval_score=sr.score,
        )
        chunk_store[sr.chunk_id] = rc
        ev_id = make_evidence_id(cid, sr.chunk_id)
        evs.append(
            EvidenceUnit(
                evidence_id=ev_id,
                claim_id=cid,
                chunk_id=sr.chunk_id,
                relevant_span=sr.text,
                retrieval_round=0,
            )
        )
        verifs.append(
            VerificationResult(
                claim_id=cid,
                evidence_id=ev_id,
                chunk_id=sr.chunk_id,
                label=VerificationLabel.SUPPORTS,
                confidence=1.0,
                cited_span=sr.text,
                is_valid=True,
            )
        )
        if sr.source_citation not in cit_labels:
            cit_labels.append(sr.source_citation)

    overall = OverallSufficiency.SUFFICIENT if chunks else OverallSufficiency.INSUFFICIENT
    return ReasoningResult(
        question_id=qid,
        original_question=question.original_question,
        language=question.language,
        decomposition=DecompositionResult(
            question_id=qid,
            original_question=question.original_question,
            language=question.language,
            status=DecompositionStatus.SUCCESS,
            prompt_version="baseline_direct",
            claims=[claim],
        ),
        chunk_store=chunk_store,
        evidence_units=evs,
        verifications=verifs,
        conflicts=[],
        gate_decision=GateDecision(
            per_claim=[
                ClaimGateResult(
                    claim_id=cid,
                    claim_type=ClaimType.FACTUAL,
                    importance=ClaimImportance.CORE,
                    status=ClaimStatus.COVERED if chunks else ClaimStatus.MISSING,
                    supporting_evidence=[v.evidence_id for v in verifs],
                    best_confidence=1.0 if chunks else 0.0,
                )
            ],
            overall=overall,
            missing_core_claims=[] if chunks else [cid],
            covered_count=1 if chunks else 0,
            total_core=1,
        ),
        all_citations=cit_labels,
        validation_passed=True,
    )


def _aligned_cited_ids_and_pages(
    citations: Sequence[Any],
) -> tuple[list[str], list[int]]:
    """Extract positionally aligned ``(doc_id, page_number)`` lists for metric comparison."""
    doc_ids: list[str] = []
    pages: list[int] = []
    for c in citations:
        if getattr(c, "doc_id", None) and getattr(c, "page_number", None) is not None:
            doc_ids.append(str(c.doc_id))
            pages.append(int(c.page_number))
    if not doc_ids:
        doc_ids = [str(c.doc_id) for c in citations if getattr(c, "doc_id", None)]
    return doc_ids, pages


def _evaluate_assertion_stats(
    generator: GroundedAnswerGenerator,
    ans: GeneratedAnswer | None,
    raw_gen_output: str | None,
    turn: AssistantTurnResult,
) -> tuple[int, int, bool | None]:
    """Audit served answer assertion grounding and raw LLM draft validity independently."""
    if ans is None:
        return 0, 0, None

    facts, cits, unresolved, has_conflict = generator._extract_facts_and_unresolved(turn)
    draft_valid: bool | None = None
    val = None

    if raw_gen_output is not None:
        val = ResponseGroundingValidator().validate(
            raw_gen_output,
            language=turn.understanding.language,
            verified_facts=facts,
            citations=cits,
            assessment=turn.eligibility_assessment,
            unresolved_items=unresolved,
            has_conflict=has_conflict,
        )
        draft_valid = bool(val.is_valid)
    elif ans.generation_path == "technical_fallback":
        draft_valid = False

    if ans.used_fallback:
        fact_count = min(6, len(facts)) if facts else 0
        return 0, fact_count, draft_valid

    if val is not None:
        total_a = len(val.assertions)
        if total_a == 0:
            return (1, 1, draft_valid) if (not val.is_valid and facts) else (0, 0, draft_valid)
        bad = len(val.unsupported_assertion_indices)
        if not val.is_valid and bad == 0 and val.global_grounding_errors:
            bad = 1
        return bad, total_a, draft_valid

    return 0, 0, draft_valid


def _compute_false_covered_count(
    question: EvaluationQuestion,
    *,
    covered_core: int,
    active: bool = True,
) -> int:
    """Count covered core claims exceeding supported gold claims on unsupported/partial items.

    Uses ``expected_supported`` gold core claims as the allowance even when
    ``corpus_answerable`` is ``False`` (e.g., partial-corpus items with one supported claim
    and one missing claim), and never penalizes extra atomic sub-claims on fully supported
    corpus-answerable questions with zero unsupported gold claims.
    """
    if not active or covered_core <= 0:
        return 0
    if not question.expected_claims:
        return covered_core if not question.corpus_answerable else 0

    expected_sup_core = sum(
        1
        for c in question.expected_claims
        if c.expected_supported and c.importance == ClaimImportance.CORE
    )
    expected_unsup = sum(1 for c in question.expected_claims if not c.expected_supported)
    if (expected_unsup > 0 or not question.corpus_answerable) and covered_core > expected_sup_core:
        return covered_core - expected_sup_core
    return 0


class _StandardBaselineRunner:
    """Shared execution logic for Systems A, B, and C (fair baseline controls)."""

    def __init__(
        self,
        *,
        system_name: str,
        llm_client: BaseLLMClient,
        manifest: CorpusManifest | None = None,
        top_k: int = 5,
        max_context_tokens: int | None = None,
        generation_prompt_version: str = "v1",
        use_eligibility_engine: bool = True,
        dense_retriever: ChromaDenseRetriever | None = None,
        hybrid_retriever: HybridRetriever | None = None,
    ) -> None:
        self.system_name = system_name
        self.ablation_name = "none"
        self.metered_llm = MeteredLLMClient(llm_client)
        self.manifest = manifest or (
            load_corpus_manifest(DEFAULT_MANIFEST_PATH) if DEFAULT_MANIFEST_PATH.is_file() else None
        )
        self.top_k = top_k
        self.max_context_tokens = max_context_tokens
        self.use_eligibility_engine = use_eligibility_engine
        self.dense_retriever = dense_retriever
        self.hybrid_retriever = hybrid_retriever
        self.understander = QueryUnderstander()
        self.eligibility_engine = DeterministicEligibilityEngine()
        self.generator = GroundedAnswerGenerator(
            llm_client=self.metered_llm,
            manifest=self.manifest,
            prompt_version=generation_prompt_version,
        )

    def _retrieve(self, query: str, scheme_filter: str | None) -> list[SearchResult]:
        if self.hybrid_retriever is not None:
            return self.hybrid_retriever.retrieve(
                query=query,
                top_k=self.top_k,
                scheme_name=scheme_filter,
            )
        if self.dense_retriever is not None:
            return self.dense_retriever.search(
                query=query,
                top_k=self.top_k,
                scheme_name=scheme_filter,
            )
        raise ValueError("Baseline runner requires either dense_retriever or hybrid_retriever.")

    def _apply_token_budget(self, chunks: list[SearchResult]) -> list[SearchResult]:
        if self.max_context_tokens is None:
            return chunks
        selected: list[SearchResult] = []
        used = 0
        for ch in chunks:
            tok = _approx_tokens(ch.text)
            if selected and used + tok > self.max_context_tokens:
                break
            selected.append(ch)
            used += tok
        return selected

    def evaluate_question(self, question: EvaluationQuestion) -> QuestionRunResult:
        self.metered_llm.reset_counters()
        t_start = time.perf_counter()

        understanding = self.understander.understand(question.original_question)
        scheme_filter = (
            retrieval_scheme_filter(understanding.primary_scheme)
            if understanding.primary_scheme
            else None
        )

        t_ret0 = time.perf_counter()
        raw_chunks = self._retrieve(understanding.rewritten_query, scheme_filter)
        ret_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)
        chunks = self._apply_token_budget(raw_chunks)

        rr = _baseline_reasoning_from_chunks(
            question=question,
            chunks=chunks,
            scheme_hint=scheme_filter,
        )

        assessment = None
        if (
            self.use_eligibility_engine
            and understanding.intent == QueryIntent.ELIGIBILITY
            and understanding.primary_scheme
        ):
            assessment = self.eligibility_engine.evaluate(
                scheme_name=understanding.primary_scheme,
                profile=understanding.extracted_profile,
                reasoning_result=rr,
            )

        now = utc_now()
        clarifs: list[str] = []
        if assessment and assessment.outcome == EligibilityOutcome.NEED_MORE_INFORMATION:
            clarifs = assessment.missing_applicant_fields

        state = DialogueSessionState(
            session_id=f"eval-{self.system_name}-{question.question_id}",
            created_at=now,
            updated_at=now,
            expires_at=now,
            active_scheme=understanding.primary_scheme,
            active_intent=understanding.intent,
            preferred_language=understanding.language,
            applicant_profile=understanding.extracted_profile,
        )
        turn = AssistantTurnResult(
            session_id=state.session_id,
            turn_number=1,
            understanding=understanding,
            dialogue_state=state,
            reasoning_result=rr,
            eligibility_assessment=assessment,
            clarification_questions=clarifs,
            needs_clarification=bool(clarifs),
            citations=[c.source_citation for c in chunks],
        )

        pre_gen_count = len(self.metered_llm.raw_outputs)
        try:
            ans = self.generator.generate(turn)
            resp = build_chat_response(turn, ans)
            raw_gen = (
                self.metered_llm.raw_outputs[-1]
                if len(self.metered_llm.raw_outputs) > pre_gen_count
                else None
            )
            bad_a, tot_a, draft_valid = _evaluate_assertion_stats(
                self.generator, ans, raw_gen, turn
            )
            err = None
        except OllamaClientError as exc:
            ans = None
            err = str(exc)
            resp = None
            bad_a, tot_a, draft_valid = 0, 0, False

        e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        status_val = resp.response_status.value if resp else ResponseStatus.TECHNICAL_FALLBACK.value
        abstained = status_val in {
            ResponseStatus.INSUFFICIENT_EVIDENCE.value,
            ResponseStatus.UNSUPPORTED_SCHEME.value,
            ResponseStatus.AMBIGUOUS_SCHEME.value,
            ResponseStatus.CONFLICTING_EVIDENCE.value,
        }
        false_cov = _compute_false_covered_count(
            question,
            covered_core=1 if chunks else 0,
            active=bool(chunks and not abstained),
        )
        cited_docs, cited_pages = (
            _aligned_cited_ids_and_pages(resp.source_citations) if resp else ([], [])
        )

        return QuestionRunResult(
            system_name=self.system_name,
            ablation_name="none",
            question_id=question.question_id,
            family_id=question.family_id,
            language=question.language,
            scheme_id=question.scheme_id,
            category=question.category,
            split=question.split,
            retrieved_doc_ids=[c.doc_id for c in chunks],
            retrieved_pages=[c.page_number for c in chunks],
            retrieved_chunk_ids=[c.chunk_id for c in chunks],
            retrieved_contexts=[c.text for c in chunks],
            retrieved_tokens=sum(_approx_tokens(c.text) for c in chunks),
            retrieval_calls=1,
            unique_evidence_chunks=len({c.chunk_id for c in chunks}),
            llm_calls=self.metered_llm.calls,
            actual_inference_calls=self.metered_llm.actual_inference_calls,
            cache_hits=self.metered_llm.cache_hits,
            cache_misses=self.metered_llm.cache_misses,
            input_tokens=self.metered_llm.input_tokens,
            output_tokens=self.metered_llm.output_tokens,
            retrieval_latency_ms=ret_ms,
            llm_latency_ms=round(self.metered_llm.latency_ms, 2),
            actual_inference_latency_ms=round(self.metered_llm.actual_inference_latency_ms, 2),
            e2e_latency_ms=e2e_ms,
            peak_gpu_mb=self.metered_llm.peak_gpu_mb,
            generated_answer=resp.answer_text if resp else "",
            generation_path=ans.generation_path if ans else "technical_fallback",
            generation_used_fallback=ans.used_fallback if ans else True,
            generation_fallback_reason=ans.fallback_reason if ans else err,
            generation_model_name=ans.generation_model if ans else None,
            llm_draft_validation_passed=draft_valid,
            response_status=status_val,
            evidence_sufficiency=(
                resp.evidence_sufficiency.value
                if resp
                else EvidenceSufficiencyStatus.INSUFFICIENT.value
            ),
            cited_doc_ids=cited_docs,
            cited_pages=cited_pages,
            cited_labels=[c.citation_label for c in (resp.source_citations if resp else [])],
            predicted_claim_count=1,
            covered_core_claims=1 if chunks else 0,
            missing_core_claims=0 if chunks else 1,
            false_covered_count=false_cov,
            unsupported_assertions_count=bad_a,
            total_assertions_count=tot_a,
            predicted_eligibility_outcome=assessment.outcome if assessment else None,
            asked_clarification=bool(resp and resp.clarification_questions),
            abstained=abstained,
            error=err,
        )


class VanillaDenseRAGRunner(_StandardBaselineRunner):
    """System A: Dense BGE-M3 retrieval + standard grounded answer generation."""

    def __init__(
        self,
        *,
        dense_retriever: ChromaDenseRetriever,
        llm_client: BaseLLMClient,
        manifest: CorpusManifest | None = None,
        top_k: int = 5,
        generation_prompt_version: str = "v1",
        use_eligibility_engine: bool = True,
    ) -> None:
        super().__init__(
            system_name="system_a_vanilla_dense",
            llm_client=llm_client,
            manifest=manifest,
            top_k=top_k,
            generation_prompt_version=generation_prompt_version,
            use_eligibility_engine=use_eligibility_engine,
            dense_retriever=dense_retriever,
        )


class HybridRAGRunner(_StandardBaselineRunner):
    """System B: Hybrid (BGE-M3 + BM25 + RRF) top-5 + standard generation."""

    def __init__(
        self,
        *,
        hybrid_retriever: HybridRetriever,
        llm_client: BaseLLMClient,
        manifest: CorpusManifest | None = None,
        top_k: int = 5,
        generation_prompt_version: str = "v1",
        use_eligibility_engine: bool = True,
    ) -> None:
        super().__init__(
            system_name="system_b_hybrid",
            llm_client=llm_client,
            manifest=manifest,
            top_k=top_k,
            generation_prompt_version=generation_prompt_version,
            use_eligibility_engine=use_eligibility_engine,
            hybrid_retriever=hybrid_retriever,
        )


class BudgetMatchedHybridRAGRunner(_StandardBaselineRunner):
    """System C: Hybrid RAG calibrated to match System D's average retrieved evidence budget."""

    def __init__(
        self,
        *,
        hybrid_retriever: HybridRetriever,
        llm_client: BaseLLMClient,
        manifest: CorpusManifest | None = None,
        top_k: int = 8,
        max_context_tokens: int = 1800,
        generation_prompt_version: str = "v1",
        use_eligibility_engine: bool = True,
    ) -> None:
        super().__init__(
            system_name="system_c_budget_matched_hybrid",
            llm_client=llm_client,
            manifest=manifest,
            top_k=top_k,
            max_context_tokens=max_context_tokens,
            generation_prompt_version=generation_prompt_version,
            use_eligibility_engine=use_eligibility_engine,
            hybrid_retriever=hybrid_retriever,
        )

    @staticmethod
    def compute_matched_budget(
        reference_results: Sequence[QuestionRunResult],
        *,
        fallback_top_k: int = 8,
        fallback_tokens: int = 1800,
    ) -> tuple[int, int]:
        """Derive empirically matched ``(top_k, max_context_tokens)`` from System D dev results."""
        if not reference_results:
            return fallback_top_k, fallback_tokens
        mean_chunks = sum(r.unique_evidence_chunks for r in reference_results) / len(
            reference_results
        )
        mean_tokens = sum(r.retrieved_tokens for r in reference_results) / len(reference_results)
        matched_k = max(3, min(15, round(mean_chunks)))
        matched_tokens = max(400, round(mean_tokens))
        return matched_k, matched_tokens


class AdaptedReasoningRAGRunner:
    """System D: Proposed claim-level Adapted Reasoning RAG (supports ablations cleanly)."""

    def __init__(
        self,
        *,
        hybrid_retriever: HybridRetriever,
        llm_client: BaseLLMClient,
        manifest: CorpusManifest | None = None,
        ablation: AblationConfig | None = None,
        decomposition_prompt_version: str = "v4",
        verification_prompt_version: str = "v2",
        generation_prompt_version: str = "v1",
        use_eligibility_engine: bool = True,
    ) -> None:
        self.ablation = ablation or AblationConfig(
            name="full", description="Full Proposed System D"
        )
        self.system_name = (
            "system_d_adapted_reasoning"
            if self.ablation.name == "full"
            else f"system_d_ablation_{self.ablation.name}"
        )
        self.ablation_name = self.ablation.name
        self.metered_llm = MeteredLLMClient(llm_client)
        self.manifest = manifest or (
            load_corpus_manifest(DEFAULT_MANIFEST_PATH) if DEFAULT_MANIFEST_PATH.is_file() else None
        )
        self.use_eligibility_engine = use_eligibility_engine

        active_retriever: Any = (
            hybrid_retriever
            if self.ablation.use_bm25
            else _DenseOnlyAdapter(hybrid_retriever.dense_retriever)
        )
        decomposer: Any = (
            ClaimDecomposer(
                llm_client=self.metered_llm,
                prompt_version=decomposition_prompt_version,
                use_structured_output=True,
            )
            if self.ablation.use_claim_decomposition
            else _SingleWholeQuestionDecomposer()
        )
        extractor = EvidenceExtractor(
            hybrid_retriever=active_retriever,
            top_k=self.ablation.top_k,
        )
        verifier = ClaimVerifier(
            llm_client=self.metered_llm,
            prompt_version=verification_prompt_version,
        )
        validator: Any = (
            EvidenceValidator() if self.ablation.use_evidence_validation else _PermissiveValidator()
        )
        conflict_detector = (
            ConflictDetector(min_confidence=self.ablation.confidence_threshold)
            if self.ablation.use_conflict_detection
            else ConflictDetector(min_confidence=2.0)  # never fires when disabled cleanly
        )
        gate = (
            SufficiencyGate(threshold=self.ablation.confidence_threshold)
            if self.ablation.use_sufficiency_gate
            else _PassThroughGate(threshold=self.ablation.confidence_threshold)
        )
        targeted: Any = (
            TargetedRetriever(
                hybrid_retriever=active_retriever,
                verifier=verifier,
                validator=validator,
                llm_client=self.metered_llm,
                top_k=self.ablation.top_k,
            )
            if self.ablation.use_targeted_retrieval
            else _NoOpTargetedRetriever(active_retriever)
        )

        self.pipeline = ReasoningPipeline(
            decomposer=decomposer,
            extractor=extractor,
            verifier=verifier,
            validator=validator,
            conflict_detector=conflict_detector,
            gate=gate,
            targeted_retriever=targeted,
            confidence_threshold=self.ablation.confidence_threshold,
            top_k=self.ablation.top_k,
        )
        self.orchestrator = ConversationOrchestrator(reasoning_pipeline=self.pipeline)
        self.generator = GroundedAnswerGenerator(
            llm_client=self.metered_llm,
            manifest=self.manifest,
            prompt_version=generation_prompt_version,
        )

    def evaluate_question(self, question: EvaluationQuestion) -> QuestionRunResult:
        self.metered_llm.reset_counters()
        t0 = time.perf_counter()

        turn = self.orchestrator.handle_turn(
            question.original_question,
            session_id=None,
            run_reasoning=True,
        )
        if not self.use_eligibility_engine:
            turn = turn.model_copy(update={"eligibility_assessment": None})

        pre_gen_count = len(self.metered_llm.raw_outputs)
        ans = self.generator.generate(turn)
        resp = build_chat_response(turn, ans)
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        rr = turn.reasoning_result
        chunks = (
            sorted(
                rr.chunk_store.values(),
                key=lambda c: (c.retrieval_round, -c.retrieval_score, c.chunk_id),
            )
            if rr
            else []
        )
        ret_tokens = sum(_approx_tokens(c.passage_text) for c in chunks)

        covered_core = 0
        missing_core = 0
        conflicting_core = 0
        miss_r0 = 0
        rec_r1 = 0
        pred_claims = 0
        if rr is not None:
            pred_claims = len(rr.decomposition.claims)
            for item in rr.gate_decision.per_claim:
                if (
                    item.claim_type != ClaimType.MISSING_INFO
                    and item.importance == ClaimImportance.CORE
                ):
                    if item.status == ClaimStatus.COVERED:
                        covered_core += 1
                    elif item.status == ClaimStatus.MISSING:
                        missing_core += 1
                    elif item.status == ClaimStatus.CONFLICT:
                        conflicting_core += 1
            r0_chunks = {c.chunk_id for c in chunks if c.retrieval_round == 0}
            r1_chunks = {c.chunk_id for c in chunks if c.retrieval_round == 1}
            if rr.total_retrieval_rounds == 2 and self.ablation.use_targeted_retrieval:
                for item in rr.gate_decision.per_claim:
                    if (
                        item.claim_type == ClaimType.MISSING_INFO
                        or item.importance != ClaimImportance.CORE
                    ):
                        continue
                    had_r0_support = any(
                        v.claim_id == item.claim_id
                        and v.is_valid
                        and v.label == VerificationLabel.SUPPORTS
                        and v.confidence >= self.ablation.confidence_threshold
                        and v.chunk_id in r0_chunks
                        for v in rr.verifications
                    )
                    if not had_r0_support:
                        miss_r0 += 1
                        if item.status == ClaimStatus.COVERED and any(
                            eu.claim_id == item.claim_id and eu.chunk_id in r1_chunks
                            for eu in rr.evidence_units
                        ):
                            rec_r1 += 1

        false_cov = _compute_false_covered_count(
            question,
            covered_core=covered_core,
            active=True,
        )

        raw_gen = (
            self.metered_llm.raw_outputs[-1]
            if len(self.metered_llm.raw_outputs) > pre_gen_count
            else None
        )
        bad_a, tot_a, draft_valid = _evaluate_assertion_stats(self.generator, ans, raw_gen, turn)
        abstained = resp.response_status in {
            ResponseStatus.INSUFFICIENT_EVIDENCE,
            ResponseStatus.UNSUPPORTED_SCHEME,
            ResponseStatus.AMBIGUOUS_SCHEME,
            ResponseStatus.CONFLICTING_EVIDENCE,
        }
        cited_docs, cited_pages = _aligned_cited_ids_and_pages(resp.source_citations)

        v_tot = len(rr.verifications) if rr else 0
        v_val = sum(1 for v in (rr.verifications if rr else []) if v.is_valid)

        return QuestionRunResult(
            system_name=self.system_name,
            ablation_name=self.ablation_name,
            question_id=question.question_id,
            family_id=question.family_id,
            language=question.language,
            scheme_id=question.scheme_id,
            category=question.category,
            split=question.split,
            retrieved_doc_ids=[c.doc_id for c in chunks],
            retrieved_pages=[c.page_number for c in chunks],
            retrieved_chunk_ids=[c.chunk_id for c in chunks],
            retrieved_contexts=[c.passage_text for c in chunks],
            retrieved_tokens=ret_tokens,
            retrieval_calls=rr.total_retrieval_calls if rr else 0,
            unique_evidence_chunks=len(chunks),
            llm_calls=self.metered_llm.calls,
            actual_inference_calls=self.metered_llm.actual_inference_calls,
            cache_hits=self.metered_llm.cache_hits,
            cache_misses=self.metered_llm.cache_misses,
            input_tokens=self.metered_llm.input_tokens,
            output_tokens=self.metered_llm.output_tokens,
            retrieval_latency_ms=max(0.0, round(e2e_ms - self.metered_llm.latency_ms, 2)),
            llm_latency_ms=round(self.metered_llm.latency_ms, 2),
            actual_inference_latency_ms=round(self.metered_llm.actual_inference_latency_ms, 2),
            e2e_latency_ms=e2e_ms,
            peak_gpu_mb=self.metered_llm.peak_gpu_mb,
            generated_answer=resp.answer_text,
            generation_path=ans.generation_path,
            generation_used_fallback=ans.used_fallback,
            generation_fallback_reason=ans.fallback_reason,
            generation_model_name=ans.generation_model,
            llm_draft_validation_passed=draft_valid,
            response_status=resp.response_status.value,
            evidence_sufficiency=resp.evidence_sufficiency.value,
            cited_doc_ids=cited_docs,
            cited_pages=cited_pages,
            cited_labels=[c.citation_label for c in resp.source_citations],
            predicted_claim_count=pred_claims,
            covered_core_claims=covered_core,
            missing_core_claims=missing_core,
            conflicting_core_claims=conflicting_core,
            false_covered_count=false_cov,
            recovered_round1_claims=rec_r1,
            missing_round0_core_claims=miss_r0,
            unsupported_assertions_count=bad_a,
            total_assertions_count=tot_a,
            predicted_eligibility_outcome=(
                resp.eligibility_assessment.outcome if resp.eligibility_assessment else None
            ),
            asked_clarification=bool(resp.clarification_questions),
            abstained=abstained,
            detected_conflicts_count=len(rr.conflicts) if rr else 0,
            verifier_pairs_total=v_tot,
            verifier_pairs_valid=v_val,
        )
