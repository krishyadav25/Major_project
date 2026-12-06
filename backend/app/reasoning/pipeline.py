"""End-to-end Milestone 4 Reasoning Pipeline orchestrator.

Integrates claim decomposition, hybrid evidence extraction, LLM claim-passage
verification, deterministic evidence validation, conservative conflict
detection, per-claim sufficiency gating, and at most one targeted re-retrieval
round into a single deterministic boundary returning ``ReasoningResult``.

This module explicitly stops at ``ReasoningResult`` and never computes
applicant eligibility decisions or generates user-facing answers.
"""

import time
from collections.abc import Sequence

from app.reasoning.conflicts import ConflictDetector
from app.reasoning.decomposer import ClaimDecomposer, detect_question_language
from app.reasoning.extractor import (
    EvidenceExtractor,
    RetrieverProtocol,
    ValidatorLike,
    validate_batch_verifications,
)
from app.reasoning.gate import SufficiencyGate
from app.reasoning.models import (
    Claim,
    ClaimImportance,
    ClaimType,
    ConflictRecord,
    DecompositionResult,
    DecompositionStatus,
    EvidenceUnit,
    GateDecision,
    ReasoningResult,
    RetrievedChunk,
    VerificationLabel,
    VerificationResult,
    make_question_id,
)
from app.reasoning.ollama_client import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    BaseLLMClient,
    OllamaClientError,
)
from app.reasoning.prompts import (
    DEFAULT_PROMPT_VERSION,
    REFORMULATION_PROMPTS,
    VERIFICATION_PROMPTS,
)
from app.reasoning.targeted import TargetedRetriever
from app.reasoning.verifier import ClaimVerifier


def _collect_used_citations(
    gate_decision: GateDecision,
    verifications: Sequence[VerificationResult],
    conflicts: Sequence[ConflictRecord],
    chunk_store: dict[str, RetrievedChunk],
) -> list[str]:
    """Collect canonically sorted, deduplicated citations from accepted evidence/conflicts."""
    citations: set[str] = set()
    vr_by_evidence_id = {vr.evidence_id: vr for vr in verifications}

    for claim_result in gate_decision.per_claim:
        for ev_id in claim_result.supporting_evidence:
            vr = vr_by_evidence_id.get(ev_id)
            if vr and vr.chunk_id in chunk_store:
                citations.add(chunk_store[vr.chunk_id].source_citation)
        for ev_id in claim_result.contradicting_evidence:
            vr = vr_by_evidence_id.get(ev_id)
            if vr and vr.chunk_id in chunk_store:
                citations.add(chunk_store[vr.chunk_id].source_citation)
        if claim_result.best_citation:
            citations.add(claim_result.best_citation)

    for conflict in conflicts:
        if conflict.source_a_citation:
            citations.add(conflict.source_a_citation)
        if conflict.source_b_citation:
            citations.add(conflict.source_b_citation)

    return sorted(citations)


def _align_verifications_with_evidence(
    verifications: Sequence[VerificationResult],
    evidence_units: Sequence[EvidenceUnit],
) -> list[VerificationResult]:
    """Return verifications ordered canonically matching ``evidence_units``."""
    rank_by_evidence_id = {eu.evidence_id: idx for idx, eu in enumerate(evidence_units)}
    return sorted(
        verifications,
        key=lambda v: (
            rank_by_evidence_id.get(v.evidence_id, len(evidence_units)),
            v.claim_id,
            v.evidence_id,
            v.chunk_id,
        ),
    )


class ReasoningPipeline:
    """Orchestrates Milestone 4 claim-level evidence sufficiency checking."""

    def __init__(
        self,
        decomposer: ClaimDecomposer | None = None,
        extractor: EvidenceExtractor | None = None,
        verifier: ClaimVerifier | None = None,
        validator: ValidatorLike | None = None,
        conflict_detector: ConflictDetector | None = None,
        gate: SufficiencyGate | None = None,
        targeted_retriever: TargetedRetriever | None = None,
        *,
        hybrid_retriever: RetrieverProtocol | None = None,
        llm_client: BaseLLMClient | None = None,
        confidence_threshold: float = 0.6,
        top_k: int = 5,
        model_name: str = DEFAULT_OLLAMA_MODEL,
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        decomposition_prompt_version: str | None = None,
        verification_prompt_version: str | None = None,
        reformulation_prompt_version: str | None = None,
    ) -> None:
        """Initialize all pipeline components via direct injection or shared defaults.

        Supports both full explicit component injection and lightweight wiring via
        ``hybrid_retriever`` + optional ``llm_client``.
        """
        decomp_version = (
            decomposition_prompt_version
            if decomposition_prompt_version is not None
            else prompt_version
        )
        verif_version = (
            verification_prompt_version
            if verification_prompt_version is not None
            else (
                prompt_version if prompt_version in VERIFICATION_PROMPTS else DEFAULT_PROMPT_VERSION
            )
        )
        reform_version = (
            reformulation_prompt_version
            if reformulation_prompt_version is not None
            else (
                prompt_version
                if prompt_version in REFORMULATION_PROMPTS
                else DEFAULT_PROMPT_VERSION
            )
        )

        effective_retriever = (
            hybrid_retriever
            if hybrid_retriever is not None
            else (
                getattr(extractor, "hybrid_retriever", None)
                or getattr(targeted_retriever, "hybrid_retriever", None)
            )
        )
        if extractor is None and effective_retriever is None:
            raise ValueError("Either extractor or hybrid_retriever must be provided.")
        if targeted_retriever is None and effective_retriever is None:
            raise ValueError("Either targeted_retriever or hybrid_retriever must be provided.")

        effective_llm_client = (
            llm_client
            if llm_client is not None
            else (getattr(verifier, "client", None) or getattr(decomposer, "client", None))
        )

        self.conflict_detector = (
            conflict_detector
            if conflict_detector is not None
            else ConflictDetector(min_confidence=confidence_threshold)
        )
        self.gate = gate if gate is not None else SufficiencyGate(threshold=confidence_threshold)
        self.validator = validator

        self.decomposer = (
            decomposer
            if decomposer is not None
            else ClaimDecomposer(
                llm_client=effective_llm_client,
                model_name=model_name,
                ollama_base_url=ollama_base_url,
                timeout_seconds=timeout_seconds,
                prompt_version=decomp_version,
            )
        )
        self.extractor = (
            extractor
            if extractor is not None
            else EvidenceExtractor(
                hybrid_retriever=effective_retriever,  # type: ignore[arg-type]
                top_k=top_k,
            )
        )
        self.verifier = (
            verifier
            if verifier is not None
            else ClaimVerifier(
                llm_client=effective_llm_client,
                model_name=model_name,
                ollama_base_url=ollama_base_url,
                timeout_seconds=timeout_seconds,
                prompt_version=verif_version,
            )
        )
        self.targeted_retriever = (
            targeted_retriever
            if targeted_retriever is not None
            else TargetedRetriever(
                hybrid_retriever=effective_retriever,  # type: ignore[arg-type]
                verifier=self.verifier,
                validator=self.validator,
                llm_client=effective_llm_client,
                model_name=model_name,
                ollama_base_url=ollama_base_url,
                timeout_seconds=timeout_seconds,
                prompt_version=reform_version,
                top_k=top_k,
            )
        )

    def _abstain_result(
        self,
        question: str,
        decomposition: DecompositionResult,
        started: float,
    ) -> ReasoningResult:
        """Build a clean abstention ``ReasoningResult`` without running retrieval."""
        gate_decision = self.gate.evaluate(
            claims=[],
            verifications=[],
            conflicts=[],
            round=0,
            chunk_store={},
        )
        latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        return ReasoningResult(
            question_id=decomposition.question_id,
            original_question=question,
            language=decomposition.language,
            decomposition=decomposition,
            chunk_store={},
            evidence_units=[],
            verifications=[],
            conflicts=[],
            gate_decision=gate_decision,
            total_retrieval_rounds=0,
            total_retrieval_calls=0,
            total_chunks_retrieved=0,
            total_verified_pairs=0,
            reasoning_latency_ms=latency_ms,
            unverified_claims=[],
            missing_info_claims=[],
            all_citations=[],
            validation_passed=False,
        )

    def reason(
        self,
        question: str,
        scheme_hint: str | None = None,
    ) -> ReasoningResult:
        """Execute end-to-end claim decomposition, verification, and sufficiency gating.

        Args:
            question: Raw user question in English, Hindi, or Hinglish.
            scheme_hint: Optional government scheme identifier hint.

        Returns:
            Typed ``ReasoningResult`` containing decomposed items, chunk store,
            validated verifications, conflict records, gate decision, citations,
            and counters.

        Raises:
            ValueError: If ``question`` is empty or not a string.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must not be empty.")

        started = time.perf_counter()

        # 1. Claim decomposition.
        try:
            decomposition = self.decomposer.decompose(question, scheme_hint=scheme_hint)
        except OllamaClientError as exc:
            decomposition = DecompositionResult(
                question_id=make_question_id(question),
                original_question=question,
                language=detect_question_language(question),
                claims=[],
                status=DecompositionStatus.FAILED,
                error_message=str(exc),
                decomposition_model=getattr(
                    getattr(self.decomposer, "client", None), "model_name", ""
                ),
            )

        if not decomposition.claims or decomposition.status in (
            DecompositionStatus.EMPTY,
            DecompositionStatus.FAILED,
        ):
            return self._abstain_result(
                question=question,
                decomposition=decomposition,
                started=started,
            )

        ordered_claims = sorted(decomposition.claims, key=lambda c: c.claim_id)
        chunk_store: dict[str, RetrievedChunk] = {}
        seen_pairs: set[tuple[str, str]] = set()

        # 2. Initial evidence extraction (round 0; MISSING_INFO claims are skipped).
        evidence_units = list(
            self.extractor.extract(
                claims=ordered_claims,
                chunk_store=chunk_store,
                seen_pairs=seen_pairs,
                retrieval_round=0,
            )
        )
        raw_initial_calls = getattr(self.extractor, "last_call_count", None)
        if isinstance(raw_initial_calls, int) and not isinstance(raw_initial_calls, bool):
            total_retrieval_calls = raw_initial_calls
        else:
            total_retrieval_calls = sum(
                1 for claim in ordered_claims if claim.claim_type != ClaimType.MISSING_INFO
            )
        total_retrieval_rounds = 1 if total_retrieval_calls > 0 else 0

        # 3. Initial claim-evidence verification.
        verifications = list(
            self.verifier.verify_batch(
                claims=ordered_claims,
                evidence_units=evidence_units,
                chunk_store=chunk_store,
            )
        )

        # 4. Deterministic evidence integrity validation.
        verifications = list(
            validate_batch_verifications(
                validator=self.validator,
                verifications=verifications,
                evidence_units=evidence_units,
                chunk_store=chunk_store,
            )
        )

        # 5. Context-aware deterministic conflict detection.
        conflicts = list(
            self.conflict_detector.detect_all(
                claims=ordered_claims,
                verifications=verifications,
                chunk_store=chunk_store,
            )
        )

        # 6. Initial per-claim sufficiency evaluation (round 0).
        gate_decision = self.gate.evaluate(
            claims=ordered_claims,
            verifications=verifications,
            conflicts=conflicts,
            round=0,
            chunk_store=chunk_store,
        )

        # 7. At most ONE targeted retrieval round for missing core documentary claims.
        if gate_decision.retrieval_round == 0 and gate_decision.missing_core_claims:
            missing_core_id_set = set(gate_decision.missing_core_claims)
            missing_core_claims = [
                claim
                for claim in ordered_claims
                if claim.claim_id in missing_core_id_set
                and claim.claim_type in (ClaimType.FACTUAL, ClaimType.VERIFICATION)
                and claim.importance == ClaimImportance.CORE
            ]

            if missing_core_claims:
                new_ev, new_vr = self.targeted_retriever.retrieve_for_missing(
                    missing_claims=missing_core_claims,
                    chunk_store=chunk_store,
                    existing_evidence=evidence_units,
                    seen_pairs=seen_pairs,
                )
                raw_targeted_calls = getattr(self.targeted_retriever, "last_retrieval_calls", None)
                if isinstance(raw_targeted_calls, int) and not isinstance(raw_targeted_calls, bool):
                    total_retrieval_calls += raw_targeted_calls
                else:
                    total_retrieval_calls += len(missing_core_claims)

                total_retrieval_rounds = 2 if total_retrieval_rounds >= 1 else 1
                evidence_units.extend(new_ev)
                verifications.extend(new_vr)

                # 8. Re-detect conflicts and re-evaluate sufficiency gate (round 1 — final).
                conflicts = list(
                    self.conflict_detector.detect_all(
                        claims=ordered_claims,
                        verifications=verifications,
                        chunk_store=chunk_store,
                    )
                )
                gate_decision = self.gate.evaluate(
                    claims=ordered_claims,
                    verifications=verifications,
                    conflicts=conflicts,
                    round=1,
                    chunk_store=chunk_store,
                )

        # 9. Canonicalize ordering and construct final ReasoningResult.
        sorted_chunk_store = {cid: chunk_store[cid] for cid in sorted(chunk_store)}
        ordered_verifications = _align_verifications_with_evidence(verifications, evidence_units)

        unverified_ids = set(gate_decision.missing_core_claims) | set(
            gate_decision.conflicting_core_claims
        )
        unverified_claims: list[Claim] = [
            claim for claim in ordered_claims if claim.claim_id in unverified_ids
        ]
        missing_info_claims: list[Claim] = [
            claim for claim in ordered_claims if claim.claim_type == ClaimType.MISSING_INFO
        ]
        all_citations = _collect_used_citations(
            gate_decision=gate_decision,
            verifications=ordered_verifications,
            conflicts=conflicts,
            chunk_store=sorted_chunk_store,
        )

        non_error_verifications = [
            v for v in ordered_verifications if v.label != VerificationLabel.ERROR
        ]
        if ordered_verifications:
            validation_passed = bool(non_error_verifications) and all(
                v.is_valid for v in non_error_verifications
            )
        else:
            validation_passed = True

        latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        return ReasoningResult(
            question_id=decomposition.question_id,
            original_question=question,
            language=decomposition.language,
            decomposition=decomposition,
            chunk_store=sorted_chunk_store,
            evidence_units=evidence_units,
            verifications=ordered_verifications,
            conflicts=conflicts,
            gate_decision=gate_decision,
            total_retrieval_rounds=total_retrieval_rounds,
            total_retrieval_calls=total_retrieval_calls,
            total_chunks_retrieved=len(sorted_chunk_store),
            total_verified_pairs=len(ordered_verifications),
            reasoning_latency_ms=latency_ms,
            unverified_claims=unverified_claims,
            missing_info_claims=missing_info_claims,
            all_citations=all_citations,
            validation_passed=validation_passed,
        )
