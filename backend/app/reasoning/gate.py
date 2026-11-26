"""Deterministic per-claim sufficiency gate.

Applies exact threshold and validation rules over validated verification
results and conflict records to emit COVERED, CONFLICT, or MISSING per claim,
plus overall sufficiency across core documentary claims.

No LLM calls are made inside the gate.
"""

import math

from app.reasoning.models import (
    Claim,
    ClaimGateResult,
    ClaimImportance,
    ClaimStatus,
    ClaimType,
    ConflictRecord,
    GateDecision,
    OverallSufficiency,
    RetrievedChunk,
    VerificationLabel,
    VerificationResult,
)


class SufficiencyGate:
    """Deterministic per-claim sufficiency evaluator."""

    def __init__(self, threshold: float = 0.6) -> None:
        """Initialize the sufficiency gate with an uncalibrated confidence threshold.

        Args:
            threshold: Minimum confidence tau in [0.0, 1.0] (default 0.6).

        Raises:
            ValueError: If threshold is non-numeric, boolean, non-finite, or outside [0.0, 1.0].
        """
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
            or float(threshold) < 0.0
            or float(threshold) > 1.0
        ):
            raise ValueError(f"threshold must be a finite float in [0.0, 1.0], got {threshold!r}.")
        self.threshold = float(threshold)

    def _evaluate_single_claim(
        self,
        claim: Claim,
        claim_verifications: list[VerificationResult],
        claim_conflicts: list[ConflictRecord],
        chunk_store: dict[str, RetrievedChunk] | None,
    ) -> ClaimGateResult:
        """Evaluate one claim deterministically using validated evidence and conflicts."""
        # Keep stable deterministic order of verifications and conflicts.
        sorted_vrs = sorted(claim_verifications, key=lambda v: (v.evidence_id, v.chunk_id))
        sorted_conflicts = sorted(claim_conflicts, key=lambda cf: cf.conflict_id)

        # Rule R1: MISSING_INFO items represent applicant gaps, never documentary verification.
        if claim.claim_type == ClaimType.MISSING_INFO:
            return ClaimGateResult(
                claim_id=claim.claim_id,
                claim_type=claim.claim_type,
                importance=claim.importance,
                status=ClaimStatus.MISSING,
                conflicts=sorted_conflicts,
                status_reason="missing_applicant_information",
            )

        error_ids = [v.evidence_id for v in sorted_vrs if v.label == VerificationLabel.ERROR]
        non_error_vrs = [v for v in sorted_vrs if v.label != VerificationLabel.ERROR]
        invalid_non_error = [v for v in non_error_vrs if not v.is_valid]
        valid_vrs = [v for v in non_error_vrs if v.is_valid]

        valid_neutral_ids = [
            v.evidence_id for v in valid_vrs if v.label == VerificationLabel.NEUTRAL
        ]
        support_above_tau = [
            v
            for v in valid_vrs
            if v.label == VerificationLabel.SUPPORTS and v.confidence >= self.threshold
        ]
        contradict_above_tau = [
            v
            for v in valid_vrs
            if v.label == VerificationLabel.CONTRADICTS and v.confidence >= self.threshold
        ]
        unresolved_conflicts = [cf for cf in sorted_conflicts if not cf.resolved]

        supporting_ids = [v.evidence_id for v in support_above_tau]
        contradicting_ids = [v.evidence_id for v in contradict_above_tau]

        best_confidence = 0.0
        best_citation: str | None = None
        if support_above_tau:
            best_vr = min(support_above_tau, key=lambda v: (-v.confidence, v.evidence_id))
            best_confidence = best_vr.confidence
            if chunk_store is not None and best_vr.chunk_id in chunk_store:
                best_citation = chunk_store[best_vr.chunk_id].source_citation
            else:
                best_citation = best_vr.chunk_id

        # Evaluate deterministic status with explicit audit reason.
        # Note: valid supporting evidence is NEVER discarded solely because another
        # verification returned ERROR or failed validation.
        if contradict_above_tau or unresolved_conflicts:
            status = ClaimStatus.CONFLICT
            if support_above_tau and contradict_above_tau:
                reason = "direct_support_and_contradiction"
            elif contradict_above_tau:
                reason = "direct_contradiction_only"
            else:
                reason = "unresolved_evidence_conflict"
        elif support_above_tau:
            status = ClaimStatus.COVERED
            reason = "supported_by_validated_evidence"
        elif not sorted_vrs:
            status = ClaimStatus.MISSING
            reason = "no_retrieved_evidence"
        elif valid_vrs:
            status = ClaimStatus.MISSING
            # Either only NEUTRAL or SUPPORTS/CONTRADICTS below tau.
            has_subthreshold_assertive = any(
                v.label in (VerificationLabel.SUPPORTS, VerificationLabel.CONTRADICTS)
                for v in valid_vrs
            )
            reason = (
                "below_confidence_threshold"
                if has_subthreshold_assertive
                else "neutral_evidence_only"
            )
        elif invalid_non_error and not error_ids:
            status = ClaimStatus.MISSING
            reason = "validation_failure"
        elif error_ids and not invalid_non_error:
            status = ClaimStatus.MISSING
            reason = "verifier_error"
        else:
            status = ClaimStatus.MISSING
            reason = "validation_and_verifier_failures"

        return ClaimGateResult(
            claim_id=claim.claim_id,
            claim_type=claim.claim_type,
            importance=claim.importance,
            status=status,
            supporting_evidence=supporting_ids,
            contradicting_evidence=contradicting_ids,
            neutral_evidence=valid_neutral_ids,
            error_evidence=error_ids,
            best_confidence=best_confidence,
            best_citation=best_citation,
            conflicts=sorted_conflicts,
            invalid_evidence_count=len(invalid_non_error),
            status_reason=reason,
        )

    def evaluate(
        self,
        claims: list[Claim],
        verifications: list[VerificationResult],
        conflicts: list[ConflictRecord],
        round: int = 0,
        chunk_store: dict[str, RetrievedChunk] | None = None,
    ) -> GateDecision:
        """Evaluate claim-level sufficiency deterministically across all claims.

        Args:
            claims: Decomposed claims for the question.
            verifications: Validated VerificationResult list.
            conflicts: ConflictRecord list from ConflictDetector.
            round: Retrieval round index (0 for initial, 1 for targeted re-retrieval).
            chunk_store: Optional global chunk store to resolve human-readable citations.

        Returns:
            Deterministic GateDecision with stable claim_id ordering.

        Raises:
            ValueError: If round is outside {0, 1}.
        """
        if isinstance(round, bool) or not isinstance(round, int) or round not in (0, 1):
            raise ValueError(f"retrieval round must be 0 or 1, got {round!r}.")

        sorted_claims = sorted(claims, key=lambda c: c.claim_id)

        vrs_by_claim: dict[str, list[VerificationResult]] = {}
        for vr in verifications:
            vrs_by_claim.setdefault(vr.claim_id, []).append(vr)

        conflicts_by_claim: dict[str, list[ConflictRecord]] = {}
        for cf in conflicts:
            conflicts_by_claim.setdefault(cf.claim_id, []).append(cf)

        per_claim: list[ClaimGateResult] = []
        missing_core_claims: list[str] = []
        conflicting_core_claims: list[str] = []
        missing_info_claims: list[str] = []

        total_core = 0
        total_peripheral = 0
        covered_count = 0
        total_invalid = 0
        total_errors = 0

        for claim in sorted_claims:
            result = self._evaluate_single_claim(
                claim=claim,
                claim_verifications=vrs_by_claim.get(claim.claim_id, []),
                claim_conflicts=conflicts_by_claim.get(claim.claim_id, []),
                chunk_store=chunk_store,
            )
            per_claim.append(result)
            total_invalid += result.invalid_evidence_count
            total_errors += len(result.error_evidence)

            if claim.claim_type == ClaimType.MISSING_INFO:
                missing_info_claims.append(claim.claim_id)
                continue

            if claim.importance == ClaimImportance.CORE:
                total_core += 1
                if result.status == ClaimStatus.MISSING:
                    missing_core_claims.append(claim.claim_id)
                elif result.status == ClaimStatus.CONFLICT:
                    conflicting_core_claims.append(claim.claim_id)
                elif result.status == ClaimStatus.COVERED:
                    covered_count += 1
            else:
                total_peripheral += 1
                if result.status == ClaimStatus.COVERED:
                    covered_count += 1

        if not sorted_claims:
            overall = OverallSufficiency.INSUFFICIENT
            summary = "No claims provided; abstaining."
        elif conflicting_core_claims:
            overall = OverallSufficiency.CONFLICT
            summary = (
                f"{len(conflicting_core_claims)} conflicting core claim(s), "
                f"{len(missing_core_claims)} missing core claim(s); "
                f"invalid={total_invalid}, verifier_errors={total_errors}."
            )
        elif missing_core_claims:
            overall = OverallSufficiency.INSUFFICIENT
            summary = (
                f"{len(missing_core_claims)} missing core claim(s) out of {total_core}; "
                f"invalid={total_invalid}, verifier_errors={total_errors}."
            )
        else:
            overall = OverallSufficiency.SUFFICIENT
            summary = (
                f"All {total_core} core documentary claim(s) covered; "
                f"missing_info={len(missing_info_claims)}, "
                f"invalid={total_invalid}, verifier_errors={total_errors}."
            )

        return GateDecision(
            per_claim=per_claim,
            overall=overall,
            missing_core_claims=missing_core_claims,
            conflicting_core_claims=conflicting_core_claims,
            missing_info_claims=missing_info_claims,
            covered_count=covered_count,
            total_core=total_core,
            total_peripheral=total_peripheral,
            retrieval_round=round,
            validation_summary=summary,
        )
