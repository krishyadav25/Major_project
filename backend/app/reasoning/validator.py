"""Deterministic evidence integrity validation (pre-gate).

Ensures that no fabricated citation spans, orphaned chunk/evidence references,
cross-claim mismatches, or invalid confidence values can ever satisfy the
per-claim sufficiency gate. Verifier ERROR outcomes remain distinct from
NEUTRAL evidence and structural validation failures.
"""

import math
from collections.abc import Sequence

from app.reasoning.models import (
    EvidenceUnit,
    RetrievedChunk,
    VerificationLabel,
    VerificationResult,
)


class EvidenceValidator:
    """Deterministic integrity checker for claim-evidence verification results."""

    def __init__(self, chunk_store: dict[str, RetrievedChunk] | None = None) -> None:
        """Initialize validator with an optional default chunk store.

        Args:
            chunk_store: Optional mapping from chunk_id to RetrievedChunk used
                when callers omit an explicit request ``chunk_store`` on
                ``validate()`` or ``validate_batch()``.
        """
        self.chunk_store: dict[str, RetrievedChunk] = chunk_store if chunk_store is not None else {}

    def validate(
        self,
        verification: VerificationResult,
        evidence_units: dict[str, EvidenceUnit],
        chunk_store: dict[str, RetrievedChunk] | None = None,
    ) -> VerificationResult:
        """Validate a single verification result against chunk store and evidence links.

        Sets ``verification.is_valid`` and populates ``verification.validation_errors``
        with auditable failure descriptions. Never clamps out-of-range confidence
        values; invalid or non-finite values fail validation instead. Never mutates
        ``self.chunk_store`` when an explicit per-request ``chunk_store`` is passed.

        Args:
            verification: The verification result to check.
            evidence_units: Mapping from evidence_id to EvidenceUnit.
            chunk_store: Optional per-request chunk store override; defaults to
                ``self.chunk_store`` when omitted.

        Returns:
            The same VerificationResult with ``is_valid`` and ``validation_errors`` updated.
        """
        active_store = self.chunk_store if chunk_store is None else chunk_store
        errors: list[str] = []

        # 1. Label validity (guards against unvalidated / model_construct inputs)
        valid_label = verification.label in (
            VerificationLabel.SUPPORTS,
            VerificationLabel.CONTRADICTS,
            VerificationLabel.NEUTRAL,
            VerificationLabel.ERROR,
        )
        if not valid_label:
            errors.append(f"invalid label: {verification.label!r}")

        # 2. Confidence finiteness and bounds (reject rather than clamp)
        conf = verification.confidence
        if (
            isinstance(conf, bool)
            or not isinstance(conf, (int, float))
            or not math.isfinite(float(conf))
            or float(conf) < 0.0
            or float(conf) > 1.0
        ):
            errors.append(
                f"invalid confidence value {conf!r}; must be finite and within [0.0, 1.0]"
            )

        # 3. Evidence unit existence & claim/chunk ownership consistency
        eu = evidence_units.get(verification.evidence_id)
        if eu is None:
            errors.append(f"evidence_id not found: '{verification.evidence_id}'")
        else:
            if eu.claim_id != verification.claim_id:
                errors.append(
                    f"claim_id mismatch: verification='{verification.claim_id}' "
                    f"!= evidence_unit='{eu.claim_id}'"
                )
            if eu.chunk_id != verification.chunk_id:
                errors.append(
                    f"chunk_id mismatch: verification='{verification.chunk_id}' "
                    f"!= evidence_unit='{eu.chunk_id}'"
                )

        # 4. Chunk store integrity & citation span checks
        chunk = active_store.get(verification.chunk_id)
        if chunk is None:
            errors.append(f"chunk_id not found in chunk store: '{verification.chunk_id}'")
        elif valid_label:
            if verification.label in (VerificationLabel.SUPPORTS, VerificationLabel.CONTRADICTS):
                if not verification.cited_span or not verification.cited_span.strip():
                    errors.append("cited_span must not be empty for SUPPORTS/CONTRADICTS")
                elif verification.cited_span not in chunk.passage_text:
                    errors.append(
                        f"cited_span not found in passage for chunk '{verification.chunk_id}'"
                    )

                if not verification.reasoning or not verification.reasoning.strip():
                    errors.append("reasoning must not be empty for SUPPORTS/CONTRADICTS")
            elif (
                verification.label == VerificationLabel.NEUTRAL
                and verification.cited_span
                and verification.cited_span.strip()
                and verification.cited_span not in chunk.passage_text
            ):
                # Neutral results do not require a cited_span or reasoning,
                # but any non-empty span provided must still exist verbatim in the passage.
                errors.append(
                    f"cited_span not found in passage for chunk '{verification.chunk_id}'"
                )

        verification.validation_errors = errors
        # Verifier ERROR outcomes are never valid evidence, even if IDs are structurally sound.
        if verification.label == VerificationLabel.ERROR:
            verification.is_valid = False
        else:
            verification.is_valid = len(errors) == 0

        return verification

    def validate_batch(
        self,
        verifications: Sequence[VerificationResult],
        evidence_units: Sequence[EvidenceUnit] | dict[str, EvidenceUnit],
        chunk_store: dict[str, RetrievedChunk] | None = None,
    ) -> list[VerificationResult]:
        """Validate a sequence of verification results deterministically.

        Args:
            verifications: Sequence of VerificationResult items to check.
            evidence_units: Collection or lookup dict of EvidenceUnit objects.
            chunk_store: Optional per-request chunk store override; defaults to
                ``self.chunk_store`` when omitted.

        Returns:
            List of validated VerificationResult objects in the same order.
        """
        eu_map = (
            evidence_units
            if isinstance(evidence_units, dict)
            else {eu.evidence_id: eu for eu in evidence_units}
        )
        return [self.validate(vr, eu_map, chunk_store=chunk_store) for vr in verifications]
