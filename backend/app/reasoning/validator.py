"""Deterministic evidence integrity validation (pre-gate).

Ensures that no fabricated citation spans, orphaned chunk/evidence references,
cross-claim mismatches, or invalid confidence values can ever satisfy the
per-claim sufficiency gate. Verifier ERROR outcomes remain distinct from
NEUTRAL evidence and structural validation failures.
"""

import math
import unicodedata
from collections.abc import Sequence

from app.reasoning.models import (
    EvidenceUnit,
    RetrievedChunk,
    VerificationLabel,
    VerificationResult,
)

_TYPO_CHAR_MAP: dict[str, str] = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
}
_DROP_FORMAT_CHARS: frozenset[str] = frozenset({"\u200b", "\ufeff", "\u00ad"})
_EXTRA_SPACE_CHARS: frozenset[str] = frozenset({"\u00a0", "\u202f", "\u2009"})


def _build_normalized_with_spans(
    text: str,
    *,
    compact_currency_space: bool = False,
) -> tuple[str, list[tuple[int, int]]]:
    """Normalize trivial whitespace/Unicode formatting while mapping exact source offsets.

    Leaves words, numbers, dates, and semantics strictly intact (zero fuzzy matching,
    zero numeric repair, zero paraphrase acceptance).
    """
    out_chars: list[str] = []
    spans: list[tuple[int, int]] = []
    n = len(text)
    i = 0
    prev_was_space = False

    while i < n:
        c_start = i
        cluster = text[i]
        i += 1
        while i < n and unicodedata.category(text[i]) in {"Mn", "Mc"}:
            cluster += text[i]
            i += 1
        c_end = i

        if cluster in _DROP_FORMAT_CHARS:
            continue

        if cluster in _EXTRA_SPACE_CHARS or cluster.isspace():
            if out_chars and not prev_was_space:
                out_chars.append(" ")
                spans.append((c_start, c_end))
                prev_was_space = True
            continue

        prev_was_space = False
        nfc = unicodedata.normalize("NFC", cluster)
        for ch in nfc:
            out_chars.append(_TYPO_CHAR_MAP.get(ch, ch))
            spans.append((c_start, c_end))

    if out_chars and prev_was_space:
        out_chars.pop()
        spans.pop()

    if compact_currency_space and out_chars:
        filtered_chars: list[str] = []
        filtered_spans: list[tuple[int, int]] = []
        for idx, (ch, sp) in enumerate(zip(out_chars, spans, strict=True)):
            if ch == " " and filtered_chars:
                if filtered_chars[-1] == "₹":
                    continue
                if len(filtered_chars) >= 3 and "".join(filtered_chars[-3:]).lower() == "rs.":
                    continue
            filtered_chars.append(ch)
            filtered_spans.append(sp)
        out_chars = filtered_chars
        spans = filtered_spans

    return "".join(out_chars), spans


def _recover_exact_cited_span(cited_span: str, passage_text: str) -> str | None:
    """Return an exact verbatim substring of ``passage_text`` or ``None``.

    Accepts exact match immediately, or recovers the exact original passage slice
    after conservative Unicode NFC + whitespace/line-break (and optional currency
    prefix spacing) normalization. Never performs fuzzy matching or numeric repair.
    """
    if cited_span in passage_text:
        return cited_span

    for compact_currency in (False, True):
        norm_query, _ = _build_normalized_with_spans(
            cited_span,
            compact_currency_space=compact_currency,
        )
        if not norm_query:
            continue
        norm_passage, spans = _build_normalized_with_spans(
            passage_text,
            compact_currency_space=compact_currency,
        )
        match_idx = norm_passage.find(norm_query)
        if match_idx == -1:
            continue
        end_pos = match_idx + len(norm_query) - 1
        orig_start = spans[match_idx][0]
        orig_end = spans[end_pos][1]
        exact_slice = passage_text[orig_start:orig_end]
        if exact_slice:
            return exact_slice

    return None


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
                else:
                    recovered_span = _recover_exact_cited_span(
                        verification.cited_span,
                        chunk.passage_text,
                    )
                    if recovered_span is None:
                        errors.append(
                            f"cited_span not found in passage for chunk '{verification.chunk_id}'"
                        )
                    elif recovered_span != verification.cited_span:
                        # Map back to exact verbatim slice from source passage so
                        # downstream citations match raw document text identically.
                        verification.cited_span = recovered_span

                if not verification.reasoning or not verification.reasoning.strip():
                    errors.append("reasoning must not be empty for SUPPORTS/CONTRADICTS")
            elif (
                verification.label == VerificationLabel.NEUTRAL
                and verification.cited_span
                and verification.cited_span.strip()
            ):
                # Neutral results do not require a cited_span or reasoning,
                # but any non-empty span provided must still exist in the passage.
                recovered_span = _recover_exact_cited_span(
                    verification.cited_span,
                    chunk.passage_text,
                )
                if recovered_span is None:
                    errors.append(
                        f"cited_span not found in passage for chunk '{verification.chunk_id}'"
                    )
                elif recovered_span != verification.cited_span:
                    verification.cited_span = recovered_span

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
