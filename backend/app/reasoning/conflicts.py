"""Conservative deterministic conflict detection for verified evidence.

Detects:
1. Direct opposition: valid SUPPORTS vs valid CONTRADICTS for the same claim.
2. Same-attribute, same-context value disagreements across supporting evidence.

Safeguards built into this v1 detector:
- Different attributes (e.g. landholding hectares vs beneficiary age vs currency)
  are never treated as conflicting.
- Annual totals and installment / periodic amounts are treated as distinct
  granularities rather than contradictions.
- Mutually distinct explicit applicant/geographic categories (e.g. rural vs urban,
  plain vs hilly, Shishu vs Kishor) are not marked as unresolved conflicts.
- Newer effective dates never automatically supersede older documents; differing
  provenance is preserved in unresolved ConflictRecord entries for downstream review.
- Effective dates and document authority are never fabricated.
"""

import math
import re
from dataclasses import dataclass

from app.reasoning.models import (
    Claim,
    ConflictRecord,
    ConflictType,
    RetrievedChunk,
    VerificationLabel,
    VerificationResult,
    make_conflict_id,
)

# Numeric pattern supporting Indian comma groupings (e.g. 6,000 or 2,00,000) and decimals.
_NUMBER_RE = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")

# Scale multipliers normalized to base units.
_INDIAN_SCALE_WORDS: dict[str, float] = {
    "thousand": 1_000.0,
    "k": 1_000.0,
    "हजार": 1_000.0,
    "हज़ार": 1_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "lac": 100_000.0,
    "lacs": 100_000.0,
    "लाख": 100_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
    "cr": 10_000_000.0,
    "करोड़": 10_000_000.0,
}

# Patterns mapped to standardized semantic attributes.
_CURRENCY_BEFORE_RE = re.compile(
    r"(?:₹|rs\.?|inr|rupees?\b|रुपये|रुपए)\s*$",
    re.IGNORECASE,
)
_CURRENCY_AFTER_RE = re.compile(
    r"^\s*(?:rupees?\b|inr\b|rs\.?|/-|रुपये|रुपए)",
    re.IGNORECASE,
)
_AREA_AFTER_RE = re.compile(
    r"^\s*(?:hectares?|ha\b|acres?|हेक्टेयर|एकड़)",
    re.IGNORECASE,
)
_AGE_CONTEXT_RE = re.compile(
    r"\b(?:age|aged|years?\s+of\s+age|minimum\s+age|maximum\s+age)\b|आयु|उम्र",
    re.IGNORECASE,
)
_DURATION_AFTER_RE = re.compile(
    r"^\s*(?:years?|yrs?|months?|days?|वर्ष|साल|माह|महीने)", re.IGNORECASE
)
_PERCENT_AFTER_RE = re.compile(r"^\s*(?:%|percent|percentage|प्रतिशत)", re.IGNORECASE)

# Sub-attributes for currency numbers so income ceilings and benefit payouts don't collide.
_INCOME_CUE_RE = re.compile(r"\b(?:income|salary|earning|earnings|turnover)\b|आय", re.IGNORECASE)
_COVERAGE_CUE_RE = re.compile(
    r"\b(?:cover|coverage|insurance|hospitali[sz]ation|sum\s+insured)\b|बीमा",
    re.IGNORECASE,
)
_LOAN_CUE_RE = re.compile(r"\b(?:loan|credit|borrow|collateral)\b|ऋण|लोन", re.IGNORECASE)
_BENEFIT_CUE_RE = re.compile(
    r"\b(?:benefit|assistance|support|grant|subsidy|pension|amount|financial|aid|install?ment)\b"
    r"|सहायता|लाभ|राशि|किस्त",
    re.IGNORECASE,
)

# Cadence cues distinguishing annual totals from installment/monthly amounts.
_INSTALLMENT_CUE_RE = re.compile(
    r"\b(?:install?ments?|kist|tranches?|per\s+month|monthly|every\s+\w+\s+months?|quarterly)\b"
    r"|किस्त|प्रतिमाह",
    re.IGNORECASE,
)
_INSTALLMENT_COUNT_RE = re.compile(
    r"^\s*(?:equal\s+)?(?:install?ments?|tranches?|kists?|किस्तें|किस्तों)\b",
    re.IGNORECASE,
)
_ANNUAL_CUE_RE = re.compile(
    r"\b(?:per\s+year|per\s+annum|annual(?:ly)?|yearly|every\s+year|p\.a\.)\b"
    r"|प्रति\s*वर्ष|सालाना|वार्षिक",
    re.IGNORECASE,
)

# Explicit category tags; differing non-empty tags prevent false value conflicts.
_CATEGORY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("rural", re.compile(r"\brural\b|ग्रामीण", re.IGNORECASE)),
    ("urban", re.compile(r"\burban\b|शहरी", re.IGNORECASE)),
    ("plain", re.compile(r"\bplains?\b|मैदानी", re.IGNORECASE)),
    (
        "hilly",
        re.compile(r"\bhilly\b|\bdifficult\s+areas?\b|\bnorth[\s-]?east\b|पहाड़ी", re.IGNORECASE),
    ),
    ("shishu", re.compile(r"\bshishu\b|शिशु", re.IGNORECASE)),
    ("kishor", re.compile(r"\bkishor(?:e)?\b|किशोर", re.IGNORECASE)),
    ("tarun", re.compile(r"\btarun\b|तरुण", re.IGNORECASE)),
    ("bpl", re.compile(r"\bbpl\b|\bbelow\s+poverty\b", re.IGNORECASE)),
    ("apl", re.compile(r"\bapl\b|\babove\s+poverty\b", re.IGNORECASE)),
    (
        "sc_st",
        re.compile(r"\b(?:sc|st|sc/st|scheduled\s+caste|scheduled\s+tribe)\b", re.IGNORECASE),
    ),
    ("general", re.compile(r"\bgeneral\s+category\b", re.IGNORECASE)),
    (
        "female",
        re.compile(r"\b(?:women|woman|female|girl\s+child|daughter)\b|महिला|बेटी", re.IGNORECASE),
    ),
    ("male", re.compile(r"\b(?:men|man|male|boy)\b|पुरुष", re.IGNORECASE)),
]


@dataclass(frozen=True)
class _ExtractedNumericFact:
    """Typed normalized numeric mention extracted from an evidence span."""

    attribute: str
    cadence: str
    categories: frozenset[str]
    normalized_value: float
    raw_text: str


def _extract_categories(text: str) -> frozenset[str]:
    """Extract explicit applicant/geographic/tier categories present in text."""
    found: set[str] = set()
    for name, pattern in _CATEGORY_PATTERNS:
        if pattern.search(text):
            found.add(name)
    return frozenset(found)


def _detect_cadence(local_window: str) -> str:
    """Classify local cadence as 'installment', 'annual', or 'unspecified'."""
    has_inst = bool(_INSTALLMENT_CUE_RE.search(local_window))
    has_ann = bool(_ANNUAL_CUE_RE.search(local_window))
    if has_inst and not has_ann:
        return "installment"
    if has_ann and not has_inst:
        return "annual"
    if has_inst and has_ann:
        # Pick the cue closest to the end/center of the local window.
        inst_pos = max(m.start() for m in _INSTALLMENT_CUE_RE.finditer(local_window))
        ann_pos = max(m.start() for m in _ANNUAL_CUE_RE.finditer(local_window))
        return "installment" if inst_pos > ann_pos else "annual"
    return "unspecified"


def _classify_currency_attribute(context: str) -> str:
    """Disambiguate currency values by financial attribute context."""
    if _INCOME_CUE_RE.search(context):
        return "currency_income"
    if _COVERAGE_CUE_RE.search(context):
        return "currency_coverage"
    if _LOAN_CUE_RE.search(context):
        return "currency_loan"
    if _BENEFIT_CUE_RE.search(context):
        return "currency_benefit"
    return "currency_generic"


def _extract_numeric_facts(span_text: str, full_passage: str) -> list[_ExtractedNumericFact]:
    """Extract comparable typed numeric facts from a cited span."""
    if not span_text.strip():
        return []

    facts: list[_ExtractedNumericFact] = []
    span_categories = _extract_categories(span_text)
    if not span_categories and span_text in full_passage:
        idx = full_passage.find(span_text)
        window = full_passage[max(0, idx - 60) : min(len(full_passage), idx + len(span_text) + 40)]
        span_categories = _extract_categories(window)
    full_context = f"{span_text} {full_passage}" if full_passage != span_text else span_text

    for match in _NUMBER_RE.finditer(span_text):
        num_str = match.group(0).replace(",", "")
        try:
            base_val = float(num_str)
        except ValueError:
            continue

        start, end = match.span()
        before = span_text[max(0, start - 32) : start]
        after = span_text[end : min(len(span_text), end + 40)]
        local_window = span_text[max(0, start - 40) : min(len(span_text), end + 45)]

        # Skip installment count numbers such as "3 equal instalments".
        if _INSTALLMENT_COUNT_RE.match(after):
            continue

        # Check optional Indian scale word right after the number (lakh, crore, thousand).
        raw_end = end
        scale = 1.0
        scale_match = re.match(
            r"^\s*(thousand|k|lakh|lakhs|lac|lacs|crore|crores|cr|हजार|हज़ार|लाख|करोड़)\b",
            after,
            re.IGNORECASE,
        )
        if scale_match:
            scale = _INDIAN_SCALE_WORDS.get(scale_match.group(1).lower(), 1.0)
            raw_end = end + scale_match.end()
            after_after_scale = span_text[raw_end : min(len(span_text), raw_end + 32)]
        else:
            after_after_scale = after

        normalized_val = base_val * scale
        raw_text = span_text[max(0, start - 6) : raw_end].strip()

        # Classify attribute.
        if _CURRENCY_BEFORE_RE.search(before) or _CURRENCY_AFTER_RE.match(after_after_scale):
            attribute = _classify_currency_attribute(full_context)
            raw_prefix = _CURRENCY_BEFORE_RE.search(before)
            prefix_str = raw_prefix.group(0) if raw_prefix else ""
            raw_text = f"{prefix_str}{span_text[start:raw_end]}".strip()
        elif _AREA_AFTER_RE.match(after_after_scale):
            attribute = "land_area"
            area_m = _AREA_AFTER_RE.match(after_after_scale)
            unit_txt = area_m.group(0).lower() if area_m else ""
            if "acre" in unit_txt or "एकड़" in unit_txt:
                attribute = "land_area_acres"
            raw_text = span_text[start : raw_end + (area_m.end() if area_m else 0)].strip()
        elif _PERCENT_AFTER_RE.match(after_after_scale):
            attribute = "percentage"
        elif _DURATION_AFTER_RE.match(after_after_scale):
            if _AGE_CONTEXT_RE.search(local_window) or _AGE_CONTEXT_RE.search(span_text):
                attribute = "age"
            else:
                attribute = "duration"
        elif _AGE_CONTEXT_RE.search(local_window):
            attribute = "age"
        else:
            # Unqualified bare numbers are not compared to avoid spurious conflicts.
            continue

        cadence = (
            _detect_cadence(local_window) if attribute.startswith("currency_") else "unspecified"
        )
        facts.append(
            _ExtractedNumericFact(
                attribute=attribute,
                cadence=cadence,
                categories=span_categories if span_categories else _extract_categories(span_text),
                normalized_value=normalized_val,
                raw_text=raw_text,
            )
        )

    return facts


def _are_facts_comparable(a: _ExtractedNumericFact, b: _ExtractedNumericFact) -> bool:
    """Return True only when two facts describe the same attribute and applicable context."""
    # Allow generic currency to compare with specific currency only when same category/cadence,
    # unless their specific currency sub-attributes actively conflict (e.g. income vs benefit).
    if a.attribute != b.attribute:
        both_currency = a.attribute.startswith("currency_") and b.attribute.startswith("currency_")
        one_generic = "currency_generic" in (a.attribute, b.attribute)
        if not (both_currency and one_generic):
            return False

    # Never compare annual/total cadence against explicit installment/periodic cadence.
    if a.cadence != b.cadence and "installment" in (a.cadence, b.cadence):
        return False

    # If both facts explicitly specify applicant/geographic categories and they differ,
    # they apply to distinct groups rather than contradicting each other.
    return not (a.categories and b.categories and a.categories != b.categories)


def _values_equal(a: float, b: float) -> bool:
    """Compare normalized numeric values with floating-point tolerance."""
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)


class ConflictDetector:
    """Conservative, deterministic v1 conflict detector for validated verifications."""

    def __init__(self, min_confidence: float = 0.6) -> None:
        """Initialize the conflict detector.

        Args:
            min_confidence: Minimum validated confidence required for a verification
                to participate in conflict analysis (default 0.6, aligned with gate tau).
        """
        if (
            isinstance(min_confidence, bool)
            or not isinstance(min_confidence, (int, float))
            or not math.isfinite(float(min_confidence))
            or float(min_confidence) < 0.0
            or float(min_confidence) > 1.0
        ):
            raise ValueError(
                f"min_confidence must be a finite float in [0.0, 1.0], got {min_confidence!r}."
            )
        self.min_confidence = float(min_confidence)

    def detect(
        self,
        claim: Claim,
        verifications: list[VerificationResult],
        chunk_store: dict[str, RetrievedChunk],
    ) -> list[ConflictRecord]:
        """Detect direct contradictions and same-attribute value conflicts for one claim.

        Args:
            claim: The Claim being evaluated.
            verifications: VerificationResult list (only valid results above threshold are used).
            chunk_store: Global deduplicated chunk store for citations and metadata.

        Returns:
            Deterministically ordered list of ConflictRecord items (unresolved).
        """
        relevant = [
            v
            for v in verifications
            if v.claim_id == claim.claim_id
            and v.is_valid
            and v.confidence >= self.min_confidence
            and v.label in (VerificationLabel.SUPPORTS, VerificationLabel.CONTRADICTS)
        ]
        # Deterministic canonical order before pairwise comparison.
        relevant.sort(key=lambda v: (v.evidence_id, v.chunk_id))

        supports = [v for v in relevant if v.label == VerificationLabel.SUPPORTS]
        contradicts = [v for v in relevant if v.label == VerificationLabel.CONTRADICTS]

        records_by_id: dict[str, ConflictRecord] = {}

        # 1. Direct opposition: valid SUPPORTS vs valid CONTRADICTS.
        for sup in supports:
            for con in contradicts:
                chunk_a = chunk_store.get(sup.chunk_id)
                chunk_b = chunk_store.get(con.chunk_id)
                cit_a = chunk_a.source_citation if chunk_a else sup.chunk_id
                cit_b = chunk_b.source_citation if chunk_b else con.chunk_id

                date_note = ""
                if (
                    chunk_a
                    and chunk_b
                    and chunk_a.effective_date
                    and chunk_b.effective_date
                    and chunk_a.effective_date != chunk_b.effective_date
                ):
                    date_note = (
                        f" Observed metadata dates differ ({chunk_a.effective_date} vs "
                        f"{chunk_b.effective_date}); preserved unresolved without assuming "
                        "supersession."
                    )

                conflict_id = make_conflict_id(claim.claim_id, sup.evidence_id, con.evidence_id)
                records_by_id[conflict_id] = ConflictRecord(
                    conflict_id=conflict_id,
                    claim_id=claim.claim_id,
                    evidence_a_id=sup.evidence_id,
                    evidence_b_id=con.evidence_id,
                    conflict_type=ConflictType.DIRECT_CONTRADICTION,
                    description=(
                        f"Direct opposition for claim '{claim.claim_id}': supporting evidence "
                        f"({cit_a}) conflicts with contradicting evidence ({cit_b}).{date_note}"
                    ),
                    value_a=sup.cited_span,
                    value_b=con.cited_span,
                    source_a_citation=cit_a,
                    source_b_citation=cit_b,
                    resolved=False,
                    resolution=None,
                )

        # 2. Pairwise value comparison across supporting evidence.
        for idx, sup_a in enumerate(supports):
            for sup_b in supports[idx + 1 :]:
                if sup_a.chunk_id == sup_b.chunk_id and sup_a.cited_span == sup_b.cited_span:
                    continue

                chunk_a = chunk_store.get(sup_a.chunk_id)
                chunk_b = chunk_store.get(sup_b.chunk_id)
                passage_a = chunk_a.passage_text if chunk_a else sup_a.cited_span
                passage_b = chunk_b.passage_text if chunk_b else sup_b.cited_span
                cit_a = chunk_a.source_citation if chunk_a else sup_a.chunk_id
                cit_b = chunk_b.source_citation if chunk_b else sup_b.chunk_id

                facts_a = _extract_numeric_facts(sup_a.cited_span, passage_a)
                facts_b = _extract_numeric_facts(sup_b.cited_span, passage_b)

                disagreement: tuple[_ExtractedNumericFact, _ExtractedNumericFact] | None = None
                for fa in facts_a:
                    for fb in facts_b:
                        if _are_facts_comparable(fa, fb) and not _values_equal(
                            fa.normalized_value, fb.normalized_value
                        ):
                            disagreement = (fa, fb)
                            break
                    if disagreement is not None:
                        break

                if disagreement is None:
                    continue

                fa, fb = disagreement
                date_note = ""
                if (
                    chunk_a
                    and chunk_b
                    and chunk_a.effective_date
                    and chunk_b.effective_date
                    and chunk_a.effective_date != chunk_b.effective_date
                ):
                    date_note = (
                        f" Observed metadata dates differ ({chunk_a.effective_date} vs "
                        f"{chunk_b.effective_date}); preserved unresolved without assuming "
                        "supersession."
                    )

                conflict_id = make_conflict_id(claim.claim_id, sup_a.evidence_id, sup_b.evidence_id)
                records_by_id[conflict_id] = ConflictRecord(
                    conflict_id=conflict_id,
                    claim_id=claim.claim_id,
                    evidence_a_id=sup_a.evidence_id,
                    evidence_b_id=sup_b.evidence_id,
                    conflict_type=ConflictType.VALUE_DISAGREEMENT,
                    description=(
                        f"Conflicting values for attribute '{fa.attribute}': '{fa.raw_text}' "
                        f"({cit_a}) vs '{fb.raw_text}' ({cit_b}).{date_note}"
                    ),
                    value_a=fa.raw_text,
                    value_b=fb.raw_text,
                    source_a_citation=cit_a,
                    source_b_citation=cit_b,
                    resolved=False,
                    resolution=None,
                )

        return [records_by_id[k] for k in sorted(records_by_id)]

    def detect_all(
        self,
        claims: list[Claim],
        verifications: list[VerificationResult],
        chunk_store: dict[str, RetrievedChunk],
    ) -> list[ConflictRecord]:
        """Run conflict detection deterministically across all claims.

        Args:
            claims: All decomposed claims.
            verifications: All verification results.
            chunk_store: Global chunk store.

        Returns:
            Sorted list of all ConflictRecord items across claims.
        """
        all_records: list[ConflictRecord] = []
        for claim in sorted(claims, key=lambda c: c.claim_id):
            all_records.extend(self.detect(claim, verifications, chunk_store))
        return all_records
