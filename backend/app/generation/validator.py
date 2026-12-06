"""Deterministic validation of LLM-generated answers against verified evidence."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field, ValidationError

from app.eligibility.models import EligibilityAssessment, EligibilityOutcome
from app.generation.models import GeneratedAssertion, SourceCitation, VerifiedFact
from app.reasoning.ollama_client import OllamaResponseError, parse_strict_json

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DEVANAGARI_SCRIPT_RE = re.compile(r"[\u0900-\u097F]")
_CIT_TAG_RE = re.compile(r"\[CIT-(\d+)\]")
_ANY_BRACKET_CIT_RE = re.compile(r"\[([A-Za-z0-9_-]*CIT[A-Za-z0-9_-]*|DOC-\d+)\]", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)
_PDF_NAME_RE = re.compile(r"\b[A-Za-z0-9_.-]+\.pdf\b", re.IGNORECASE)
_NUM_RE = re.compile(r"(?<![A-Za-z])\d+(?:,\d+)*(?:\.\d+)?%?(?![A-Za-z])")

_EN_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "also",
        "among",
        "amount",
        "applicant",
        "apply",
        "based",
        "because",
        "been",
        "being",
        "between",
        "both",
        "cannot",
        "citizen",
        "claim",
        "conditions",
        "could",
        "criteria",
        "details",
        "document",
        "documents",
        "does",
        "each",
        "eligibility",
        "eligible",
        "every",
        "evidence",
        "family",
        "from",
        "government",
        "guidelines",
        "have",
        "however",
        "including",
        "india",
        "indian",
        "information",
        "informational",
        "into",
        "more",
        "must",
        "official",
        "only",
        "other",
        "otherwise",
        "page",
        "provided",
        "provides",
        "question",
        "required",
        "rule",
        "rules",
        "scheme",
        "schemes",
        "should",
        "some",
        "source",
        "specified",
        "stated",
        "such",
        "summary",
        "support",
        "that",
        "their",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "under",
        "verify",
        "verified",
        "welfare",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "within",
        "would",
        "yojana",
        "your",
    }
)

_AFFIRMATIVE_ELIGIBLE_RE = re.compile(
    r"(?:\byou\s+are\s+eligible\b|\bapplicant\s+is\s+eligible\b|\bqualifies?\s+for\s+(?:the\s+)?scheme\b|"
    r"आप\s+पात्र\s+हैं|aap\s+paatra\s+hain)",
    re.IGNORECASE,
)
_NEGATED_ELIGIBLE_RE = re.compile(
    r"(?:\bnot\s+eligible\b|\bineligible\b|\bdisqualified\b|पात्र\s+नहीं|paatra\s+nahi|अपात्र)",
    re.IGNORECASE,
)
_OFFICIAL_DECISION_CLAIM_RE = re.compile(
    r"(?:\bofficially\s+approved\b|\bguaranteed\s+government\s+approval\b|"
    r"\bofficial\s+government\s+determination\b|सरकारी\s+मंजूरी\s+पक्की)",
    re.IGNORECASE,
)


def _normalize_number_variants(token: str) -> set[str]:
    """Produce normalized string forms for comma/trailing-zero numeric comparison."""
    ascii_tok = token.translate(_DEVANAGARI_DIGITS).rstrip("%").replace(",", "").strip()
    variants = {ascii_tok}
    try:
        num = float(ascii_tok)
        variants.add(f"{num:g}")
        if num.is_integer():
            variants.add(str(int(num)))
    except ValueError:
        pass
    return variants


def _extract_numeric_tokens(text: str) -> list[str]:
    cleaned = _CIT_TAG_RE.sub(" ", text)
    # Remove line-leading bullet numbers like "1. " or "2) "
    cleaned = re.sub(r"(?m)^\s*\d+[.)]\s+", " ", cleaned)
    return _NUM_RE.findall(cleaned.translate(_DEVANAGARI_DIGITS))


def _stem_en(tok: str) -> str:
    return tok[:5] if len(tok) > 5 else tok[:4]


def _content_tokens_en(text: str) -> set[str]:
    tokens = {
        _stem_en(tok)
        for tok in re.findall(r"[a-z]{4,}", text.lower())
        if tok not in _EN_STOPWORDS and not tok.startswith("cit")
    }
    return tokens


class GroundingValidationResult(BaseModel):
    """Audit result produced by ResponseGroundingValidator."""

    is_valid: bool
    errors: list[str] = Field(default_factory=list)
    unsupported_assertion_indices: list[int] = Field(default_factory=list)
    global_grounding_errors: list[str] = Field(default_factory=list)
    validated_citation_ids: list[str] = Field(default_factory=list)
    answer_text: str = ""
    assertions: list[GeneratedAssertion] = Field(default_factory=list)
    unresolved_note: str = ""


class _LLMGeneratedPayload(BaseModel):
    answer_text: str
    assertions: list[GeneratedAssertion] = Field(default_factory=list)
    unresolved_note: str = ""


class ResponseGroundingValidator:
    """Rejects fabricated citations, unsupported assertions, and outcome overrides."""

    def validate(
        self,
        raw_output: str,
        *,
        language: str,
        verified_facts: Sequence[VerifiedFact],
        citations: Sequence[SourceCitation],
        assessment: EligibilityAssessment | None = None,
        unresolved_items: Sequence[str] = (),
        has_conflict: bool = False,
    ) -> GroundingValidationResult:
        """Validate structured JSON output from the answer generation model."""
        errors: list[str] = []
        unsupported_indices: list[int] = []
        global_errors: list[str] = []

        try:
            decoded = parse_strict_json(raw_output)
        except OllamaResponseError as exc:
            return GroundingValidationResult(
                is_valid=False,
                errors=[f"Malformed JSON from generation model: {exc}"],
            )

        if not isinstance(decoded, dict):
            return GroundingValidationResult(
                is_valid=False,
                errors=["Generation JSON root must be an object."],
            )

        try:
            payload = _LLMGeneratedPayload.model_validate(decoded)
        except ValidationError as exc:
            return GroundingValidationResult(
                is_valid=False,
                errors=[f"Generation JSON schema mismatch: {exc}"],
            )

        answer_text = payload.answer_text.strip()
        if not answer_text:
            return GroundingValidationResult(
                is_valid=False,
                errors=["Generated answer_text is empty."],
            )

        facts_by_cit: dict[str, list[VerifiedFact]] = {}
        for fact in verified_facts:
            facts_by_cit.setdefault(fact.citation_id, []).append(fact)

        valid_cit_ids = {c.citation_id for c in citations} | set(facts_by_cit.keys())
        allowed_urls = {c.source_url.lower().rstrip("/") for c in citations if c.source_url}
        allowed_pdfs = {c.filename.lower() for c in citations if c.filename}

        # 1. Verify zero fabricated citation brackets & inline citations present in answer_text
        seen_cits: list[str] = []
        for match in _ANY_BRACKET_CIT_RE.finditer(answer_text):
            raw_tag = match.group(1).upper()
            if raw_tag not in valid_cit_ids:
                msg = f"Fabricated citation identifier [{raw_tag}] in answer_text."
                errors.append(msg)
                global_errors.append(msg)
            elif raw_tag not in seen_cits:
                seen_cits.append(raw_tag)

        if verified_facts and not seen_cits:
            msg = "Generated answer_text must cite at least one [CIT-k] tag inline."
            errors.append(msg)
            global_errors.append(msg)

        if language == "hinglish" and _DEVANAGARI_SCRIPT_RE.search(answer_text):
            msg = "Hinglish response must remain Romanized and avoid Devanagari script."
            errors.append(msg)
            global_errors.append(msg)
        elif language == "hi" and not _DEVANAGARI_SCRIPT_RE.search(answer_text):
            msg = "Hindi response must be written in Devanagari script."
            errors.append(msg)
            global_errors.append(msg)

        # 2. Verify zero fabricated URLs or unverified PDF filenames
        for url in _URL_RE.findall(answer_text):
            norm_url = url.lower().rstrip("/.,;")
            if norm_url not in allowed_urls:
                msg = f"Unverified URL in answer_text: {url}"
                errors.append(msg)
                global_errors.append(msg)

        for pdf_name in _PDF_NAME_RE.findall(answer_text):
            if pdf_name.lower() not in allowed_pdfs:
                msg = f"Unverified document reference in answer_text: {pdf_name}"
                errors.append(msg)
                global_errors.append(msg)

        # 3. Validate assertions array: every assertion must have valid citations + support!
        if not payload.assertions and verified_facts:
            msg = "Generated response omitted structured assertions/citations for factual content."
            errors.append(msg)
            global_errors.append(msg)

        for idx, assertion in enumerate(payload.assertions):
            stmt = assertion.statement.strip()
            assertion_failed = False
            if not stmt:
                errors.append(f"Assertion #{idx} has empty statement.")
                unsupported_indices.append(idx)
                continue
            if not assertion.citation_ids:
                errors.append(f"Assertion #{idx} has no citation_ids: {stmt!r}")
                unsupported_indices.append(idx)
                continue

            linked_texts: list[str] = []
            for cid in assertion.citation_ids:
                if cid not in valid_cit_ids:
                    errors.append(f"Assertion #{idx} cites unknown citation ID {cid!r}.")
                    assertion_failed = True
                    continue
                if cid not in seen_cits:
                    seen_cits.append(cid)
                for fact in facts_by_cit.get(cid, []):
                    linked_texts.append(f"{fact.claim_text} {fact.evidence_quote}")

            if not linked_texts:
                errors.append(f"Assertion #{idx} references citations without verified facts.")
                unsupported_indices.append(idx)
                continue

            combined_linked = " ".join(linked_texts)
            linked_num_variants: set[str] = set()
            for tok in _extract_numeric_tokens(combined_linked):
                linked_num_variants.update(_normalize_number_variants(tok))

            # Every numeric value in the assertion must exist in the cited facts
            for tok in _extract_numeric_tokens(stmt):
                variants = _normalize_number_variants(tok)
                if not (variants & linked_num_variants):
                    errors.append(
                        f"Assertion #{idx} states ungrounded numeric value {tok!r} "
                        f"absent from cited evidence {assertion.citation_ids}."
                    )
                    assertion_failed = True

            # Enforce lexical grounding against cited evidence for English assertions
            if language == "en":
                stmt_tokens = _content_tokens_en(stmt)
                ev_tokens = _content_tokens_en(combined_linked)
                overlap = stmt_tokens & ev_tokens
                if len(stmt_tokens) >= 2 and not overlap:
                    errors.append(
                        f"Assertion #{idx} lacks lexical support from cited evidence "
                        f"{assertion.citation_ids}: {stmt!r}"
                    )
                    assertion_failed = True

            if assertion_failed and idx not in unsupported_indices:
                unsupported_indices.append(idx)

        # 4. Also check answer_text numbers globally against combined verified facts + summary
        all_allowed_text = " ".join(f"{f.claim_text} {f.evidence_quote}" for f in verified_facts)
        if assessment is not None:
            all_allowed_text += f" {assessment.summary_reason} " + " ".join(
                f"{r.description} {r.exact_supporting_text}" for r in assessment.rule_evaluations
            )
        global_num_variants: set[str] = set()
        for tok in _extract_numeric_tokens(all_allowed_text):
            global_num_variants.update(_normalize_number_variants(tok))

        for tok in _extract_numeric_tokens(answer_text):
            if not (_normalize_number_variants(tok) & global_num_variants):
                msg = f"Answer text contains unverified number {tok!r}."
                errors.append(msg)
                global_errors.append(msg)

        # 5. Deterministic Eligibility Outcome Preservation & Non-Official-Approval Check
        if assessment is not None:
            if assessment.outcome == EligibilityOutcome.ELIGIBLE and _NEGATED_ELIGIBLE_RE.search(
                answer_text
            ):
                msg = "Generated text contradicts ELIGIBLE deterministic outcome."
                errors.append(msg)
                global_errors.append(msg)
            elif (
                assessment.outcome == EligibilityOutcome.NOT_ELIGIBLE
                and _AFFIRMATIVE_ELIGIBLE_RE.search(answer_text)
                and not _NEGATED_ELIGIBLE_RE.search(answer_text)
            ):
                msg = "Generated text contradicts NOT_ELIGIBLE deterministic outcome."
                errors.append(msg)
                global_errors.append(msg)
            elif assessment.outcome in {
                EligibilityOutcome.INSUFFICIENT_EVIDENCE,
                EligibilityOutcome.NEED_MORE_INFORMATION,
            } and (
                _AFFIRMATIVE_ELIGIBLE_RE.search(answer_text)
                or (
                    _NEGATED_ELIGIBLE_RE.search(answer_text)
                    and "eligible" in answer_text.lower()
                    and "insufficient" not in answer_text.lower()
                    and "more information" not in answer_text.lower()
                )
            ):
                msg = (
                    f"Generated text states decisive verdict overriding {assessment.outcome.value}."
                )
                errors.append(msg)
                global_errors.append(msg)

        if _OFFICIAL_DECISION_CLAIM_RE.search(answer_text) and "not an official" not in (
            answer_text.lower()
        ):
            msg = "Generated text presents output as an official government approval."
            errors.append(msg)
            global_errors.append(msg)

        if has_conflict and not (payload.unresolved_note.strip() or unresolved_items):
            msg = "Conflict exists without unresolved_note disclosure."
            errors.append(msg)
            global_errors.append(msg)

        return GroundingValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            unsupported_assertion_indices=unsupported_indices,
            global_grounding_errors=global_errors,
            validated_citation_ids=seen_cits,
            answer_text=answer_text,
            assertions=payload.assertions,
            unresolved_note=payload.unresolved_note.strip(),
        )
