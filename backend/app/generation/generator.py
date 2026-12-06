"""Grounded multilingual answer generation with strict citation & fallback safety."""

from __future__ import annotations

import inspect
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.core.schemes import SUPPORTED_CORPUS_SCHEMES, UNRESOLVED_PMAY_SCHEME
from app.dialogue.models import AssistantTurnResult
from app.eligibility.models import (
    EligibilityAssessment,
    EligibilityOutcome,
    RuleEvaluationStatus,
)
from app.generation.models import (
    ChatResponse,
    EvidenceSufficiencyStatus,
    GeneratedAnswer,
    ResponseStatus,
    SourceCitation,
    VerifiedFact,
)
from app.generation.prompts import (
    DEFAULT_GENERATION_PROMPT_VERSION,
    get_generation_json_schema,
    is_information_requirement,
    render_generation_prompt,
)
from app.generation.validator import ResponseGroundingValidator
from app.ingestion.manifest import (
    DEFAULT_MANIFEST_PATH,
    CorpusDocumentEntry,
    CorpusManifest,
    load_corpus_manifest,
)
from app.reasoning.models import (
    ClaimStatus,
    OverallSufficiency,
    ReasoningResult,
    VerificationLabel,
)
from app.reasoning.ollama_client import BaseLLMClient, OllamaClientError

logger = logging.getLogger(__name__)

_DEFAULT_DISCLAIMER = (
    "This assessment is an informational summary derived from verified official government documents "
    "in the system knowledge base and is not an official government eligibility determination."
)

_DISCLAIMER_BY_LANG = {
    "en": _DEFAULT_DISCLAIMER,
    "hi": (
        "अस्वीकरण: यह जानकारी सिस्टम के सत्यापित सरकारी दस्तावेजों पर आधारित एक सूचनात्मक सारांश है, "
        "इसे आधिकारिक सरकारी पात्रता निर्णय न मानें।"
    ),
    "hinglish": (
        "Disclaimer: Yeh jankari verified sarkari documents par aadharit sirf informational summary hai, "
        "ise official government eligibility decision na maanein."
    ),
}


def _dedup_preserve(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        clean = item.strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _trim_evidence_snippet(text: str, max_chars: int = 240) -> str:
    compact = " ".join(text.split()).strip()
    if len(compact) <= max_chars:
        return compact
    clipped = compact[: max_chars - 3].rsplit(" ", 1)[0].rstrip()
    return f"{clipped}..." if clipped else f"{compact[: max_chars - 3].rstrip()}..."


def _format_deterministic_fact_bullet(fact: VerifiedFact, lang: str) -> str:
    """Format one verified fact directly without repeating imperative requirements."""
    snippet = _trim_evidence_snippet(fact.evidence_quote)
    scheme_prefix = f"{fact.scheme_id}: " if fact.scheme_id else ""
    if is_information_requirement(fact.claim_text):
        if lang == "hi":
            return f'- {scheme_prefix}सत्यापित आधिकारिक दस्तावेज़ [{fact.citation_id}] के अनुसार: "{snippet}"'
        if lang == "hinglish":
            return (
                f'- {scheme_prefix}Official document [{fact.citation_id}] ke mutabik: "{snippet}"'
            )
        return f'- {scheme_prefix}"{snippet}" [{fact.citation_id}]'
    if lang == "hi":
        return f'- {scheme_prefix}सत्यापित तथ्य [{fact.citation_id}]: "{snippet}"'
    if lang == "hinglish":
        return f'- {scheme_prefix}{fact.claim_text} [{fact.citation_id}] — "{snippet}"'
    return f'- {fact.claim_text} [{fact.citation_id}] — "{snippet}"'


class GroundedAnswerGenerator:
    """Synthesizes evidence-grounded answers from Milestone 6 turn outputs."""

    def __init__(
        self,
        llm_client: BaseLLMClient | None = None,
        manifest: CorpusManifest | None = None,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        prompt_version: str = DEFAULT_GENERATION_PROMPT_VERSION,
        validator: ResponseGroundingValidator | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.prompt_version = prompt_version
        self.validator = validator or ResponseGroundingValidator()

        if manifest is not None:
            self.manifest: CorpusManifest | None = manifest
        elif manifest_path.is_file():
            self.manifest = load_corpus_manifest(manifest_path)
        else:
            self.manifest = None

        self._doc_by_id: dict[str, CorpusDocumentEntry] = {}
        self._doc_by_filename: dict[str, CorpusDocumentEntry] = {}
        if self.manifest is not None:
            for doc in self.manifest.documents:
                self._doc_by_id[doc.doc_id] = doc
                self._doc_by_filename[doc.filename.lower()] = doc

    def _resolve_doc_entry(
        self, doc_id: str | None, filename: str | None
    ) -> CorpusDocumentEntry | None:
        if doc_id and doc_id in self._doc_by_id:
            return self._doc_by_id[doc_id]
        if filename and filename.lower() in self._doc_by_filename:
            return self._doc_by_filename[filename.lower()]
        return None

    def _register_citation(
        self,
        cit_map: dict[tuple[str | None, int | None, str], SourceCitation],
        *,
        citation_label: str,
        scheme_id: str | None = None,
        doc_id: str | None = None,
        filename: str | None = None,
        page_number: int | None = None,
    ) -> SourceCitation:
        key = (doc_id or filename, page_number, citation_label)
        if key in cit_map:
            return cit_map[key]

        entry = self._resolve_doc_entry(doc_id, filename)
        resolved_filename = filename or (entry.filename if entry else None)
        resolved_doc_id = doc_id or (entry.doc_id if entry else None)
        resolved_scheme = scheme_id or (entry.scheme_id if entry else None)

        cit = SourceCitation(
            citation_id=f"CIT-{len(cit_map) + 1}",
            citation_label=citation_label,
            scheme_id=resolved_scheme,
            doc_id=resolved_doc_id,
            document_title=entry.title if entry else resolved_filename,
            source_url=entry.source_url if entry else None,
            filename=resolved_filename,
            page_number=page_number,
        )
        cit_map[key] = cit
        return cit

    def _extract_facts_and_unresolved(
        self,
        turn_result: AssistantTurnResult,
    ) -> tuple[list[VerifiedFact], list[SourceCitation], list[str], bool]:
        cit_map: dict[tuple[str | None, int | None, str], SourceCitation] = {}
        facts: list[VerifiedFact] = []
        unresolved: list[str] = []
        has_conflict = False

        rr: ReasoningResult | None = turn_result.reasoning_result
        if rr is not None:
            claims_by_id = {c.claim_id: c for c in rr.decomposition.claims}
            claim_status_by_id = {r.claim_id: r for r in rr.gate_decision.per_claim}

            # Include strictly validated supporting documentary verifications that were
            # accepted by the sufficiency gate (or confident valid conflict evidence).
            for vr in rr.verifications:
                if not vr.is_valid or vr.label != VerificationLabel.SUPPORTS:
                    continue
                gate_rec = claim_status_by_id.get(vr.claim_id)
                if gate_rec is not None:
                    if gate_rec.status == ClaimStatus.MISSING:
                        continue
                    if (
                        gate_rec.status == ClaimStatus.COVERED
                        and gate_rec.supporting_evidence
                        and vr.evidence_id not in gate_rec.supporting_evidence
                    ):
                        continue
                chunk = rr.chunk_store.get(vr.chunk_id)
                if chunk is None:
                    continue
                claim_obj = claims_by_id.get(vr.claim_id)
                cit = self._register_citation(
                    cit_map,
                    citation_label=chunk.source_citation,
                    scheme_id=chunk.scheme_name,
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                )
                quote = vr.cited_span.strip() or chunk.passage_text.strip()[:300]
                facts.append(
                    VerifiedFact(
                        citation_id=cit.citation_id,
                        source_citation=cit.citation_label,
                        claim_text=claim_obj.text if claim_obj else quote,
                        evidence_quote=quote,
                        scheme_id=cit.scheme_id,
                        doc_id=cit.doc_id,
                        filename=cit.filename,
                        page_number=cit.page_number,
                        source_kind="document_evidence",
                    )
                )

            # Record unresolved conflicts without auto-picking a winner by date
            for conflict in rr.conflicts:
                if not conflict.resolved:
                    has_conflict = True
                    msg = conflict.description.strip()
                    if conflict.source_a_citation or conflict.source_b_citation:
                        msg = (
                            f"{msg} (Conflicting sources: "
                            f"{conflict.source_a_citation or 'Source A'} vs "
                            f"{conflict.source_b_citation or 'Source B'})"
                        )
                    unresolved.append(msg)
                    for cit_str in (conflict.source_a_citation, conflict.source_b_citation):
                        if cit_str:
                            # Register conflict source metadata safely so URLs/titles remain visible
                            matching_chunk = next(
                                (
                                    c
                                    for c in rr.chunk_store.values()
                                    if c.source_citation == cit_str
                                ),
                                None,
                            )
                            self._register_citation(
                                cit_map,
                                citation_label=cit_str,
                                scheme_id=matching_chunk.scheme_name if matching_chunk else None,
                                doc_id=matching_chunk.doc_id if matching_chunk else None,
                                filename=matching_chunk.filename if matching_chunk else None,
                                page_number=matching_chunk.page_number if matching_chunk else None,
                            )

            # Collect unresolved documentary claims
            for missing_cid in rr.gate_decision.missing_core_claims:
                c_obj = claims_by_id.get(missing_cid)
                gate_rec = claim_status_by_id.get(missing_cid)
                if gate_rec is not None and gate_rec.invalid_evidence_count > 0:
                    if c_obj is not None:
                        unresolved.append(
                            f"Unverified documentary point ({gate_rec.status_reason}; failed validation): {c_obj.text}"
                        )
                    else:
                        unresolved.append(
                            f"Unverified documentary point ({gate_rec.status_reason}): {gate_rec.status_reason}"
                        )
                elif c_obj is not None:
                    unresolved.append(f"Unverified documentary point: {c_obj.text}")
                elif gate_rec is not None:
                    unresolved.append(f"Unverified documentary point: {gate_rec.status_reason}")

        ea: EligibilityAssessment | None = turn_result.eligibility_assessment
        if ea is not None:
            for rec in ea.rule_evaluations:
                cit = self._register_citation(
                    cit_map,
                    citation_label=rec.source_citation,
                    scheme_id=rec.scheme_id,
                    doc_id=rec.source_doc_id,
                    page_number=rec.page_number,
                )
                if rec.status in {RuleEvaluationStatus.PASS, RuleEvaluationStatus.FAIL}:
                    facts.append(
                        VerifiedFact(
                            citation_id=cit.citation_id,
                            source_citation=cit.citation_label,
                            claim_text=(
                                f"Rule {rec.rule_id} [{rec.status.value.upper()}]: {rec.description} ({rec.reason})"
                            ),
                            evidence_quote=rec.exact_supporting_text,
                            scheme_id=rec.scheme_id,
                            doc_id=cit.doc_id,
                            filename=cit.filename,
                            page_number=rec.page_number,
                            source_kind=f"verified_rule_{rec.status.value}",
                        )
                    )
                elif rec.status == RuleEvaluationStatus.UNVERIFIED:
                    unresolved.append(f"Modified/unverified rule ({rec.rule_id}): {rec.reason}")

            if ea.document_conflicts:
                has_conflict = True
                unresolved.extend(ea.document_conflicts)
            unresolved.extend(ea.coverage_gaps)

        citations = list(cit_map.values())
        return facts, citations, _dedup_preserve(unresolved), has_conflict

    def _compute_sufficiency(
        self,
        turn_result: AssistantTurnResult,
        facts: Sequence[VerifiedFact],
        unresolved: Sequence[str],
        has_conflict: bool,
    ) -> EvidenceSufficiencyStatus:
        if has_conflict:
            return EvidenceSufficiencyStatus.CONFLICT

        ea = turn_result.eligibility_assessment
        rr = turn_result.reasoning_result

        if ea is not None:
            if ea.outcome == EligibilityOutcome.ELIGIBLE and not unresolved:
                return EvidenceSufficiencyStatus.SUFFICIENT
            if ea.outcome == EligibilityOutcome.NOT_ELIGIBLE:
                return EvidenceSufficiencyStatus.SUFFICIENT
            if facts and unresolved:
                return EvidenceSufficiencyStatus.PARTIAL
            if ea.outcome == EligibilityOutcome.INSUFFICIENT_EVIDENCE:
                return (
                    EvidenceSufficiencyStatus.PARTIAL
                    if facts
                    else EvidenceSufficiencyStatus.INSUFFICIENT
                )
            return (
                EvidenceSufficiencyStatus.PARTIAL
                if facts
                else EvidenceSufficiencyStatus.NOT_APPLICABLE
            )

        if rr is not None:
            if rr.gate_decision.overall == OverallSufficiency.CONFLICT:
                return EvidenceSufficiencyStatus.CONFLICT
            if rr.gate_decision.overall == OverallSufficiency.SUFFICIENT and facts:
                return (
                    EvidenceSufficiencyStatus.PARTIAL
                    if unresolved
                    else EvidenceSufficiencyStatus.SUFFICIENT
                )
            if facts:
                return EvidenceSufficiencyStatus.PARTIAL
            return EvidenceSufficiencyStatus.INSUFFICIENT

        return (
            EvidenceSufficiencyStatus.SUFFICIENT
            if facts
            else EvidenceSufficiencyStatus.INSUFFICIENT
        )

    def _eligibility_status_summary(self, ea: EligibilityAssessment | None, lang: str) -> str:
        if ea is None:
            return "No eligibility check triggered (factual or informational query)."
        return (
            f"Scheme: {ea.scheme_id} | Deterministic Outcome: {ea.outcome.value} | "
            f"Summary: {ea.summary_reason} | Target Language: {lang}"
        )

    def _format_outcome_header(self, ea: EligibilityAssessment, lang: str) -> str:
        if lang == "hi":
            labels = {
                EligibilityOutcome.ELIGIBLE: "पात्रता आकलन (सूचनात्मक): पात्र (ELIGIBLE)",
                EligibilityOutcome.NOT_ELIGIBLE: "पात्रता आकलन (सूचनात्मक): अपात्र (NOT_ELIGIBLE)",
                EligibilityOutcome.NEED_MORE_INFORMATION: "पात्रता आकलन: अतिरिक्त जानकारी आवश्यक (NEED_MORE_INFORMATION)",
                EligibilityOutcome.INSUFFICIENT_EVIDENCE: "पात्रता आकलन: अपर्याप्त साक्ष्य (INSUFFICIENT_EVIDENCE)",
            }
        elif lang == "hinglish":
            labels = {
                EligibilityOutcome.ELIGIBLE: "Eligibility Assessment (Informational): ELIGIBLE",
                EligibilityOutcome.NOT_ELIGIBLE: "Eligibility Assessment (Informational): NOT_ELIGIBLE",
                EligibilityOutcome.NEED_MORE_INFORMATION: "Eligibility Assessment: NEED_MORE_INFORMATION",
                EligibilityOutcome.INSUFFICIENT_EVIDENCE: "Eligibility Assessment: INSUFFICIENT_EVIDENCE",
            }
        else:
            labels = {
                EligibilityOutcome.ELIGIBLE: "Eligibility Assessment (Informational): ELIGIBLE",
                EligibilityOutcome.NOT_ELIGIBLE: "Eligibility Assessment (Informational): NOT_ELIGIBLE",
                EligibilityOutcome.NEED_MORE_INFORMATION: "Eligibility Assessment: NEED_MORE_INFORMATION",
                EligibilityOutcome.INSUFFICIENT_EVIDENCE: "Eligibility Assessment: INSUFFICIENT_EVIDENCE",
            }
        return f"{labels[ea.outcome]} — {ea.scheme_id}"

    def _build_deterministic_answer(
        self,
        *,
        lang: str,
        facts: Sequence[VerifiedFact],
        unresolved: Sequence[str],
        has_conflict: bool,
        assessment: EligibilityAssessment | None,
        clarification_questions: Sequence[str],
        disclaimer: str,
        technical_note: str | None = None,
    ) -> str:
        parts: list[str] = []

        if assessment is not None:
            parts.append(self._format_outcome_header(assessment, lang))
            parts.append(assessment.summary_reason)

        if clarification_questions:
            header = {
                "hi": "कृपया आगे जांच के लिए नीचे दिए प्रश्नों का उत्तर दें:",
                "hinglish": "Aage eligibility check karne ke liye kripya in sawalon ka jawab dein:",
                "en": "Please provide the following details to continue eligibility evaluation:",
            }[lang if lang in {"hi", "hinglish"} else "en"]
            q_lines = "\n".join(f"- {q}" for q in clarification_questions)
            parts.append(f"{header}\n{q_lines}")

        if facts:
            fact_header = {
                "hi": "सत्यापित आधिकारिक तथ्य:",
                "hinglish": "Verified official facts:",
                "en": "Verified official facts:",
            }[lang if lang in {"hi", "hinglish"} else "en"]
            fact_lines = [_format_deterministic_fact_bullet(f, lang) for f in facts[:6]]
            parts.append(f"{fact_header}\n" + "\n".join(fact_lines))
        elif not clarification_questions:
            no_ev = {
                "hi": "वर्तमान सत्यापित सरकारी दस्तावेजों में इस प्रश्न का उत्तर देने के लिए पर्याप्त प्रत्यक्ष साक्ष्य नहीं मिला।",
                "hinglish": "Current verified sarkari documents mein is sawal ka jawab dene ke liye paryapt evidence nahi mila.",
                "en": "The current verified official knowledge base does not contain sufficient validated evidence to answer this question reliably.",
            }[lang if lang in {"hi", "hinglish"} else "en"]
            parts.append(no_ev)

        if has_conflict:
            conf_msg = {
                "hi": "नोट: दस्तावेजों के बीच विरोधाभास मिला है; केवल तारीख के आधार पर नियम स्वतः नहीं चुना गया है।",
                "hinglish": "Note: Documents mein conflict paya gaya hai; sirf date dekhkar rule automatically resolve nahi kiya gaya hai.",
                "en": "Note: Conflicting documentary rules were detected and are not automatically resolved based solely on document dates.",
            }[lang if lang in {"hi", "hinglish"} else "en"]
            parts.append(conf_msg)

        if unresolved:
            unres_header = {
                "hi": "असत्यापित / अपूर्ण बिंदु एवं सीमाएं:",
                "hinglish": "Unresolved points & limitations:",
                "en": "Unresolved points & limitations:",
            }[lang if lang in {"hi", "hinglish"} else "en"]
            u_lines = "\n".join(f"- {u}" for u in unresolved[:5])
            parts.append(f"{unres_header}\n{u_lines}")

        if technical_note:
            parts.append(technical_note)

        parts.append(disclaimer)
        return "\n\n".join(parts)

    def _determine_status(
        self,
        *,
        assessment: EligibilityAssessment | None,
        sufficiency: EvidenceSufficiencyStatus,
        has_conflict: bool,
        technical_failure: bool = False,
    ) -> ResponseStatus:
        if assessment is not None:
            if assessment.outcome == EligibilityOutcome.NOT_ELIGIBLE:
                return ResponseStatus.NOT_ELIGIBLE
            if assessment.outcome == EligibilityOutcome.ELIGIBLE and not has_conflict:
                return ResponseStatus.ELIGIBLE
            if assessment.outcome == EligibilityOutcome.NEED_MORE_INFORMATION:
                return ResponseStatus.NEED_MORE_INFORMATION
            if has_conflict:
                return ResponseStatus.CONFLICTING_EVIDENCE
            return ResponseStatus.INSUFFICIENT_EVIDENCE

        if technical_failure:
            return ResponseStatus.TECHNICAL_FALLBACK
        if has_conflict or sufficiency == EvidenceSufficiencyStatus.CONFLICT:
            return ResponseStatus.CONFLICTING_EVIDENCE
        if sufficiency == EvidenceSufficiencyStatus.PARTIAL:
            return ResponseStatus.PARTIAL_ANSWER
        if sufficiency == EvidenceSufficiencyStatus.SUFFICIENT:
            return ResponseStatus.ANSWERED
        return ResponseStatus.INSUFFICIENT_EVIDENCE

    def generate(
        self,
        turn_result: AssistantTurnResult,
        *,
        upstream_warnings: Sequence[str] = (),
    ) -> GeneratedAnswer:
        """Produce a grounded, citation-verified answer from ``AssistantTurnResult``."""
        started = time.perf_counter()
        lang = turn_result.understanding.language or "en"
        if lang not in {"en", "hi", "hinglish"}:
            lang = "en"
        disclaimer = _DISCLAIMER_BY_LANG.get(lang, _DEFAULT_DISCLAIMER)
        warnings = list(upstream_warnings)

        # --- 1. Ambiguous PMAY short-circuit (zero wasted LLM calls) ---
        if turn_result.dialogue_state.active_scheme == UNRESOLVED_PMAY_SCHEME:
            clarifs = turn_result.clarification_questions or [
                "Are you asking about PMAY-Gramin (rural housing) or PMAY-Urban?"
            ]
            body = (
                "कृपया स्पष्ट करें कि आप ग्रामीण (PMAY-G) या शहरी (PMAY-Urban) आवास योजना के बारे में पूछ रहे हैं। वर्तमान डेटाबेस में केवल PMAY-Gramin शामिल है।"
                if lang == "hi"
                else "Kripya batayein ki aap PMAY-Gramin (rural) ya PMAY-Urban ke baare mein pooch rahe hain. Current KB mein sirf PMAY-Gramin covered hai."
                if lang == "hinglish"
                else "Please clarify whether your question relates to PMAY-Gramin (rural housing) or PMAY-Urban. Only PMAY-Gramin is covered in the current verified knowledge base."
            )
            return GeneratedAnswer(
                answer_text=f"{body}\n\n- " + "\n- ".join(clarifs) + f"\n\n{disclaimer}",
                language=lang,
                response_status=ResponseStatus.AMBIGUOUS_SCHEME,
                evidence_sufficiency=EvidenceSufficiencyStatus.NOT_APPLICABLE,
                warnings=warnings,
                limitations=["Generic PMAY reference requires rural vs. urban disambiguation."],
                generation_path="deterministic_short_circuit",
                prompt_version=self.prompt_version,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                disclaimer=disclaimer,
            )

        # --- 2. Unsupported scheme or vague greeting short-circuit ---
        if turn_result.unsupported_notice or (
            turn_result.understanding.intent.value == "unsupported_or_ambiguous"
            and not turn_result.dialogue_state.active_scheme
        ):
            supported_list = ", ".join(SUPPORTED_CORPUS_SCHEMES)
            notice = turn_result.unsupported_notice or (
                f"Please ask a specific question about one of the supported verified schemes: {supported_list}."
            )
            if lang == "hi":
                msg = f"{notice}\n\nवर्तमान में समर्थित सत्यापित योजनाएं: {supported_list}।"
            elif lang == "hinglish":
                msg = f"{notice}\n\nAbhi supported verified schemes hain: {supported_list}."
            else:
                msg = f"{notice}\n\nSupported verified schemes: {supported_list}."
            return GeneratedAnswer(
                answer_text=f"{msg}\n\n{disclaimer}",
                language=lang,
                response_status=ResponseStatus.UNSUPPORTED_SCHEME,
                evidence_sufficiency=EvidenceSufficiencyStatus.NOT_APPLICABLE,
                warnings=warnings,
                limitations=[notice],
                generation_path="deterministic_short_circuit",
                prompt_version=self.prompt_version,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                disclaimer=disclaimer,
            )

        facts, citations, unresolved, has_conflict = self._extract_facts_and_unresolved(turn_result)
        rr = turn_result.reasoning_result
        if rr is not None and not rr.validation_passed:
            warnings.append(
                "One or more candidate verification results failed strict validation and were excluded."
            )
        sufficiency = self._compute_sufficiency(turn_result, facts, unresolved, has_conflict)
        ea = turn_result.eligibility_assessment
        limitations = list(ea.coverage_gaps) if ea else []

        # --- 3. Clarification turn (do not burn an LLM call on clarification questions) ---
        if turn_result.needs_clarification and (
            ea is None or ea.outcome != EligibilityOutcome.NOT_ELIGIBLE
        ):
            text = self._build_deterministic_answer(
                lang=lang,
                facts=facts,
                unresolved=unresolved,
                has_conflict=has_conflict,
                assessment=ea,
                clarification_questions=turn_result.clarification_questions,
                disclaimer=disclaimer,
            )
            return GeneratedAnswer(
                answer_text=text,
                language=lang,
                response_status=ResponseStatus.NEED_MORE_INFORMATION,
                evidence_sufficiency=sufficiency,
                citations=citations,
                unresolved_items=unresolved,
                warnings=warnings,
                limitations=limitations,
                generation_path="deterministic_short_circuit",
                prompt_version=self.prompt_version,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                disclaimer=disclaimer,
            )

        # --- 4. Zero verified basis -> deterministic insufficient/conflict response ---
        if not facts:
            text = self._build_deterministic_answer(
                lang=lang,
                facts=facts,
                unresolved=unresolved,
                has_conflict=has_conflict,
                assessment=ea,
                clarification_questions=(),
                disclaimer=disclaimer,
            )
            status = self._determine_status(
                assessment=ea,
                sufficiency=sufficiency,
                has_conflict=has_conflict,
                technical_failure=bool(
                    upstream_warnings and any("unavailable" in w.lower() for w in upstream_warnings)
                ),
            )
            return GeneratedAnswer(
                answer_text=text,
                language=lang,
                response_status=status,
                evidence_sufficiency=sufficiency,
                citations=citations,
                unresolved_items=unresolved,
                warnings=warnings,
                limitations=limitations,
                generation_path="deterministic_no_evidence",
                prompt_version=self.prompt_version,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                disclaimer=disclaimer,
            )

        # --- 5. Optional grounded LLM synthesis + strict validator guard ---
        used_fallback = False
        fallback_reason: str | None = None
        technical_failure = False
        model_name: str | None = self.llm_client.model_name if self.llm_client else None
        final_text: str | None = None
        used_citation_ids: list[str] | None = None

        generation_path = "deterministic_fallback"
        if self.llm_client is not None:
            sys_prompt, usr_prompt = render_generation_prompt(
                question=turn_result.understanding.original_text,
                language=lang,
                eligibility_summary=self._eligibility_status_summary(ea, lang),
                facts=facts,
                unresolved_items=unresolved,
                version=self.prompt_version,
            )
            try:
                schema_arg = get_generation_json_schema()
                if _supports_kwarg(self.llm_client.generate, "json_schema"):
                    gen_res = self.llm_client.generate(  # type: ignore[call-arg]
                        prompt=usr_prompt,
                        system_prompt=sys_prompt,
                        json_mode=True,
                        json_schema=schema_arg,
                    )
                else:
                    gen_res = self.llm_client.generate(
                        prompt=usr_prompt,
                        system_prompt=sys_prompt,
                        json_mode=True,
                    )
                val_res = self.validator.validate(
                    gen_res.text,
                    language=lang,
                    verified_facts=facts,
                    citations=citations,
                    assessment=ea,
                    unresolved_items=unresolved,
                    has_conflict=has_conflict,
                )
                if val_res.is_valid:
                    generation_path = "llm_grounded"
                    blocks: list[str] = []
                    if ea is not None:
                        blocks.append(self._format_outcome_header(ea, lang))
                    blocks.append(val_res.answer_text)
                    if unresolved:
                        unres_header = {
                            "hi": "असत्यापित / अपूर्ण बिंदु एवं सीमाएं:",
                            "hinglish": "Unresolved points & limitations:",
                            "en": "Unresolved / Limitations:",
                        }[lang if lang in {"hi", "hinglish"} else "en"]
                        u_list = "\n".join(f"- {u}" for u in unresolved[:5])
                        blocks.append(f"{unres_header}\n{u_list}")
                    elif val_res.unresolved_note:
                        blocks.append(val_res.unresolved_note)
                    blocks.append(disclaimer)
                    final_text = "\n\n".join(blocks)
                    used_citation_ids = val_res.validated_citation_ids
                else:
                    used_fallback = True
                    generation_path = "deterministic_fallback"
                    fallback_reason = "; ".join(val_res.errors[:3])
                    warnings.append(
                        "Generated draft failed strict citation/grounding validation; returned deterministic evidence summary."
                    )
                    logger.warning(
                        "Answer generation rejected by validator (%d issues): %s",
                        len(val_res.errors),
                        fallback_reason,
                    )
            except (OllamaClientError, RuntimeError, ValueError, TypeError) as exc:
                used_fallback = True
                technical_failure = True
                generation_path = "technical_fallback"
                fallback_reason = type(exc).__name__
                warnings.append(
                    "Answer generation model unavailable; returned conservative deterministic evidence summary."
                )
                logger.warning(
                    "Generation LLM error (%s); falling back cleanly.", type(exc).__name__
                )

        if final_text is None:
            final_text = self._build_deterministic_answer(
                lang=lang,
                facts=facts,
                unresolved=unresolved,
                has_conflict=has_conflict,
                assessment=ea,
                clarification_questions=(),
                disclaimer=disclaimer,
            )

        # Keep cited sources (plus conflict sources when conflicts exist)
        if used_citation_ids is not None and not has_conflict:
            cit_id_set = set(used_citation_ids)
            final_citations = [c for c in citations if c.citation_id in cit_id_set] or citations
        else:
            final_citations = citations

        status = self._determine_status(
            assessment=ea,
            sufficiency=sufficiency,
            has_conflict=has_conflict,
            technical_failure=technical_failure,
        )

        return GeneratedAnswer(
            answer_text=final_text,
            language=lang,
            response_status=status,
            evidence_sufficiency=sufficiency,
            citations=final_citations,
            unresolved_items=unresolved,
            warnings=_dedup_preserve(warnings),
            limitations=_dedup_preserve(limitations),
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            generation_path=generation_path,
            generation_model=model_name,
            prompt_version=self.prompt_version,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            disclaimer=disclaimer,
        )


def build_chat_response(
    turn_result: AssistantTurnResult,
    answer: GeneratedAnswer,
    *,
    processing_latency_ms: float | None = None,
) -> ChatResponse:
    """Project internal turn + generated answer cleanly onto public ``ChatResponse``."""
    titles = _dedup_preserve([c.document_title for c in answer.citations if c.document_title])
    urls = _dedup_preserve([c.source_url for c in answer.citations if c.source_url])
    pages = sorted({c.page_number for c in answer.citations if c.page_number is not None})

    scheme_ids = list(turn_result.understanding.canonical_schemes)
    if (
        not scheme_ids
        and turn_result.dialogue_state.active_scheme
        and turn_result.dialogue_state.active_scheme
        not in turn_result.understanding.unsupported_schemes
    ):
        scheme_ids = [turn_result.dialogue_state.active_scheme]

    latency = (
        round(processing_latency_ms, 2)
        if processing_latency_ms is not None
        else round(answer.latency_ms, 2)
    )

    return ChatResponse(
        answer_text=answer.answer_text,
        language=answer.language,
        response_status=answer.response_status,
        session_id=turn_result.session_id,
        turn_number=turn_result.turn_number,
        detected_intent=turn_result.understanding.intent,
        scheme_ids=scheme_ids,
        primary_scheme=turn_result.dialogue_state.active_scheme
        or turn_result.understanding.primary_scheme,
        eligibility_assessment=turn_result.eligibility_assessment,
        clarification_questions=list(turn_result.clarification_questions),
        source_citations=list(answer.citations),
        document_titles=titles,
        official_source_urls=urls,
        page_numbers=pages,
        evidence_sufficiency=answer.evidence_sufficiency,
        warnings=_dedup_preserve(
            list(answer.warnings) + list(turn_result.understanding.privacy_warnings)
        ),
        limitations=list(answer.limitations),
        unresolved_items=list(answer.unresolved_items),
        processing_latency_ms=latency,
        disclaimer=answer.disclaimer,
    )
