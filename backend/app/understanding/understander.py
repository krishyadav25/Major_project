"""Query Understanding for English, Hindi, and Hinglish welfare-scheme queries.

Performs:
1. Language identification (``en``, ``hi``, ``hinglish``).
2. Canonical scheme identification using the central scheme registry, including
   multi-scheme detection, explicit rural/urban PMAY vs. ambiguous PMAY handling,
   and unsupported-scheme flagging.
3. Intent classification across 8 taxonomy categories using deterministic rules
   first (with optional validated LLM fallback, never trusting raw LLM intents blindly).
4. Multilingual query rewriting for hybrid dense + BM25 retrieval while always
   preserving ``original_text`` verbatim.
5. Deterministic applicant profile extraction via ``extract_applicant_profile``.
"""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel

from app.core.schemes import (
    CANONICAL_SCHEME_ALIASES,
    SCHEME_DEFINITIONS,
    UNRESOLVED_PMAY_SCHEME,
    canonicalize_scheme_name,
    normalize_scheme_key,
)
from app.reasoning.ollama_client import (
    BaseLLMClient,
    OllamaClientError,
    OllamaResponseError,
    parse_strict_json,
)
from app.understanding.models import QueryIntent, QueryUnderstandingResult
from app.understanding.profile_extractor import extract_applicant_profile

_PURE_HINGLISH_MARKERS = frozenset(
    {
        "kya",
        "kaise",
        "kitna",
        "kitni",
        "kitne",
        "paisa",
        "paise",
        "zameen",
        "jameen",
        "milta",
        "milti",
        "milenge",
        "milega",
        "milegi",
        "paatra",
        "patra",
        "patrata",
        "yogya",
        "hai",
        "hain",
        "hum",
        "meri",
        "mera",
        "mere",
        "chahiye",
        "sakte",
        "sakta",
        "sakti",
        "parivar",
        "ladki",
        "makan",
        "ghar",
        "mein",
        "umar",
        "umr",
        "mahina",
        "mahine",
        "maheena",
        "saal",
        "gaav",
        "gaon",
        "shahri",
        "shehri",
        "kist",
        "byaj",
        "padhai",
        "aavedan",
        "kaagaz",
        "kagaz",
        "dastawez",
        "batao",
        "bataiye",
        "nahi",
        "haan",
        "han",
        "karz",
        "ke",
        "liye",
        "ka",
        "ki",
        "ko",
        "se",
        "salana",
        "kheti",
        "dukandaar",
        "shauchalay",
        "bachi",
        "galti",
    }
)

_COMPARISON_RE = re.compile(
    r"(?:\bcompare\b|\bcomparison\b|\bversus\b|\bvs\.?\b|\bdifference\s+between\b|"
    r"\bwhich\s+is\s+better\b|तुलना|अंतर|fark)",
    re.IGNORECASE,
)
_ELIGIBILITY_RE = re.compile(
    r"(?:\beligib(?:le|ility)\b|\bqualif(?:y|ies|ied)\b|\bam\s+i\b|\bcan\s+i\s+(?:get|open|avail|take)\b|"
    r"\bdo\s+i\s+qualify\b|\bpaatra\b|\bpatrata\b|\byogya\b|\bmil\s+sakt[ai]\b|\bmilega\b|\bmilegi\b|"
    r"पात्र|योग्य|मिल\s+सकती|मिलेगा|मिलेगी|खाता\s+खोल\s+सकत)",
    re.IGNORECASE,
)
_DOCS_RE = re.compile(
    r"(?:\bdocuments?\s+(?:required|needed)\b|\bwhich\s+documents\b|\brequired\s+documents\b|"
    r"\bpaperwork\b|\bbirth\s+certificate\b|\bkagaz\b|\bkaagaz\b|\bdastawez\b|"
    r"दस्तावेज|कागज|कागजात)",
    re.IGNORECASE,
)
_APPLY_RE = re.compile(
    r"(?:\bhow\s+to\s+apply\b|\bwhere\s+to\s+apply\b|\bapplication\s+(?:process|procedure|steps|form)\b|"
    r"\bregister\b|\bregistration\b|\bkaise\s+apply\b|\baavedan\b|आवेदन\s+(?:प्रक्रिया|कैसे)|पंजीकरण)",
    re.IGNORECASE,
)
_BENEFITS_RE = re.compile(
    r"(?:\bbenefits?\b|\bhow\s+much\b|\bamount\b|\binterest\s+rate\b|\bsubsidy\b|"
    r"\binstall?ments?\b|\bloan\s+limit\b|\bcoverage\b|\bkitna\s+paisa\b|\bkitne\s+paise\b|"
    r"\bkitni\s+kist\b|\bbyaj\b|लाभ|कितना\s+पैसा|कितनी\s+सहायता|ब्याज\s+दर|राशि|किस्त)",
    re.IGNORECASE,
)
_GENERAL_INFO_RE = re.compile(
    r"(?:\bwhat\s+is\b|\btell\s+me\s+about\b|\bexplain\b|\bdetails?\s+about\b|"
    r"\bfeatures\b|\bmeaning\b|\bkya\s+hai\b|क्या\s+है|जानकारी|विवरण|उद्देश्य)",
    re.IGNORECASE,
)
_VAGUE_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|help|namaste|नमस्ते|मदद|madad)[!.\s?]*$",
    re.IGNORECASE,
)

# Detect explicit unmapped scheme mentions (e.g. "... Yojana" or "... Scheme")
_UNMAPPED_SCHEME_PHRASE_RE = re.compile(
    r"\b((?:[A-Z][A-Za-z0-9'-]*\s+){1,5}(?:Yojana|Yojna|Scheme|yojana|yojna|scheme))\b|"
    r"([\u0900-\u097F]+(?:\s+[\u0900-\u097F]+){0,5}\s+योजना)"
)

_QUERY_TERM_GLOSSARY: tuple[tuple[str, str], ...] = (
    ("आयुष्मान", "Ayushman Bharat PM-JAY health cover"),
    ("आयकर", "income tax payer exclusion"),
    ("पेंशन", "pension"),
    ("किसान", "farmer landholding"),
    ("जमीन", "cultivable landholding"),
    ("ज़मीन", "cultivable landholding"),
    ("किस्त", "installment"),
    ("कच्चा", "kutcha house"),
    ("पक्का", "pucca house"),
    ("ग्रामीण", "rural"),
    ("शहरी", "urban"),
    ("ब्याज", "interest rate"),
    ("सुकन्या", "Sukanya Samriddhi girl child"),
    ("मुद्रा", "MUDRA loan Shishu Kishor Tarun"),
    ("दस्तावेज", "required documents"),
    ("आवेदन", "application process"),
    ("पात्र", "eligibility criteria"),
    ("beti", "girl child"),
    ("zameen", "cultivable landholding"),
    ("jameen", "cultivable landholding"),
    ("kist", "installment"),
    ("byaj", "interest rate"),
    ("padhai", "education withdrawal"),
    ("shauchalay", "toilet SBM-G assistance"),
    ("mahina", "monthly"),
    ("salana", "annual"),
)


def _detect_language(text: str) -> str:
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return "hi"
    raw_tokens = re.findall(r"[a-zA-Z]+", text)
    skip_caps_acronyms = not text.isupper()
    tokens = {
        tok.lower()
        for tok in raw_tokens
        if not (skip_caps_acronyms and tok.isupper() and len(tok) >= 2)
    }
    if tokens & _PURE_HINGLISH_MARKERS:
        return "hinglish"
    return "en"


def extract_scheme_references(
    text: str,
    fallback_scheme: str | None = None,
) -> tuple[list[str], bool, list[str]]:
    """Extract canonical schemes, ambiguous PMAY flag, and unsupported schemes.

    Scans aliases longest-first using consumed spans so specific aliases like
    ``pradhan mantri awas yojana gramin`` resolve strictly to ``PMAY-G`` without
    redundantly firing generic ``PMAY-AMBIGUOUS`` on the same words.
    """
    norm_text = f" {normalize_scheme_key(text)} "
    aliases_sorted = sorted(
        CANONICAL_SCHEME_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True
    )

    matches: list[tuple[int, str]] = []
    consumed = [False] * len(norm_text)

    for alias_key, canonical_id in aliases_sorted:
        pattern = re.compile(rf"(?<!\w){re.escape(alias_key)}(?!\w)")
        for m in pattern.finditer(norm_text):
            start, end = m.span()
            if any(consumed[start:end]):
                continue
            for idx in range(start, end):
                consumed[idx] = True
            matches.append((start, canonical_id))

    matches.sort(key=lambda item: item[0])

    canonical_list: list[str] = []
    unsupported: list[str] = []
    has_ambiguous_pmay = False

    for _, cid in matches:
        if cid == UNRESOLVED_PMAY_SCHEME:
            has_ambiguous_pmay = True
            if cid not in canonical_list:
                canonical_list.append(cid)
            continue
        if cid not in canonical_list:
            canonical_list.append(cid)
        defn = SCHEME_DEFINITIONS.get(cid)
        if defn is not None and not defn.corpus_supported and cid not in unsupported:
            unsupported.append(cid)

    # Check if user explicitly named an unknown external scheme (e.g. "Laadli Behna Yojana")
    for m in _UNMAPPED_SCHEME_PHRASE_RE.finditer(unicodedata.normalize("NFC", text)):
        raw_phrase = (m.group(1) or m.group(2) or "").strip()
        if not raw_phrase:
            continue
        mapped = canonicalize_scheme_name(raw_phrase)
        # Skip generic filler like "This scheme" or already matched schemes
        low = raw_phrase.lower()
        if any(
            skip in low
            for skip in (
                "this scheme",
                "the scheme",
                "government scheme",
                "welfare scheme",
                "which scheme",
                "my scheme",
                "other scheme",
            )
        ):
            continue
        if mapped == raw_phrase and mapped not in canonical_list and mapped not in unsupported:
            # Make sure it wasn't partially overlapping an already matched known scheme
            norm_phrase = normalize_scheme_key(raw_phrase)
            if not any(alias in norm_phrase for alias in CANONICAL_SCHEME_ALIASES):
                unsupported.append(raw_phrase)

    if not canonical_list and not unsupported and fallback_scheme:
        fb_canonical = canonicalize_scheme_name(fallback_scheme)
        if fb_canonical:
            if fb_canonical == UNRESOLVED_PMAY_SCHEME:
                has_ambiguous_pmay = True
            canonical_list.append(fb_canonical)
            fb_defn = SCHEME_DEFINITIONS.get(fb_canonical)
            if fb_defn is not None and not fb_defn.corpus_supported:
                unsupported.append(fb_canonical)

    return canonical_list, has_ambiguous_pmay, unsupported


class _LLMIntentPayload(BaseModel):
    intent: str
    rewritten_query: str | None = None


class QueryUnderstander:
    """Deterministic-first query understanding with optional bounded LLM fallback."""

    def __init__(self, llm_client: BaseLLMClient | None = None) -> None:
        self.llm_client = llm_client

    def _rewrite_query(
        self,
        original_text: str,
        language: str,
        canonical_schemes: list[str],
        intent: QueryIntent,
    ) -> str:
        base = re.sub(r"\s+", " ", original_text).strip()
        hints: list[str] = []

        for cid in canonical_schemes:
            if cid == UNRESOLVED_PMAY_SCHEME:
                hints.append("PMAY-G PMAY-U housing")
            elif cid in SCHEME_DEFINITIONS:
                hints.append(SCHEME_DEFINITIONS[cid].display_name)
            else:
                hints.append(cid)

        low = base.lower()
        for src_term, eng_expansion in _QUERY_TERM_GLOSSARY:
            if (src_term in low or src_term in base) and eng_expansion.lower() not in low:
                hints.append(eng_expansion)

        if intent == QueryIntent.ELIGIBILITY and "eligib" not in low:
            hints.append("eligibility criteria exclusions")
        elif intent == QueryIntent.BENEFITS and "benefit" not in low:
            hints.append("benefits assistance amount rate")

        if language == "en" and not hints:
            return base
        combined_hints = " ".join(dict.fromkeys(hints))
        if not combined_hints:
            return base
        return f"{base} | {combined_hints}".strip()

    def _optional_llm_intent(self, text: str) -> QueryIntent | None:
        if self.llm_client is None:
            return None
        allowed = ", ".join(item.value for item in QueryIntent)
        system = (
            "Classify the welfare scheme user query intent cleanly. "
            f'Respond ONLY with JSON matching {{"intent": one of [{allowed}]}}.'
        )
        try:
            res = self.llm_client.generate(
                prompt=f"Query: {text}",
                system_prompt=system,
                json_mode=True,
            )
            raw_obj = parse_strict_json(res.text)
            if not isinstance(raw_obj, dict):
                return None
            payload = _LLMIntentPayload.model_validate(raw_obj)
            candidate = QueryIntent(payload.intent)
            return candidate
        except (OllamaClientError, OllamaResponseError, ValueError):
            return None

    def understand(
        self,
        user_text: str,
        *,
        fallback_scheme: str | None = None,
        has_active_clarification: bool = False,
    ) -> QueryUnderstandingResult:
        """Analyze user text into language, intent, schemes, rewritten query, and profile."""
        original = user_text
        stripped = user_text.strip()
        language = _detect_language(stripped or "en")

        profile, correction_detected, privacy_warnings = extract_applicant_profile(stripped)
        canonical_schemes, has_ambiguous_pmay, unsupported = extract_scheme_references(
            stripped,
            fallback_scheme=fallback_scheme if has_active_clarification else None,
        )

        # Deterministic intent resolution (high precision, guarded against greetings/unsupported)
        intent_source = "deterministic_rules"
        specific_schemes = [s for s in canonical_schemes if s != UNRESOLVED_PMAY_SCHEME]

        if (
            not stripped
            or _VAGUE_GREETING_RE.match(stripped)
            or (unsupported and not specific_schemes and not has_ambiguous_pmay)
        ):
            intent = QueryIntent.UNSUPPORTED_OR_AMBIGUOUS
        elif _COMPARISON_RE.search(stripped) or len(specific_schemes) >= 2:
            intent = QueryIntent.SCHEME_COMPARISON
        elif has_active_clarification and (
            correction_detected
            or bool(profile.populated_fields())
            or has_ambiguous_pmay
            or any(s in {"PMAY-G", "PMAY-U"} for s in specific_schemes)
        ):
            intent = QueryIntent.FOLLOW_UP
            intent_source = "follow_up_context"
        elif _ELIGIBILITY_RE.search(stripped):
            intent = QueryIntent.ELIGIBILITY
        elif _DOCS_RE.search(stripped):
            intent = QueryIntent.REQUIRED_DOCUMENTS
        elif _APPLY_RE.search(stripped):
            intent = QueryIntent.APPLICATION_PROCEDURE
        elif _BENEFITS_RE.search(stripped):
            intent = QueryIntent.BENEFITS
        elif _GENERAL_INFO_RE.search(stripped) and canonical_schemes:
            intent = QueryIntent.GENERAL_INFO
        elif bool(profile.populated_fields()) and bool(canonical_schemes):
            intent = QueryIntent.ELIGIBILITY
        elif canonical_schemes and not has_ambiguous_pmay:
            intent = QueryIntent.GENERAL_INFO
        elif has_ambiguous_pmay:
            intent = QueryIntent.UNSUPPORTED_OR_AMBIGUOUS
        else:
            # Optional bounded LLM fallback for ambiguous natural language phrasings,
            # validated deterministically (never overrides explicit unsupported/greeting).
            llm_intent = self._optional_llm_intent(stripped)
            if llm_intent is not None:
                intent = llm_intent
                intent_source = "hybrid_llm_validated"
            else:
                intent = QueryIntent.UNSUPPORTED_OR_AMBIGUOUS

        primary_scheme: str | None = canonical_schemes[0] if canonical_schemes else None
        if unsupported and not canonical_schemes:
            primary_scheme = None

        rewritten = self._rewrite_query(stripped, language, canonical_schemes, intent)

        return QueryUnderstandingResult(
            original_text=original,
            language=language,
            intent=intent,
            intent_source=intent_source,
            canonical_schemes=canonical_schemes,
            primary_scheme=primary_scheme,
            has_multiple_schemes=len(canonical_schemes) >= 2,
            has_ambiguous_pmay=has_ambiguous_pmay,
            unsupported_schemes=unsupported,
            rewritten_query=rewritten,
            extracted_profile=profile,
            correction_detected=correction_detected,
            corrected_fields=profile.populated_fields() if correction_detected else [],
            privacy_warnings=privacy_warnings,
        )
