"""LLM-backed claim decomposition using Qwen2.5 via OllamaClient.

Converts English, Hindi (Devanagari), or Hinglish user questions into 1–6
typed atomic items (FACTUAL, VERIFICATION, MISSING_INFO) with stable IDs,
preserved original language, and source-phrase traceability.
"""

import inspect
import re
import time
import unicodedata
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from app.reasoning.models import (
    Claim,
    ClaimImportance,
    ClaimType,
    DecompositionResult,
    DecompositionStatus,
    make_claim_id,
    make_question_id,
)
from app.reasoning.ollama_client import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    BaseLLMClient,
    OllamaClient,
    OllamaClientError,
    OllamaConnectionError,
    OllamaResponseError,
    OllamaTimeoutError,
    parse_strict_json,
)
from app.reasoning.prompts import (
    DEFAULT_PROMPT_VERSION,
    get_decomposition_prompt,
    render_decomposition_prompt,
    render_decomposition_retry_prompt,
)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_ALLOWED_LANGUAGES = frozenset({"en", "hi", "hinglish"})
_HINGLISH_MARKERS = frozenset(
    {
        "kya",
        "kaise",
        "kitna",
        "kitni",
        "kitne",
        "paise",
        "paisa",
        "zameen",
        "jameen",
        "milta",
        "milti",
        "milte",
        "milenge",
        "milega",
        "milegi",
        "patra",
        "paatra",
        "patrata",
        "yogya",
        "hai",
        "hain",
        "hoon",
        "mere",
        "meri",
        "mera",
        "hum",
        "aap",
        "chahiye",
        "sakte",
        "sakta",
        "sakti",
        "parivar",
        "makan",
        "ghar",
        "mein",
        "tahat",
        "zaroori",
        "salana",
        "saal",
        "mahina",
        "mahine",
        "kist",
        "byaj",
        "nahi",
        "nahin",
        "batao",
        "bataiye",
        "kaun",
        "kahan",
        "kab",
        "aavedan",
        "dastawez",
        "umar",
        "umr",
        "karne",
        "liye",
        "ke",
        "ki",
        "ko",
        "kheti",
        "dukandaar",
        "bachi",
    }
)


def _normalize_for_trace(text: str) -> str:
    """Normalize Unicode, casing, and punctuation for source-phrase checking."""
    composed = unicodedata.normalize("NFC", text).lower()
    stripped = re.sub(r"[^\w\s\u0900-\u097F₹]", " ", composed)
    return re.sub(r"\s+", " ", stripped).strip()


def _is_source_phrase_traceable(source_phrase: str, question: str) -> bool:
    """Verify that a claimed source phrase actually comes from the user question."""
    norm_phrase = _normalize_for_trace(source_phrase)
    norm_question = _normalize_for_trace(question)
    if not norm_phrase or not norm_question:
        return False
    if norm_phrase in norm_question:
        return True

    phrase_tokens = [tok for tok in norm_phrase.split(" ") if len(tok) > 1]
    question_tokens = set(norm_question.split(" "))
    if not phrase_tokens:
        return norm_phrase in question_tokens
    overlap = sum(1 for tok in phrase_tokens if tok in question_tokens)
    return (overlap / len(phrase_tokens)) >= 0.75


def detect_question_language(question: str) -> str:
    """Deterministically detect 'hi', 'hinglish', or 'en' from surface text.

    Devanagari characters always resolve to Hindi ('hi'). Pure Latin-script text
    is never classified as Hindi ('hi'), and uppercase acronyms (e.g. 'PM',
    'KYC', 'SECC') are ignored unless the entire question is uppercase so
    English questions mentioning Indian scheme names stay 'en'.
    """
    if _DEVANAGARI_RE.search(question):
        return "hi"
    raw_tokens = re.findall(r"[a-zA-Z]+", question)
    skip_caps_acronyms = not question.isupper()
    latin_tokens = {
        tok.lower()
        for tok in raw_tokens
        if not (skip_caps_acronyms and tok.isupper() and len(tok) >= 2)
    }
    if latin_tokens & _HINGLISH_MARKERS:
        return "hinglish"
    return "en"


class _RawClaimPayload(BaseModel):
    """Strict schema validated against raw LLM JSON items before constructing Claim."""

    claim_type: ClaimType
    importance: ClaimImportance
    text: str
    original_text: str
    search_query: str | None = None
    scheme_name: str | None = None
    source_phrase: str | None = None
    target_entity: str | None = None
    requested_attribute: str | None = None
    requested_units: str | None = None
    requested_cadence: str | None = None

    @field_validator("text", "original_text")
    @classmethod
    def require_non_empty(cls, v: str, info) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{info.field_name} must be a non-empty string.")
        return v.strip()

    @field_validator(
        "search_query",
        "scheme_name",
        "source_phrase",
        "target_entity",
        "requested_attribute",
        "requested_units",
        "requested_cadence",
        mode="before",
    )
    @classmethod
    def normalize_optional_strings(cls, v: Any) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError(  # noqa: TRY004
                f"Expected string or null, got {type(v).__name__}."
            )
        cleaned = v.strip()
        if not cleaned or cleaned.lower() == "null":
            return None
        return cleaned

    @model_validator(mode="after")
    def validate_claim_type_rules(self) -> "_RawClaimPayload":
        if self.claim_type == ClaimType.MISSING_INFO and self.search_query is not None:
            raise ValueError("MISSING_INFO claim must have search_query=null.")
        if (
            self.claim_type in (ClaimType.FACTUAL, ClaimType.VERIFICATION)
            and self.search_query is None
        ):
            raise ValueError(f"{self.claim_type.value} claim must provide a search_query.")
        return self


class _RawDecompositionPayload(BaseModel):
    """Strict envelope validated against raw LLM JSON output."""

    language: str
    claims: list[_RawClaimPayload] = Field(default_factory=list, max_length=6)

    @field_validator("language")
    @classmethod
    def validate_language_code(cls, v: str) -> str:
        normalized = v.strip().lower()
        if normalized not in _ALLOWED_LANGUAGES:
            raise ValueError(
                f"Invalid language '{v}'; expected one of {sorted(_ALLOWED_LANGUAGES)}."
            )
        return normalized


def get_decomposition_json_schema(prompt_version: str | None = None) -> dict[str, Any]:
    """Build an Ollama/HF-compatible JSON Schema derived from ``_RawDecompositionPayload``.

    Flattens Pydantic ``$defs`` and enforces explicit required fields on both the
    outer envelope and each claim item. For ``prompt_version == "v4"``, also
    exposes optional structured constraint properties (``target_entity``,
    ``requested_attribute``, ``requested_units``, ``requested_cadence``) while
    keeping legacy schemas identical for prior prompt versions.
    """
    raw_schema = _RawDecompositionPayload.model_json_schema()
    defs = raw_schema.get("$defs", {})
    raw_claim_props = defs.get("_RawClaimPayload", {}).get("properties", {})

    nullable_str = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    claim_properties: dict[str, Any] = {
        "claim_type": {
            "type": "string",
            "enum": [ct.value for ct in ClaimType],
        },
        "importance": {
            "type": "string",
            "enum": [ci.value for ci in ClaimImportance],
        },
        "text": {"type": "string"},
        "original_text": {"type": "string"},
        "search_query": nullable_str,
        "scheme_name": nullable_str,
        "source_phrase": nullable_str,
    }
    if prompt_version == "v4":
        claim_properties.update(
            {
                "target_entity": nullable_str,
                "requested_attribute": nullable_str,
                "requested_units": nullable_str,
                "requested_cadence": nullable_str,
            }
        )
    # Verify schema keys stay synchronized with _RawClaimPayload.model_json_schema().
    for key in claim_properties:
        if key not in raw_claim_props:
            raise AssertionError(f"Missing property '{key}' in _RawClaimPayload schema.")

    return {
        "type": "object",
        "properties": {
            "language": {
                "type": "string",
                "enum": sorted(_ALLOWED_LANGUAGES),
            },
            "claims": {
                "type": "array",
                "maxItems": 6,
                "items": {
                    "type": "object",
                    "properties": claim_properties,
                    "required": [
                        "claim_type",
                        "importance",
                        "text",
                        "original_text",
                        "search_query",
                        "scheme_name",
                        "source_phrase",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["language", "claims"],
        "additionalProperties": False,
    }


def _supports_kwarg(fn: Any, name: str) -> bool:
    """Return True if ``fn`` accepts keyword argument ``name``."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


class ClaimDecomposer:
    """Breaks user questions into atomic, traceable claims using Ollama."""

    def __init__(
        self,
        llm_client: BaseLLMClient | None = None,
        model_name: str = DEFAULT_OLLAMA_MODEL,
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        *,
        use_structured_output: bool = True,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ) -> None:
        """Initialize the claim decomposer.

        Args:
            llm_client: Optional injected ``BaseLLMClient`` (useful for testing).
            model_name: Ollama model tag used when building a default client.
            ollama_base_url: Ollama base URL when building a default client.
            timeout_seconds: HTTP timeout seconds when building a default client.
            prompt_version: Registered version string in ``prompts.DECOMPOSITION_PROMPTS``.
            use_structured_output: When True and supported by ``llm_client``, pass
                ``get_decomposition_json_schema()`` to Ollama's ``format`` parameter.
            num_ctx: Optional context window limit when creating a default ``OllamaClient``.
            num_predict: Optional output token limit when creating a default ``OllamaClient``.
        """
        get_decomposition_prompt(prompt_version)  # Validate eagerly.
        self.prompt_version = prompt_version
        self.use_structured_output = use_structured_output
        self.client: BaseLLMClient = (
            llm_client
            if llm_client is not None
            else OllamaClient(
                model_name=model_name,
                base_url=ollama_base_url,
                timeout_seconds=timeout_seconds,
                temperature=0.0,
                num_ctx=num_ctx,
                num_predict=num_predict,
            )
        )

    def _parse_and_build_claims(
        self,
        raw_text: str,
        question: str,
        question_id: str,
        scheme_hint: str | None,
    ) -> tuple[str, list[Claim]]:
        """Strictly parse LLM JSON output and validate schema + source traceability."""
        decoded = parse_strict_json(raw_text)
        if not isinstance(decoded, dict):
            raise OllamaResponseError(
                f"Expected top-level JSON object, got {type(decoded).__name__}."
            )

        try:
            payload = _RawDecompositionPayload.model_validate(decoded)
        except ValidationError as exc:
            raise ValueError(f"Decomposition schema validation failed: {exc}") from exc

        # Enforce deterministic script/surface language invariant:
        # Devanagari script -> 'hi'; zero-Devanagari text can NEVER become 'hi'
        # and English scheme queries cannot drift into 'hinglish'.
        has_devanagari = bool(_DEVANAGARI_RE.search(question))
        surface_lang = detect_question_language(question)
        language = "hi" if has_devanagari else surface_lang

        hint_clean = scheme_hint.strip() if scheme_hint and scheme_hint.strip() else None
        claims: list[Claim] = []

        for idx, item in enumerate(payload.claims):
            # Traceability check: factual & verification claims must map to words in the question;
            # missing_info claims must also have a valid source_phrase whenever one is supplied.
            if item.claim_type in (ClaimType.FACTUAL, ClaimType.VERIFICATION):
                if item.source_phrase is None:
                    raise ValueError(
                        f"Claim {idx} ({item.claim_type.value}) is missing required source_phrase."
                    )
                if not _is_source_phrase_traceable(item.source_phrase, question):
                    raise ValueError(
                        f"Claim {idx} source_phrase '{item.source_phrase}' is not traceable "
                        "to the original question."
                    )
            elif item.source_phrase is not None and not _is_source_phrase_traceable(
                item.source_phrase, question
            ):
                raise ValueError(
                    f"Claim {idx} source_phrase '{item.source_phrase}' is not traceable "
                    "to the original question."
                )

            claims.append(
                Claim(
                    claim_id=make_claim_id(question_id, idx),
                    claim_type=item.claim_type,
                    importance=item.importance,
                    text=item.text,
                    original_text=item.original_text,
                    original_language=language,
                    search_query=item.search_query,
                    scheme_name=item.scheme_name or hint_clean,
                    source_phrase=item.source_phrase,
                    target_entity=item.target_entity or item.scheme_name or hint_clean,
                    requested_attribute=item.requested_attribute,
                    requested_units=item.requested_units,
                    requested_cadence=item.requested_cadence,
                )
            )

        return language, claims

    def decompose(
        self,
        question: str,
        scheme_hint: str | None = None,
    ) -> DecompositionResult:
        """Decompose a user question into 0–6 structured, traceable claims.

        Retries at most once on malformed JSON or schema/traceability errors.
        Transport errors (connection refused, timeouts) fail immediately without
        retrying and return a ``DecompositionResult`` with ``status=FAILED``.

        Args:
            question: Original user question (English, Hindi, or Hinglish).
            scheme_hint: Optional government scheme name hint.

        Returns:
            Structured ``DecompositionResult`` with explicit ``status``.

        Raises:
            ValueError: If ``question`` is empty or whitespace-only.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must not be empty.")

        question_id = make_question_id(question)
        fallback_lang = detect_question_language(question)
        started = time.perf_counter()

        system_prompt, user_prompt = render_decomposition_prompt(
            question=question,
            scheme_hint=scheme_hint,
            version=self.prompt_version,
        )

        last_error: str | None = None
        retry_count = 0
        model_used = self.client.model_name

        schema_arg = (
            get_decomposition_json_schema(prompt_version=self.prompt_version)
            if (self.use_structured_output and _supports_kwarg(self.client.generate, "json_schema"))
            else None
        )

        for attempt in range(2):
            try:
                if attempt == 0:
                    if schema_arg is not None:
                        llm_result = self.client.generate(  # type: ignore[call-arg]
                            user_prompt,
                            system_prompt=system_prompt,
                            json_mode=True,
                            json_schema=schema_arg,
                            temperature=0.0,
                        )
                    else:
                        llm_result = self.client.generate(
                            user_prompt,
                            system_prompt=system_prompt,
                            json_mode=True,
                            temperature=0.0,
                        )
                else:
                    retry_count = 1
                    retry_sys, retry_user = render_decomposition_retry_prompt(
                        question=question,
                        error_reason=last_error or "invalid JSON/schema",
                        scheme_hint=scheme_hint,
                        version=self.prompt_version,
                    )
                    if schema_arg is not None:
                        llm_result = self.client.generate(  # type: ignore[call-arg]
                            retry_user,
                            system_prompt=retry_sys,
                            json_mode=True,
                            json_schema=schema_arg,
                            temperature=0.0,
                        )
                    else:
                        llm_result = self.client.generate(
                            retry_user,
                            system_prompt=retry_sys,
                            json_mode=True,
                            temperature=0.0,
                        )
                model_used = llm_result.model
            except (OllamaConnectionError, OllamaTimeoutError) as exc:
                latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
                return DecompositionResult(
                    question_id=question_id,
                    original_question=question,
                    language=fallback_lang,
                    claims=[],
                    status=DecompositionStatus.FAILED,
                    error_message=str(exc),
                    retry_count=retry_count,
                    decomposition_model=model_used,
                    decomposition_latency_ms=latency_ms,
                    prompt_version=self.prompt_version,
                )
            except OllamaClientError as exc:
                last_error = str(exc)
                continue

            try:
                language, claims = self._parse_and_build_claims(
                    raw_text=llm_result.text,
                    question=question,
                    question_id=question_id,
                    scheme_hint=scheme_hint,
                )
            except (OllamaClientError, ValueError) as exc:
                last_error = str(exc)
                continue

            latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
            status = DecompositionStatus.SUCCESS if claims else DecompositionStatus.EMPTY
            return DecompositionResult(
                question_id=question_id,
                original_question=question,
                language=language,
                claims=claims,
                status=status,
                error_message=None,
                retry_count=retry_count,
                decomposition_model=model_used,
                decomposition_latency_ms=latency_ms,
                prompt_version=self.prompt_version,
            )

        latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        return DecompositionResult(
            question_id=question_id,
            original_question=question,
            language=fallback_lang,
            claims=[],
            status=DecompositionStatus.FAILED,
            error_message=last_error or "Claim decomposition failed after retry.",
            retry_count=retry_count,
            decomposition_model=model_used,
            decomposition_latency_ms=latency_ms,
            prompt_version=self.prompt_version,
        )
