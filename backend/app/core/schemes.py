"""Centralized canonical government scheme registry.

Provides the single source of truth for canonical scheme identifiers across
PDF ingestion, corpus manifests, ChromaDB/BM25 indexing, and claim reasoning.
Loaded declaratively from ``configs/scheme_registry.json``.
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

from app.core.config import ROOT_DIR

SCHEME_REGISTRY_PATH: Path = ROOT_DIR / "configs" / "scheme_registry.json"


class SchemeDefinition(BaseModel):
    """Canonical scheme metadata entry stored in the registry."""

    scheme_id: str
    display_name: str
    hindi_name: str = ""
    ministry: str = ""
    official_portal: str = ""
    corpus_supported: bool = True
    aliases: list[str] = Field(default_factory=list)


class AmbiguousSchemeGroup(BaseModel):
    """Generic alias group requiring downstream user clarification."""

    marker: str
    candidate_schemes: list[str] = Field(default_factory=list)
    reason: str = ""
    aliases: list[str] = Field(default_factory=list)


class SchemeRegistryData(BaseModel):
    """Top-level structure of ``configs/scheme_registry.json``."""

    version: str
    unresolved_pmay_scheme: str
    schemes: list[SchemeDefinition]
    ambiguous_groups: list[AmbiguousSchemeGroup] = Field(default_factory=list)


def normalize_scheme_key(raw_name: str) -> str:
    """Normalize casing, punctuation, hyphens, and whitespace for alias matching."""
    composed = unicodedata.normalize("NFC", raw_name).lower()
    cleaned = re.sub(r"[-_/.,()\[\]:]+", " ", composed)
    return re.sub(r"\s+", " ", cleaned).strip()


@lru_cache(maxsize=1)
def load_scheme_registry(
    registry_path: Path = SCHEME_REGISTRY_PATH,
) -> SchemeRegistryData:
    """Load and validate the scheme registry JSON once cleanly."""
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    return SchemeRegistryData.model_validate(payload)


def _build_alias_map(registry: SchemeRegistryData) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for scheme in registry.schemes:
        aliases[normalize_scheme_key(scheme.scheme_id)] = scheme.scheme_id
        for alias in scheme.aliases:
            key = normalize_scheme_key(alias)
            if key:
                aliases[key] = scheme.scheme_id
    for group in registry.ambiguous_groups:
        for alias in group.aliases:
            key = normalize_scheme_key(alias)
            if key:
                aliases[key] = group.marker
    return aliases


_REGISTRY = load_scheme_registry()

UNRESOLVED_PMAY_SCHEME: str = _REGISTRY.unresolved_pmay_scheme
SCHEME_DEFINITIONS: dict[str, SchemeDefinition] = {s.scheme_id: s for s in _REGISTRY.schemes}
SUPPORTED_CORPUS_SCHEMES: tuple[str, ...] = tuple(
    s.scheme_id for s in _REGISTRY.schemes if s.corpus_supported
)
CANONICAL_SCHEME_ALIASES: dict[str, str] = _build_alias_map(_REGISTRY)


def canonicalize_scheme_name(scheme_name: str | None) -> str | None:
    """Map supported scheme aliases to canonical identifiers or unresolved markers.

    Returns:
        - ``None`` for ``None`` or blank inputs.
        - Canonical tag (``PMAY-G``, ``PMAY-U``, ``PM-Kisan``, etc.) when unambiguous.
        - ``UNRESOLVED_PMAY_SCHEME`` (``"PMAY-AMBIGUOUS"``) for generic PMAY strings
          that omit rural/urban scope so callers can request clarification without
          guessing applicant location.
        - Original trimmed string unchanged for custom/unrecognized scheme names.
    """
    if scheme_name is None:
        return None
    stripped = scheme_name.strip()
    if not stripped:
        return None
    key = normalize_scheme_key(stripped)
    return CANONICAL_SCHEME_ALIASES.get(key, stripped)


def retrieval_scheme_filter(scheme_name: str | None) -> str | None:
    """Return the metadata filter value to pass to ``HybridRetriever.retrieve()``.

    Converts ``UNRESOLVED_PMAY_SCHEME`` into ``None`` (unfiltered retrieval) so
    ambiguous PMAY queries can surface both ``PMAY-G`` and ``PMAY-U`` passages
    without silently guessing one scheme over the other.
    """
    canonical = canonicalize_scheme_name(scheme_name)
    if canonical == UNRESOLVED_PMAY_SCHEME:
        return None
    return canonical


def resolve_ingestion_scheme_name(scheme_name: str | None) -> str | None:
    """Canonicalize scheme identifier for PDF ingestion and corpus indexing.

    Guarantees ingestion chunk metadata uses the exact same canonical identifier
    that ``HybridRetriever`` and ``EvidenceExtractor`` filter on, while rejecting
    ambiguous generic PMAY labels that omit rural (PMAY-G) vs. urban (PMAY-U) scope.
    """
    canonical = canonicalize_scheme_name(scheme_name)
    if canonical == UNRESOLVED_PMAY_SCHEME:
        raise ValueError(
            "Ambiguous PMAY scheme name during ingestion; specify explicit 'PMAY-G' or 'PMAY-U'."
        )
    return canonical


def get_scheme_definition(scheme_name: str | None) -> SchemeDefinition | None:
    """Look up structured metadata for a scheme alias or canonical ID."""
    canonical = canonicalize_scheme_name(scheme_name)
    if canonical is None:
        return None
    return SCHEME_DEFINITIONS.get(canonical)
