"""Machine-readable corpus manifest models and integrity verification helpers.

Tracks authoritative government scheme PDFs, source provenance, applicability
status, redistribution status, and SHA-256 checksums without requiring raw PDF
binaries to be tracked inside Git.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.core.config import ROOT_DIR
from app.core.schemes import resolve_ingestion_scheme_name

DEFAULT_MANIFEST_PATH: Path = ROOT_DIR / "data" / "corpus_manifest.json"
DEFAULT_RAW_CORPUS_DIR: Path = ROOT_DIR / "data" / "raw"

ApplicabilityStatus = Literal[
    "current",
    "foundational_with_updates",
    "partially_superseded_interest_rate",
    "institutional_eligibility",
]


class CorpusDocumentEntry(BaseModel):
    """Provenance, integrity, and applicability record for one official document."""

    doc_id: str
    scheme_id: str
    title: str
    source_authority: str
    source_domain: str
    source_url: str
    filename: str
    local_relpath: str
    sha256: str
    size_bytes: int = Field(gt=0)
    page_count: int = Field(gt=0)
    language: str
    publication_date: str = Field(
        default="unknown",
        description="Official publication/answer date (ISO YYYY-MM-DD) or 'unknown'.",
    )
    last_modified_header: str = Field(
        default="unknown",
        description="HTTP Last-Modified header captured during retrieval, or 'unknown'.",
    )
    retrieved_date: str
    applicability_status: ApplicabilityStatus
    redistribution_permitted: bool = Field(
        default=False,
        description="False when source portal does not grant explicit blanket Git redistribution.",
    )
    notes: str = ""

    @field_validator("scheme_id")
    @classmethod
    def validate_canonical_scheme(cls, value: str) -> str:
        resolved = resolve_ingestion_scheme_name(value)
        if not resolved:
            raise ValueError("scheme_id must not be blank.")
        return resolved

    @field_validator("sha256")
    @classmethod
    def validate_sha256_hex(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if len(cleaned) != 64 or any(ch not in "0123456789abcdef" for ch in cleaned):
            raise ValueError(f"Invalid SHA-256 digest: {value!r}")
        return cleaned


class ExcludedCandidateRecord(BaseModel):
    """Audit note explaining official files inspected and excluded from indexing."""

    filename: str
    scheme_id: str
    source_url: str
    reason: str


class CorpusManifest(BaseModel):
    """Top-level manifest stored in ``data/corpus_manifest.json``."""

    manifest_version: str
    generated_at: str
    supported_schemes: list[str]
    documents: list[CorpusDocumentEntry]
    excluded_candidates: list[ExcludedCandidateRecord] = Field(default_factory=list)


@dataclass(frozen=True)
class DocumentVerificationStatus:
    """Integrity result for a single manifest document checked on local disk."""

    doc_id: str
    local_path: Path
    exists: bool
    checksum_valid: bool
    actual_sha256: str | None = None


def compute_file_sha256(filepath: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase SHA-256 hex digest for a local file."""
    digest = hashlib.sha256()
    with filepath.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def load_corpus_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> CorpusManifest:
    """Load and validate the JSON corpus manifest."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return CorpusManifest.model_validate(raw)


def verify_local_corpus(
    manifest: CorpusManifest,
    raw_dir: Path = DEFAULT_RAW_CORPUS_DIR,
) -> list[DocumentVerificationStatus]:
    """Verify presence and SHA-256 integrity of every document in the manifest."""
    statuses: list[DocumentVerificationStatus] = []
    for entry in manifest.documents:
        target = raw_dir / entry.local_relpath
        if not target.is_file():
            statuses.append(
                DocumentVerificationStatus(
                    doc_id=entry.doc_id,
                    local_path=target,
                    exists=False,
                    checksum_valid=False,
                    actual_sha256=None,
                )
            )
            continue
        actual = compute_file_sha256(target)
        statuses.append(
            DocumentVerificationStatus(
                doc_id=entry.doc_id,
                local_path=target,
                exists=True,
                checksum_valid=(actual == entry.sha256),
                actual_sha256=actual,
            )
        )
    return statuses
