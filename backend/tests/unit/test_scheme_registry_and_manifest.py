"""Offline unit tests for canonical scheme registry, manifest integrity, and index parity.

Uses temporary files, synthetic PyMuPDF documents, and FakeDeterministicEmbedder so
tests remain 100% offline with zero network, Ollama, or BGE-M3 downloads.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from app.core.schemes import (
    SUPPORTED_CORPUS_SCHEMES,
    UNRESOLVED_PMAY_SCHEME,
    canonicalize_scheme_name,
    get_scheme_definition,
    resolve_ingestion_scheme_name,
    retrieval_scheme_filter,
)
from app.ingestion.manifest import (
    CorpusDocumentEntry,
    CorpusManifest,
    compute_file_sha256,
    load_corpus_manifest,
    verify_local_corpus,
)
from app.ingestion.models import ChunkMetadata, TextChunk
from app.ingestion.pipeline import ingest_pdf
from app.reasoning.extractor import (
    CANONICAL_SCHEME_ALIASES as REASONING_ALIASES,
)
from app.reasoning.extractor import (
    UNRESOLVED_PMAY_SCHEME as REASONING_UNRESOLVED_PMAY,
)
from app.reasoning.extractor import (
    canonicalize_scheme_name as reasoning_canonicalize,
)
from app.retrieval.dense import ChromaDenseRetriever
from app.retrieval.embeddings import FakeDeterministicEmbedder
from app.retrieval.pipeline import HybridRetriever
from app.retrieval.sparse import BM25Retriever


def _make_sample_pdf(path: Path, body: str) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), body, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


def test_central_scheme_registry_covers_five_corpus_schemes() -> None:
    assert set(SUPPORTED_CORPUS_SCHEMES) == {
        "PM-Kisan",
        "Ayushman Bharat",
        "PM Mudra Yojana",
        "PMAY-G",
        "Sukanya Samriddhi Yojana",
    }
    assert canonicalize_scheme_name("PM Kisan Samman Nidhi") == "PM-Kisan"
    assert canonicalize_scheme_name("पीएम किसान") == "PM-Kisan"
    assert canonicalize_scheme_name("pmjay") == "Ayushman Bharat"
    assert canonicalize_scheme_name("PMMY") == "PM Mudra Yojana"
    assert canonicalize_scheme_name("PMAY-Gramin") == "PMAY-G"
    assert canonicalize_scheme_name("PMAY-Urban") == "PMAY-U"
    assert canonicalize_scheme_name("SSY") == "Sukanya Samriddhi Yojana"

    defn = get_scheme_definition("mudra loan")
    assert defn is not None
    assert defn.scheme_id == "PM Mudra Yojana"


def test_reasoning_reexports_match_central_registry() -> None:
    assert REASONING_UNRESOLVED_PMAY == UNRESOLVED_PMAY_SCHEME
    assert reasoning_canonicalize("PM Kisan") == canonicalize_scheme_name("PM Kisan")
    assert "pm kisan" in REASONING_ALIASES


def test_generic_pmay_ambiguity_handling_across_ingestion_and_retrieval() -> None:
    assert canonicalize_scheme_name("PMAY") == UNRESOLVED_PMAY_SCHEME
    assert canonicalize_scheme_name("प्रधानमंत्री आवास योजना") == UNRESOLVED_PMAY_SCHEME
    assert retrieval_scheme_filter("PMAY") is None
    assert retrieval_scheme_filter("PMAY-G") == "PMAY-G"
    assert retrieval_scheme_filter("PMAY-U") == "PMAY-U"

    with pytest.raises(ValueError, match="Ambiguous PMAY"):
        resolve_ingestion_scheme_name("PM Awas Yojana")


def test_ingest_pdf_canonicalizes_scheme_aliases_consistently(tmp_path: Path) -> None:
    pdf = _make_sample_pdf(
        tmp_path / "guidelines.pdf",
        "Under PM KISAN scheme eligible farmer families receive Rs 6000 per year.",
    )
    chunks = ingest_pdf(pdf, scheme_name="pm kisan samman nidhi", use_content_hash=True)
    assert chunks
    assert all(ch.metadata.scheme_name == "PM-Kisan" for ch in chunks)
    assert chunks[0].metadata.doc_id.startswith("pm_kisan_")

    ambig_pdf = _make_sample_pdf(tmp_path / "pmay.pdf", "Housing scheme text.")
    with pytest.raises(ValueError, match="Ambiguous PMAY"):
        ingest_pdf(ambig_pdf, scheme_name="PMAY")


def test_repo_corpus_manifest_is_valid_and_provenance_complete() -> None:
    manifest = load_corpus_manifest()
    assert len(manifest.documents) >= 5
    covered = {doc.scheme_id for doc in manifest.documents}
    assert set(SUPPORTED_CORPUS_SCHEMES).issubset(covered)

    for doc in manifest.documents:
        assert doc.source_url.startswith("https://")
        assert doc.redistribution_permitted is False
        assert len(doc.sha256) == 64
        assert doc.publication_date == "unknown" or len(doc.publication_date) == 10


def test_verify_local_corpus_detects_missing_and_corrupted_files(tmp_path: Path) -> None:
    good_file = tmp_path / "pmkisan.pdf"
    good_file.write_bytes(b"%PDF-1.7\nverified official bytes")
    tampered_file = tmp_path / "tampered.pdf"
    tampered_file.write_bytes(b"%PDF-1.7\nwrong bytes")

    good_sha = compute_file_sha256(good_file)
    manifest = CorpusManifest(
        manifest_version="1.0.0",
        generated_at="2026-12-06T00:00:00Z",
        supported_schemes=["PM-Kisan"],
        documents=[
            CorpusDocumentEntry(
                doc_id="doc_ok",
                scheme_id="PM Kisan",
                title="OK Doc",
                source_authority="DA&FW",
                source_domain="pmkisan.gov.in",
                source_url="https://pmkisan.gov.in/doc.pdf",
                filename="pmkisan.pdf",
                local_relpath="pmkisan.pdf",
                sha256=good_sha,
                size_bytes=good_file.stat().st_size,
                page_count=1,
                language="en",
                publication_date="unknown",
                retrieved_date="2026-12-06",
                applicability_status="current",
            ),
            CorpusDocumentEntry(
                doc_id="doc_tampered",
                scheme_id="PM-Kisan",
                title="Tampered Doc",
                source_authority="DA&FW",
                source_domain="pmkisan.gov.in",
                source_url="https://pmkisan.gov.in/tampered.pdf",
                filename="tampered.pdf",
                local_relpath="tampered.pdf",
                sha256="a" * 64,
                size_bytes=tampered_file.stat().st_size,
                page_count=1,
                language="en",
                publication_date="unknown",
                retrieved_date="2026-12-06",
                applicability_status="current",
            ),
            CorpusDocumentEntry(
                doc_id="doc_missing",
                scheme_id="PM-Kisan",
                title="Missing Doc",
                source_authority="DA&FW",
                source_domain="pmkisan.gov.in",
                source_url="https://pmkisan.gov.in/missing.pdf",
                filename="missing.pdf",
                local_relpath="missing.pdf",
                sha256="b" * 64,
                size_bytes=123,
                page_count=1,
                language="en",
                publication_date="unknown",
                retrieved_date="2026-12-06",
                applicability_status="current",
            ),
        ],
    )

    statuses = {s.doc_id: s for s in verify_local_corpus(manifest, tmp_path)}
    assert statuses["doc_ok"].exists and statuses["doc_ok"].checksum_valid
    assert statuses["doc_tampered"].exists and not statuses["doc_tampered"].checksum_valid
    assert not statuses["doc_missing"].exists and not statuses["doc_missing"].checksum_valid


def test_dense_and_sparse_index_consistency_and_persistence(tmp_path: Path) -> None:
    chunks = [
        TextChunk(
            text="PM-Kisan provides Rs 6000 per year in three installments.",
            metadata=ChunkMetadata(
                chunk_id="pmk::chunk::0000",
                doc_id="pmk",
                filename="pmk.pdf",
                page_number=1,
                chunk_index=0,
                char_count=56,
                scheme_name=resolve_ingestion_scheme_name("PM Kisan"),
            ),
        ),
        TextChunk(
            text="Sukanya Samriddhi Account interest rate is 8.2 percent per annum.",
            metadata=ChunkMetadata(
                chunk_id="ssy::chunk::0000",
                doc_id="ssy",
                filename="ssy.pdf",
                page_number=4,
                chunk_index=0,
                char_count=65,
                scheme_name=resolve_ingestion_scheme_name("SSY"),
            ),
        ),
    ]

    dense_dir = tmp_path / "chroma_test"
    bm25_file = tmp_path / "bm25_test.json"
    embedder = FakeDeterministicEmbedder(dimension=64)

    dense = ChromaDenseRetriever(
        embedder=embedder, persist_directory=dense_dir, collection_name="parity_test"
    )
    sparse = BM25Retriever()
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)
    hybrid.index_chunks(chunks)
    sparse.save_to_json(bm25_file)

    parity = hybrid.verify_index_consistency()
    assert parity["consistent"] is True
    assert parity["dense_count"] == 2
    assert parity["sparse_count"] == 2

    # Verify reloaded persistence maintains exact parity
    dense_reloaded = ChromaDenseRetriever(
        embedder=embedder, persist_directory=dense_dir, collection_name="parity_test"
    )
    sparse_reloaded = BM25Retriever.from_json(bm25_file)
    hybrid_reloaded = HybridRetriever(
        dense_retriever=dense_reloaded, sparse_retriever=sparse_reloaded
    )
    assert hybrid_reloaded.verify_index_consistency()["consistent"] is True

    # Introduce sparse deletion skew and confirm consistency guard flags it
    sparse_reloaded.delete_document("ssy")
    skew = hybrid_reloaded.verify_index_consistency()
    assert skew["consistent"] is False
    assert skew["missing_in_sparse_count"] == 1
    assert skew["missing_in_sparse_sample"] == ["ssy::chunk::0000"]
