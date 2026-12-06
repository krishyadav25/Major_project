"""Reproducible Milestone 5 Official Government Knowledge Base builder.

Supports verification, reproducible download (from verified gov.in/org.in/sansad.in
URLs with SHA-256 verification), PDF ingestion via ``ingest_pdf``, persistent
BGE-M3 + ChromaDB + BM25 index building, dense/sparse parity verification, and
real multilingual (English, Hindi, Hinglish) + PMAY ambiguity smoke tests.

Raw PDFs and generated indexes live under ``data/raw/`` and ``data/processed/``
(excluded from Git tracking), while ``data/corpus_manifest.json`` records full
provenance and SHA-256 checksums inside the repository.
"""

from __future__ import annotations

import argparse
import json
import platform
import ssl
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly via `python scripts/build_knowledge_base.py`.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "backend"))

import httpx
import psutil
import pymupdf
from app.core.schemes import (
    UNRESOLVED_PMAY_SCHEME,
    canonicalize_scheme_name,
    retrieval_scheme_filter,
)
from app.ingestion.chunker import ChunkConfig
from app.ingestion.cleaner import clean_page_text
from app.ingestion.manifest import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_RAW_CORPUS_DIR,
    CorpusDocumentEntry,
    CorpusManifest,
    compute_file_sha256,
    load_corpus_manifest,
    verify_local_corpus,
)
from app.ingestion.models import TextChunk
from app.ingestion.pipeline import ingest_pdf
from app.retrieval.dense import ChromaDenseRetriever
from app.retrieval.embeddings import BGEEmbedder
from app.retrieval.models import RetrievalQuery
from app.retrieval.pipeline import HybridRetriever
from app.retrieval.sparse import BM25Retriever

DEFAULT_PROCESSED_DIR = _ROOT / "data" / "processed"
DEFAULT_CHROMA_DIR = DEFAULT_PROCESSED_DIR / "chroma_db"
DEFAULT_BM25_PATH = DEFAULT_PROCESSED_DIR / "bm25_index.json"
DEFAULT_COLLECTION = "official_schemes"


def _download_via_windows_schannel(url: str, dest: Path, timeout_s: int = 120) -> None:
    """Download using Windows SChannel/CryptoAPI strict TLS (handles AIA intermediates)."""
    ps_cmd = (
        f"$ProgressPreference='SilentlyContinue'; "
        f"Invoke-WebRequest -Uri '{url}' -OutFile '{dest}' -UseBasicParsing -TimeoutSec {timeout_s}"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"PowerShell download failed for {url}: {proc.stderr.strip()}")


def _fetch_file(url: str, dest: Path, timeout_s: float = 90.0) -> None:
    """Fetch a verified URL strictly over TLS without bypassing certificate checks."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ctx = ssl.create_default_context()
    try:
        with httpx.Client(
            verify=ctx,
            follow_redirects=True,
            timeout=timeout_s,
            headers={"User-Agent": "AdaptedReasoningRAG-CorpusFetcher/1.0"},
        ) as client:
            resp = client.get(url)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            return
    except httpx.ConnectError as exc:
        if "CERTIFICATE_VERIFY_FAILED" in str(exc) and platform.system() == "Windows":
            _download_via_windows_schannel(url, dest, timeout_s=int(timeout_s))
            return
        raise


def download_corpus(manifest: CorpusManifest, raw_dir: Path) -> dict[str, Any]:
    """Ensure every manifest document exists locally and passes SHA-256 verification."""
    statuses = verify_local_corpus(manifest, raw_dir)
    entry_by_id = {doc.doc_id: doc for doc in manifest.documents}

    downloaded: list[str] = []
    skipped_verified: list[str] = []
    failed: list[dict[str, str]] = []

    for status in statuses:
        entry = entry_by_id[status.doc_id]
        if status.exists and status.checksum_valid:
            skipped_verified.append(entry.doc_id)
            continue

        try:
            _fetch_file(entry.source_url, status.local_path)
            actual_sha = compute_file_sha256(status.local_path)
            if actual_sha != entry.sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {entry.filename}: "
                    f"expected {entry.sha256}, got {actual_sha}"
                )
            downloaded.append(entry.doc_id)
        except (httpx.HTTPError, OSError, RuntimeError, ValueError) as exc:
            failed.append({"doc_id": entry.doc_id, "url": entry.source_url, "error": str(exc)})

    return {
        "total": len(manifest.documents),
        "downloaded": downloaded,
        "skipped_verified": skipped_verified,
        "failed": failed,
    }


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024**2), 1)


def ingest_manifest_corpus(
    manifest: CorpusManifest,
    raw_dir: Path,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> tuple[list[TextChunk], list[dict[str, Any]]]:
    """Verify checksums and ingest every manifest PDF through ``ingest_pdf``."""
    statuses = verify_local_corpus(manifest, raw_dir)
    bad = [s for s in statuses if not (s.exists and s.checksum_valid)]
    if bad:
        details = ", ".join(f"{s.doc_id} (exists={s.exists}, ok={s.checksum_valid})" for s in bad)
        raise RuntimeError(f"Corpus integrity check failed before ingestion: {details}")

    cfg = ChunkConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    all_chunks: list[TextChunk] = []
    per_doc_stats: list[dict[str, Any]] = []

    for entry in manifest.documents:
        pdf_path = raw_dir / entry.local_relpath
        t0 = time.perf_counter()
        chunks = ingest_pdf(
            filepath=pdf_path,
            scheme_name=entry.scheme_id,
            config=cfg,
            use_content_hash=True,
        )
        elapsed_s = round(time.perf_counter() - t0, 3)

        if not chunks:
            raise RuntimeError(f"Ingestion yielded zero chunks for {entry.doc_id}")
        for chunk in chunks:
            if chunk.metadata.scheme_name != entry.scheme_id:
                raise RuntimeError(
                    f"Canonical scheme mismatch in {chunk.metadata.chunk_id}: "
                    f"expected {entry.scheme_id!r}, got {chunk.metadata.scheme_name!r}"
                )

        all_chunks.extend(chunks)
        per_doc_stats.append(
            {
                "doc_id": chunks[0].metadata.doc_id,
                "manifest_doc_id": entry.doc_id,
                "scheme_id": entry.scheme_id,
                "filename": entry.filename,
                "pages": entry.page_count,
                "chunks": len(chunks),
                "ingest_s": elapsed_s,
            }
        )

    return all_chunks, per_doc_stats


def build_persistent_indexes(
    manifest: CorpusManifest,
    raw_dir: Path,
    chroma_dir: Path,
    bm25_path: Path,
    collection_name: str = DEFAULT_COLLECTION,
    embed_model: str = "BAAI/bge-m3",
    device: str = "cpu",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Ingest PDFs and build synchronized persistent ChromaDB + BM25 indexes."""
    t_total0 = time.perf_counter()
    rss_start = _rss_mb()

    t_ingest0 = time.perf_counter()
    chunks, per_doc_stats = ingest_manifest_corpus(manifest, raw_dir)
    ingest_s = round(time.perf_counter() - t_ingest0, 3)

    t_load0 = time.perf_counter()
    embedder = BGEEmbedder(model_name=embed_model, device=device)
    _ = embedder.embed_query("warm up bge m3 model")
    model_load_s = round(time.perf_counter() - t_load0, 3)

    dense = ChromaDenseRetriever(
        embedder=embedder,
        persist_directory=chroma_dir,
        collection_name=collection_name,
    )
    # Reset existing collection cleanly so removed documents do not leave stale vectors.
    existing_names = {
        col if isinstance(col, str) else col.name for col in dense._client.list_collections()
    }
    if collection_name in existing_names:
        dense._client.delete_collection(collection_name)
        dense = ChromaDenseRetriever(
            embedder=embedder,
            persist_directory=chroma_dir,
            collection_name=collection_name,
        )

    sparse = BM25Retriever()

    t_dense0 = time.perf_counter()
    for start in range(0, len(chunks), batch_size):
        dense.index_chunks(chunks[start : start + batch_size])
    dense_index_s = round(time.perf_counter() - t_dense0, 3)

    t_sparse0 = time.perf_counter()
    sparse.index_chunks(chunks)
    sparse.save_to_json(bm25_path)
    sparse_index_s = round(time.perf_counter() - t_sparse0, 3)

    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)
    parity = hybrid.verify_index_consistency()

    scheme_chunk_counts: dict[str, int] = {}
    for ch in chunks:
        sname = ch.metadata.scheme_name or "UNSET"
        scheme_chunk_counts[sname] = scheme_chunk_counts.get(sname, 0) + 1

    total_s = round(time.perf_counter() - t_total0, 3)
    rss_peak = _rss_mb()

    summary = {
        "embed_model": embed_model,
        "device": device,
        "collection_name": collection_name,
        "chroma_dir": str(chroma_dir),
        "bm25_path": str(bm25_path),
        "documents_indexed": len(per_doc_stats),
        "total_chunks": len(chunks),
        "scheme_chunk_counts": scheme_chunk_counts,
        "index_consistency": parity,
        "timing_seconds": {
            "ingest_pdfs_s": ingest_s,
            "bge_load_s": model_load_s,
            "dense_embed_upsert_s": dense_index_s,
            "sparse_bm25_save_s": sparse_index_s,
            "total_build_s": total_s,
        },
        "rss_mb": {"start": rss_start, "end": rss_peak},
        "per_document": per_doc_stats,
    }
    return summary


def _verify_chunk_against_pdf(
    entry_by_doc_id: dict[str, CorpusDocumentEntry],
    raw_dir: Path,
    doc_id: str,
    page_number: int,
    chunk_text: str,
) -> tuple[bool, str]:
    """Confirm retrieved chunk text actually matches cleaned source PDF page text."""
    entry = entry_by_doc_id.get(doc_id)
    if entry is None:
        return False, f"doc_id {doc_id!r} not found in manifest"
    pdf_path = raw_dir / entry.local_relpath
    if not pdf_path.is_file():
        return False, f"PDF missing: {pdf_path}"

    doc = pymupdf.open(str(pdf_path))
    try:
        if page_number < 1 or page_number > len(doc):
            return False, f"page_number {page_number} out of bounds (1..{len(doc)})"
        cleaned_page = clean_page_text(doc[page_number - 1].get_text("text"))
    finally:
        doc.close()

    # Chunk text comes directly from normalized cleaned_page words.
    probe = " ".join(chunk_text.split())[:120]
    norm_page = " ".join(cleaned_page.split())
    matched = probe in norm_page
    return matched, (
        "" if matched else f"probe snippet missing from {entry.filename} p.{page_number}"
    )


def run_smoke_tests(
    manifest: CorpusManifest,
    raw_dir: Path,
    chroma_dir: Path,
    bm25_path: Path,
    collection_name: str = DEFAULT_COLLECTION,
    embed_model: str = "BAAI/bge-m3",
    device: str = "cpu",
) -> dict[str, Any]:
    """Reload persisted dense+sparse indexes and verify EN/HI/Hinglish retrieval + provenance."""
    embedder = BGEEmbedder(model_name=embed_model, device=device)
    dense = ChromaDenseRetriever(
        embedder=embedder,
        persist_directory=chroma_dir,
        collection_name=collection_name,
    )
    sparse = BM25Retriever.from_json(bm25_path)
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)
    parity = hybrid.verify_index_consistency()

    # Check PMAY ambiguity & canonical scheme mapping consistency
    ambiguity_checks = {
        "pm_kisan_alias": canonicalize_scheme_name("PM Kisan Samman Nidhi"),
        "pmay_generic_canonical": canonicalize_scheme_name("प्रधानमंत्री आवास योजना"),
        "pmay_generic_filter": retrieval_scheme_filter("PMAY"),
        "pmay_rural_filter": retrieval_scheme_filter("PMAY-Gramin"),
        "pmay_urban_filter": retrieval_scheme_filter("PMAY-Urban"),
        "unresolved_constant": UNRESOLVED_PMAY_SCHEME,
    }

    entry_by_doc_id = {
        make_id: entry for entry in manifest.documents for make_id in (entry.doc_id,)
    }
    smoke_queries = [
        # PM-Kisan
        (
            "en_pm_kisan",
            "en",
            "PM-Kisan",
            "Who is excluded from PM-KISAN including income tax payers and pensioners?",
            ["6,000", "tax", "pension", "exclusion"],
        ),
        (
            "hi_pm_kisan",
            "hi",
            "पीएम किसान",
            "पीएम किसान योजना में आयकर दाता और संवैधानिक पद वाले पात्र हैं या अपात्र?",
            ["tax", "exclusion", "eligible", "installment", "aadhaar", "6,000"],
        ),
        (
            "hg_pm_kisan",
            "hinglish",
            "PM Kisan",
            "PM Kisan me har saal kitni kist aur kitne paise milte hain?",
            ["6,000", "2,000", "installment", "three", "aadhaar"],
        ),
        # Ayushman Bharat
        (
            "en_pmjay_70",
            "en",
            "PM-JAY",
            "Does Ayushman Vay Vandana provide Rs 5 lakh cover to all senior citizens aged 70 years and above?",
            ["70", "5 lakh", "senior citizens", "ayushman"],
        ),
        (
            "hi_pmjay",
            "hi",
            "आयुष्मान भारत",
            "आयुष्मान भारत में 70 साल से ऊपर के वरिष्ठ नागरिकों को 5 लाख का इलाज मुफ्त मिलता है?",
            ["70", "5 lakh", "beneficiar", "secc"],
        ),
        (
            "hg_pmjay_secc",
            "hinglish",
            "Ayushman Bharat PMJAY",
            "PMJAY me rural aur urban parivar ki SECC patrata kaise check hoti hai?",
            ["secc", "rural", "urban", "deprivation", "beneficiar"],
        ),
        # PM Mudra Yojana
        (
            "en_mudra_tiers",
            "en",
            "PMMY",
            "What are the loan limits for Shishu, Kishor, Tarun, and Tarun Plus under MUDRA Yojana?",
            ["shishu", "kishor", "tarun", "20 lakh", "50,000"],
        ),
        (
            "hi_mudra",
            "hi",
            "मुद्रा योजना",
            "प्रधानमंत्री मुद्रा योजना में बिना गारंटी शिशु किशोर और तरुण प्लस लोन कितना मिलता है?",
            ["shishu", "kishor", "tarun", "collateral"],
        ),
        (
            "hg_mudra",
            "hinglish",
            "Mudra Loan",
            "Mudra loan Tarun Plus me 20 lakh tak bina collateral loan milta hai kya?",
            ["tarun", "20 lakh", "shishu", "collateral"],
        ),
        # PMAY-G
        (
            "en_pmayg_aid",
            "en",
            "PMAY-Gramin",
            "What unit assistance is provided in plain areas versus hilly states under PMAY-G and Awaas+ 2024?",
            ["1.20", "1.30", "awaas+", "2024-29", "mgnregs"],
        ),
        (
            "hi_pmayg",
            "hi",
            "प्रधानमंत्री आवास योजना ग्रामीण",
            "पीएम आवास योजना ग्रामीण में मैदानी और पहाड़ी क्षेत्रों के लिए कितनी सहायता राशि और मनरेगा मजदूरी मिलती है?",
            ["1.20", "1.30", "12,000", "mgnregs", "rural"],
        ),
        (
            "hg_pmayg",
            "hinglish",
            "PMAY-G",
            "PMAY-G me ghar banane ke liye 1.20 lakh aur shauchalay ke liye 12000 milte hain kya?",
            ["1.20", "12,000", "awaas", "toilet", "mgnregs"],
        ),
        # Sukanya Samriddhi Yojana
        (
            "en_ssy_rules",
            "en",
            "Sukanya Samriddhi Yojana",
            "What are the girl child age limit, minimum and maximum annual deposit, and current interest rate under Sukanya Samriddhi?",
            ["8.2", "ten years", "two hundred", "fifty thousand", "21"],
        ),
        (
            "hi_ssy_rate",
            "hi",
            "सुकन्या समृद्धि योजना",
            "सुकन्या समृद्धि योजना में लड़की की उम्र सीमा, जमा राशि और 8.2 प्रतिशत ब्याज दर क्या है?",
            ["8.2", "सुकन्या", "deposit", "ten years", "birth"],
        ),
        (
            "hg_ssy",
            "hinglish",
            "SSY",
            "Sukanya Samriddhi account me 18 saal ke baad padhai ke liye kitna paisa nikal sakte hain?",
            ["education", "fifty per cent", "eighteen", "withdrawal", "account"],
        ),
        # Ambiguous generic PMAY (must stay unfiltered = None filter)
        (
            "ambig_pmay_hi",
            "hi",
            "प्रधानमंत्री आवास योजना",
            "प्रधानमंत्री आवास योजना में ग्रामीण क्षेत्र में घर बनाने की सहायता कितनी है?",
            ["pmay-g", "1.20", "rural", "awaas"],
        ),
    ]

    results: list[dict[str, Any]] = []
    for qid, lang, raw_scheme, query_text, expected_terms in smoke_queries:
        canonical = canonicalize_scheme_name(raw_scheme)
        scheme_filter = retrieval_scheme_filter(raw_scheme)
        t0 = time.perf_counter()
        hits = hybrid.retrieve(RetrievalQuery(query=query_text, top_k=3, scheme_name=scheme_filter))
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        top_hits: list[dict[str, Any]] = []
        any_pdf_verified = False
        term_hit_in_top3 = False
        for idx, hit in enumerate(hits, start=1):
            pdf_ok, pdf_msg = _verify_chunk_against_pdf(
                entry_by_doc_id, raw_dir, hit.doc_id, hit.page_number, hit.text
            )
            if pdf_ok:
                any_pdf_verified = True
            combined_lower = hit.text.lower()
            if any(term.lower() in combined_lower for term in expected_terms):
                term_hit_in_top3 = True
            top_hits.append(
                {
                    "rank": idx,
                    "chunk_id": hit.chunk_id,
                    "doc_id": hit.doc_id,
                    "filename": hit.filename,
                    "page_number": hit.page_number,
                    "scheme_name": hit.scheme_name,
                    "citation": hit.source_citation,
                    "rrf_score": round(hit.score, 6),
                    "pdf_page_verified": pdf_ok,
                    "pdf_verify_note": pdf_msg,
                    "snippet": " ".join(hit.text.split())[:240],
                }
            )

        results.append(
            {
                "query_id": qid,
                "language": lang,
                "raw_scheme": raw_scheme,
                "canonical_tag": canonical,
                "applied_filter": scheme_filter,
                "query": query_text,
                "latency_ms": latency_ms,
                "hits_count": len(hits),
                "top3_keyword_relevance": term_hit_in_top3,
                "top3_pdf_provenance_verified": any_pdf_verified,
                "hits": top_hits,
            }
        )

    return {
        "index_consistency": parity,
        "ambiguity_checks": ambiguity_checks,
        "queries_run": len(results),
        "relevant_top3_count": sum(1 for r in results if r["top3_keyword_relevance"]),
        "provenance_verified_count": sum(1 for r in results if r["top3_pdf_provenance_verified"]),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build & verify Milestone 5 Official Knowledge Base"
    )
    parser.add_argument(
        "--stage", choices=["verify", "download", "index", "smoke", "all"], default="all"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_CORPUS_DIR)
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--bm25-path", type=Path, default=DEFAULT_BM25_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    manifest = load_corpus_manifest(args.manifest)

    if args.stage == "verify":
        statuses = verify_local_corpus(manifest, args.raw_dir)
        ok_cnt = sum(1 for s in statuses if s.exists and s.checksum_valid)
        print(json.dumps({"verified": ok_cnt, "total": len(statuses)}, indent=2))
        if ok_cnt != len(statuses):
            sys.exit(1)
        return

    if args.stage in ("download", "all"):
        dl_report = download_corpus(manifest, args.raw_dir)
        print("DOWNLOAD_REPORT:", json.dumps(dl_report), flush=True)
        if dl_report["failed"]:
            sys.exit(1)

    if args.stage in ("index", "all"):
        build_summary = build_persistent_indexes(
            manifest=manifest,
            raw_dir=args.raw_dir,
            chroma_dir=args.chroma_dir,
            bm25_path=args.bm25_path,
            collection_name=args.collection,
            device=args.device,
        )
        summary_path = args.bm25_path.parent / "kb_build_summary.json"
        summary_path.write_text(
            json.dumps(build_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("BUILD_SUMMARY:", json.dumps(build_summary, ensure_ascii=False), flush=True)
        if not build_summary["index_consistency"]["consistent"]:
            sys.exit(1)

    if args.stage in ("smoke", "all"):
        smoke_report = run_smoke_tests(
            manifest=manifest,
            raw_dir=args.raw_dir,
            chroma_dir=args.chroma_dir,
            bm25_path=args.bm25_path,
            collection_name=args.collection,
            device=args.device,
        )
        smoke_path = args.bm25_path.parent / "kb_smoke_results.json"
        smoke_path.write_text(
            json.dumps(smoke_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("SMOKE_REPORT:", json.dumps(smoke_report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
