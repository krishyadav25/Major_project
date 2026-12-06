"""Evaluation dataset serialization, manifest validation, and leakage-free splitting."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from app.core.config import ROOT_DIR
from app.evaluation.models import AnnotationStatus, EvaluationQuestion, EvaluationSplit
from app.ingestion.manifest import DEFAULT_MANIFEST_PATH, CorpusManifest, load_corpus_manifest

DEFAULT_EVAL_DIR: Path = ROOT_DIR / "data" / "evaluation"
DEFAULT_DATASET_PATH: Path = DEFAULT_EVAL_DIR / "evaluation_dataset.jsonl"
DEFAULT_DEV_PATH: Path = DEFAULT_EVAL_DIR / "eval_dev.jsonl"
DEFAULT_TEST_PATH: Path = DEFAULT_EVAL_DIR / "eval_test.jsonl"


def load_evaluation_dataset(path: Path = DEFAULT_DATASET_PATH) -> list[EvaluationQuestion]:
    """Load JSONL evaluation records cleanly."""
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset file not found: {path}")
    records: list[EvaluationQuestion] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            records.append(EvaluationQuestion.model_validate_json(stripped))
        except Exception as exc:
            raise ValueError(f"Invalid record at {path}:{line_no}: {exc}") from exc
    return records


def save_evaluation_dataset(records: list[EvaluationQuestion], path: Path) -> None:
    """Persist evaluation records deterministically as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [rec.model_dump_json() for rec in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def validate_no_family_leakage(records: list[EvaluationQuestion]) -> None:
    """Ensure every question family stays strictly in a single split (dev XOR test)."""
    splits_by_family: dict[str, set[EvaluationSplit]] = defaultdict(set)
    seen_ids: set[str] = set()
    for rec in records:
        if rec.question_id in seen_ids:
            raise ValueError(f"Duplicate question_id detected: {rec.question_id!r}")
        seen_ids.add(rec.question_id)
        splits_by_family[rec.family_id].add(rec.split)

    leaked = {fid: sp for fid, sp in splits_by_family.items() if len(sp) > 1}
    if leaked:
        raise ValueError(f"Dev/test split leakage across question families: {leaked}")


def validate_all_human_approved(
    records: list[EvaluationQuestion] | tuple[EvaluationQuestion, ...],
) -> None:
    """Block unapproved pending annotations from entering final benchmark runs silently."""
    pending = [
        rec.question_id
        for rec in records
        if rec.annotation_status != AnnotationStatus.HUMAN_APPROVED
    ]
    if pending:
        raise ValueError(
            "Human annotation approval required: found "
            f"{len(pending)} non-approved items (e.g. {pending[:3]}). "
            "Approve all items or pass explicit engineering override (allow_pending_annotations=True)."
        )


def validate_gold_evidence_against_manifest(
    records: list[EvaluationQuestion],
    manifest: CorpusManifest | None = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    *,
    raw_dir: Path | None = None,
) -> list[str]:
    """Verify every gold document ID, page number, and (when PDFs exist) span text.

    Raises ``ValueError`` on invalid/fabricated doc IDs, out-of-bounds pages, or
    missing verified verbatim spans when ``raw_dir`` is supplied.
    """
    loaded_manifest = manifest or load_corpus_manifest(manifest_path)
    doc_by_id = {doc.doc_id: doc for doc in loaded_manifest.documents}
    errors: list[str] = []

    pdf_cache: dict[str, list[str]] = {}
    if raw_dir is not None:
        import pymupdf

        from app.ingestion.cleaner import clean_page_text

        for doc_id, doc in doc_by_id.items():
            pdf_file = raw_dir / doc.local_relpath
            if pdf_file.is_file():
                pdf_doc = pymupdf.open(str(pdf_file))
                try:
                    pdf_cache[doc_id] = [
                        clean_page_text(pdf_doc[i].get_text("text")) for i in range(len(pdf_doc))
                    ]
                finally:
                    pdf_doc.close()

    for rec in records:
        if rec.corpus_answerable and not rec.gold_evidence_doc_ids:
            errors.append(f"{rec.question_id}: corpus_answerable question has no gold doc_ids.")

        for doc_id in rec.gold_evidence_doc_ids:
            if doc_id not in doc_by_id:
                errors.append(
                    f"{rec.question_id}: unknown/fabricated gold doc_id {doc_id!r} not in manifest."
                )

        if rec.gold_evidence_pages and len(rec.gold_evidence_pages) != len(
            rec.gold_evidence_doc_ids
        ):
            # Allow 1 doc -> multiple pages OR aligned lists
            pass

        # Validate every page number lies within the max page count of cited docs
        max_pages = max(
            (doc_by_id[did].page_count for did in rec.gold_evidence_doc_ids if did in doc_by_id),
            default=0,
        )
        for pno in rec.gold_evidence_pages:
            if pno < 1 or (max_pages > 0 and pno > max_pages):
                errors.append(
                    f"{rec.question_id}: page_number {pno} exceeds cited doc page_count ({max_pages})."
                )

        # Verify expected atomic claims reference valid doc IDs cleanly
        for claim in rec.expected_claims:
            for cdoc in claim.gold_doc_ids:
                if cdoc not in doc_by_id:
                    errors.append(
                        f"{rec.question_id} claim[{claim.claim_index}]: invalid gold_doc_id {cdoc!r}."
                    )

        # If raw PDFs are available on disk, verify every verbatim span appears on cited pages
        if raw_dir is not None and rec.gold_evidence_spans:
            cited_pages_text = " ".join(
                " ".join(pdf_cache[did][pno - 1].split())
                for did in rec.gold_evidence_doc_ids
                if did in pdf_cache
                for pno in rec.gold_evidence_pages
                if 1 <= pno <= len(pdf_cache[did])
            ).lower()
            for span in rec.gold_evidence_spans:
                norm_span = " ".join(span.split()).lower()
                if norm_span not in cited_pages_text:
                    errors.append(
                        f"{rec.question_id}: gold_evidence_span not found on cited PDF pages: {span[:80]!r}"
                    )

    if errors:
        raise ValueError(
            f"Gold evidence validation failed ({len(errors)} issues): " + "; ".join(errors[:5])
        )
    return errors


def assign_deterministic_family_split(
    records: list[EvaluationQuestion],
    *,
    dev_ratio: float = 0.30,
    seed: int = 42,
) -> tuple[list[EvaluationQuestion], list[EvaluationQuestion], list[EvaluationQuestion]]:
    """Deterministically assign dev vs. held-out test splits grouped strictly by ``family_id``.

    Stratifies families by ``(scheme_id, category)`` before selecting ~``dev_ratio``
    of families per stratum so translations/paraphrases never cross splits.
    """
    if not 0.0 < dev_ratio < 1.0:
        raise ValueError(f"dev_ratio must be strictly inside (0, 1), got {dev_ratio}")

    rng = random.Random(seed)
    families: dict[str, list[EvaluationQuestion]] = defaultdict(list)
    for rec in records:
        families[rec.family_id].append(rec)

    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for fid in sorted(families):
        rep = families[fid][0]
        strata[(rep.scheme_id, rep.category.value)].append(fid)

    # Sort strata cleanly and allocate target count across schemes/categories evenly
    all_family_ids = sorted(families.keys())
    target_dev_families = max(1, round(len(all_family_ids) * dev_ratio))

    by_scheme: dict[str, list[str]] = defaultdict(list)
    for fid in all_family_ids:
        by_scheme[families[fid][0].scheme_id].append(fid)

    dev_fids: set[str] = set()
    scheme_names = sorted(by_scheme.keys())
    per_scheme_target = max(1, target_dev_families // max(len(scheme_names), 1))

    for scheme in scheme_names:
        fids_in_scheme = sorted(by_scheme[scheme])
        rng.shuffle(fids_in_scheme)
        # Ensure category diversity first cleanly across the scheme
        seen_cats: set[str] = set()
        picked: list[str] = []
        for fid in fids_in_scheme:
            cat = families[fid][0].category.value
            if cat not in seen_cats and len(picked) < per_scheme_target:
                picked.append(fid)
                seen_cats.add(cat)
        for fid in fids_in_scheme:
            if len(picked) >= per_scheme_target:
                break
            if fid not in picked:
                picked.append(fid)
        dev_fids.update(picked)

    # Adjust exact family count to match target_dev_families cleanly
    remaining_pool = [f for f in all_family_ids if f not in dev_fids]
    rng.shuffle(remaining_pool)
    while len(dev_fids) < target_dev_families and remaining_pool:
        dev_fids.add(remaining_pool.pop())

    updated: list[EvaluationQuestion] = []
    dev_list: list[EvaluationQuestion] = []
    test_list: list[EvaluationQuestion] = []
    for rec in records:
        split = EvaluationSplit.DEV if rec.family_id in dev_fids else EvaluationSplit.TEST
        new_rec = rec.model_copy(update={"split": split})
        updated.append(new_rec)
        if split == EvaluationSplit.DEV:
            dev_list.append(new_rec)
        else:
            test_list.append(new_rec)

    validate_no_family_leakage(updated)
    return updated, dev_list, test_list


def dataset_summary(records: list[EvaluationQuestion]) -> dict[str, object]:
    """Compute summary counts by split, language, scheme, category, and annotation."""
    by_split: dict[str, int] = defaultdict(int)
    by_lang: dict[str, int] = defaultdict(int)
    by_scheme: dict[str, int] = defaultdict(int)
    by_cat: dict[str, int] = defaultdict(int)
    by_annot: dict[str, int] = defaultdict(int)
    for r in records:
        by_split[r.split.value] += 1
        by_lang[r.language] += 1
        by_scheme[r.scheme_id] += 1
        by_cat[r.category.value] += 1
        by_annot[r.annotation_status.value] += 1
    return {
        "total": len(records),
        "families": len({r.family_id for r in records}),
        "by_split": dict(sorted(by_split.items())),
        "by_language": dict(sorted(by_lang.items())),
        "by_scheme": dict(sorted(by_scheme.items())),
        "by_category": dict(sorted(by_cat.items())),
        "by_annotation_status": dict(sorted(by_annot.items())),
    }
