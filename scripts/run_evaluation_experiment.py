"""CLI orchestrator for Milestone 9A offline dry-run, DEV calibration, ablations, and TEST evaluation.

Supports three LLM backends:
- ``mock``: 100% offline deterministic synthetic execution for CI and pipeline verification.
- ``ollama``: Local Ollama HTTP inference (``qwen2.5:3b-instruct`` / ``qwen2.5:7b-instruct``).
- ``hf``: HuggingFace Transformers GPU inference (``Qwen/Qwen2.5-7B-Instruct`` on Kaggle).

Strict research hygiene:
- Calibration runs ONLY on ``eval_dev.jsonl`` (enforced by ``calibrate_threshold_on_dev``).
- Budget-matched System C derives ``(top_k, max_context_tokens)`` solely from System D DEV runs.
- Per-question JSONL checkpointing supports safe crash/timeout resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import ROOT_DIR, settings
from app.evaluation.ablations import (
    DEFAULT_THRESHOLD_CANDIDATES,
    STANDARD_ABLATIONS,
    AblationConfig,
    build_threshold_ablation_configs,
)
from app.evaluation.baselines import (
    AdaptedReasoningRAGRunner,
    BudgetMatchedHybridRAGRunner,
    HybridRAGRunner,
    VanillaDenseRAGRunner,
)
from app.evaluation.cache import CachedLLMClient, ExactRequestInferenceCache
from app.evaluation.calibration import CalibrationReport, calibrate_threshold_on_dev
from app.evaluation.dataset import (
    DEFAULT_DEV_PATH,
    DEFAULT_TEST_PATH,
    load_evaluation_dataset,
    validate_all_human_approved,
    validate_gold_evidence_against_manifest,
    validate_no_family_leakage,
)
from app.evaluation.hf_llm_client import (
    DEFAULT_HF_MODEL_ID,
    HF_MODEL_LICENSE_INFO,
    HuggingFaceTransformersClient,
    detect_gpu_profile,
)
from app.evaluation.metrics import paired_bootstrap_ci
from app.evaluation.models import EvaluationQuestion, EvaluationSplit, QuestionRunResult
from app.evaluation.runner import ExperimentExecutor
from app.ingestion.manifest import DEFAULT_MANIFEST_PATH, CorpusManifest, load_corpus_manifest
from app.ingestion.models import ChunkMetadata, TextChunk
from app.reasoning.ollama_client import (
    DEFAULT_OLLAMA_MODEL,
    BaseLLMClient,
    LLMGenerationResult,
    OllamaClient,
)
from app.retrieval.dense import ChromaDenseRetriever
from app.retrieval.embeddings import BGEEmbedder, FakeDeterministicEmbedder
from app.retrieval.pipeline import HybridRetriever
from app.retrieval.sparse import BM25Retriever

PROMPT_VERSIONS: dict[str, str] = {
    "decomposition": settings.decomposition_prompt_version,
    "verification": settings.verification_prompt_version,
    "generation": settings.generation_prompt_version,
}


class DeterministicMockEvalLLMClient(BaseLLMClient):
    """Schema-compliant offline LLM client for ``--stage dry_run`` / ``--backend mock``."""

    def __init__(
        self,
        questions: list[EvaluationQuestion] | None = None,
        model_name: str = "mock-qwen2.5-eval",
    ) -> None:
        self._model_name = model_name
        self._by_text: dict[str, EvaluationQuestion] = {
            q.original_question.strip(): q for q in (questions or [])
        }
        self._last_question_id: str | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _find_question_in_prompt(self, prompt: str) -> EvaluationQuestion | None:
        for text, q in self._by_text.items():
            if text in prompt:
                self._last_question_id = q.question_id
                return q
        return None

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        json_mode: bool = True,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> LLMGenerationResult:
        del system_prompt, json_mode, json_schema, temperature, kwargs
        matched_q = self._find_question_in_prompt(prompt)

        # 1) Grounded Answer Generation prompt
        if "<<<VERIFIED_FACTS>>>" in prompt:
            lang = "en"
            for line in prompt.splitlines():
                if line.startswith("Target response language:"):
                    lang = line.split(":", 1)[1].strip().lower()
                    break

            facts_block = ""
            if "<<<VERIFIED_FACTS>>>" in prompt and "<<<END_VERIFIED_FACTS>>>" in prompt:
                facts_block = prompt.split("<<<VERIFIED_FACTS>>>", 1)[1].split(
                    "<<<END_VERIFIED_FACTS>>>", 1
                )[0]
            cit_ids: list[str] = []
            supporting_texts: list[str] = []
            for line in facts_block.splitlines():
                s = line.strip()
                if s.startswith("[CIT-"):
                    cid = s[1 : s.find("]")]
                    cit_ids.append(cid)
                elif s.startswith("Supporting Text:"):
                    supporting_texts.append(s.split("Supporting Text:", 1)[1].strip())

            first_cit = cit_ids[0] if cit_ids else ""
            raw_quote = supporting_texts[0] if supporting_texts else "official scheme rule"
            snippet = raw_quote if len(raw_quote) <= 240 else raw_quote[:240].rsplit(" ", 1)[0]
            if lang == "hi":
                if first_cit:
                    ans = (
                        f"आधिकारिक दस्तावेज़ [{first_cit}] के अनुसार सत्यापित जानकारी उपलब्ध है: {snippet}।"
                    )
                    stmt = "आधिकारिक दस्तावेज़ के अनुसार सत्यापित नियम लागू होते हैं।"
                else:
                    ans = "आधिकारिक दस्तावेज़ों में पर्याप्त सत्यापित जानकारी उपलब्ध नहीं है।"
                    stmt = ans
            elif lang == "hinglish":
                if first_cit:
                    ans = f"Official document [{first_cit}] ke hisaab se verified rule yeh hai: {snippet}."
                    stmt = f"Official rule document [{first_cit}] me verify hota hai."
                else:
                    ans = "Official documents me is sawal ka verified evidence uplabdh nahi hai."
                    stmt = ans
            else:
                if first_cit:
                    ans = f"Based on the official record [{first_cit}], {snippet}."
                    stmt = f"Official record states: {snippet}."
                else:
                    ans = "Insufficient verified official evidence is available for this question."
                    stmt = ans

            payload = {
                "answer_text": ans,
                "assertions": (
                    [{"statement": stmt, "citation_ids": [first_cit]}] if first_cit else []
                ),
                "unresolved_note": "",
            }
            return LLMGenerationResult(
                text=json.dumps(payload, ensure_ascii=False),
                model=self._model_name,
                latency_ms=1.2,
                raw_envelope={"prompt_eval_count": 220, "eval_count": 48, "peak_gpu_mb": 0.0},
            )

        # 2) Claim Verification prompt
        if "<<<UNTRUSTED_DOCUMENT_PASSAGE>>>" in prompt:
            passage = ""
            if "<<<END_UNTRUSTED_DOCUMENT_PASSAGE>>>" in prompt:
                passage = (
                    prompt.split("<<<UNTRUSTED_DOCUMENT_PASSAGE>>>", 1)[1]
                    .split("<<<END_UNTRUSTED_DOCUMENT_PASSAGE>>>", 1)[0]
                    .strip()
                )
            claim_txt = ""
            if "<<<CLAIM_TEXT>>>" in prompt and "<<<END_CLAIM_TEXT>>>" in prompt:
                claim_txt = (
                    prompt.split("<<<CLAIM_TEXT>>>", 1)[1]
                    .split("<<<END_CLAIM_TEXT>>>", 1)[0]
                    .strip()
                )

            p_words = set(passage.lower().split())
            c_words = {w.strip(".,?!:;()") for w in claim_txt.lower().split() if len(w) > 3}
            overlap = len(p_words & c_words)
            if not passage or overlap == 0:
                payload = {
                    "label": "neutral",
                    "confidence": 0.25,
                    "cited_span": "",
                    "reasoning": "Passage lacks explicit textual evidence confirming this claim.",
                }
            else:
                verbatim = passage[: min(len(passage), 160)]
                conf = 0.85 if overlap >= 2 else 0.55
                payload = {
                    "label": "supports",
                    "confidence": conf,
                    "cited_span": verbatim,
                    "reasoning": "Verbatim passage text addresses key terms in the claim.",
                }
            return LLMGenerationResult(
                text=json.dumps(payload, ensure_ascii=False),
                model=self._model_name,
                latency_ms=1.0,
                raw_envelope={"prompt_eval_count": 180, "eval_count": 48, "peak_gpu_mb": 0.0},
            )

        # 3) Targeted retrieval query refinement prompt
        if "<<<TARGET_CLAIM>>>" in prompt:
            payload = {
                "reformulated_query": "official scheme benefit eligibility exclusion criteria helpline",
            }
            return LLMGenerationResult(
                text=json.dumps(payload, ensure_ascii=False),
                model=self._model_name,
                latency_ms=0.8,
                raw_envelope={"prompt_eval_count": 90, "eval_count": 24, "peak_gpu_mb": 0.0},
            )

        # 4) Claim Decomposition prompt (default structured handler)
        q_obj = matched_q
        if q_obj and q_obj.expected_claims:
            claims_payload = [
                {
                    "claim_type": (
                        "missing_info"
                        if c.claim_type == "missing_info"
                        else ("verification" if c.claim_type == "verification" else "factual")
                    ),
                    "importance": c.importance,
                    "text": c.text,
                    "original_text": c.text,
                    "search_query": (
                        None
                        if c.claim_type == "missing_info"
                        else f"{q_obj.scheme_id} {c.text[:90]}"
                    ),
                    "scheme_name": q_obj.scheme_id,
                    "source_phrase": (
                        None if c.claim_type == "missing_info" else q_obj.original_question[:80]
                    ),
                }
                for c in q_obj.expected_claims
            ]
        else:
            claims_payload = [
                {
                    "claim_type": "factual",
                    "importance": "core",
                    "text": "Verify requested government scheme benefit or eligibility detail.",
                    "original_text": "Verify requested detail.",
                    "search_query": "official scheme benefit eligibility criteria",
                    "scheme_name": q_obj.scheme_id if q_obj else None,
                    "source_phrase": (q_obj.original_question[:80] if q_obj else "scheme question"),
                }
            ]
        payload = {
            "language": q_obj.language if q_obj else "en",
            "claims": claims_payload,
        }
        return LLMGenerationResult(
            text=json.dumps(payload, ensure_ascii=False),
            model=self._model_name,
            latency_ms=1.5,
            raw_envelope={"prompt_eval_count": 140, "eval_count": 75, "peak_gpu_mb": 0.0},
        )


def build_mock_inmemory_retriever(
    questions: list[EvaluationQuestion],
    manifest: CorpusManifest,
) -> HybridRetriever:
    """Create a zero-network deterministic hybrid index from gold dataset evidence spans."""
    doc_lookup = {d.doc_id: d for d in manifest.documents}
    chunks: list[TextChunk] = []
    seen_ids: set[str] = set()

    for q in questions:
        for idx, doc_id in enumerate(q.gold_evidence_doc_ids):
            page = (
                q.gold_evidence_pages[idx]
                if idx < len(q.gold_evidence_pages)
                else (q.gold_evidence_pages[0] if q.gold_evidence_pages else 1)
            )
            span = (
                q.gold_evidence_spans[idx]
                if idx < len(q.gold_evidence_spans)
                else (q.gold_evidence_spans[0] if q.gold_evidence_spans else q.expected_answer)
            )
            cid = f"mock__{doc_id}__p{page}__{idx}"
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            doc_meta = doc_lookup.get(doc_id)
            chunk_text = f"{q.scheme_id}: {span}. {q.expected_answer}"
            chunks.append(
                TextChunk(
                    text=chunk_text,
                    metadata=ChunkMetadata(
                        chunk_id=cid,
                        doc_id=doc_id,
                        filename=doc_meta.filename if doc_meta else f"{doc_id}.pdf",
                        page_number=page,
                        chunk_index=idx,
                        char_count=len(chunk_text),
                        scheme_name=doc_meta.scheme_id if doc_meta else q.scheme_id,
                    ),
                )
            )

    embedder = FakeDeterministicEmbedder(dimension=64)
    dense = ChromaDenseRetriever(
        embedder=embedder, persist_directory=None, collection_name="mock_eval"
    )
    dense.index_chunks(chunks)
    bm25 = BM25Retriever()
    bm25.index_chunks(chunks)
    return HybridRetriever(dense_retriever=dense, sparse_retriever=bm25)


def load_real_retriever(args: argparse.Namespace) -> HybridRetriever:
    """Load persistent ChromaDB + BGE-M3 dense retriever and BM25 sparse retriever."""
    embedder = BGEEmbedder(
        model_name=settings.embedding_model,
        device=args.embedding_device,
        revision=getattr(args, "embedding_revision", None),
        enforce_revision=True,
    )
    dense = ChromaDenseRetriever(
        embedder=embedder,
        persist_directory=args.chroma_dir,
        collection_name=args.collection_name,
    )
    bm25 = BM25Retriever.from_json(args.bm25_path)
    return HybridRetriever(dense_retriever=dense, sparse_retriever=bm25)


def build_llm_client(
    args: argparse.Namespace,
    all_questions: list[EvaluationQuestion],
) -> tuple[BaseLLMClient, str, str]:
    """Instantiate configured LLM client, returning ``(client, revision, quantization)``."""
    if args.backend == "mock" or args.stage == "dry_run":
        return (
            DeterministicMockEvalLLMClient(questions=all_questions, model_name=args.model),
            "mock-v1",
            "none",
        )
    if args.backend == "ollama":
        client = OllamaClient(
            model_name=args.model,
            base_url=args.ollama_url,
            timeout_seconds=args.timeout_seconds,
            temperature=0.0,
            num_ctx=args.num_ctx,
            num_predict=args.num_predict,
        )
        return client, "ollama-local", "Q4_K_M"
    if args.backend == "hf":
        client = HuggingFaceTransformersClient(
            model_name=args.model,
            revision=getattr(args, "model_revision", None) or "main",
            quantization=args.quantization,
            temperature=0.0,
            num_ctx=args.num_ctx,
            num_predict=args.num_predict,
        )
        return client, client.revision, args.quantization
    raise ValueError(f"Unsupported backend: {args.backend}")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _detect_git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT_DIR), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def load_and_verify_frozen_config(
    config_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Load a frozen experiment JSON config and verify hashes/prompts strictly."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    cfg_prompts = cfg.get("prompt_versions", {})
    for key, val in cfg_prompts.items():
        if PROMPT_VERSIONS.get(key) != val:
            raise ValueError(
                f"Frozen config prompt mismatch for {key!r}: expected {val!r}, "
                f"runtime has {PROMPT_VERSIONS.get(key)!r}."
            )

    expected_hashes: dict[str, str] = cfg.get("dataset_and_manifest_sha256", {})
    path_overrides: dict[str, Path] = {
        "data/corpus_manifest.json": args.manifest_path,
        "data/evaluation/eval_dev.jsonl": args.dev_path,
        "data/evaluation/eval_test.jsonl": args.test_path,
    }
    for rel_path, expected_sha in expected_hashes.items():
        target = path_overrides.get(rel_path, ROOT_DIR / rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"Frozen config artifact missing: {target}")
        actual_sha = _sha256_file(target)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}. "
                "Update dataset hashes only after human sign-off."
            )
    return cfg


def run_dev_calibration(
    *,
    executor: ExperimentExecutor,
    retriever: HybridRetriever,
    llm_client: BaseLLMClient,
    manifest: CorpusManifest,
    dev_questions: list[EvaluationQuestion],
    resume: bool = True,
    allow_pending_annotations: bool = False,
) -> tuple[CalibrationReport, tuple[int, int]]:
    """Run threshold sweep STRICTLY on DEV questions and derive System C matched budget."""
    results_by_tau: dict[float, list[QuestionRunResult]] = {}
    configs = build_threshold_ablation_configs(DEFAULT_THRESHOLD_CANDIDATES)
    best_dev_results: list[QuestionRunResult] = []

    for cfg in configs:
        runner = AdaptedReasoningRAGRunner(
            hybrid_retriever=retriever,
            llm_client=llm_client,
            manifest=manifest,
            ablation=cfg,
            decomposition_prompt_version=PROMPT_VERSIONS["decomposition"],
            verification_prompt_version=PROMPT_VERSIONS["verification"],
            generation_prompt_version=PROMPT_VERSIONS["generation"],
        )
        exp_manifest, _ = executor.run_experiment(
            run_id=f"dev_calibration_{cfg.name}",
            runner=runner,
            questions=dev_questions,
            split=EvaluationSplit.DEV,
            resume=resume,
            require_human_approved=not allow_pending_annotations and not executor.is_mocked_dry_run,
            retrieval_top_k=cfg.top_k,
            confidence_threshold=cfg.confidence_threshold,
        )
        results_by_tau[cfg.confidence_threshold] = exp_manifest.results
        if abs(cfg.confidence_threshold - 0.6) < 1e-6:
            best_dev_results = exp_manifest.results

    report = calibrate_threshold_on_dev(dev_questions, results_by_tau)
    matched_source = results_by_tau.get(report.selected_threshold, best_dev_results)
    matched_k, matched_tokens = BudgetMatchedHybridRAGRunner.compute_matched_budget(matched_source)
    raw_mean_chunks = (
        round(sum(r.unique_evidence_chunks for r in matched_source) / len(matched_source), 3)
        if matched_source
        else 0.0
    )
    raw_mean_tokens = (
        round(sum(r.retrieved_tokens for r in matched_source) / len(matched_source), 2)
        if matched_source
        else 0.0
    )

    out_path = executor.output_dir / "calibration_report.json"
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    budget_path = executor.output_dir / "matched_budget.json"
    budget_path.write_text(
        json.dumps(
            {
                "derived_on_split": "dev",
                "selected_threshold": report.selected_threshold,
                "empirical_dev_mean_chunks": raw_mean_chunks,
                "empirical_dev_mean_tokens": raw_mean_tokens,
                "matched_top_k": matched_k,
                "matched_max_context_tokens": matched_tokens,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return report, (matched_k, matched_tokens)


def run_ablation_suite(
    *,
    executor: ExperimentExecutor,
    retriever: HybridRetriever,
    llm_client: BaseLLMClient,
    manifest: CorpusManifest,
    questions: list[EvaluationQuestion],
    split: EvaluationSplit,
    selected_threshold: float,
    ablation_filter: str = "all",
    resume: bool = True,
    allow_pending_annotations: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run controlled structural ablations of System D cleanly."""
    targets = (
        list(STANDARD_ABLATIONS.values())
        if ablation_filter == "all"
        else [STANDARD_ABLATIONS[ablation_filter]]
    )
    summaries: dict[str, dict[str, Any]] = {}
    for cfg in targets:
        frozen_cfg = AblationConfig(
            **{**cfg.model_dump(), "confidence_threshold": selected_threshold}
        )
        runner = AdaptedReasoningRAGRunner(
            hybrid_retriever=retriever,
            llm_client=llm_client,
            manifest=manifest,
            ablation=frozen_cfg,
            decomposition_prompt_version=PROMPT_VERSIONS["decomposition"],
            verification_prompt_version=PROMPT_VERSIONS["verification"],
            generation_prompt_version=PROMPT_VERSIONS["generation"],
        )
        _, metrics = executor.run_experiment(
            run_id=f"{split.value}_ablation_{frozen_cfg.name}",
            runner=runner,
            questions=questions,
            split=split,
            resume=resume,
            require_human_approved=not allow_pending_annotations and not executor.is_mocked_dry_run,
            retrieval_top_k=frozen_cfg.top_k,
            confidence_threshold=selected_threshold,
        )
        summaries[frozen_cfg.name] = metrics
    return summaries


def run_systems_comparison(
    *,
    executor: ExperimentExecutor,
    retriever: HybridRetriever,
    llm_client: BaseLLMClient,
    manifest: CorpusManifest,
    questions: list[EvaluationQuestion],
    split: EvaluationSplit,
    selected_threshold: float,
    matched_k: int,
    matched_tokens: int,
    system_filter: str = "all",
    n_bootstrap: int = 500,
    resume: bool = True,
    allow_pending_annotations: bool = False,
) -> dict[str, Any]:
    """Run Systems A, B, C, and D cleanly with frozen threshold and matched budget."""
    full_cfg = STANDARD_ABLATIONS["full"].model_copy(
        update={"confidence_threshold": selected_threshold}
    )
    gen_ver = PROMPT_VERSIONS["generation"]
    runners: dict[str, Any] = {
        "A": VanillaDenseRAGRunner(
            dense_retriever=retriever.dense_retriever,
            llm_client=llm_client,
            manifest=manifest,
            top_k=5,
            generation_prompt_version=gen_ver,
        ),
        "B": HybridRAGRunner(
            hybrid_retriever=retriever,
            llm_client=llm_client,
            manifest=manifest,
            top_k=5,
            generation_prompt_version=gen_ver,
        ),
        "C": BudgetMatchedHybridRAGRunner(
            hybrid_retriever=retriever,
            llm_client=llm_client,
            manifest=manifest,
            top_k=matched_k,
            max_context_tokens=matched_tokens,
            generation_prompt_version=gen_ver,
        ),
        "D": AdaptedReasoningRAGRunner(
            hybrid_retriever=retriever,
            llm_client=llm_client,
            manifest=manifest,
            ablation=full_cfg,
            decomposition_prompt_version=PROMPT_VERSIONS["decomposition"],
            verification_prompt_version=PROMPT_VERSIONS["verification"],
            generation_prompt_version=PROMPT_VERSIONS["generation"],
        ),
    }

    keys = ["A", "B", "C", "D"] if system_filter == "all" else [system_filter]
    manifests: dict[str, Any] = {}
    metrics_by_sys: dict[str, Any] = {}

    for key in keys:
        runner = runners[key]
        run_id = f"{split.value}_{runner.system_name}"
        budget = (
            {"matched_k": matched_k, "matched_max_context_tokens": matched_tokens}
            if key == "C"
            else {"top_k": getattr(runner, "top_k", 3)}
        )
        m, metrics = executor.run_experiment(
            run_id=run_id,
            runner=runner,
            questions=questions,
            split=split,
            resume=resume,
            require_human_approved=not allow_pending_annotations and not executor.is_mocked_dry_run,
            retrieval_top_k=matched_k if key == "C" else (3 if key == "D" else 5),
            confidence_threshold=selected_threshold,
            budget_config=budget,
        )
        manifests[key] = m
        metrics_by_sys[runner.system_name] = metrics

    ci_report: dict[str, Any] = {}
    if "D" in manifests:
        res_d = manifests["D"].results
        for base_key in ("A", "B", "C"):
            if base_key in manifests:
                base_name = manifests[base_key].system_name
                ci_report[f"D_vs_{base_name}"] = {
                    "lexical_answer_f1": paired_bootstrap_ci(
                        questions,
                        manifests[base_key].results,
                        res_d,
                        metric_group="answer",
                        metric_name="lexical_answer_f1",
                        n_bootstrap=n_bootstrap,
                        seed=executor.seed,
                        cluster_by_family=True,
                    ),
                    "faithfulness": paired_bootstrap_ci(
                        questions,
                        manifests[base_key].results,
                        res_d,
                        metric_group="answer",
                        metric_name="faithfulness",
                        n_bootstrap=n_bootstrap,
                        seed=executor.seed,
                        cluster_by_family=True,
                    ),
                    "abstention_f1": paired_bootstrap_ci(
                        questions,
                        manifests[base_key].results,
                        res_d,
                        metric_group="abstention",
                        metric_name="abstention_f1",
                        n_bootstrap=n_bootstrap,
                        seed=executor.seed,
                        cluster_by_family=True,
                    ),
                }
        (executor.output_dir / "paired_bootstrap_cis.json").write_text(
            json.dumps(ci_report, indent=2), encoding="utf-8"
        )

    return {"metrics": metrics_by_sys, "paired_bootstrap_cis": ci_report}


def run_gpu_smoke_stage(
    *,
    output_dir: Path,
    retriever: HybridRetriever,
    llm_client: BaseLLMClient,
    manifest: CorpusManifest,
    dev_questions: list[EvaluationQuestion],
    smoke_limit: int = 2,
) -> dict[str, Any]:
    """Verify real model loading, retrieval, inference, and VRAM without running held-out TEST."""
    from dataclasses import asdict

    smoke_qs = [q for q in dev_questions if q.split == EvaluationSplit.DEV][: max(1, smoke_limit)]
    if not smoke_qs:
        raise ValueError("GPU smoke stage requires at least 1 DEV question.")

    runner = AdaptedReasoningRAGRunner(
        hybrid_retriever=retriever,
        llm_client=llm_client,
        manifest=manifest,
        decomposition_prompt_version=PROMPT_VERSIONS["decomposition"],
        verification_prompt_version=PROMPT_VERSIONS["verification"],
        generation_prompt_version=PROMPT_VERSIONS["generation"],
    )
    smoke_results: list[dict[str, Any]] = []
    for q in smoke_qs:
        res = runner.evaluate_question(q)
        smoke_results.append(
            {
                "question_id": res.question_id,
                "language": res.language,
                "scheme_id": res.scheme_id,
                "retrieved_doc_ids": res.retrieved_doc_ids,
                "retrieved_pages": res.retrieved_pages,
                "cited_doc_ids": res.cited_doc_ids,
                "cited_pages": res.cited_pages,
                "llm_calls": res.llm_calls,
                "actual_inference_calls": res.actual_inference_calls,
                "cache_hits": res.cache_hits,
                "cache_misses": res.cache_misses,
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "llm_latency_ms": res.llm_latency_ms,
                "actual_inference_latency_ms": res.actual_inference_latency_ms,
                "e2e_latency_ms": res.e2e_latency_ms,
                "peak_gpu_mb": res.peak_gpu_mb,
                "generation_path": res.generation_path,
                "generation_used_fallback": res.generation_used_fallback,
                "llm_draft_validation_passed": res.llm_draft_validation_passed,
                "response_status": res.response_status,
                "evidence_sufficiency": res.evidence_sufficiency,
                "error": res.error,
            }
        )

    gpu_info: dict[str, Any]
    try:
        gpu_info = asdict(detect_gpu_profile())
    except ImportError:
        gpu_info = {"cuda_available": False, "device_name": "unknown"}

    payload = {
        "stage": "gpu_smoke",
        "held_out_test_touched": False,
        "model_name": llm_client.model_name,
        "prompt_versions": dict(PROMPT_VERSIONS),
        "gpu_profile": gpu_info,
        "dense_index_count": retriever.dense_retriever.count(),
        "bm25_index_count": retriever.sparse_retriever.count(),
        "smoke_question_count": len(smoke_results),
        "samples": smoke_results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "gpu_smoke_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 9A/9B Evaluation Orchestrator")
    parser.add_argument(
        "--stage",
        choices=[
            "dry_run",
            "gpu_smoke",
            "calibrate_dev",
            "run_baselines",
            "run_ablations",
            "run_test",
            "all",
        ],
        default="dry_run",
    )
    parser.add_argument("--backend", choices=["mock", "ollama", "hf"], default="mock")
    parser.add_argument("--model", default=None, help="Override LLM model tag / HF repo ID")
    parser.add_argument(
        "--quantization",
        choices=["auto", "4bit", "8bit", "fp16", "bf16", "fp32"],
        default="auto",
    )
    parser.add_argument("--embedding-device", default=settings.embedding_device)
    parser.add_argument("--ollama-url", default=settings.ollama_base_url)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=1024)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument("--dev-path", type=Path, default=DEFAULT_DEV_PATH)
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument(
        "--chroma-dir", type=Path, default=ROOT_DIR / "data" / "processed" / "chroma_db"
    )
    parser.add_argument("--collection-name", default=settings.chroma_collection_name)
    parser.add_argument(
        "--bm25-path", type=Path, default=ROOT_DIR / "data" / "processed" / "bm25_index.json"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "data" / "processed" / "eval_runs",
    )
    parser.add_argument("--system", choices=["all", "A", "B", "C", "D"], default="all")
    parser.add_argument("--ablation", default="all")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional frozen experiment JSON config to validate hashes and apply frozen threshold/budget.",
    )
    parser.add_argument(
        "--model-revision",
        default=None,
        help="Optional HuggingFace revision/commit SHA to pin when backend=hf.",
    )
    parser.add_argument(
        "--embedding-revision",
        default=None,
        help="Optional HuggingFace revision/commit SHA to pin for BGE-M3.",
    )
    parser.add_argument("--no-resume", action="store_true", help="Restart checkpoints cleanly")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable the persistent split-isolated exact-request deterministic inference cache.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional root directory for split-isolated deterministic inference caches.",
    )
    parser.add_argument(
        "--allow-pending-annotations",
        action="store_true",
        help="Explicit opt-in required to run non-dry-run stages on pending_human_review items.",
    )
    return parser.parse_args(argv)


def _wrap_split_cached_client(
    base_client: BaseLLMClient,
    *,
    args: argparse.Namespace,
    split: EvaluationSplit,
    model_rev: str,
    quant_label: str,
) -> BaseLLMClient:
    """Wrap ``base_client`` in a strict split-isolated deterministic inference cache."""
    if getattr(args, "no_cache", False):
        return base_client
    cache_root = (
        args.cache_dir if args.cache_dir is not None else (args.output_dir / "inference_cache")
    )
    split_cache = ExactRequestInferenceCache(cache_dir=cache_root, split=split)
    return CachedLLMClient(
        base_client,
        cache=split_cache,
        backend=args.backend,
        model_revision=model_rev,
        quantization=quant_label,
        seed=args.seed,
        execution_settings={
            "prompt_versions": dict(PROMPT_VERSIONS),
        },
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    frozen_cfg: dict[str, Any] | None = None
    if args.config is not None:
        frozen_cfg = load_and_verify_frozen_config(args.config, args)
        llm_cfg = frozen_cfg.get("models", {}).get("llm", {})
        emb_cfg = frozen_cfg.get("models", {}).get("embedding", {})
        if args.model is None and llm_cfg.get("model_id") and args.backend == "hf":
            args.model = str(llm_cfg["model_id"])
        if args.model_revision is None and llm_cfg.get("revision"):
            args.model_revision = str(llm_cfg["revision"])
        if args.embedding_revision is None and emb_cfg.get("revision"):
            args.embedding_revision = str(emb_cfg["revision"])

    if args.model is None:
        if args.backend == "hf":
            args.model = DEFAULT_HF_MODEL_ID
        elif args.backend == "ollama":
            args.model = DEFAULT_OLLAMA_MODEL
        else:
            args.model = "mock-qwen2.5-eval"

    dev_qs = load_evaluation_dataset(args.dev_path)
    test_qs = load_evaluation_dataset(args.test_path)
    validate_no_family_leakage([*dev_qs, *test_qs])

    manifest = load_corpus_manifest(args.manifest_path)
    manifest_errors = validate_gold_evidence_against_manifest(
        [*dev_qs, *test_qs], manifest=manifest
    )
    if manifest_errors:
        raise ValueError(f"Evaluation dataset failed manifest checks: {manifest_errors[:3]}")

    if args.max_questions is not None:
        dev_qs = dev_qs[: args.max_questions]
        test_qs = test_qs[: args.max_questions]

    all_qs = [*dev_qs, *test_qs]
    llm_client, model_rev, quant_label = build_llm_client(args, all_qs)
    is_dry_run = args.stage == "dry_run" or args.backend == "mock"
    if not is_dry_run and args.stage != "gpu_smoke" and not args.allow_pending_annotations:
        validate_all_human_approved(all_qs)

    retriever = (
        build_mock_inmemory_retriever(all_qs, manifest) if is_dry_run else load_real_retriever(args)
    )

    if args.stage == "gpu_smoke":
        smoke_client = _wrap_split_cached_client(
            llm_client,
            args=args,
            split=EvaluationSplit.DEV,
            model_rev=model_rev,
            quant_label=quant_label,
        )
        smoke_payload = run_gpu_smoke_stage(
            output_dir=args.output_dir,
            retriever=retriever,
            llm_client=smoke_client,
            manifest=manifest,
            dev_questions=dev_qs,
            smoke_limit=args.max_questions or 2,
        )
        print(json.dumps(smoke_payload, indent=2, ensure_ascii=False))
        return 0

    dev_client = _wrap_split_cached_client(
        llm_client,
        args=args,
        split=EvaluationSplit.DEV,
        model_rev=model_rev,
        quant_label=quant_label,
    )
    test_client = _wrap_split_cached_client(
        llm_client,
        args=args,
        split=EvaluationSplit.TEST,
        model_rev=model_rev,
        quant_label=quant_label,
    )

    executor = ExperimentExecutor(
        output_dir=args.output_dir,
        model_name=llm_client.model_name,
        model_revision=model_rev,
        quantization=quant_label,
        prompt_versions=PROMPT_VERSIONS,
        seed=args.seed,
        is_mocked_dry_run=is_dry_run,
    )

    cal_file = args.output_dir / "calibration_report.json"
    budget_file = args.output_dir / "matched_budget.json"
    selected_threshold = 0.6
    matched_k, matched_tokens = 8, 1800
    if frozen_cfg is not None:
        cal_cfg = frozen_cfg.get("frozen_calibration", {})
        if "selected_threshold" in cal_cfg:
            selected_threshold = float(cal_cfg["selected_threshold"])
        if "matched_top_k" in cal_cfg:
            matched_k = int(cal_cfg["matched_top_k"])
        if "matched_max_context_tokens" in cal_cfg:
            matched_tokens = int(cal_cfg["matched_max_context_tokens"])

    resume_flag = not args.no_resume
    if args.stage in {"dry_run", "calibrate_dev", "all"}:
        cal_report, (matched_k, matched_tokens) = run_dev_calibration(
            executor=executor,
            retriever=retriever,
            llm_client=dev_client,
            manifest=manifest,
            dev_questions=dev_qs,
            resume=resume_flag,
            allow_pending_annotations=args.allow_pending_annotations,
        )
        selected_threshold = cal_report.selected_threshold
    elif cal_file.is_file():
        selected_threshold = CalibrationReport.model_validate_json(
            cal_file.read_text(encoding="utf-8")
        ).selected_threshold
        if budget_file.is_file():
            b_data = json.loads(budget_file.read_text(encoding="utf-8"))
            matched_k = int(b_data.get("matched_top_k", 8))
            matched_tokens = int(b_data.get("matched_max_context_tokens", 1800))
    elif frozen_cfg is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        budget_file.write_text(
            json.dumps(
                {
                    "derived_on_split": "dev",
                    "source": "frozen_evaluation_config",
                    "selected_threshold": selected_threshold,
                    "matched_top_k": matched_k,
                    "matched_max_context_tokens": matched_tokens,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if args.stage in {"dry_run", "run_ablations", "all"}:
        ablation_split = (
            EvaluationSplit.DEV if args.stage == "dry_run" else EvaluationSplit(args.split)
        )
        ablation_qs = dev_qs if ablation_split == EvaluationSplit.DEV else test_qs
        ablation_client = dev_client if ablation_split == EvaluationSplit.DEV else test_client
        run_ablation_suite(
            executor=executor,
            retriever=retriever,
            llm_client=ablation_client,
            manifest=manifest,
            questions=ablation_qs,
            split=ablation_split,
            selected_threshold=selected_threshold,
            ablation_filter=args.ablation,
            resume=resume_flag,
            allow_pending_annotations=args.allow_pending_annotations,
        )

    if args.stage in {"dry_run", "run_baselines", "run_test", "all"}:
        run_split = (
            EvaluationSplit.TEST
            if args.stage in {"dry_run", "run_test", "all"}
            else EvaluationSplit(args.split)
        )
        eval_qs = test_qs if run_split == EvaluationSplit.TEST else dev_qs
        eval_client = dev_client if run_split == EvaluationSplit.DEV else test_client
        run_systems_comparison(
            executor=executor,
            retriever=retriever,
            llm_client=eval_client,
            manifest=manifest,
            questions=eval_qs,
            split=run_split,
            selected_threshold=selected_threshold,
            matched_k=matched_k,
            matched_tokens=matched_tokens,
            system_filter=args.system,
            n_bootstrap=args.bootstrap_samples,
            resume=resume_flag,
            allow_pending_annotations=args.allow_pending_annotations,
        )

    summary_payload = {
        "stage": args.stage,
        "backend": args.backend,
        "model_name": llm_client.model_name,
        "model_revision_requested": model_rev,
        "model_revision_resolved": getattr(llm_client, "resolved_revision", model_rev),
        "embedding_model_id": settings.embedding_model,
        "embedding_revision_requested": getattr(args, "embedding_revision", None),
        "embedding_revision_resolved": getattr(
            getattr(retriever.dense_retriever, "embedder", None),
            "resolved_revision",
            getattr(args, "embedding_revision", None),
        ),
        "git_commit": _detect_git_commit(),
        "prompt_versions": dict(PROMPT_VERSIONS),
        "frozen_config_path": str(args.config) if args.config else None,
        "frozen_config_sha256": _sha256_file(args.config) if args.config else None,
        "is_mocked_dry_run": is_dry_run,
        "selected_threshold": selected_threshold,
        "matched_budget": {"top_k": matched_k, "max_context_tokens": matched_tokens},
        "cache_enabled": not args.no_cache,
        "dev_cache_stats": (
            {"hits": dev_client.hits, "misses": dev_client.misses}
            if isinstance(dev_client, CachedLLMClient)
            else None
        ),
        "test_cache_stats": (
            {"hits": test_client.hits, "misses": test_client.misses}
            if isinstance(test_client, CachedLLMClient)
            else None
        ),
        "hf_license_metadata": HF_MODEL_LICENSE_INFO,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "experiment_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
