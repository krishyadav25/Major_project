"""Checkpointed evaluation runner supporting safe resume and CSV/JSON export."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from app.evaluation.metrics import compute_stratified_metrics
from app.evaluation.models import (
    EvaluationQuestion,
    EvaluationSplit,
    ExperimentRunManifest,
    QuestionRunResult,
)


class EvaluationRunnerProtocol(Protocol):
    """Protocol implemented by Systems A, B, C, and D evaluation runners."""

    system_name: str
    ablation_name: str

    def evaluate_question(self, question: EvaluationQuestion) -> QuestionRunResult:
        """Execute end-to-end pipeline on a single evaluation question."""
        ...


def load_checkpoint_results(checkpoint_path: Path) -> dict[str, QuestionRunResult]:
    """Read already completed ``QuestionRunResult`` records from JSONL checkpoint."""
    completed: dict[str, QuestionRunResult] = {}
    if not checkpoint_path.is_file():
        return completed
    for raw in checkpoint_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        item = QuestionRunResult.model_validate_json(line)
        completed[item.question_id] = item
    return completed


def export_results_csv(results: Sequence[QuestionRunResult], csv_path: Path) -> None:
    """Export flat per-question telemetry CSV for external inspection and plotting."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "system_name",
        "ablation_name",
        "question_id",
        "family_id",
        "language",
        "scheme_id",
        "category",
        "split",
        "response_status",
        "evidence_sufficiency",
        "abstained",
        "asked_clarification",
        "predicted_eligibility_outcome",
        "retrieval_calls",
        "unique_evidence_chunks",
        "retrieved_tokens",
        "llm_calls",
        "input_tokens",
        "output_tokens",
        "retrieval_latency_ms",
        "llm_latency_ms",
        "e2e_latency_ms",
        "peak_gpu_mb",
        "covered_core_claims",
        "missing_core_claims",
        "false_covered_count",
        "detected_conflicts_count",
        "recovered_round1_claims",
        "missing_round0_core_claims",
        "cited_doc_ids",
        "cited_pages",
        "error",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "system_name": r.system_name,
                    "ablation_name": r.ablation_name,
                    "question_id": r.question_id,
                    "family_id": r.family_id,
                    "language": r.language,
                    "scheme_id": r.scheme_id,
                    "category": r.category.value,
                    "split": r.split.value,
                    "response_status": r.response_status,
                    "evidence_sufficiency": r.evidence_sufficiency,
                    "abstained": r.abstained,
                    "asked_clarification": r.asked_clarification,
                    "predicted_eligibility_outcome": (
                        r.predicted_eligibility_outcome.value
                        if r.predicted_eligibility_outcome is not None
                        else ""
                    ),
                    "retrieval_calls": r.retrieval_calls,
                    "unique_evidence_chunks": r.unique_evidence_chunks,
                    "retrieved_tokens": r.retrieved_tokens,
                    "llm_calls": r.llm_calls,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "retrieval_latency_ms": r.retrieval_latency_ms,
                    "llm_latency_ms": r.llm_latency_ms,
                    "e2e_latency_ms": r.e2e_latency_ms,
                    "peak_gpu_mb": r.peak_gpu_mb if r.peak_gpu_mb is not None else "",
                    "covered_core_claims": r.covered_core_claims,
                    "missing_core_claims": r.missing_core_claims,
                    "false_covered_count": r.false_covered_count,
                    "detected_conflicts_count": r.detected_conflicts_count,
                    "recovered_round1_claims": r.recovered_round1_claims,
                    "missing_round0_core_claims": r.missing_round0_core_claims,
                    "cited_doc_ids": "|".join(r.cited_doc_ids),
                    "cited_pages": "|".join(str(p) for p in r.cited_pages),
                    "error": r.error or "",
                }
            )


class ExperimentExecutor:
    """Executes benchmark runs with per-question JSONL checkpointing & resume support."""

    def __init__(
        self,
        *,
        output_dir: Path,
        model_name: str,
        model_revision: str = "unknown",
        quantization: str = "none",
        prompt_versions: dict[str, str] | None = None,
        seed: int = 42,
        is_mocked_dry_run: bool = False,
    ) -> None:
        self.output_dir = output_dir
        self.model_name = model_name
        self.model_revision = model_revision
        self.quantization = quantization
        self.prompt_versions = prompt_versions or {}
        self.seed = seed
        self.is_mocked_dry_run = is_mocked_dry_run

    def run_experiment(
        self,
        *,
        run_id: str,
        runner: EvaluationRunnerProtocol,
        questions: Sequence[EvaluationQuestion],
        split: EvaluationSplit,
        resume: bool = True,
        retrieval_top_k: int = 5,
        confidence_threshold: float = 0.6,
        budget_config: dict[str, object] | None = None,
    ) -> tuple[ExperimentRunManifest, dict[str, object]]:
        """Run or resume a system configuration on ``questions`` cleanly."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        run_dir = self.output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = run_dir / "checkpoint.jsonl"

        completed = load_checkpoint_results(ckpt_path) if resume else {}
        if not resume and ckpt_path.exists():
            ckpt_path.unlink()

        started_at = datetime.now(UTC).isoformat()
        ordered_results: list[QuestionRunResult] = []

        with ckpt_path.open("a", encoding="utf-8") as ckpt_handle:
            for q in questions:
                if q.question_id in completed:
                    ordered_results.append(completed[q.question_id])
                    continue
                res = runner.evaluate_question(q)
                ordered_results.append(res)
                ckpt_handle.write(res.model_dump_json() + "\n")
                ckpt_handle.flush()

        completed_at = datetime.now(UTC).isoformat()
        metrics = compute_stratified_metrics(questions, ordered_results, k=retrieval_top_k)
        manifest = ExperimentRunManifest(
            run_id=run_id,
            system_name=runner.system_name,
            ablation_name=runner.ablation_name,
            split=split,
            seed=self.seed,
            model_name=self.model_name,
            model_revision=self.model_revision,
            quantization=self.quantization,
            prompt_versions=self.prompt_versions,
            retrieval_top_k=retrieval_top_k,
            confidence_threshold=confidence_threshold,
            budget_config=budget_config or {},
            started_at=started_at,
            completed_at=completed_at,
            is_mocked_dry_run=self.is_mocked_dry_run,
            results=ordered_results,
        )

        (run_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        (run_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        export_results_csv(ordered_results, run_dir / "per_question.csv")
        return manifest, metrics
