"""Offline integration tests for Systems A-D, ablations, checkpoint/resume, and chart export."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.evaluation import (
    STANDARD_ABLATIONS,
    AdaptedReasoningRAGRunner,
    BudgetMatchedHybridRAGRunner,
    EvaluationQuestion,
    EvaluationSplit,
    ExperimentExecutor,
    HybridRAGRunner,
    VanillaDenseRAGRunner,
    load_evaluation_dataset,
)
from app.ingestion.manifest import DEFAULT_MANIFEST_PATH, load_corpus_manifest

from scripts.generate_evaluation_charts import generate_all_artifacts
from scripts.run_evaluation_experiment import (
    DeterministicMockEvalLLMClient,
    build_mock_inmemory_retriever,
)
from scripts.run_evaluation_experiment import (
    main as run_eval_main,
)


def _sample_subset() -> list[EvaluationQuestion]:
    dev_items = load_evaluation_dataset()
    # Select 4 distinct items covering different categories/languages cleanly
    picked: list[EvaluationQuestion] = []
    seen_cats: set[str] = set()
    for item in dev_items:
        if item.category.value not in seen_cats:
            picked.append(item)
            seen_cats.add(item.category.value)
        if len(picked) >= 4:
            break
    return picked


def test_systems_a_b_c_d_and_ablations_end_to_end_offline() -> None:
    questions = _sample_subset()
    manifest = load_corpus_manifest(DEFAULT_MANIFEST_PATH)
    retriever = build_mock_inmemory_retriever(questions, manifest)
    llm = DeterministicMockEvalLLMClient(questions=questions)

    sys_a = VanillaDenseRAGRunner(
        dense_retriever=retriever.dense_retriever,
        llm_client=llm,
        manifest=manifest,
        top_k=3,
    )
    sys_b = HybridRAGRunner(
        hybrid_retriever=retriever,
        llm_client=llm,
        manifest=manifest,
        top_k=3,
    )
    sys_c = BudgetMatchedHybridRAGRunner(
        hybrid_retriever=retriever,
        llm_client=llm,
        manifest=manifest,
        top_k=4,
        max_context_tokens=800,
    )
    sys_d = AdaptedReasoningRAGRunner(
        hybrid_retriever=retriever,
        llm_client=llm,
        manifest=manifest,
        ablation=STANDARD_ABLATIONS["full"],
    )

    for runner in (sys_a, sys_b, sys_c, sys_d):
        res = runner.evaluate_question(questions[0])
        assert res.question_id == questions[0].question_id
        assert res.system_name == runner.system_name
        assert res.error is None
        assert res.e2e_latency_ms >= 0.0
        assert res.llm_calls >= 0

    # Verify structural ablation wiring alters real behavior rather than renaming labels
    ab_no_decomp = AdaptedReasoningRAGRunner(
        hybrid_retriever=retriever,
        llm_client=llm,
        manifest=manifest,
        ablation=STANDARD_ABLATIONS["without_claim_decomposition"],
    )
    res_no_decomp = ab_no_decomp.evaluate_question(questions[0])
    assert res_no_decomp.ablation_name == "without_claim_decomposition"
    assert res_no_decomp.predicted_claim_count == 1

    ab_no_bm25 = AdaptedReasoningRAGRunner(
        hybrid_retriever=retriever,
        llm_client=llm,
        manifest=manifest,
        ablation=STANDARD_ABLATIONS["without_bm25"],
    )
    res_no_bm25 = ab_no_bm25.evaluate_question(questions[0])
    assert res_no_bm25.ablation_name == "without_bm25"


def test_experiment_executor_checkpoint_and_resume_skips_completed(tmp_path: Path) -> None:
    questions = _sample_subset()
    manifest = load_corpus_manifest(DEFAULT_MANIFEST_PATH)
    retriever = build_mock_inmemory_retriever(questions, manifest)
    llm = DeterministicMockEvalLLMClient(questions=questions)
    inner = AdaptedReasoningRAGRunner(hybrid_retriever=retriever, llm_client=llm, manifest=manifest)

    # First run writes all 4 checkpoints
    executor = ExperimentExecutor(
        output_dir=tmp_path,
        model_name="mock-qwen2.5",
        is_mocked_dry_run=True,
    )
    executor.run_experiment(
        run_id="resume_test",
        runner=inner,
        questions=questions,
        split=EvaluationSplit.DEV,
        resume=False,
    )

    ckpt_path = tmp_path / "resume_test" / "checkpoint.jsonl"
    lines = ckpt_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4

    # Simulate partial crash: keep only first 2 checkpointed lines
    ckpt_path.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")

    # Spy runner counts only newly executed questions on resume
    executed_ids: list[str] = []

    class _SpyRunner:
        system_name = inner.system_name
        ablation_name = inner.ablation_name

        def evaluate_question(self, question: EvaluationQuestion):
            executed_ids.append(question.question_id)
            return inner.evaluate_question(question)

    manifest_out, _metrics_out = executor.run_experiment(
        run_id="resume_test",
        runner=_SpyRunner(),
        questions=questions,
        split=EvaluationSplit.DEV,
        resume=True,
    )
    assert len(executed_ids) == 2
    assert executed_ids == [q.question_id for q in questions[2:]]
    assert len(manifest_out.results) == 4
    assert (tmp_path / "resume_test" / "manifest.json").is_file()
    assert (tmp_path / "resume_test" / "metrics.json").is_file()
    assert (tmp_path / "resume_test" / "per_question.csv").is_file()


def test_dry_run_cli_and_chart_generation_pipeline(tmp_path: Path) -> None:
    run_out = tmp_path / "eval_runs"
    chart_out = tmp_path / "charts"

    exit_code = run_eval_main(
        [
            "--stage",
            "dry_run",
            "--backend",
            "mock",
            "--max-questions",
            "3",
            "--bootstrap-samples",
            "30",
            "--output-dir",
            str(run_out),
        ]
    )
    assert exit_code == 0
    assert (run_out / "calibration_report.json").is_file()
    assert (run_out / "matched_budget.json").is_file()
    assert (run_out / "paired_bootstrap_cis.json").is_file()
    assert (run_out / "experiment_summary.json").is_file()

    chart_summary = generate_all_artifacts(run_out, chart_out)
    assert chart_summary["is_mocked_dry_run"] is True
    assert len(chart_summary["charts_generated"]) >= 8

    for fname in (
        "baseline_comparison.csv",
        "baseline_comparison.md",
        "ablation_comparison.csv",
        "ablation_comparison.md",
        "paired_bootstrap_ci.csv",
        "01_baseline_comparison.svg",
        "05_threshold_calibration_curve.svg",
        "06_ablation_comparison.svg",
        "evaluation_report.html",
    ):
        assert (chart_out / fname).is_file(), f"Missing generated artifact: {fname}"

    html_body = (chart_out / "evaluation_report.html").read_text(encoding="utf-8")
    assert "SYNTHETIC ENGINEERING VALIDATION" in html_body

    with pytest.raises(FileNotFoundError):
        generate_all_artifacts(tmp_path / "missing_dir", chart_out)
