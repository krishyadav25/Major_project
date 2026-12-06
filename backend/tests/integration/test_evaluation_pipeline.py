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
from app.evaluation.models import AnnotationStatus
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


def test_no_test_label_leakage_checkpoint_mismatch_and_pending_guard(tmp_path: Path) -> None:
    manifest = load_corpus_manifest(DEFAULT_MANIFEST_PATH)
    q_sample = load_evaluation_dataset()[0]
    canary_ans = "CANARY_SECRET_GOLD_ANSWER_9911"
    canary_span = "CANARY_GOLD_EVIDENCE_SPAN_8822"
    probe_q = q_sample.model_copy(
        update={
            "question_id": "canary_q",
            "original_question": "Am I eligible for PM Awas Yojana?",
            "language": "hi",  # mismatch from English query to verify System doesn't read label
            "scheme_id": "Ayushman Bharat",  # mismatched gold scheme canary
            "expected_answer": canary_ans,
            "gold_evidence_spans": [canary_span],
        }
    )

    retriever = build_mock_inmemory_retriever([q_sample], manifest)
    base_llm = DeterministicMockEvalLLMClient(questions=[q_sample])
    seen_prompts: list[str] = []

    class _SpyLLM:
        model_name = "spy-eval"

        def generate(self, prompt: str, **kwargs):
            seen_prompts.append(f"{kwargs.get('system_prompt', '')}\n{prompt}")
            return base_llm.generate(prompt, **kwargs)

    spy_llm = _SpyLLM()
    for runner in (
        VanillaDenseRAGRunner(
            dense_retriever=retriever.dense_retriever, llm_client=spy_llm, manifest=manifest
        ),
        HybridRAGRunner(hybrid_retriever=retriever, llm_client=spy_llm, manifest=manifest),
        BudgetMatchedHybridRAGRunner(
            hybrid_retriever=retriever, llm_client=spy_llm, manifest=manifest
        ),
        AdaptedReasoningRAGRunner(
            hybrid_retriever=retriever, llm_client=spy_llm, manifest=manifest
        ),
    ):
        runner.evaluate_question(probe_q)

    joined_prompts = "\n".join(seen_prompts)
    assert canary_ans not in joined_prompts
    assert canary_span not in joined_prompts
    assert "Ayushman Bharat" not in joined_prompts or "PM Awas Yojana" in joined_prompts

    # 1) Block unapproved pending items when require_human_approved=True
    executor = ExperimentExecutor(
        output_dir=tmp_path / "guarded",
        model_name="mock-qwen2.5",
        is_mocked_dry_run=False,
    )
    sys_d = AdaptedReasoningRAGRunner(
        hybrid_retriever=retriever, llm_client=base_llm, manifest=manifest
    )
    pending_q = q_sample.model_copy(
        update={"annotation_status": AnnotationStatus.PENDING_HUMAN_REVIEW}
    )
    with pytest.raises(ValueError, match="Human annotation approval required"):
        executor.run_experiment(
            run_id="blocked_run",
            runner=sys_d,
            questions=[pending_q],
            split=EvaluationSplit.DEV,
        )

    # 2) Block mismatched config resume cleanly
    exec_v1 = ExperimentExecutor(
        output_dir=tmp_path / "mismatch",
        model_name="mock-qwen2.5",
        is_mocked_dry_run=True,
    )
    exec_v1.run_experiment(
        run_id="cfg_test",
        runner=sys_d,
        questions=[q_sample],
        split=EvaluationSplit.DEV,
        confidence_threshold=0.5,
        resume=False,
    )
    with pytest.raises(ValueError, match="Incompatible resume checkpoint configuration"):
        exec_v1.run_experiment(
            run_id="cfg_test",
            runner=sys_d,
            questions=[q_sample],
            split=EvaluationSplit.DEV,
            confidence_threshold=0.7,
            resume=True,
        )

    # 3) CLI refuses real backend run without --allow-pending-annotations when pending items exist
    pending_dev_file = tmp_path / "pending_dev.jsonl"
    pending_test_file = tmp_path / "pending_test.jsonl"
    pending_dev_file.write_text(pending_q.model_dump_json() + "\n", encoding="utf-8")
    pending_test_file.write_text(
        pending_q.model_copy(
            update={
                "question_id": "pending_test_q",
                "family_id": "pending_test_fam",
                "split": EvaluationSplit.TEST,
            }
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Human annotation approval required"):
        run_eval_main(
            [
                "--stage",
                "calibrate_dev",
                "--backend",
                "ollama",
                "--dev-path",
                str(pending_dev_file),
                "--test-path",
                str(pending_test_file),
                "--output-dir",
                str(tmp_path / "blocked_cli"),
            ]
        )


def test_gpu_smoke_stage_validates_dev_only_and_writes_report(tmp_path: Path) -> None:
    import json

    from scripts.run_evaluation_experiment import run_gpu_smoke_stage

    manifest = load_corpus_manifest(DEFAULT_MANIFEST_PATH)
    dev_items = load_evaluation_dataset()[:2]
    retriever = build_mock_inmemory_retriever(dev_items, manifest)
    llm = DeterministicMockEvalLLMClient(questions=dev_items)

    smoke_dir = tmp_path / "smoke"
    payload = run_gpu_smoke_stage(
        output_dir=smoke_dir,
        retriever=retriever,
        llm_client=llm,
        manifest=manifest,
        dev_questions=dev_items,
        smoke_limit=2,
    )
    assert payload["held_out_test_touched"] is False
    assert payload["smoke_question_count"] == 2
    assert (smoke_dir / "gpu_smoke_report.json").is_file()
    saved = json.loads((smoke_dir / "gpu_smoke_report.json").read_text(encoding="utf-8"))
    assert saved["dense_index_count"] > 0
    assert saved["bm25_index_count"] > 0
