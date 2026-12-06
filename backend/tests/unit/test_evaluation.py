"""Offline unit tests for Milestone 9A evaluation dataset, metrics, calibration, and HF client."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from app.core.config import ROOT_DIR
from app.eligibility.models import EligibilityOutcome
from app.evaluation import (
    DEFAULT_DATASET_PATH,
    DEFAULT_DEV_PATH,
    DEFAULT_TEST_PATH,
    DEFAULT_THRESHOLD_CANDIDATES,
    METRIC_DEFINITIONS,
    STANDARD_ABLATIONS,
    AnnotationStatus,
    AnswerabilityStatus,
    BudgetMatchedHybridRAGRunner,
    EvaluationQuestion,
    EvaluationSplit,
    ExpectedAtomicClaim,
    HuggingFaceTransformersClient,
    QuestionCategory,
    QuestionRunResult,
    assign_deterministic_family_split,
    build_threshold_ablation_configs,
    calibrate_threshold_on_dev,
    compute_all_metrics,
    dataset_summary,
    detect_gpu_profile,
    load_evaluation_dataset,
    paired_bootstrap_ci,
    validate_gold_evidence_against_manifest,
    validate_no_family_leakage,
)
from app.ingestion.manifest import load_corpus_manifest
from app.reasoning.ollama_client import OllamaResponseError


def _make_q(
    qid: str,
    *,
    family_id: str | None = None,
    split: EvaluationSplit = EvaluationSplit.DEV,
    lang: str = "en",
    scheme: str = "PM-Kisan",
    cat: QuestionCategory = QuestionCategory.FACTUAL_BENEFIT,
    answerable: bool = True,
    answerability: AnswerabilityStatus | None = None,
    doc_ids: list[str] | None = None,
    pages: list[int] | None = None,
    claims: list[ExpectedAtomicClaim] | None = None,
    elig: EligibilityOutcome | None = None,
    clarif: bool = False,
) -> EvaluationQuestion:
    return EvaluationQuestion(
        question_id=qid,
        family_id=family_id or f"fam_{qid}",
        original_question=f"Sample question {qid}?",
        language=lang,  # type: ignore[arg-type]
        scheme_id=scheme,
        category=cat,
        split=split,
        expected_answer="Annual benefit is Rs. 6000 per year across three installments.",
        expected_claims=claims
        or [
            ExpectedAtomicClaim(
                claim_index=0,
                text="Verify scheme benefit amount",
                importance="core",
                expected_supported=answerable,
                gold_doc_ids=doc_ids or (["pmk_doc"] if answerable else []),
                gold_pages=pages or ([1] if answerable else []),
            )
        ],
        gold_evidence_doc_ids=doc_ids
        if doc_ids is not None
        else (["pmk_doc"] if answerable else []),
        gold_evidence_pages=pages if pages is not None else ([1] if answerable else []),
        gold_evidence_spans=["Rs. 6000 per year"] if answerable else [],
        expected_eligibility_outcome=elig,
        expected_clarification_required=clarif,
        answerability=answerability
        or (
            AnswerabilityStatus.ANSWERABLE_CORPUS
            if answerable
            else AnswerabilityStatus.UNANSWERABLE_CORPUS_MISSING
        ),
        corpus_answerable=answerable,
        real_world_answerable_note="Synthetic unit fixture.",
    )


def _make_res(
    q: EvaluationQuestion,
    *,
    doc_ids: list[str] | None = None,
    pages: list[int] | None = None,
    cited_docs: list[str] | None = None,
    cited_pages: list[int] | None = None,
    answer: str = "Annual benefit is Rs. 6000 per year across three installments [doc p.1].",
    covered_core: int = 1,
    missing_core: int = 0,
    false_cov: int = 0,
    abstained: bool = False,
    conflicts: int = 0,
    unsup_assert: int = 0,
    tot_assert: int = 1,
    rec_r1: int = 0,
    miss_r0: int = 0,
    elig: EligibilityOutcome | None = None,
    asked_clarif: bool = False,
    e2e_ms: float = 120.0,
) -> QuestionRunResult:
    return QuestionRunResult(
        system_name="system_d_adapted_reasoning",
        ablation_name="full",
        question_id=q.question_id,
        family_id=q.family_id,
        language=q.language,
        scheme_id=q.scheme_id,
        category=q.category,
        split=q.split,
        retrieved_doc_ids=doc_ids if doc_ids is not None else ["pmk_doc"],
        retrieved_pages=pages if pages is not None else [1],
        retrieved_chunk_ids=["c1"],
        cited_doc_ids=cited_docs if cited_docs is not None else ["pmk_doc"],
        cited_pages=cited_pages if cited_pages is not None else [1],
        generated_answer=answer,
        covered_core_claims=covered_core,
        missing_core_claims=missing_core,
        false_covered_count=false_cov,
        abstained=abstained,
        detected_conflicts_count=conflicts,
        unsupported_assertions_count=unsup_assert,
        total_assertions_count=tot_assert,
        recovered_round1_claims=rec_r1,
        missing_round0_core_claims=miss_r0,
        predicted_eligibility_outcome=elig,
        asked_clarification=asked_clarif,
        e2e_latency_ms=e2e_ms,
        input_tokens=150,
        output_tokens=50,
        retrieved_tokens=300,
        unique_evidence_chunks=3,
        llm_calls=3,
        retrieval_calls=1,
    )


def test_load_verified_dataset_counts_and_leakage_free() -> None:
    all_recs = load_evaluation_dataset(DEFAULT_DATASET_PATH)
    dev_recs = load_evaluation_dataset(DEFAULT_DEV_PATH)
    test_recs = load_evaluation_dataset(DEFAULT_TEST_PATH)

    assert len(all_recs) == 150
    assert len(dev_recs) == 45
    assert len(test_recs) == 105
    assert len(dev_recs) + len(test_recs) == len(all_recs)

    validate_no_family_leakage(all_recs)
    dev_families = {r.family_id for r in dev_recs}
    test_families = {r.family_id for r in test_recs}
    assert dev_families.isdisjoint(test_families)
    assert len(dev_families) + len(test_families) == 50

    summary = dataset_summary(all_recs)
    assert summary["by_language"] == {"en": 50, "hi": 50, "hinglish": 50}
    assert summary["by_annotation_status"] == {AnnotationStatus.PENDING_HUMAN_REVIEW.value: 150}
    assert all(count == 30 for count in summary["by_scheme"].values())

    manifest = load_corpus_manifest(ROOT_DIR / "data" / "corpus_manifest.json")
    manifest_errors = validate_gold_evidence_against_manifest(all_recs, manifest=manifest)
    assert manifest_errors == []


def test_dataset_validation_rejects_fabricated_doc_out_of_range_page_and_leakage() -> None:
    manifest = load_corpus_manifest(ROOT_DIR / "data" / "corpus_manifest.json")
    real_doc = manifest.documents[0]

    bad_doc_q = _make_q("bad_doc", doc_ids=["nonexistent_fake_scheme_doc"], pages=[1])
    bad_page_q = _make_q(
        "bad_page",
        doc_ids=[real_doc.doc_id],
        pages=[real_doc.page_count + 99],
    )
    with pytest.raises(ValueError, match="Gold evidence validation failed") as exc_info:
        validate_gold_evidence_against_manifest([bad_doc_q, bad_page_q], manifest=manifest)
    err_msg = str(exc_info.value)
    assert "nonexistent_fake_scheme_doc" in err_msg
    assert "exceeds cited doc page_count" in err_msg

    leak_a = _make_q("q_en", family_id="shared_fam", split=EvaluationSplit.DEV, lang="en")
    leak_b = _make_q("q_hi", family_id="shared_fam", split=EvaluationSplit.TEST, lang="hi")
    with pytest.raises(ValueError, match="split leakage"):
        validate_no_family_leakage([leak_a, leak_b])


def test_deterministic_family_split_stays_balanced_and_leakage_free() -> None:
    items = []
    for idx in range(10):
        fam = f"fam_{idx}"
        for lang in ("en", "hi", "hinglish"):
            items.append(
                _make_q(
                    f"{fam}_{lang}",
                    family_id=fam,
                    lang=lang,
                    scheme="PM-Kisan" if idx % 2 == 0 else "PMAY-G",
                )
            )
    full1, dev1, test1 = assign_deterministic_family_split(items, dev_ratio=0.3, seed=42)
    full2, dev2, test2 = assign_deterministic_family_split(items, dev_ratio=0.3, seed=42)
    assert [r.split for r in full1] == [r.split for r in full2]
    assert {r.family_id for r in dev1}.isdisjoint({r.family_id for r in test1})
    assert len(dev1) == len(dev2) and len(test1) == len(test2)


def test_compute_all_metrics_math_and_edge_cases() -> None:
    q_ans = _make_q("q1", answerable=True, elig=EligibilityOutcome.ELIGIBLE)
    q_unans = _make_q("q2", answerable=False, cat=QuestionCategory.UNANSWERABLE)
    q_conf = _make_q(
        "q3",
        answerable=True,
        cat=QuestionCategory.CONTRADICTORY_OUTDATED,
        answerability=AnswerabilityStatus.CONFLICTING_EVIDENCE,
    )
    q_amb = _make_q(
        "q4",
        answerable=False,
        cat=QuestionCategory.AMBIGUOUS_INCOMPLETE,
        clarif=True,
    )

    r_ans = _make_res(
        q_ans,
        covered_core=1,
        elig=EligibilityOutcome.ELIGIBLE,
        rec_r1=1,
        miss_r0=1,
        e2e_ms=100.0,
    )
    r_unans = _make_res(
        q_unans,
        doc_ids=["pmk_doc"],
        pages=[1],
        cited_docs=[],
        cited_pages=[],
        answer="Official documents do not mention this detail.",
        covered_core=0,
        false_cov=0,
        abstained=True,
        unsup_assert=0,
        tot_assert=1,
        e2e_ms=80.0,
    )
    r_conf = _make_res(
        q_conf,
        conflicts=1,
        covered_core=1,
        e2e_ms=140.0,
    )
    r_amb = _make_res(
        q_amb,
        cited_docs=[],
        cited_pages=[],
        covered_core=0,
        abstained=True,
        asked_clarif=True,
        e2e_ms=90.0,
    )

    metrics = compute_all_metrics(
        [q_ans, q_unans, q_conf, q_amb], [r_ans, r_unans, r_conf, r_amb], k=5
    )
    assert metrics["count"] == 4
    assert metrics["retrieval"]["recall_at_k"] == 1.0
    assert metrics["reasoning"]["core_claim_coverage"] == 1.0
    assert metrics["reasoning"]["false_covered_rate"] == 0.0
    assert metrics["reasoning"]["contradiction_f1"] == 1.0
    assert metrics["reasoning"]["targeted_retrieval_recovery_rate"] == 1.0
    assert metrics["answer"]["faithfulness"] == 1.0
    assert metrics["answer"]["eligibility_outcome_correctness"] == 1.0
    assert metrics["answer"]["clarification_correctness"] == 1.0
    assert metrics["abstention"]["abstention_f1"] == 1.0
    assert metrics["performance"]["mean_e2e_latency_ms"] == 102.5

    # Empty / undefined denominators never raise ZeroDivisionError
    empty_m = compute_all_metrics([], [])
    assert empty_m["count"] == 0
    assert empty_m["retrieval"].get("recall_at_k") is None
    assert empty_m["reasoning"].get("targeted_retrieval_recovery_rate") is None

    unans_only_m = compute_all_metrics([q_unans], [r_unans])
    assert unans_only_m["retrieval"]["recall_at_k"] is None
    assert unans_only_m["reasoning"]["core_claim_coverage"] is None
    assert unans_only_m["reasoning"]["targeted_retrieval_recovery_rate"] is None
    assert len(METRIC_DEFINITIONS) >= 13
    assert {m.group for m in METRIC_DEFINITIONS} >= {
        "retrieval",
        "reasoning",
        "answer",
        "abstention",
    }

    # Paired bootstrap CI sanity
    weak_ans = _make_res(q_ans, answer="wrong text", covered_core=0, unsup_assert=1, tot_assert=1)
    ci = paired_bootstrap_ci([q_ans], [weak_ans], [r_ans], n_bootstrap=50, seed=42)
    assert ci["mean_diff"] is not None and ci["mean_diff"] > 0.0
    assert ci["ci_low"] <= ci["mean_diff"] <= ci["ci_high"]


def test_dev_calibration_blocks_test_leakage_and_selects_safe_tau() -> None:
    dev_q = _make_q("d1", split=EvaluationSplit.DEV)
    test_q = _make_q("t1", split=EvaluationSplit.TEST)

    with pytest.raises(ValueError, match="Test-set leakage blocked"):
        calibrate_threshold_on_dev([dev_q, test_q], {0.6: [_make_res(dev_q), _make_res(test_q)]})

    # Tau 0.4 has high coverage but excessive false_covered_rate (1.0 > 0.10); Tau 0.6 stays safe.
    unans_q = _make_q(
        "d_unans", split=EvaluationSplit.DEV, answerable=False, cat=QuestionCategory.UNANSWERABLE
    )
    res_by_tau = {
        0.4: [
            _make_res(dev_q, covered_core=1, abstained=False),
            _make_res(unans_q, covered_core=0, false_cov=1, abstained=False),
        ],
        0.6: [
            _make_res(dev_q, covered_core=1, abstained=False),
            _make_res(unans_q, covered_core=0, false_cov=0, abstained=True),
        ],
    }
    report = calibrate_threshold_on_dev([dev_q, unans_q], res_by_tau, max_false_covered_rate=0.10)
    assert report.selected_threshold == 0.6
    assert report.dev_question_count == 2


def test_ablation_configs_and_budget_matching() -> None:
    assert set(STANDARD_ABLATIONS.keys()) == {
        "full",
        "without_bm25",
        "without_claim_decomposition",
        "without_sufficiency_gate",
        "without_targeted_retrieval",
    }
    assert STANDARD_ABLATIONS["without_bm25"].use_bm25 is False
    assert STANDARD_ABLATIONS["without_claim_decomposition"].use_claim_decomposition is False
    assert STANDARD_ABLATIONS["without_sufficiency_gate"].use_sufficiency_gate is False
    assert STANDARD_ABLATIONS["without_targeted_retrieval"].use_targeted_retrieval is False

    sweeps = build_threshold_ablation_configs(DEFAULT_THRESHOLD_CANDIDATES)
    assert [s.confidence_threshold for s in sweeps] == [0.4, 0.5, 0.6, 0.7, 0.8]

    q = _make_q("q_b")
    matched_k, matched_toks = BudgetMatchedHybridRAGRunner.compute_matched_budget(
        [_make_res(q), _make_res(q)]
    )
    assert matched_k == 3
    assert matched_toks == 400


def test_hf_client_gpu_detection_and_offline_injected_generation() -> None:
    cpu_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    assert detect_gpu_profile(cpu_torch).recommended_quantization == "fp32"

    t4_props = SimpleNamespace(total_memory=15 * (1024**3))
    t4_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda _idx: t4_props,
            get_device_name=lambda _idx: "Tesla T4",
            is_bf16_supported=lambda: False,
        )
    )
    t4_prof = detect_gpu_profile(t4_torch)
    assert t4_prof.recommended_quantization == "4bit"
    assert t4_prof.device_name == "Tesla T4"

    l4_props = SimpleNamespace(total_memory=24 * (1024**3))
    l4_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda _idx: l4_props,
            get_device_name=lambda _idx: "NVIDIA L4",
            is_bf16_supported=lambda: True,
        )
    )
    assert detect_gpu_profile(l4_torch).recommended_quantization == "bf16"

    # Fake injected HF model + tokenizer
    class _FakeTensor:
        def __init__(self, data: list[int]) -> None:
            self._data = data
            self.shape = (1, len(data))

        def __len__(self) -> int:
            return len(self._data)

        def __getitem__(self, item: slice) -> _FakeTensor:
            return _FakeTensor(self._data[item])

        def to(self, _dev: object) -> _FakeTensor:
            return self

    class _FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def apply_chat_template(self, messages: list[dict[str, str]], **_kwargs: object) -> str:
            return "\n".join(m["content"] for m in messages)

        def __call__(self, _text: str, **_kwargs: object) -> dict[str, _FakeTensor]:
            return {"input_ids": _FakeTensor([10, 11, 12])}

        def decode(self, _tokens: object, **_kwargs: object) -> str:
            return '```json\n{"status": "ok", "value": 42}\n```'

    class _FakeModel:
        device = "cpu"

        def __init__(self) -> None:
            self.captured_kwargs: dict[str, object] = {}

        def generate(self, **kwargs: object) -> list[_FakeTensor]:
            self.captured_kwargs = dict(kwargs)
            return [_FakeTensor([10, 11, 12, 99, 100])]

    fake_model = _FakeModel()
    client = HuggingFaceTransformersClient(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        model=fake_model,
        tokenizer=_FakeTokenizer(),
        torch_module=cpu_torch,
    )
    res = client.generate("Return ok JSON", system_prompt="JSON only", json_mode=True)
    assert json.loads(res.text) == {"status": "ok", "value": 42}
    assert fake_model.captured_kwargs["do_sample"] is False
    assert res.raw_envelope["prompt_eval_count"] == 3
    assert res.raw_envelope["eval_count"] == 2

    # Empty completion raises OllamaResponseError cleanly
    class _EmptyTokenizer(_FakeTokenizer):
        def decode(self, _tokens: object, **_kwargs: object) -> str:
            return "   "

    empty_client = HuggingFaceTransformersClient(
        model=fake_model,
        tokenizer=_EmptyTokenizer(),
        torch_module=cpu_torch,
    )
    with pytest.raises(OllamaResponseError, match="empty completion"):
        empty_client.generate("Test")


def test_cluster_bootstrap_accounts_for_correlated_family_translations() -> None:
    qs = []
    res_a = []
    res_b = []
    for f_idx in range(2):
        fid = f"corr_fam_{f_idx}"
        for lang in ("en", "hi", "hinglish"):
            q = _make_q(f"{fid}_{lang}", family_id=fid, lang=lang)
            qs.append(q)
            res_a.append(_make_res(q, answer="wrong mismatch"))
            res_b.append(_make_res(q, answer=q.expected_answer))

    ci = paired_bootstrap_ci(
        qs,
        res_a,
        res_b,
        metric_group="answer",
        metric_name="lexical_answer_f1",
        n_bootstrap=40,
        seed=42,
        cluster_by_family=True,
    )
    assert ci["cluster_unit"] == "family_id"
    assert ci["n_families"] == 2
    assert ci["n_questions"] == 6
    assert ci["n"] == 2.0
    assert ci["mean_diff"] is not None and ci["mean_diff"] > 0.0


def test_multidoc_gold_pairs_and_pending_annotation_guard() -> None:
    from app.evaluation.dataset import validate_all_human_approved
    from app.evaluation.metrics import _gold_pairs_for_question

    q = _make_q(
        "multi_doc_q",
        doc_ids=["doc_a", "doc_b"],
        pages=[2, 3, 4],
        claims=[
            ExpectedAtomicClaim(claim_index=0, text="c1", gold_doc_ids=["doc_a"], gold_pages=[2]),
            ExpectedAtomicClaim(claim_index=1, text="c2", gold_doc_ids=["doc_a"], gold_pages=[3]),
            ExpectedAtomicClaim(claim_index=2, text="c3", gold_doc_ids=["doc_b"], gold_pages=[4]),
        ],
    )
    pairs = _gold_pairs_for_question(q)
    assert pairs == [("doc_a", 2), ("doc_a", 3), ("doc_b", 4)]

    m = compute_all_metrics([q], [_make_res(q, doc_ids=["doc_a"], pages=[2])])
    assert "lexical_answer_f1" in m["answer"]
    assert any(spec.name == "lexical_answer_f1" for spec in METRIC_DEFINITIONS)

    with pytest.raises(ValueError, match="Human annotation approval required"):
        validate_all_human_approved([q])


def test_baseline_reasoning_preserves_full_512_char_chunk_text() -> None:
    from app.evaluation.baselines import _baseline_reasoning_from_chunks
    from app.reasoning import EvidenceUnit
    from app.retrieval.models import SearchResult

    long_text = (
        "Prefix sentence about PM-KISAN. " + ("X" * 350) + " Suffix key figure Rs. 6000 per year."
    )
    sr = SearchResult(
        chunk_id="c_long",
        doc_id="doc_pmk",
        filename="pmk.pdf",
        page_number=2,
        chunk_index=0,
        scheme_name="PM-Kisan",
        text=long_text,
        score=0.9,
        source_citation="[PM-Kisan] pmk.pdf (Page 2)",
    )
    rr = _baseline_reasoning_from_chunks(
        question=_make_q("q_long"), chunks=[sr], scheme_hint="PM-Kisan"
    )
    assert isinstance(rr.evidence_units[0], EvidenceUnit)
    assert len(rr.verifications[0].cited_span) == len(long_text)
    assert "Rs. 6000 per year" in rr.verifications[0].cited_span
