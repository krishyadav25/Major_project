# Milestone 9A Research Evaluation Protocol & Kaggle GPU Experiment Specification

**Project:** Adapted Reasoning RAG (Bilingual Indian Welfare Scheme Assistant)  
**Baseline Codebase Reference:** Milestone 8 Commit `6fe8f7e`  
**Evaluation Infrastructure Scope:** Benchmark dataset construction, baseline & ablation runners, development-only calibration, RAGAS-aligned & safety metrics, automated visualization suite, and reproducible Kaggle GPU runner (`Qwen/Qwen2.5-7B-Instruct`).  
**Status Note:** Milestone 9A builds, validates (via offline tests + synthetic engineering dry run), and freezes the experimental protocol **prior to formal Kaggle GPU benchmark execution**. No real GPU benchmark numbers are reported here.

---

## 1. Research Hypotheses

The evaluation suite tests five explicit falsifiable hypotheses on held-out multilingual queries (`eval_test.jsonl`, `N = 105`):

1. **H1 (Grounded Multi-Claim Coverage):** Claim-level decomposition + per-claim verification (`System D`) improves **Core Claim Coverage** and **Answer Correctness** on complex multi-claim and eligibility questions compared to vanilla dense retrieval (`System A`) and single-pass hybrid RAG (`System B`).
2. **H2 (Reasoning vs. Pure Context Budget):** `System D` achieves higher **Faithfulness**, **Citation Accuracy**, and **Abstention F1** — and lower **False `COVERED` Rate** — than a budget-matched single-pass hybrid baseline (`System C`) granted the same mean retrieved chunk count and context token budget observed in `System D` DEV runs.
3. **H3 (Targeted Re-Retrieval Recovery):** Enabling bounded Round-1 targeted query reformulation + retrieval recovers missing core claims without materially inflating `False COVERED` errors relative to `without_targeted_retrieval`.
4. **H4 (Conservative Gate Safety):** Removing the conservative sufficiency gate (`without_sufficiency_gate`) sharply raises `false_covered_rate` and `unsupported_answer_rate` on unanswerable and ambiguous inputs.
5. **H5 (Multilingual Parity & Lexical Anchors):** Removing sparse BM25 matching (`without_bm25`) degrades recall on scheme acronyms, rule numbers, currency figures, and Hinglish code-mixed queries.

---

## 2. Benchmark Dataset Specification & Provenance

Built deterministically via `scripts/build_evaluation_dataset.py` and persisted under `data/evaluation/`:

| Artifact | Purpose | Question Count | Family Count |
|---|---|---:|---:|
| `data/evaluation/evaluation_dataset.jsonl` | Full trilingual evaluation corpus | 150 | 50 |
| `data/evaluation/eval_dev.jsonl` | Threshold calibration, budget matching & ablation development | 45 | 15 |
| `data/evaluation/eval_test.jsonl` | Frozen held-out evaluation split (`seed = 42`, `dev_ratio = 0.30`) | 105 | 35 |

### Exact Observed Distribution (`dataset_summary`)

- **By Language:** `en`: **50**, `hi` (Devanagari): **50**, `hinglish` (Romanized): **50** (`1:1:1` parallel concept families across every question family).
- **By Scheme (`30` per scheme):**
  - `Ayushman Bharat`: **30**
  - `PM Mudra Yojana`: **30**
  - `PM-Kisan`: **30**
  - `PMAY-G`: **30**
  - `Sukanya Samriddhi Yojana`: **30**
- **By Question Category:**
  - `factual_benefit`: **36**
  - `eligibility`: **36**
  - `multi_claim`: **30**
  - `unanswerable`: **18**
  - `contradictory_outdated`: **15**
  - `ambiguous_incomplete`: **15**
- **Split Isolation Guarantee:** Split assignment (`assign_deterministic_family_split`) groups strictly by `family_id`, guaranteeing `dev_families ∩ test_families = ∅`. Enforced by `validate_no_family_leakage()` at dataset load, experiment start, and unit tests.
- **Gold Provenance Verification:** Every `doc_id`, `page_number`, and verbatim `gold_evidence_spans` substring was programmatically checked character-for-character against cleaned pages of the 11 SHA-256-verified official PDFs in `data/corpus_manifest.json` (`validate_gold_evidence_against_manifest(..., raw_dir=data/raw)` exited cleanly with `0` errors).
- **Human Annotation Status (`PENDING`):** All `150` records carry `annotation_status = "pending_human_review"`. They are **not** yet human-signed-off. Prior to thesis/paper submission, human annotators must review: (a) Hindi/Hinglish semantic equivalence per family, (b) atomic claim completeness, and (c) unanswerable/conflicting edge-case labels, transitioning reviewed records explicitly to `"human_approved"`.

---

## 3. Experimental Systems & Controlled Ablations

Implemented in `backend/app/evaluation/baselines.py` and `backend/app/evaluation/ablations.py`, all sharing unified `MeteredLLMClient` telemetry and identical `GroundedAnswerGenerator` answer formatting to isolate retrieval/reasoning architecture from prompt styling:

### Comparison Systems (A–D)
| System | Identifier | Retrieval & Reasoning Configuration | Context Budget Rule |
|---|---|---|---|
| **System A** | `system_a_vanilla_dense` | Dense `ChromaDenseRetriever` (`BAAI/bge-m3`), single-pass generation | Fixed `top_k = 5` |
| **System B** | `system_b_hybrid` | `HybridRetriever` (BGE-M3 dense + multilingual BM25 + RRF), single-pass generation | Fixed `top_k = 5` |
| **System C** | `system_c_budget_matched_hybrid` | `HybridRetriever` + single-pass generation | `(top_k, max_context_tokens)` derived strictly via `BudgetMatchedHybridRAGRunner.compute_matched_budget()` from `System D` DEV run |
| **System D** | `system_d_adapted_reasoning` | Full `ReasoningPipeline` (Decomposer v3 + Verifier v1 + EvidenceValidator + ConflictDetector + SufficiencyGate + TargetedRetriever + EligibilityEngine) | Frozen `top_k = 3`, DEV-calibrated `confidence_threshold` |

### Controlled Structural Ablations (`STANDARD_ABLATIONS`)
Each ablation modifies **exactly one** component inside `AdaptedReasoningRAGRunner`:
- `full`: Complete Proposed System D reference.
- `without_bm25`: Swaps `HybridRetriever` for `_DenseOnlyAdapter` (isolates BM25 + RRF contribution).
- `without_claim_decomposition`: Replaces LLM `ClaimDecomposer` with `_SingleWholeClaimDecomposer` emitting one single whole-question `FACTUAL` claim (eliminates decomposition LLM call).
- `without_sufficiency_gate`: Uses `_PassThroughGate` marking `SUFFICIENT` whenever any retrieved chunk exists.
- `without_targeted_retrieval`: Uses `_NoOpTargetedRetriever` (`retrieve_for_missing -> [], []`, `last_retrieval_calls = 0`) disabling Round-1 recovery.

---

## 4. Development-Only Threshold Calibration & Anti-Leakage Protocol

- Candidate thresholds: `DEFAULT_THRESHOLD_CANDIDATES = (0.4, 0.5, 0.6, 0.7, 0.8)`.
- `calibrate_threshold_on_dev()` (`backend/app/evaluation/calibration.py`) explicitly enforces `_assert_dev_only(questions)`: supplying even a single `EvaluationSplit.TEST` record raises `ValueError("Test-set leakage blocked...")`.
- Selection rule: maximizes the harmonic mean of `core_claim_coverage` and `abstention_precision` among candidates keeping `false_covered_rate <= 0.10` (falling back to best score when all exceed limit in degenerate runs).
- **Important Methodological Note:** As recorded in `CalibrationReport.note`, these confidence thresholds operate directly on **uncalibrated self-reported model confidence scores** and serve purely as discrete operating-point trade-offs selected prior to held-out testing.
- Once selected on `eval_dev.jsonl`, `calibration_report.json` and `matched_budget.json` freeze `selected_threshold`, `matched_top_k`, and `matched_max_context_tokens` before `--stage run_test` touches `eval_test.jsonl`.

---

## 5. Formal Metric Definitions & Edge-Case Rules

Defined formally in `backend/app/evaluation/metrics.py` (`METRIC_DEFINITIONS`):

- **Retrieval (`k = 5` unless budget-specified):** `recall_at_k`, `precision_at_k`, `mrr`, `gold_evidence_retrieval_rate` evaluated at `(doc_id, page_number)` pair granularity. Unanswerable questions without gold evidence (`gold_evidence_doc_ids == []`) are excluded from retrieval denominators and NEVER count as 0-recall penalties.
- **Reasoning & Safety:** `claim_coverage`, `core_claim_coverage`, `claim_verification_accuracy`, `false_covered_rate` (false `COVERED` verdicts on unanswerable/unsupported claims), `contradiction_precision`/`recall`/`f1`, `missing_evidence_detection_rate`, `targeted_retrieval_recovery_rate` (`recovered_round1_claims / missing_round0_core_claims`).
- **Answer Quality & RAGAS-Aligned Faithfulness:** `lexical_answer_f1` (automated heuristic token+number overlap F1 against verified reference; **not** human-verified semantic accuracy; exposed alongside compatibility alias `answer_correctness`), `faithfulness` (`1 - unsupported_assertions_count / total_assertions_count`, backed by `ResponseGroundingValidator` sentence & numeric checks + optional `llm_judge_faithfulness`), `citation_accuracy`, `citation_completeness`, `eligibility_outcome_correctness`, `clarification_correctness`.
- **Abstention & Cost:** `abstention_precision`, `abstention_recall`, `abstention_f1`, `incorrect_abstention_rate`, `unsupported_answer_rate`, `mean_e2e_latency_ms`, `median_e2e_latency_ms`, `mean_input_tokens`, `mean_output_tokens`, `peak_gpu_mb`.
- **Statistical Significance:** `paired_bootstrap_ci()` computes deterministic paired **cluster bootstrap** 95% confidence intervals grouped by `family_id` (`cluster_by_family=True`, `n_bootstrap = 500`, `seed = 42`) to account for correlated EN/HI/Hinglish translations within each concept family.
- **Undefined Denominators:** All metrics return `None` (serialized as `null`/`N/A`) rather than raising `ZeroDivisionError` when eligible denominators equal `0`.

---

## 6. Synthetic Engineering Dry-Run Verification (Non-Benchmark)

> **STRICT NOTICE:** All runs below used `--backend mock` (`DeterministicMockEvalLLMClient` + `FakeDeterministicEmbedder`) solely to verify software wiring, schema handling, metric denominators, checkpoint/resume recovery, and chart export prior to real GPU evaluation. **Zero benchmark conclusions or model capability claims can be drawn from these synthetic numbers.**

Executed end-to-end across all **45 DEV + 105 TEST** questions (`~32s` total runtime) into gitignored `data/processed/eval_dry_run/`:

- **Pipeline Execution:** Exited with code `0`; generated full `manifest.json`, `metrics.json`, `checkpoint.jsonl`, `per_question.csv`, `calibration_report.json`, `matched_budget.json`, and `paired_bootstrap_cis.json`.
- **Observed Mock Engineering Checkpoints (Synthetic):**
  - DEV sweep ran across $\tau \in \{0.4, 0.5, 0.6, 0.7, 0.8\}$ (`selected_threshold = 0.8`; `matched_budget = {top_k: 3, max_context_tokens: 400}`).
  - Ablation isolation behaved as engineered: `without_sufficiency_gate` increased mock `FalseCovRate` (`0.7778 -> 0.9444`); `without_targeted_retrieval` and `without_sufficiency_gate` reported `TargetedRecovery = N/A`; `without_claim_decomposition` dropped `CoreClaimCov` (`0.5714 -> 0.3095`).
  - Bugs uncovered and fixed during the 150-question dry run:
    1. `backend/app/understanding/profile_extractor.py`: regex character class `[\d,]+` matched punctuation-only commas (`"Mudra loan, ..."`) causing `ValueError` in `_scale_amount` — tightened to `\d[\d,]*` with regression tests in `test_understanding.py`.
    2. `backend/app/evaluation/baselines.py`: `_NoOpTargetedRetriever` aligned to `ReasoningPipeline`'s exact `retrieve_for_missing(...)` interface and `last_retrieval_calls = 0` telemetry attribute.
    3. `backend/app/evaluation/hf_llm_client.py`: `_extract_clean_json_text` normalized markdown JSON code fences cleanly to raw parseable JSON strings.
- **Generated Artifacts Verified (`data/processed/eval_dry_run/charts/`):** `baseline_comparison.{csv,md}`, `ablation_comparison.{csv,md}`, `paired_bootstrap_ci.{csv,md}`, `10` pure-Python SVG charts, and `evaluation_report.html` (explicitly watermarked `SYNTHETIC ENGINEERING VALIDATION`).

---

## 7. Kaggle GPU Reproducibility Protocol

Designed in `notebooks/kaggle_gpu_evaluation.ipynb` and `backend/app/evaluation/hf_llm_client.py` (`HuggingFaceTransformersClient`):

- **Verified Open-Weight Model Provenance & Licenses:**
  - Generation/Reasoning LLM: `Qwen/Qwen2.5-7B-Instruct` (**Apache-2.0 License**, `https://huggingface.co/Qwen/Qwen2.5-7B-Instruct`)
  - Multilingual Dense Retriever: `BAAI/bge-m3` (**MIT License**, `https://huggingface.co/BAAI/bge-m3`)
- **Hardware-Adaptive Precision Policy (`quantization="auto"`):**
  - `<= 18 GB` per-GPU VRAM (e.g., Kaggle Tesla T4 `15 GB` / T4 x2): 4-bit NF4 via `BitsAndBytesConfig` (`bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`).
  - `> 18 GB` per-GPU VRAM (e.g., Kaggle NVIDIA L4 `24 GB` / A100): native `bfloat16` (if supported) or `float16`.
  - Decoding: deterministic greedy decoding (`temperature=0.0`, `do_sample=False`).
- **Execution Sequence:**
  1. `python scripts/build_knowledge_base.py --stage all` (or load private Kaggle dataset + `--stage verify` SHA-256 verification).
  2. `python scripts/run_evaluation_experiment.py --stage gpu_smoke --backend hf --quantization auto --embedding-device cuda --output-dir /kaggle/working/eval_results` (verifies model load, retrieval, JSON inference, and VRAM on DEV smoke items prior to sweeps).
  3. `python scripts/run_evaluation_experiment.py --stage calibrate_dev --backend hf --quantization auto --embedding-device cuda --allow-pending-annotations --output-dir /kaggle/working/eval_results` (omit `--allow-pending-annotations` once [docs/evaluation_dataset_review.md](evaluation_dataset_review.md) human sign-off completes).
  4. `python scripts/run_evaluation_experiment.py --stage run_ablations --split dev --backend hf ...`
  5. `python scripts/run_evaluation_experiment.py --stage run_test --backend hf ...` (requires explicit `APPROVE_HELD_OUT_TEST = True` gate in the notebook).
  6. `python scripts/generate_evaluation_charts.py --input-dir /kaggle/working/eval_results --output-dir /kaggle/working/eval_results/charts`
- **Resumability & Compatibility Guards:** Every run appends question-level JSONL records immediately to `checkpoint.jsonl` paired with a SHA-256 `checkpoint_config.json` fingerprint; incompatible resume configurations fail fast (`ValueError`), preventing mixed-model or mixed-threshold checkpoints.

---

## 8. Known Remaining Application Issues & Limitations Requiring Future Work

Documented transparently across Milestones 4–9A prior to formal GPU benchmarking and thesis sign-off:

1. **Over-Abstention on 3B Local Model:** In Milestone 4E live evaluation (`qwen2.5:3b-instruct`), 1 of 4 local end-to-end queries exhibited overly conservative abstention despite partial evidence — targeted for 3B vs. 7B comparative error analysis in Kaggle experiments.
2. **Hinglish Decomposition Devanagari Conversion Regression:** `qwen2.5:3b-instruct` intermittently converted Romanized Hinglish `source_phrase`/`original_text` strings into Devanagari script even under prompt `v3`, causing script-fidelity and search-query drift.
3. **Paraphrase / Semantic False-Negative Verification:** Strict verbatim `cited_span` rules reduce hallucination but can cause `ClaimVerifier` (`qwen2.5:3b/7b`) to label valid paraphrases or multi-sentence statutory conditions as `neutral` (false negatives).
4. **Spurious `missing_info` Claim Emission:** Decomposer prompts occasionally emit superfluous `missing_info` claims on straightforward factual queries, triggering avoidable clarification or partial-sufficiency flags.
5. **Unrecovered Live Targeted Retrieval Round:** In local 3B live testing, Round-1 `TargetedRetriever` calls frequently failed to convert initially `missing` core claims into `covered` when official circulars dispersed definitions across distant pages or tables.
6. **Temporal & Multi-Document Corpus Conflicts:** Official documents span revisions (e.g., PM-Kisan 2020 Operational Guidelines vs. 2025 Lok Sabha FAQ e-KYC updates; PMAY-G modified 2024–29 Awaas+ exclusion criteria; Sukanya Samriddhi historical 2019–20 rules vs. 2024 G.S.R. 109(E) 8.2% interest notification). Automated date-based conflict resolution remains intentionally disabled until verified machine-readable supersession metadata is added.
7. **Slow Local CPU Inference Latency:** Concurrent local `qwen2.5:3b-instruct` + CPU `BAAI/bge-m3` execution averaged `~43.7 s` per E2E query (`~11.6–11.9 GB` RAM on Ryzen 7 7730U / 16 GB RAM), making local CPU unsuitable for 150-question multi-baseline benchmarking.
8. **Optional Local Speech Weights Unbundled:** Local `WhisperLocalAdapter` and `IndicTTSAdapter` interfaces exist in `backend/app/voice/`, but local ASR/TTS neural model weights remain uninstalled on resource-constrained CPU hardware; browser Web Speech API (`SpeechRecognition` / `speechSynthesis`) is used in development.
9. **Browser Visual & Live Integration Testing Scope:** Milestone 8 verified frontend TypeScript, ESLint, 8 Vitest suites, production Vite bundle, and localhost preview connectivity, but comprehensive cross-browser visual regression (mobile viewports, screen readers, slow network throttling) remains open.
10. **Live Microphone & Audio Hardware Acceptance Testing:** End-to-end physical microphone capture and non-Chrome browser `SpeechRecognition` behavior have not been verified in automated hardware-in-the-loop browser tests (mitigated via editable voice-to-text composer confirmation).
11. **Evaluation Dataset Human Sign-Off Pending:** All `150` items in `data/evaluation/` remain `"pending_human_review"` and await systematic manual annotation review alongside Milestone 9B Kaggle execution results.
