# Milestone 9 — Evaluation Reliability, Grounded Presentation & Inference Caching Report

**Pre-Task Baseline Commit:** `b520fea`  
**Live GPU Experiment Status:** **Offline verified; awaiting Kaggle re-execution.** No Kaggle GPU metric improvements or wall-clock speedups are claimed until re-measured directly on Kaggle after pulling this commit.

---

## 1. Executive Summary

Following the `pmk_fam_01` (EN/HI/Hinglish) DEV pilot on Kaggle (`Qwen/Qwen2.5-7B-Instruct` 4-bit + `BAAI/bge-m3`), all three answers recovered the official `₹6,000` annual benefit cleanly with `9/9` valid verifier pairs, yet evaluation diagnostics surfaced zero citation accuracy, zero English `Recall@k`, `50%` faithfulness, raw `v4` imperative strings echoed in fallback output, and redundant LLM inference across calibration threshold sweeps. This milestone resolves those confirmed metric, generation, and runtime bottlenecks without weakening evaluation criteria or inflating scores.

---

## 2. Evaluation Metric Audit (Part A)

### 2.1 Confirmed Implementation Bugs vs. Legitimate Annotation/Metric Limitations

| Question Audited | Root Classification | Exact Code / Corpus Cause | Resolution Implemented |
| :--- | :--- | :--- | :--- |
| **1. Citation accuracy & completeness = 0% despite genuine citations** | **Code Bug + Corpus Redundancy** | (a) `baselines.py` iterated `rr.chunk_store.values()` in alphabetical `chunk_id` order (`pm_kisan_pmkisan_ls_q2589_2025_...` ahead of `pm_kisan_pmkisan_operational_guidelines_2020_...`), placing the Parliament annex citation `[CIT-1]` first; (b) `baselines.py` filtered `doc_id` and `page_number` separately (`_aligned_cited_ids_and_pages` bug risk when `page_number` is `None`); (c) `pmk_fam_01` only listed `(operational_guidelines_2020, p. 2)` as gold even though `pmkisan_ls_q2589_2025` Page 1 and `operational_guidelines_2020` Page 10 also explicitly verify `₹6,000/year`. | Preserved strict gold-page `citation_accuracy` & `citation_completeness` completely uninflated. Fixed positional `(doc_id, page_number)` alignment in [baselines.py](file:///D:/Major_Project/backend/app/evaluation/baselines.py) and added separate supplementary reporting for independently reviewed alternative corpus evidence (`alternative_gold_doc_ids`, `alternative_gold_pages`, `citation_accuracy_with_reviewed_alternatives`) in [metrics.py](file:///D:/Major_Project/backend/app/evaluation/metrics.py) & [models.py](file:///D:/Major_Project/backend/app/evaluation/models.py). |
| **2. English `Recall@k` = 0% while HI/Hinglish = 100%** | **Ordering Bug + Multi-Doc Corpus Redundancy** | `pipeline.py` sorted `chunk_store` lexicographically by `chunk_id`, and `AdaptedReasoningRAGRunner` sliced `retrieved_doc_ids[:k]` in alphabetical ID order rather than retrieval score order—pushing `operational_guidelines_2020` behind alphabetically earlier docs when >`k` chunks existed. Simultaneously, `pmkisan_ls_q2589_2025` Page 1 matched English phrase *"annual financial benefit"* while `pmk_fam_01` annotated only `operational_guidelines_2020` Page 2. | Sorted retrieved chunks by `(retrieval_round, -retrieval_score, chunk_id)` in [baselines.py](file:///D:/Major_Project/backend/app/evaluation/baselines.py). Added separate `recall_at_k_with_reviewed_alternatives` & `precision_at_k_with_reviewed_alternatives` when reviewed alternative pages are provided cleanly. |
| **3. Hinglish faithfulness = 0% (50% overall) despite quoting exact evidence** | **3 Interlocking Code Bugs** | (a) `GroundedAnswerGenerator.generate()` omitted `json_schema` when calling `llm_client.generate()`, causing JSON schema failures on Qwen2.5-7B and falling back cleanly to `_build_deterministic_answer`; (b) `_evaluate_assertion_stats` audited `raw_llm_outputs[-1]` (the rejected pre-fallback LLM draft!) even when fallback replaced the served response with verbatim verified quotes, and used `min(total_a, max(1, len(val.errors)))` which blamed answer-level script/formatting errors onto assertions; (c) `ResponseGroundingValidator` lacked per-assertion `unsupported_assertion_indices` tracking and light English stem matching (`_stem_en`). | Passed `get_generation_json_schema()` in [generator.py](file:///D:/Major_Project/backend/app/generation/generator.py); separated `unsupported_assertion_indices` from `global_grounding_errors` in [validator.py](file:///D:/Major_Project/backend/app/generation/validator.py); recorded `generation_path`, `generation_used_fallback`, and `llm_draft_validation_passed` transparently on `QuestionRunResult` so raw LLM rejection rates (`llm_draft_validation_pass_rate`, `generation_fallback_rate`) remain visible while served deterministic assertions are evaluated accurately. |
| **4. `claim_verification_accuracy` (100%) & `false_covered_rate` (0%)** | **Misleading Naming + Partial-Corpus Blind Spot** | `claim_verification_accuracy` computed `verifier_pairs_valid / verifier_pairs_total`, which checks `EvidenceValidator` syntactic/span rules ONLY—not semantic gold label accuracy (so `9/9` valid spans yield `100%` even on semantically wrong-scheme `SUPPORTS` labels if not caught). Meanwhile, `false_cov = covered_core if not corpus_answerable else 0` missed over-coverage (`covered_core > expected_sup_core`) on `PARTIAL_CORPUS` items. | Added explicit `verifier_structural_validity_rate` & `gold_evidence_backed_coverage` in [metrics.py](file:///D:/Major_Project/backend/app/evaluation/metrics.py), clearly marked `claim_verification_accuracy` as deprecated structural alias in `METRIC_DEFINITIONS`, and caught `covered_core > expected_sup_core` in [baselines.py](file:///D:/Major_Project/backend/app/evaluation/baselines.py). |
| **5. `answer_correctness` == `lexical_answer_f1`** | **Confirmed Duplicate Alias** | `metrics.py` emitted the identical `_token_f1` float under both `"lexical_answer_f1"` and `"answer_correctness"`. | Retained `"answer_correctness"` purely as a documented deprecated compatibility alias for chart scripts (`generate_evaluation_charts.py` column headers display `LexicalAnsF1(Heur.)`), clearly distinguished from `llm_judge_correctness`. |
| **6. Multilingual tokenization & extraction** | **Regex Bug + Cross-Lingual Limitation** | (a) `_NUM_TOK_RE` (`\d+(?:[.,]\d+)?`) split Indian multi-comma numbers (`1,20,000` -> `1,20`) and did not translate Devanagari numerals (`६,०००` -> `6000`); (b) All `expected_answer` fields in `eval_dev.jsonl` / `eval_test.jsonl` are written in English even for `hi` & `hinglish` questions, structurally penalizing Hindi/Hinglish answers on English token F1 (`~54.69%`). | Fixed Devanagari numeral translation, Unicode NFC normalization, and multi-comma regex `\d+(?:,\d+)*(?:\.\d+)?` inside `_token_f1` in [metrics.py](file:///D:/Major_Project/backend/app/evaluation/metrics.py), without inflating cross-lingual F1 via fake translation. |

---

## 3. Grounded Answer Generation Fixes & Telemetry (Part B)

Inspection confirmed that the EN and Hinglish pilot outputs (`"- State the exact annual financial benefit amount... [CIT-1] — \"...\""`) came from the **deterministic fallback path (`_build_deterministic_answer`)** after the LLM output failed JSON schema/validator checks (`used_fallback=True`, omitted `"assertions"` because `json_schema` was not sent).

Fixes implemented without hardcoding any scheme-specific answers:
- Added `is_information_requirement()` and `get_generation_json_schema()` in [prompts.py](file:///D:/Major_Project/backend/app/generation/prompts.py): `format_verified_facts_block()` labels imperative/question `v4` claims as `"Query Topic (do NOT copy as fact)"` and instructs the generation LLM to synthesize natural declarative facts strictly from `"Supporting Text"`.
- Added `_format_deterministic_fact_bullet()` in [generator.py](file:///D:/Major_Project/backend/app/generation/generator.py) so fallback answers in `en`, `hi`, and `hinglish` never echo imperative prompts like `"State the exact..."`, directly present the cited verified official evidence snippet (`[CIT-k]`), preserve beneficiary conditions, localize conflict/unresolved headers across `en`/`hi`/`hinglish`, and pass `json_schema=get_generation_json_schema()` on the LLM path.
- Added explicit telemetry (`generation_path`: `llm_grounded` | `deterministic_fallback` | `technical_fallback` | `deterministic_no_evidence` | `deterministic_short_circuit`, plus `generation_used_fallback`, `generation_fallback_reason`, `generation_model_name`, `llm_draft_validation_passed`) across [models.py](file:///D:/Major_Project/backend/app/generation/models.py), [evaluation/models.py](file:///D:/Major_Project/backend/app/evaluation/models.py), and [runner.py](file:///D:/Major_Project/backend/app/evaluation/runner.py).

---

## 4. Persistent Exact-Request Inference Cache & Safeguards (Part C)

Implemented in [cache.py](file:///D:/Major_Project/backend/app/evaluation/cache.py) and wired into [run_evaluation_experiment.py](file:///D:/Major_Project/scripts/run_evaluation_experiment.py):
- **Cryptographic Exactness (`INFERENCE_CACHE_FORMAT_VERSION = "v1"`):** SHA-256 key covers `cache_format_version`, `split_namespace`, `backend`, `model_name`, immutable `model_revision` (via `HuggingFaceTransformersClient.resolve_model_revision()`), `quantization`, `system_prompt`, `prompt`, `json_mode`, canonical `json_schema`, `temperature`, `do_sample`, `num_ctx`, `num_predict`, `seed`, and `execution_settings` (`prompt_versions`).
- **Strict Non-Equivalence Exclusion:** Any change to threshold-induced retrieved passages, targeted reformulation prompts, generation facts blocks, model revision, quantization, seed, or decoding limits hashes to a different key (`cache_miss`). Calls with `temperature > 0.0` bypass the cache completely.
- **No Poisoned Cache Entries:** Transport/response errors, empty text, `prompt_truncated=True`, and invalid JSON when `json_mode`/`json_schema` is set are never persisted. Corrupt JSON files on disk are cleanly removed and recomputed.
- **Atomic Writes & Split Isolation:** Entries are persisted atomically via `tempfile.mkstemp` + `fsync` + `os.replace` under `<cache_dir>/split_dev/` and `<cache_dir>/split_test/`. `DEV` entries can never match or leak into held-out `TEST`.
- **Honest Latency & Telemetry Separation:** `MeteredLLMClient`, `QuestionRunResult`, `ExperimentRunManifest`, and `metrics["performance"]` report `llm_calls` separately from `actual_inference_calls` (`cache_hits` vs. `cache_misses`), keep hit latency at `0.0 ms`, and track `mean_actual_llm_latency_ms` alongside `uncached_question_mean_llm_latency_ms` (computed solely over uncached questions) so cached speedups are never presented as uncached model latency.

---

## 5. Verification Results & Experimental Integrity (Parts D & E)

- **Dataset Split & Approval Invariants:** `eval_dev.jsonl` (`45` items) and `eval_test.jsonl` (`105` items) were untouched; zero held-out gold answers were inspected for tuning; all `150` items retain `annotation_status: "pending_human_review"`.
- **Lint & Formatting:**
  - `.venv\Scripts\ruff.exe check backend scripts` -> `All checks passed!`
  - `.venv\Scripts\ruff.exe format --check backend scripts` -> `98 files already formatted`
- **Backend Automated Test Suite + Coverage:**
  - `.venv\Scripts\python.exe -m pytest --cov=app --cov-report=term-missing backend/tests -q` -> **`311 passed in 37.48s`**, **`91%` overall coverage** (includes `6` new test functions covering all metric, citation alignment, alternative evidence, generation fallback/schema, cache equivalence/invalidation/split isolation, checkpoint resume, performance telemetry, and mocked `dry_run` CLI checks in [test_evaluation_reliability.py](file:///D:/Major_Project/backend/tests/unit/test_evaluation_reliability.py)).
- **Mocked 3-Question DEV Pilot (`--stage gpu_smoke --backend mock --max-questions 3`):**
  - Clean exit `0`, `held_out_test_touched: false`, `prompt_versions: {"decomposition": "v4", "verification": "v2", "generation": "v1"}`, aligned `[doc_id]`/`[page]` citations, `generation_path: "llm_grounded"`, `llm_draft_validation_passed: true`, and `cache_hits: 1` on repeated identical verification calls across EN -> HI/Hinglish.
- **Frontend Verification (`D:\Major_Project\frontend`):**
  - `npm run typecheck` (`tsc -b --noEmit`): passed
  - `npm run lint` (`eslint .`): passed
  - `npm test` (`vitest run`): `2` test files passed, `8 passed`
  - `npm run build` (`tsc -b && vite build`): `built in 3.25s`

---

## 6. Exact Kaggle Execution Commands & Artifact Paths (Part F)

After pulling latest `main` and **restarting the Kaggle Python runtime/kernel**:

```bash
git -C /kaggle/working/Major_project pull --ff-only origin main
git -C /kaggle/working/Major_project rev-parse --short HEAD
```

### A. Re-Run 3-Question DEV Pilot (`pmk_fam_01` EN/HI/Hinglish)
```bash
python scripts/run_evaluation_experiment.py \
    --stage gpu_smoke \
    --backend hf \
    --quantization auto \
    --embedding-device cuda \
    --max-questions 3 \
    --output-dir /kaggle/working/eval_pilot
```
- **Expected Artifacts:** `/kaggle/working/eval_pilot/gpu_smoke_report.json`, `/kaggle/working/eval_pilot/inference_cache/split_dev/`
- Inspect `samples[*].generation_path`, `generation_used_fallback`, `llm_draft_validation_passed`, `cited_doc_ids`, and `actual_inference_calls` before launching full DEV calibration.

### B. Full DEV Threshold Calibration & Ablations (`eval_dev.jsonl`, `N=45`)
```bash
python scripts/run_evaluation_experiment.py \
    --stage calibrate_dev \
    --backend hf \
    --quantization auto \
    --embedding-device cuda \
    --allow-pending-annotations \
    --output-dir /kaggle/working/eval_results
```
- **Expected Artifacts:**
  - `/kaggle/working/eval_results/calibration_report.json`
  - `/kaggle/working/eval_results/matched_budget.json`
  - `/kaggle/working/eval_results/dev_calibration_threshold_*/{checkpoint.jsonl,checkpoint_config.json,manifest.json,metrics.json,per_question.csv}`
  - `/kaggle/working/eval_results/inference_cache/split_dev/`
- **Safe Resume After Timeout:** Re-run the exact same command without `--no-resume` using the same `--output-dir`. Existing `checkpoint.jsonl` rows skip completed questions immediately (verifying identical `config_fingerprint`), and existing `inference_cache/split_dev/` reuses prior exact deterministic calls safely. Pass `--no-cache` if an uncached wall-clock timing audit is desired.
- **Held-Out Gate:** Do **NOT** execute `--stage run_test` until DEV calibration outputs and human annotation status (`docs/evaluation_final_review.md`) are reviewed and signed off.
