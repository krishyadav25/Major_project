# Final Research Evaluation Readiness Report

**Base Commit Before Readiness Hardening:** `9fb215f`  
**Scope:** Final metric integrity audit, research integrity & human-approval gate, frozen experiment specification, and reproducible Kaggle held-out execution notebook — prepared without repeating completed Kaggle GPU DEV calibration (`28.38 min`) or ablations (`24.01 min`).

---

## 1. Metric Integrity Audit (`false_covered_rate = 105.56%` & Calibration Threshold `0.8`)

### 1.1 Historical Kaggle DEV Findings Preserved Without Alteration
- Completed Kaggle GPU DEV experiments recorded:
  - DEV threshold calibration sweep (`tau in {0.4, 0.5, 0.6, 0.7, 0.8}`): `28.38 minutes` -> all five configurations produced identical reported metrics, selecting **`confidence_threshold = 0.8`** and derived matched budget **`top_k = 3`**, **`max_context_tokens = 400`**.
  - DEV controlled ablation suite: `24.01 minutes` -> **`without_sufficiency_gate`** reported `false_covered_rate = 105.56%` (`19 / 18`).
- **Recalculation Boundary:** Because the prior Kaggle session did not export its raw `checkpoint.jsonl` / per-question JSON results ZIP, **exact corrected `false_covered_rate` for the historical `without_sufficiency_gate` run cannot be recomputed offline without fabricating outputs**. Historical values remain documented as-reported, and the mathematical root causes are proven directly against `eval_dev.jsonl` (`N = 45`).

### 1.2 Root Cause of `105.56%` (`19 / 18`): Two Genuine Calculation Bugs
Inspection of [baselines.py](file:///d:/Major_Project/backend/app/evaluation/baselines.py), [metrics.py](file:///d:/Major_Project/backend/app/evaluation/metrics.py), and [eval_dev.jsonl](file:///d:/Major_Project/data/evaluation/eval_dev.jsonl) (`18` annotated unsupported gold claims across `pmk_fam_08`, `pmjay_fam_08`, `pmayg_fam_08`, `ssy_fam_07` Claim 1, `ssy_fam_08`, `ssy_fam_10`) established:

1. **Missing `expected_supported` Allowance on `corpus_answerable=False` Partial Items (`baselines.py`):**
   - Previously, `AdaptedReasoningRAGRunner.evaluate_question` assigned `false_cov = covered_core` unconditionally whenever `not question.corpus_answerable`.
   - In `eval_dev.jsonl`, two partial-corpus families carry `corpus_answerable = False` while still having `1` legally supported core claim (`expected_supported = True`): `pmayg_fam_04` (`[(core, True)]`, `0` unsupported gold claims) and `ssy_fam_07` (`[(core, True), (core, False)]`, `1` supported + `1` unsupported). Covering legally supported claims on these items inflated numerator `false_covered_sum` without adding matching gold unsupported claims to denominator `unsupported_claim_sum` (`18`).
   - Additionally, `elif covered_core > expected_sup_core` penalized extra atomic sub-claims on fully supported `corpus_answerable = True` items even when `0` unsupported gold claims existed.
2. **Numerator-vs-Denominator Unit Mismatch Under Multi-Claim Decomposition (`metrics.py`):**
   - `_PassThroughGate` (`without_sufficiency_gate`) marks every non-`MISSING_INFO` predicted claim as covered when any chunk exists. Multi-claim decomposition (`v4`) can split a single question (`unsup_all = 1`) into `>= 2` predicted core claims, causing `false_covered_sum` (predicted claims) to exceed `unsupported_claim_sum` (annotated gold claims = `18`), e.g., `19 / 18 = 1.0556` (`105.56%`).

### 1.3 Fixes Implemented (Zero Percentage Clamping)
- **`backend/app/evaluation/baselines.py` (`_compute_false_covered_count`):** Shared cleanly by `_StandardBaselineRunner` and `AdaptedReasoningRAGRunner`. Subtracts `expected_sup_core` whenever `expected_claims` exists (`covered_core - expected_sup_core` strictly when `expected_unsup > 0 or not corpus_answerable`), returning `0` when all expected claims on a `corpus_answerable` question are supported.
- **`backend/app/evaluation/metrics.py` (`compute_all_metrics` & `METRIC_DEFINITIONS`):**
  - Aligns numerator and denominator units **without clamping** by accumulating `unsupported_claim_slots_sum = sum(max(unsup_all, pred_unsup_core, false_covered_count))`, where `pred_unsup_core` measures excess predicted core claims on unsupported/partial items. Because `0 <= false_covered_count <= q_unsup_slots` per question by construction, `false_covered_rate` is naturally bounded in `[0.0, 1.0]`.
  - Adds transparent companion metrics `false_covered_question_rate` (`[0.0, 1.0]` question-level incidence) and `false_covered_gold_claim_ratio` (unbounded raw ratio vs. `unsup_all`).

### 1.4 Why `selected_threshold = 0.8` Needs No Recalibration
- In `backend/app/evaluation/calibration.py` (`calibrate_threshold_on_dev`), `winner` selects `max(pool, key=lambda p: (p.harmonic_score, -(p.false_covered_rate or 0.0), p.threshold))`, breaking ties toward highest conservatism (`p.threshold`).
- Because `Qwen2.5-7B-Instruct` with `verification v2` produced bimodal confidences (`SUPPORTS`/`CONTRADICTS` at `>= 0.8`, rejected/missing at `NEUTRAL`), all five candidates `{0.4, 0.5, 0.6, 0.7, 0.8}` produced identical predicted coverage and verification outputs on `eval_dev.jsonl`. Regardless of denominator normalization, tie-breaking remains strictly identical across all five points, leaving **`selected_threshold = 0.8`** mathematically unchanged (`matched_top_k = 3`, `matched_max_context_tokens = 400`).

---

## 2. Research Integrity, Approval Checklist & Exposure Protocol

- Detailed human sign-off protocol created at [evaluation_approval_checklist.md](file:///d:/Major_Project/docs/evaluation_approval_checklist.md), cross-referencing all 50 concept cards in [evaluation_final_review.md](file:///d:/Major_Project/docs/evaluation_final_review.md) and [evaluation_dataset_review.md](file:///d:/Major_Project/docs/evaluation_dataset_review.md).
- **Annotations Not Auto-Approved:** All `150` items (`45` DEV / `15` families; `105` TEST / `35` families) remain **`annotation_status = "pending_human_review"`**. Split boundaries remain completely untouched (`0` cross-split family overlap).
- **Held-Out Exposure Disclosure & Sensitivity Subsets (No Held-Out Tuning):**
  - Prompt/validator engineering (`decomp v4`, `verif v2`, `gen v1`) and threshold calibration used strictly `eval_dev.jsonl` and independent synthetic tests (`0` held-out TEST tuning).
  - Documented post-TEST sensitivity subsets to report alongside full `TEST` (`N = 105`, `35` families):
    - **Subset A (`N = 84`, `28` families):** Excludes `7` scheme/topic-adjacent families sharing statutory area with DEV/smoke exploration (`pmk_fam_02`, `pmk_fam_03`, `pmayg_fam_01`, `pmayg_fam_02`, `pmayg_fam_03`, `pmayg_fam_05`, `pmayg_fam_06`).
    - **Subset B (`N = 54`, `18` families):** Excludes both adjacent families and the `12` TEST families whose gold labels/translations were audited during 9B/9C (`pmk_fam_05`, `pmk_fam_09`, `pmk_fam_10`, `pmjay_fam_01`, `pmjay_fam_05`, `pmjay_fam_09`, `pmmy_fam_09`, `pmayg_fam_02`, `pmayg_fam_06`, `ssy_fam_05`, `ssy_fam_06`, `ssy_fam_09`).

---

## 3. Frozen Configuration & Final Kaggle Notebook

1. **Frozen Experiment Config ([final_evaluation_config.json](file:///d:/Major_Project/configs/final_evaluation_config.json)):**
   - **LLM / Embedding:** `Qwen/Qwen2.5-7B-Instruct` (`4bit` NF4, `temperature = 0.0`, Apache-2.0) and `BAAI/bge-m3` (`cuda`, MIT); runtime resolves and logs exact immutable snapshot commit SHAs (`model.config._commit_hash` via `HuggingFaceTransformersClient` & `experiment_summary.json`).
   - **Hardware:** Dual NVIDIA Tesla T4 GPUs (`2 x 15 GB`, `device_map = "auto"`).
   - **Prompts / Budget / Threshold:** `decomposition = "v4"`, `verification = "v2"`, `generation = "v1"`, `selected_threshold = 0.8`, `matched_top_k = 3`, `matched_max_context_tokens = 400`, `seed = 42`, `bootstrap_samples = 500`.
   - **Verified SHA-256 Fingerprints:**
     - `data/corpus_manifest.json`: `8b4c0c4ab5b1e4387a97b01acfa6c325e1ea88e368dd32c7aa7de0246a1902ef`
     - `data/evaluation/evaluation_dataset.jsonl`: `b4993314b726cdb503b631a892b152f86f068073568e7f7f0fc939df5e2b2e83`
     - `data/evaluation/eval_dev.jsonl`: `a3c6210743e462a6388935037d5096ca8f45d7f99d2ed9a3519898ee78f83ad1`
     - `data/evaluation/eval_test.jsonl`: `fc62a1f3c970918e37efbdd3dcf734011c0c56fd7115e46c23fc43a9df9ebc6a`
2. **CLI Support ([run_evaluation_experiment.py](file:///d:/Major_Project/scripts/run_evaluation_experiment.py)):** Added `--config` (validates frozen SHA-256 hashes and prompt versions cleanly, loads `0.8 / 3 / 400`, writes `matched_budget.json`) and `--model-revision`, logging `model_revision_resolved`, `frozen_config_sha256`, and `git_commit` into `experiment_summary.json`.
3. **Final Kaggle Notebook ([kaggle_final_evaluation.ipynb](file:///d:/Major_Project/notebooks/kaggle_final_evaluation.ipynb)):**
   - Verifies GPU (`Dual T4`), clones/pins commit (`PINNED_GIT_COMMIT`), verifies dataset/manifest SHA-256 digests, attaches/verifies private corpus & GPU `BGE-M3` + `BM25` index, blocks on `APPROVE_HELD_OUT_TEST = False` & `ALLOW_PENDING_ANNOTATIONS = False` (`validate_all_human_approved`), skips repeated calibration/ablations, executes `--stage run_test` across Systems `A, B, C, D` + paired bootstrap CIs with resumable checkpoints (`try...finally` checkpoint backup), generates publication charts & post-TEST contamination-sensitivity subsets, and runs **automatic private results ZIP export ENABLED BY DEFAULT** (`AUTO_EXPORT_ZIP = True` -> `/kaggle/working/final_eval_artifacts.zip` with `zipfile.testzip()` integrity check).

---

## 4. Verification Results

All checks ran cleanly after the final code/notebook edits:
- **Ruff Check (`ruff check backend scripts`):** `All checks passed!`
- **Ruff Format (`ruff format --check backend scripts`):** `98 files already formatted`
- **Backend Automated Suite (`pytest --cov=app --cov-report=term-missing backend/tests -q`):** **`313 passed in 38.51s`**, **91% total coverage** (`baselines.py`: `92%`, `metrics.py`: `94%`, `calibration.py`: `96%`), including new audit/config/notebook regression tests in [test_evaluation_reliability.py](file:///d:/Major_Project/backend/tests/unit/test_evaluation_reliability.py).
- **Frontend Verification (`npm run typecheck`, `lint`, `test`, `build`):** All passed (`2` test files, `8 passed`; production bundle built cleanly in `3.81s`).

---

## 5. Exact Remaining Pre-Launch Steps

1. Perform final human sign-off on [evaluation_approval_checklist.md](file:///d:/Major_Project/docs/evaluation_approval_checklist.md) (update `"annotation_status"` -> `"human_approved"` cleanly and refresh SHA-256 hashes in [final_evaluation_config.json](file:///d:/Major_Project/configs/final_evaluation_config.json)).
2. Open [kaggle_final_evaluation.ipynb](file:///d:/Major_Project/notebooks/kaggle_final_evaluation.ipynb) on Kaggle (Dual T4), set `PINNED_GIT_COMMIT` to the pushed HEAD SHA and `APPROVE_HELD_OUT_TEST = True`, execute all cells, and download `/kaggle/working/final_eval_artifacts.zip` cleanly.
