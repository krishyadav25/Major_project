# Final Evaluation Human Approval Checklist & Held-Out Exposure Protocol

> **Current Gate Status:** **BLOCKED FOR FORMAL BENCHMARK UNTIL HUMAN SIGN-OFF.**  
> All **150** evaluation items (`45` DEV / `15` families; `105` TEST / `35` families) currently remain **`annotation_status = "pending_human_review"`**. This repository **must not** auto-approve annotations in code or weaken `validate_all_human_approved(...)`.

---

## 1. Frozen Dataset & Corpus Verification Fingerprints

Before signing off or launching formal held-out evaluation on Kaggle (`eval_test.jsonl`), confirm exact SHA-256 integrity matches the frozen dataset artifacts below:

| Artifact | Split / Scope | Count | SHA-256 Digest |
| :--- | :--- | :--- | :--- |
| [corpus_manifest.json](file:///d:/Major_Project/data/corpus_manifest.json) | 11 Verified Official PDFs | 217 pages | `8b4c0c4ab5b1e4387a97b01acfa6c325e1ea88e368dd32c7aa7de0246a1902ef` |
| [evaluation_dataset.jsonl](file:///d:/Major_Project/data/evaluation/evaluation_dataset.jsonl) | Combined DEV + TEST | 150 items / 50 families | `b4993314b726cdb503b631a892b152f86f068073568e7f7f0fc939df5e2b2e83` |
| [eval_dev.jsonl](file:///d:/Major_Project/data/evaluation/eval_dev.jsonl) | Development Calibration & Ablation Split | 45 items / 15 families | `a3c6210743e462a6388935037d5096ca8f45d7f99d2ed9a3519898ee78f83ad1` |
| [eval_test.jsonl](file:///d:/Major_Project/data/evaluation/eval_test.jsonl) | Held-Out Final Comparison Split | 105 items / 35 families | `fc62a1f3c970918e37efbdd3dcf734011c0c56fd7115e46c23fc43a9df9ebc6a` |

Invariant checks verified:
- `validate_no_family_leakage`: `0` shared `family_id` values between `eval_dev.jsonl` and `eval_test.jsonl`.
- `validate_gold_evidence_against_manifest`: `0` invalid `doc_id` or page-range citations across all 150 items.

---

## 2. Human Reviewer Pre-Release Approval Checklist

Reviewers should inspect the complete semantic cards and translation tables in [evaluation_final_review.md](file:///d:/Major_Project/docs/evaluation_final_review.md) and [evaluation_dataset_review.md](file:///d:/Major_Project/docs/evaluation_dataset_review.md), then check every gate below before approving held-out `TEST` execution:

### 2.1 Verification of All 19 Corrected Families
- `[ ]` **11 Final Consistency Pass (`TASK-1 / REVIEW-2`) Families Verified:** `pmk_fam_05`, `pmk_fam_10`, `pmjay_fam_01`, `pmjay_fam_05`, `pmjay_fam_09`, `pmayg_fam_06`, `ssy_fam_05`, `ssy_fam_06`, `ssy_fam_07` (`DEV`), `ssy_fam_08` (`DEV`), `ssy_fam_09`.
- `[ ]` **8 Prior Audit (`PRIOR-9C`) Families Verified:** `pmk_fam_06` (`DEV`), `pmk_fam_08` (`DEV`), `pmk_fam_09`, `pmmy_fam_02` (`DEV`), `pmmy_fam_09`, `pmayg_fam_02`, `pmayg_fam_04` (`DEV`), `pmayg_fam_09` (`DEV`).

### 2.2 Verification Across All 50 Concept Families (EN / HI / Hinglish)
- `[ ]` **Trilingual Equivalence:** English, Hindi (Devanagari), and Hinglish phrasings preserve exact numerical values, boundary operators (`>=` / `above`), dates, and exclusions.
- `[ ]` **Official Source Grounding:** All cited `doc_id`, `page`, and verbatim spans match cleaned text of the 11 official PDFs in `data/raw/`.
- `[ ]` **Eligibility & Abstention Labels:** `ELIGIBLE`, `NOT_ELIGIBLE`, `NEED_MORE_INFORMATION`, `partial_corpus`, and `unanswerable_*` classifications avoid assuming external State rules or undisclosed applicant fields.
- `[ ]` **Contradiction Distinction:** Historical/additive policy updates annotated cleanly (`contradictory_outdated` category preserved for split stability; resolved items use `answerability = answerable_corpus`, genuinely open conflicts use `conflicting_evidence`).
- `[ ]` **Formal Approval Sign-Off Applied:** Only after human sign-off below, update `"annotation_status"` from `"pending_human_review"` to `"human_approved"` in `scripts/build_evaluation_dataset.py` (re-exporting JSONLs + updating dataset SHA-256 digests in `configs/final_evaluation_config.json`), OR retain `ALLOW_PENDING_ANNOTATIONS = False` in `notebooks/kaggle_final_evaluation.ipynb` so unapproved formal runs fail closed.

### 2.3 Reviewer Sign-Off Log

| Reviewer Role | Full Name | Date (YYYY-MM-DD) | Families Spot-Checked / Verified | Formal Sign-Off (`APPROVED` / `HOLD`) |
| :--- | :--- | :--- | :--- | :--- |
| Primary Author / Researcher | _____________________ | ____________ | All 19 corrected + 31 remaining families | `HOLD (Pending Human Review)` |
| Domain / Faculty Reviewer (optional) | _____________________ | ____________ | Stratified DEV + TEST sample | `____________________` |

---

## 3. Held-Out Exposure Audit & Sensitivity-Reporting Protocol

### 3.1 Prompt / Threshold Leakage Status
- **Prompt Tuning (`decomp v4`, `verif v2`, `gen v1`) & Validators:** Engineered exclusively using `eval_dev.jsonl` (`N=45`), automated `gpu_smoke` outputs (`pmk_fam_01_en`, `pmk_fam_01_hi`), and independent synthetic unit tests (`backend/tests/unit/test_reasoning_hardening.py`). Zero held-out `eval_test.jsonl` answers or error traces were used to tune prompts, parsing rules, or validator heuristics.
- **Confidence Threshold & Context Budget (`tau = 0.8`, `matched_top_k = 3`, `matched_max_context_tokens = 400`):** Derived exclusively on `eval_dev.jsonl` (`N=45`) during the completed 28.38-minute Kaggle calibration sweep.
- **Held-Out Split Integrity:** `eval_dev.jsonl` (`45` questions / `15` families) and `eval_test.jsonl` (`105` questions / `35` families) remain **completely unmodified**.

### 3.2 Documented Indirect Exposure / Audit Categories on `eval_test.jsonl`

Although no held-out items were used for system tuning, two categories of indirect familiarity must be disclosed cleanly:

1. **Category 1 — Smoke/DEV Topic-Adjacent Held-Out Families (`7` TEST families / `21` questions):**
   - `pmk_fam_02`, `pmk_fam_03` (`PM-Kisan`, `factual_benefit`: share scheme & statutory domain with DEV `pmk_fam_01` inspected during initial GPU smoke debugging).
   - `pmayg_fam_01`, `pmayg_fam_02`, `pmayg_fam_03`, `pmayg_fam_05`, `pmayg_fam_06` (`PMAY-G`: share scheme & rural housing guideline context with DEV `pmayg_fam_04` error inspection during hardening).
2. **Category 2 — Held-Out Families Revised During Dataset Consistency Audits (`12` TEST families / `36` questions):**
   - Directly inspected and repaired strictly for ground-truth label correctness/wording/page-alignment during Milestone 9B/9C dataset curation ([evaluation_final_review.md](file:///d:/Major_Project/docs/evaluation_final_review.md)):
     `pmk_fam_05`, `pmk_fam_09`, `pmk_fam_10`, `pmjay_fam_01`, `pmjay_fam_05`, `pmjay_fam_09`, `pmmy_fam_09`, `pmayg_fam_02`, `pmayg_fam_06`, `ssy_fam_05`, `ssy_fam_06`, `ssy_fam_09`.
   - Overlap between Category 1 and Category 2: `pmayg_fam_02`, `pmayg_fam_06` (`2` families). Union of Categories 1 ∪ 2 = `17` families (`51` questions); completely untouched/non-adjacent residual core = **`18` TEST families (`54` questions)**.

### 3.3 Post-TEST Contamination Sensitivity Reporting Protocol

Without modifying `eval_test.jsonl` or dropping families before execution, all thesis evaluation tables generated from the frozen `--stage run_test` checkpoints **must** report:
1. **Primary Benchmark Result:** Full held-out `eval_test.jsonl` (`N = 105`, `35` families).
2. **Sensitivity Subset A (Non-Adjacent Schemes / Topics Only):** Re-aggregate saved `checkpoint.jsonl` results excluding Category 1 (`7` families -> `N = 84`, `28` families) to confirm gains are not driven by scheme overlap with DEV smoke examples.
3. **Sensitivity Subset B (Strictly Untouched Held-Out Sub-Benchmark):** Re-aggregate saved `checkpoint.jsonl` results excluding Category 1 ∪ Category 2 (`17` families -> remaining `18` families / `N = 54`) to confirm no dataset-revision bias.
4. *(If any manual interactive ad-hoc prompt is later tested on Kaggle prior to formal `run_test`, log its `family_id` in run metadata and add it to the sensitivity exclusion list rather than editing splits.)*
