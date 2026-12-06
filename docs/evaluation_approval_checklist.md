# Final Evaluation Human Approval Checklist & Held-Out Exposure Protocol

> **Current Gate Status:** **APPROVED FOR FORMAL BENCHMARK EXECUTION.**  
> All **150** evaluation items (`45` DEV / `15` families; `105` TEST / `35` families) carry **`annotation_status = "human_approved"`** following explicit human reviewer sign-off below. Every question, expected answer, claim, citation, family ID, and split assignment matches the audited dataset byte-for-byte in model semantics.

## 0. Recorded Human Reviewer Declaration

- **Reviewer:** `Pranjal`
- **Date:** `2026-12-07`
- **Status:** **`APPROVED`**
- **Verbatim Reviewer Declaration:**  
  > *"I, Pranjal, confirm that I have personally completed the seven dataset review checks against the latest dataset and official source documents, and approve the dataset for formal evaluation."*

---

## 1. Frozen Dataset & Corpus Verification Fingerprints

Before launching formal held-out evaluation on Kaggle (`eval_test.jsonl`), confirm exact SHA-256 integrity matches the frozen approved dataset artifacts below:

| Artifact | Split / Scope | Count | SHA-256 Digest |
| :--- | :--- | :--- | :--- |
| [corpus_manifest.json](file:///d:/Major_Project/data/corpus_manifest.json) | 11 Verified Official PDFs | 217 pages | `8b4c0c4ab5b1e4387a97b01acfa6c325e1ea88e368dd32c7aa7de0246a1902ef` |
| [evaluation_dataset.jsonl](file:///d:/Major_Project/data/evaluation/evaluation_dataset.jsonl) | Combined DEV + TEST (`human_approved`) | 150 items / 50 families | `b3a5551cf362b3769e0300da522df30cc9898f0725d8d8ef9a6a96ef59e93fce` |
| [eval_dev.jsonl](file:///d:/Major_Project/data/evaluation/eval_dev.jsonl) | Development Split (`human_approved`) | 45 items / 15 families | `f91eba186cafd13f906accac8fae2e9ad9e11f660c68453eeacd26212f067e81` |
| [eval_test.jsonl](file:///d:/Major_Project/data/evaluation/eval_test.jsonl) | Held-Out Final Split (`human_approved`) | 105 items / 35 families | `3d9e0999e077f66fca750a57fb5a0b722fe24787eb5cda841759450e4135027f` |

Invariant checks verified:
- `validate_all_human_approved`: `150 / 150` items (`human_approved`, `0` pending).
- `validate_no_family_leakage`: `0` shared `family_id` values between `eval_dev.jsonl` and `eval_test.jsonl`.
- `validate_gold_evidence_against_manifest`: `0` invalid `doc_id` or page-range citations across all 150 items.

---

## 2. Human Reviewer Pre-Release Approval Checklist (Seven Confirmed Checks)

Reviewer **Pranjal** verified all concept cards and translation tables in [evaluation_final_review.md](file:///d:/Major_Project/docs/evaluation_final_review.md) and [evaluation_dataset_review.md](file:///d:/Major_Project/docs/evaluation_dataset_review.md) against official PDFs in `data/raw/`, confirming all seven dataset review checks below:

1. `[x]` **Check 1 — All 19 Corrected Families Verified (`11` `TASK-1 / REVIEW-2` + `8` `PRIOR-9C`):** Verified `pmk_fam_05`, `pmk_fam_10`, `pmjay_fam_01`, `pmjay_fam_05`, `pmjay_fam_09`, `pmayg_fam_06`, `ssy_fam_05`, `ssy_fam_06`, `ssy_fam_07`, `ssy_fam_08`, `ssy_fam_09`, `pmk_fam_06`, `pmk_fam_08`, `pmk_fam_09`, `pmmy_fam_02`, `pmmy_fam_09`, `pmayg_fam_02`, `pmayg_fam_04`, `pmayg_fam_09`.
2. `[x]` **Check 2 — Trilingual Equivalence (`EN` / `HI` / `Hinglish`):** Verified English, Hindi (Devanagari), and Hinglish phrasings preserve exact numerical values, boundary operators (`>=` / `above`), dates, and exclusions across all 50 concept families.
3. `[x]` **Check 3 — Official Source Grounding & Page Provenance:** Verified all cited `doc_id`, `page`, and verbatim evidence spans against cleaned pages of the 11 SHA-256-verified official PDFs in `data/raw/`.
4. `[x]` **Check 4 — Expected Answers Match Cited Official Evidence:** Confirmed every `expected_answer` and decomposed `expected_claims` item follows directly from official scheme provisions without hallucinated figures.
5. `[x]` **Check 5 — Numerical Amounts, Units & Temporal Cutoffs:** Confirmed monetary limits, percentages, interest rates, household/land cutoffs, and effective dates (`applicable_as_of = 2026-08-03`) are accurate.
6. `[x]` **Check 6 — Eligibility Outcomes & Justification:** Confirmed `ELIGIBLE`, `NOT_ELIGIBLE`, and `NEED_MORE_INFORMATION` outcomes follow strictly from stated profile facts and official rules without assuming external state criteria.
7. `[x]` **Check 7 — Unanswerable, Partial & Contradiction/Outdated Labels:** Confirmed `unanswerable_*`, `partial_corpus`, and `contradictory_outdated` vs. historical/additive update distinctions are justified and split assignments remain intact.

### 2.1 Reviewer Sign-Off Log

| Reviewer Role | Full Name | Date (YYYY-MM-DD) | Confirmed Checks | Formal Sign-Off (`APPROVED` / `HOLD`) |
| :--- | :--- | :--- | :--- | :--- |
| Assigned Human Reviewer | **Pranjal** | **2026-12-07** | All 7 dataset review checks across 50 families / 150 questions | **`APPROVED`** |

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
