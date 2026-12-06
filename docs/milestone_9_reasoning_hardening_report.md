# Milestone 9 — Reasoning Hardening Report

**Pre-Hardening Baseline Commit:** `d85396e`  
**Milestone Scope:** Consolidated reasoning, verification, citation-validation, generation-safety, and HuggingFace inference hardening prior to formal Kaggle GPU DEV calibration and held-out `TEST` evaluation.  
**Live GPU Re-Run Status:** **Pending user execution on Kaggle.** All code, schema, prompt, and offline verification checks passed locally on CPU with mocked/synthetic fixtures; **no live GPU evaluation improvements are claimed until re-executed on Kaggle**.

---

## 1. Research Integrity, Held-Out Exposure Audit & Contamination Protocol

### 1.1 Automated `gpu_smoke` Scope
- `run_gpu_smoke_stage` in `scripts/run_evaluation_experiment.py` selects strictly from `EvaluationSplit.DEV` (`dev_questions[:max(1, smoke_limit)]`, default `smoke_limit=2`) and records `"held_out_test_touched": false`.
- With default `max-questions=2`, automated `gpu_smoke` runs:
  - `pmk_fam_01_en` (`PM-Kisan`, `factual_benefit`, `en`): *"What is the annual financial benefit released under PM-Kisan?"*
  - `pmk_fam_01_hi` (`PM-Kisan`, `factual_benefit`, `hi`): *"पीएम-किसान योजना के तहत प्रति वर्ष कितनी वित्तीय सहायता राशि दी जाती है?"*

### 1.2 Observed Preliminary Failure Exposure & Semantic Overlap with Held-Out `TEST`
All ten preliminary smoke-test failure modes correspond directly to systemic pipeline bugs and DEV/synthetic prompt categories:
1. Language misclassification on English questions mentioning Indian scheme names (`pmk_fam_01_en` matching `kisan` in `_HINGLISH_MARKERS`) and Romanized Hinglish labeled `"hi"` by the LLM (`pmk_fam_01_hinglish`).
2. Vague/meta claim decomposition (`"The scheme specifies an annual benefit amount"`) and multi-part collapse (seen across multi-claim DEV families such as `pmk_fam_06`, `pmmy_fam_06`, `ssy_fam_07`).
3. Incorrect `SUPPORTS` / `CONTRADICTS` verification due to scheme/attribute/cadence confusion (`beta` scheme Rs/year figures, parliamentary aggregate figures, or general objectives flagged `CONTRADICTS` against personal `"I live in a..."` checks such as DEV `pmayg_fam_04`).
4. Verbatim span rejection on PDF line-break/whitespace mismatches in `EvidenceValidator` and omitted `json_schema` / silent prompt truncation in `HuggingFaceTransformersClient`.

**Adjacent Held-Out Topic Audit (Splits Preserved Unchanged):**
- `pmk_fam_01` (DEV: PM-Kisan annual per-family benefit) shares scheme (`PM-Kisan`) and `factual_benefit` domain adjacency with held-out `pmk_fam_03` (TEST: nationwide total PM-Kisan disbursements and instalment counts), while targeting distinct statistics.
- `pmayg_fam_04` (DEV: PMAY-G Phase-II rural kutcha house eligibility) shares scheme and PMAY-G eligibility rule context with held-out PMAY-G families (`pmayg_fam_01`, `pmayg_fam_03`, `pmayg_fam_05`, `pmayg_fam_06`).
- **Dataset Split Preservation:** `data/evaluation/eval_dev.jsonl` (`45` questions, `15` concept families) and `data/evaluation/eval_test.jsonl` (`105` questions, `35` concept families) were **NOT modified**. Zero gold answers or gold passages from `eval_test.jsonl` were inspected or used for prompt tuning or unit-test construction.

### 1.3 Contamination & Sensitivity Reporting Protocol
1. Treat `eval_dev.jsonl` (`N=45`) and independent synthetic fixtures (`backend/tests/unit/test_reasoning_hardening.py`) as the exclusive tuning and regression substrate prior to final `run_test`.
2. Record any ad-hoc manual interactive prompts tested during Kaggle exploration in experiment metadata; if any manual prompt overlapped semantically with a held-out `family_id`, flag that `family_id` as exposed before formal evaluation.
3. For thesis reporting after `--stage run_test`, report primary full held-out metrics (`N=105`) and—if any manual held-out contamination occurred during exploration—also report contamination-excluded sensitivity metrics omitting exposed families without silently altering split files.

---

## 2. Root Causes & Implemented Hardening Fixes

| Component | File(s) | Root Cause Identified | Hardening Fix Applied |
| :--- | :--- | :--- | :--- |
| **Deterministic Language Classification** | `backend/app/reasoning/decomposer.py`, `backend/app/understanding/understander.py` | `_HINGLISH_MARKERS` included scheme/common words (`yojana`, `yojna`, `kisan`, `beti`); uppercase acronyms were lowercased cleanly; `ClaimDecomposer._parse_and_build_claims` only overrode `payload.language == "en"`, allowing Romanized Hinglish to stay `"hi"` when emitted by the LLM and English scheme queries to drift into `"hinglish"`. | Removed `yojana`, `yojna`, `kisan`, `beti` from `_HINGLISH_MARKERS` (and `beti` from `_PURE_HINGLISH_MARKERS`); skipped ALL-CAPS acronyms unless the whole string is uppercase; enforced script invariant in `ClaimDecomposer` (`has_devanagari` -> `"hi"`; zero-Devanagari text uses `detect_question_language(question)` between `"en"` and `"hinglish"`) without mutating `original_question`. Verified `45/45` exact language match on `eval_dev.jsonl`. |
| **Atomic Claim Decomposition (`v4`)** | `backend/app/reasoning/prompts.py`, `backend/app/reasoning/models.py`, `backend/app/reasoning/decomposer.py` | `v3` examples included vague meta-claims (`"specifies an annual benefit amount"`) without enforcing multi-part splitting or structured entity/unit/cadence specification. | Preserved `v1`–`v3` unchanged; added `_DECOMPOSITION_SYSTEM_V4` (`"v4"`) forbidding meta-claims, splitting each independent fact/exclusion/procedure atomically, separating general scheme rules from personalized `MISSING_INFO`, prohibiting invented figures, and adding optional backward-compatible `Claim` constraint fields (`target_entity`, `requested_attribute`, `requested_units`, `requested_cadence`) + `get_decomposition_json_schema("v4")`. |
| **Answer-Specific Verification (`v2`)** | `backend/app/reasoning/prompts.py`, `backend/app/reasoning/verifier.py` | `v1` did not enforce scheme/entity attribution, requested attribute/unit/cadence alignment, parliamentary/comparative quote separation, or strict distinction between missing info (`NEUTRAL`) and true incompatibility (`CONTRADICTS`), and `ClaimVerifier.verify()` omitted `json_schema` and structured claim constraints. | Preserved `v1` unchanged; added `_VERIFICATION_SYSTEM_V2` & `_VERIFICATION_USER_V2` (`"v2"`) requiring target entity, attribute, unit/cadence, and temporal/conditional checks (`NEUTRAL` for wrong scheme/missing/background; `CONTRADICTS` only for genuinely incompatible claims under comparable conditions). Updated `ClaimVerifier.verify()` to pass claim constraint hints and `get_verification_json_schema()`. |
| **Evidence Validation (`EvidenceValidator`)** | `backend/app/reasoning/validator.py` | Strict raw `cited_span not in chunk.passage_text` rejected genuine verbatim quotes spanning PDF line breaks (`\n`), multiple spaces, non-breaking/zero-width Unicode characters, typographic punctuation, or `Rs.6000` vs `Rs. 6000` spacing. | Added `_recover_exact_cited_span` performing fast exact match first, followed by conservative Unicode NFC, zero-width (`\u200b`/`\ufeff`/`\u00ad`) removal, whitespace/line-break collapse, typographic quote/dash normalization, and optional `₹`/`Rs.` prefix space normalization while tracking character offsets to recover and store the exact original slice from `chunk.passage_text`. Zero fuzzy matching, zero paraphrase acceptance, zero numeric repair; ownership/confidence/reason checks remain strict. |
| **Gate, Targeted Retrieval & Generation Safety** | `backend/app/generation/generator.py` | `_extract_facts_and_unresolved` accepted any `vr.is_valid and SUPPORTS` even if confidence fell below `SufficiencyGate` threshold (`< tau`) leaving the claim `MISSING`, and `validation_passed=False` did not emit an explicit exclusion warning in `GeneratedAnswer`. | Restricted extracted `VerifiedFact` items using gate acceptance state (excluding `ClaimStatus.MISSING` / non-accepted sibling spans), surfaced explicit `validation_failure` details in `unresolved_items` when claims remain unverified, and appended an auditable warning when `rr.validation_passed` is `False`. Preserved single targeted retrieval round and sibling-evidence isolation. |
| **HuggingFace Inference Adapter** | `backend/app/evaluation/hf_llm_client.py` | `HuggingFaceTransformersClient.generate()` dropped the actual `json_schema` content (only appending generic text when `"json" not in prompt.lower()`), silently truncated oversized prompts without telemetry/logging, and did not track JSON parse failures in `raw_envelope`. | Embedded compact `json_schema` directly into system instructions when supplied (documenting prompt-enforced schema + post-generation parsing + strict Pydantic retry, never falsely claiming token-level grammar decoding); added untruncated length check recording `prompt_truncated` & `prompt_token_count_full` with warning logs; recorded `structured_output_mode`, `json_parse_ok`, and `json_parse_error` in `raw_envelope`. |
| **Default Config & Evaluation Wiring** | `backend/app/core/config.py`, `.env.example`, `backend/app/evaluation/baselines.py`, `scripts/run_evaluation_experiment.py` | Application defaults and `AdaptedReasoningRAGRunner` defaulted to decomposition `"v3"` and verification `"v1"`; evaluation stages did not explicitly forward `PROMPT_VERSIONS` into all runner instances or record prompt versions in `gpu_smoke_report.json`. | Updated default `decomposition_prompt_version="v4"` and `verification_prompt_version="v2"` in `Settings`, `.env.example`, and `AdaptedReasoningRAGRunner`; wired `PROMPT_VERSIONS` across `run_dev_calibration`, `run_ablation_suite`, `run_systems_comparison`, and `run_gpu_smoke_stage` (logging `"prompt_versions"` in `gpu_smoke_report.json`). |

---

## 3. Offline Verification Results

All checks below ran cleanly after the final code edits (with no edits to frontend code):

1. **Ruff Lint & Format Check:**
   - `.venv\Scripts\ruff.exe check backend scripts` -> `All checks passed!`
   - `.venv\Scripts\ruff.exe format --check backend scripts` -> `96 files already formatted`
2. **Backend Automated Test Suite + Coverage (`pytest --cov=app --cov-report=term-missing backend/tests -q`):**
   - `305 passed in 22.81s` (`294` existing tests + `11` new regression tests in `backend/tests/unit/test_reasoning_hardening.py`)
   - Total backend coverage: `91%` (`prompts.py` `100%`, `models.py` `97%`, `gate.py` `97%`, `verifier.py` `95%`, `pipeline.py` `93%`, `decomposer.py` `92%`, `validator.py` `92%`, `generator.py` `90%`)
3. **Mocked `gpu_smoke` Stage Check (`scripts/run_evaluation_experiment.py --stage gpu_smoke --backend mock --max-questions 2`):**
   - Exited cleanly (`0`), `held_out_test_touched: false`, `prompt_versions: {"decomposition": "v4", "verification": "v2", "generation": "v1"}`, processed `pmk_fam_01_en` (`language: "en"`) and `pmk_fam_01_hi` (`language: "hi"`) with zero errors.
4. **Frontend Integrity Verification (`D:\Major_Project\frontend`):**
   - `npm run typecheck` (`tsc -b --noEmit`): passed
   - `npm run lint` (`eslint .`): passed
   - `npm test` (`vitest run`): `2` test files passed, `8 passed`
   - `npm run build` (`tsc -b && vite build`): `built in 3.20s`

---

## 4. Next Kaggle Execution Protocol (Post-Push)

Before running `calibrate_dev` or `run_test` on Kaggle (`Qwen/Qwen2.5-7B-Instruct` + `BAAI/bge-m3`):

1. **Pull latest `main` and restart the Kaggle Python kernel / runtime** (ensures cached Python module imports reload updated `v4`/`v2` prompts and hardened validators):
   ```bash
   git -C /kaggle/working/Major_project pull --ff-only origin main
   git -C /kaggle/working/Major_project rev-parse --short HEAD
   ```
2. **Re-run DEV-only GPU smoke test (`gpu_smoke`):**
   ```bash
   python scripts/run_evaluation_experiment.py \
       --stage gpu_smoke \
       --backend hf \
       --quantization auto \
       --embedding-device cuda \
       --max-questions 2 \
       --output-dir /kaggle/working/eval_results
   ```
3. **Verify `gpu_smoke_report.json` manually** before proceeding to `--stage calibrate_dev`:
   - Confirm `prompt_versions` shows `decomposition: "v4"`, `verification: "v2"`.
   - Confirm `pmk_fam_01_en` is classified `"en"` (not `"hinglish"`), atomic decomposition avoids meta-claims, verification/validation pass without spurious `SUPPORTS`/`CONTRADICTS` or line-break span failures, and `held_out_test_touched` is `false`.
4. **Proceed with `--stage calibrate_dev` (`eval_dev.jsonl` only)** and `--stage run_ablations --split dev`, keeping `eval_test.jsonl` locked until human review/approval sign-off.
