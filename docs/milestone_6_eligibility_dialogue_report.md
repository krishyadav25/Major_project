# Milestone 6 Report: Query Understanding, Deterministic Eligibility Engine, and Dialogue Management

## 1. Executive Summary

Milestone 6 implements the multilingual query understanding, verified deterministic eligibility evaluation, and stateful multi-turn dialogue orchestration layers for **Adapted Reasoning RAG** (`backend/app/understanding/`, `backend/app/eligibility/`, `backend/app/dialogue/`, and `configs/eligibility_rules.json`).

All downstream evaluation logic strictly honors an **evidence-first refusal guarantee**: deterministic rule verdicts (`ELIGIBLE`, `NOT_ELIGIBLE`, `NEED_MORE_INFORMATION`, `INSUFFICIENT_EVIDENCE`) are driven exclusively by machine-readable rules traced back to SHA-256-verified PDFs in `data/corpus_manifest.json` combined with `ReasoningPipeline` sufficiency/conflict gating (`OverallSufficiency`). Answer synthesis and frontend UI are intentionally excluded from this milestone and deferred to subsequent milestones.

---

## 2. End-to-End Orchestration Architecture

```text
User Utterance (+ optional session_id)
  │
  ▼
[1] QueryUnderstander (app/understanding/)
  ├─ Language ID: "en" | "hi" | "hinglish" (scheme nouns separated from grammar markers)
  ├─ Canonical Scheme Resolution + Generic PMAY ambiguity + External-scheme flagging
  ├─ 8-Category Intent Taxonomy (deterministic rules first, validated Ollama JSON fallback)
  ├─ Multilingual Query Rewrite (for retrieval) + verbatim original_text preservation
  └─ Explicit-Only ApplicantProfile + privacy check (ignores/warns Aadhaar & bank numbers)
  │
  ▼
[2] DialogueManager & SessionStore (app/dialogue/manager.py)
  ├─ In-memory TTL session isolation, expiry reset, and explicit field corrections
  ├─ Active scheme persistence + clean scheme switching (clears stale clarifications)
  └─ PMAY rural vs urban disambiguation ("PMAY-AMBIGUOUS" -> "PMAY-G" | "PMAY-U")
  │
  ▼
[3] ReasoningPipeline (app/reasoning/, conditional)
  └─ Invoked only for supported, unambiguous schemes & non-unsupported intents
     (passes verbatim original_text so glossary tokens never pollute ClaimDecomposer)
  │
  ▼
[4] DeterministicEligibilityEngine (app/eligibility/engine.py)
  ├─ Evaluates only scheme-specific, current, applicant-level verified rules
  ├─ Blocks ELIGIBLE whenever mandatory rules remain UNVERIFIED or outdated/modified
  └─ Downgrades PASS rules to INSUFFICIENT_EVIDENCE on ReasoningResult gaps/conflicts
  │
  ▼
[5] ConversationOrchestrator -> AssistantTurnResult (app/dialogue/orchestrator.py)
  ├─ Bounded clarification questions (never re-asked; suppressed on factual/unsupported)
  └─ Deduplicated verifiable citations + safe_for_answer_generation + disclaimer
```

---

## 3. Query Understanding & Applicant Profile Guarantees

- **Language Detection (`en` / `hi` / `hinglish`):** Devanagari script maps directly to `hi`. Latin-script queries distinguish pure Hinglish grammar/content markers (`kya`, `kitna`, `saal`, `ki`, `beti`, `zameen`, `paatra`, etc.) from proper Indian scheme nouns (`Yojana`, `Kisan`, `Mudra`, `Sukanya`) so English questions such as *"What is Pradhan Mantri Mudra Yojana?"* classify cleanly as `en`.
- **8-Category `QueryIntent` Taxonomy:** `general_info`, `eligibility`, `benefits`, `required_documents`, `application_procedure`, `scheme_comparison`, `follow_up`, `unsupported_or_ambiguous`. Explicit greetings (`hi`, `hello`, `namaste`) and unsupported external schemes (`Laadli Behna Yojana`, `PMAY-U`) stay deterministically guarded and cannot be overridden by the optional `OllamaClient.generate(..., json_mode=True)` JSON fallback.
- **Explicit-Only `ApplicantProfile` (`app/understanding/profile_extractor.py`):**
  - **Income cadence:** Numerals without an explicit time unit remain `IncomeCadence.UNKNOWN` (`income_monthly_inr=None`, `income_annual_inr=None`). Monthly/annual rates normalize consistently when stated (`income_cadence` = `monthly` | `annual`).
  - **Landholding normalization:** `acre` converts deterministically via exact factor `0.40468564224` ha (`hectare` kept exact). Region-dependent units (`bigha`) preserve raw `landholding_value` with `landholding_unit="bigha"` and `landholding_hectares=None`.
  - **Zero / `False` / `None` separation:** `0` land or `0` existing SSY accounts and explicit negative statements (*"do not pay income tax"*, *"not a govt employee"*) populate concrete values (`0`, `False`) distinct from missing (`None`).
  - **Sensitive PII guard:** Aadhaar (12-digit / keyword) and bank account / IFSC identifiers are never stored in `ApplicantProfile` or `to_safe_log_summary()`; detection records a non-identifying warning in `privacy_warnings`.

---

## 4. Verified Eligibility Rule Schema & Per-Scheme Rules (`configs/eligibility_rules.json`)

Every rule in `configs/eligibility_rules.json` is Pydantic-validated against `data/corpus_manifest.json` on load (`app/eligibility/rules.py`) to verify `source_doc_id`, `source_filename`, `page_number` within PDF bounds, and verification metadata (`verified_current`, `verified_foundational`, `modified_partially_unverified`, `benefit_or_procedural`).

| Scheme | Total Rules | Core Applicant / Exclusion Rules Verified | Verified Citations (`filename` & page) | Separated Non-Borrower / Benefit Rules |
|---|---|---|---|---|
| **PM-Kisan** | 8 (`7` eval + `1` benefit) | `pmk_inc_cultivable_land`, institutional landholder (`pmk_exc_institutional`), constitutional/elected post (`pmk_exc_constitutional_post`), govt/PSE employee with MTS/Group D exemption (`pmk_exc_govt_employee`), pension ≥ ₹10,000/mo with MTS exemption (`pmk_exc_monthly_pension`), prior-year income tax (`pmk_exc_income_tax`), registered professionals (`pmk_exc_registered_professional`), NRI (`pmk_exc_nri`) | `pmkisan_operational_guidelines_2020.pdf` (Pages 2–3) | `pmk_benefit_annual_support` (₹6,000/yr DBT, p. 2) kept informational |
| **Ayushman Bharat** | 2 | Dual-track design: `pmjay_inc_vay_vandana_70_plus` (`age >= 70` or 70+ flag, universal socio-economic coverage up to ₹5 lakh/yr); `pmjay_inc_secc_2011_baseline` (`secc_deprivation_or_occupational_match`) | `pmjay_rs_q1711_2024.pdf` (Page 1), `pmjay_bis_guidelines_2019.pdf` (Page 3) | SECC-2011 D1–D5/D7 & BIS check flagged `partial_verified` for `< 70` |
| **PM Mudra Yojana** | 4 (`3` borrower + `1` PLI) | Non-corporate small-business enterprise plan (`pmmy_inc_small_business_plan`), max ceiling ≤ ₹20 lakh (`pmmy_inc_max_loan_20l`), prior repaid Tarun loan required when loan > ₹10 lakh (`pmmy_inc_tarun_plus_prior_repaid`) | `pmmy_rs_q3604_2026.pdf` (Page 1) | `pmmy_pli_refinance_institutional` (`mudra_eligibility_criteria_2025.pdf`, p. 1) isolated under `category="institutional_pli"`, never applied to individual borrowers |
| **PMAY-G** | 4 (`3` eval + `1` benefit) | Rural household scope (`pmayg_inc_rural_residence`), no pucca house / >2 rooms (`pmayg_exc_pucca_house`), modified 2024 Awaas+ exclusions placeholder (`pmayg_exc_modified_2024_awaas_exclusions`) | `pmayg_ls_q5003_2025.pdf` (Pages 1–3), `pmayg_framework_2022.pdf` (Page 92 / Annexure-I) | `pmayg_benefit_unit_assistance` (₹1.20L / ₹1.30L + toilet ₹12k, p. 3) kept informational |
| **Sukanya Samriddhi Yojana** | 6 (`5` eval + `1` benefit) | Account for girl child (`ssy_inc_girl_child`), age strictly `< 10` (`ssy_inc_age_under_10`), max 2 accounts per family with `is_multiple_birth_first_two_orders` twins/triplets proviso (`ssy_inc_family_account_limit`), FY deposit bounds ₹250–₹1,50,000 (`ssy_account_deposit_min`, `ssy_account_deposit_max`) | `ssy_rules_2019_consolidated.pdf` (Pages 1–2) | `ssy_benefit_interest_rate_2024` (8.2% p.a. w.e.f. 01.01.2024, `ssy_interest_rate_amendment_2024.pdf`, p. 4) kept informational |

---

## 5. Coverage Gaps, Modified-Rule Blocking, and Outcome Semantics

1. **Outdated / Modified Rules Blocking `ELIGIBLE` (`PMAY-G`):** `pmayg_ls_q5003_2025.pdf` (p. 2, 2025-04-01) states the Cabinet approved updating Awaas+ using *"modified exclusion criteria"* for Phase-II (FY 2024–25 to 2028–29). Because exact post-2024 exclusion thresholds are absent from the local PDF corpus, `pmayg_exc_modified_2024_awaas_exclusions` carries `verification_status="modified_partially_unverified"`. Rural applicants without a pucca house pass baseline checks yet evaluate to **`INSUFFICIENT_EVIDENCE`** (`UNVERIFIED` rule recorded), while urban applicants still fail `pmayg_inc_rural_residence` (`NOT_ELIGIBLE`).
2. **Incomplete Individual Appraisal (`PM Mudra Yojana`, `Ayushman Bharat` `< 70`):** `PM Mudra Yojana` completeness is `incomplete_lender_appraisal` (individual KYC/credit worthiness rests with lender banks); qualified small businesses ≤ ₹10L evaluate to `INSUFFICIENT_EVIDENCE` rather than unqualified `ELIGIBLE`, while exceeding ₹20L or requesting Tarun Plus (`> ₹10L`) without prior Tarun repayment cleanly emits `NOT_ELIGIBLE`. For `Ayushman Bharat`, universal Vay Vandana (`age >= 70`) is evaluated on the 2024 track while `< 70` SECC/BIS eligibility remains `partial_verified` (`INSUFFICIENT_EVIDENCE` without official NHA BIS lookup unless `secc_deprivation_or_occupational_match=False`).
3. **Rule Evaluation & Outcome Semantics:**
   - Per-rule status: `PASS`, `FAIL`, `UNKNOWN`, `UNVERIFIED`.
   - Aggregate outcome:
     - `NOT_ELIGIBLE`: any evaluated mandatory inclusion fails or exclusion triggers.
     - `NEED_MORE_INFORMATION`: no failure observed, yet required applicant profile fields remain `None`.
     - `INSUFFICIENT_EVIDENCE`: unsupported/out-of-corpus scheme, `UNVERIFIED` / modified mandatory rules (`PMAY-G`), `incomplete_lender_appraisal` / `partial_verified` ruleset gaps, or `ReasoningResult` reporting `OverallSufficiency.INSUFFICIENT` / `OverallSufficiency.CONFLICT`.
     - `ELIGIBLE`: all mandatory verified rules `PASS`, no rule `FAIL`, no `UNVERIFIED` / partial ruleset blocker, and (when `ReasoningResult` is provided) `overall == SUFFICIENT` with no unresolved conflicts or missing core documentary claims.

---

## 6. Dialogue Management Behavior

- **`SessionStore`:** In-memory TTL store (`ttl_seconds=1800` default) with automatic expired-session reset (`session_expired_reset=True`), explicit `reset_session`/`delete_session`, and cross-session isolation.
- **`DialogueManager`:** Merges multi-turn `ApplicantProfile` incrementally, detects explicit corrections (`"Actually I paid income tax..."`), resets pending clarification queues on scheme switch, caps focused clarifications to at most 4 questions, bundles PM-Kisan higher-economic exclusion prompts concisely, never asks applicant questions on factual queries (`benefits`, `general_info`, `required_documents`, `application_procedure`, `scheme_comparison`), and prompts rural vs. urban on ambiguous `PM Awas Yojana` (`PMAY-AMBIGUOUS` -> `PMAY-G` or `PMAY-U`).

---

## 7. Automated Offline Test Suite & Quality Results

Executed cleanly after all code edits (`RUFF_CHECK=0`, `RUFF_FMT=0`, `PYTEST=0`):
- **Ruff Lint & Format:** `All checks passed!`, `69 files already formatted`.
- **Full Pytest Suite:** **`267 passed in 18.84s`** (`250` prior Milestone 1–5 tests preserved + `17` new Milestone 6 tests across `test_understanding.py`, `test_eligibility.py`, and `test_dialogue_and_orchestration.py`).
- **Statement Coverage:** **`93%` overall** (`3237` statements, `228` missed):
  - `app/dialogue/orchestrator.py`: `100%`
  - `app/eligibility/models.py`: `100%`
  - `app/dialogue/models.py`: `98%`
  - `app/eligibility/engine.py`: `92%`
  - `app/understanding/understander.py`: `91%`
  - `app/understanding/models.py`: `91%`
  - `app/eligibility/rules.py`: `88%`
  - `app/dialogue/manager.py`: `87%`
  - `app/understanding/profile_extractor.py`: `68%`

---

## 8. Small Live Smoke Test (`qwen2.5:3b-instruct` + Persisted Milestone 5 KB)

Executed via local Ollama (`qwen2.5:3b-instruct`, Q4_K_M, `num_ctx=2048`, `temperature=0.0`) paired concurrently with `BAAI/bge-m3` on the persisted official index (`752/752` ChromaDB/BM25 parity):
- **Resource Telemetry:** Baseline `6.692 GB` RAM free (`4.08 GB` commit headroom) -> peak RAM `11.081 GB`, min commit headroom `0.643 GB`, total elapsed `179.731s` across 6 turns; model cleanly unloaded via `keep_alive=0` afterward (`/api/ps == {"models": []}`, `6.415 GB` RAM free).

| Case | Input (Fictional) | Understanding & Outcome | Key Citations & Live Reasoning Observation |
|---|---|---|---|
| `1_hi_pmkisan_benefits` (79.97s) | `"पीएम किसान योजना में कितना पैसा मिलता है?"` | `hi`, `benefits`, `needs_clarification=False`, `outcome=None` | Retrieved `pmkisan_ls_q2589_2025.pdf (Page 1)` + `pmkisan_operational_guidelines_2020.pdf (pp. 2, 8)`; `ClaimVerifier` labeled `pmkisan_ls_q2589_2025.pdf (Page 1)` `supports (0.95)`, while deterministic `EvidenceValidator` filtered a paraphrased quote so `SufficiencyGate` safely returned `insufficient`. |
| `2_hg_ssy_eligible` (56.41s) | `"Meri 7 saal ki beti hai aur parivar mein 0 Sukanya accounts hain. Kya SSY khata khol sakte hain?"` | `hinglish`, `eligibility`, extracted `is_girl_child=True`, `girl_child_age=7`, `existing_ssy_accounts_in_family=0`; all 3 SSY rules `PASS`, **downgraded to `INSUFFICIENT_EVIDENCE`** | Cited `[Sukanya Samriddhi Yojana] ssy_rules_2019_consolidated.pdf (Page 1)` (Rule 3(1) & 3(4) verified manually). `ClaimVerifier` returned `supports (0.80)`, but `EvidenceValidator` quote strictness left `overall="insufficient"`, demonstrating the Milestone 6 conservative guard against emitting `ELIGIBLE` when documentary verification stays incomplete. |
| `3a` -> `3b` Multi-turn PM-Kisan (35.07s + 0.001s) | T1: `"I own 1.5 hectares of cultivable land. Check my PM-Kisan eligibility."`<br>T2: `"Actually I paid income tax last year."` | T1: `pmk_inc_cultivable_land` `PASS`, `NEED_MORE_INFORMATION` (2 focused questions)<br>T2: `follow_up` + correction -> **`NOT_ELIGIBLE`** (`pmk_exc_income_tax`) | Cited `[PM-Kisan] pmkisan_operational_guidelines_2020.pdf (Pages 2–3)` (manually verified Clause 4.1(v) on p. 3). |
| `4a` -> `4b` Generic PMAY Disambiguation (0.001s + 0.001s) | T1: `"Am I eligible for PM Awas Yojana?"`<br>T2: `"I live in an urban city."` | T1: `PMAY-AMBIGUOUS`, `NEED_MORE_INFORMATION` (asks rural vs. urban)<br>T2: resolves `PMAY-U`, `unsupported_notice` set, `INSUFFICIENT_EVIDENCE`, `safe_for_answer_generation=False` | Zero wasted `ReasoningPipeline` calls on ambiguous/out-of-corpus PMAY-U. |

---

## 9. Remaining Limitations

1. **Regex Profile Extraction Coverage (`68%` in `profile_extractor.py`):** Multilingual numeric phrasings in unseen regional dialects/transliterations rely on explicit rule patterns; Milestone 7/8 can add schema-constrained LLM extraction assists strictly bounded by verbatim provenance checks.
2. **PMAY-G Modified 2024–29 Exclusions:** Until an official circular detailing the updated Cabinet-approved Awaas+ exclusion criteria is ingested, PMAY-G cannot authorize an affirmative `ELIGIBLE` outcome.
3. **Strict Substring Quote Validation with 3B Local Model:** On dense real PDF extracts, `qwen2.5:3b-instruct` occasionally paraphrases `supporting_quote` (`supports` ≥ 0.80 rejected by `EvidenceValidator`), triggering conservative `insufficient` gating even when the cited rule page is retrieved cleanly.
4. **In-Memory Dialogue State:** `SessionStore` is single-process in-memory; persistent session storage and answer generation / frontend API routes remain out of scope for Milestone 6.
