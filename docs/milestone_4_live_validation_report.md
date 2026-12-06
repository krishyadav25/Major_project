# Milestone 4 Live Validation & Benchmark Report
**Adapted Reasoning RAG — Live LLM Integration, Local Lightweight Inference & Pre-Commit Audit**

---

## 1. Executive Summary

Milestones **4D** and **4E** validate the implemented Milestone 4 reasoning pipeline (`ClaimDecomposer` → `EvidenceExtractor` → `ClaimVerifier` → `EvidenceValidator` → `ConflictDetector` → `TargetedRetriever` → `SufficiencyGate`) using live local **Ollama** inference and real **BGE-M3 + BM25 + ChromaDB** hybrid retrieval on consumer CPU hardware.

- **Offline Test Suite:** `243 passed` (`96%` overall backend coverage across `2028` statements), `ruff check` and `ruff format --check` clean.
- **Standalone Qwen2.5-7B (`v2`):** Validated `7/7` schema-compliant decompositions and `5/5` verifications (`~7.2–8.5 tok/s`), but peaked at `11.982 GB` physical RAM and `17.018 GB` commit (`0.802 GB` commit headroom), making concurrent execution with `BGE-M3` unsafe on this `16 GB` laptop.
- **Standalone Qwen2.5-3B (`v3`):** Validated `6/7` decompositions (`1` Hinglish traceability failure) and `5/5` verifications (`15.02–16.34 tok/s`, `2177.5 MB` peak Ollama RSS).
- **Concurrent `BGE-M3` + `Qwen2.5-3B` End-to-End:** Completed all `6` synthetic end-to-end cases without OOM or swap thrashing (`11.092 GB` peak RAM, `2.765 GB` min free RAM, `0.115 GB` swap, `44.57s` mean E2E latency across `23.93s–74.67s`).

---

## 2. Environment, Hardware & Model Configuration

| Component | Configuration |
| :--- | :--- |
| **OS & Hardware** | Windows 11, AMD Ryzen 7 7730U, 16 GB Physical RAM (CPU-only execution) |
| **Python Environment** | Python `3.12.10` (`D:\Major_Project\.venv`) |
| **7B Model Tag & Quantization** | `qwen2.5:7b-instruct` (`Q4_K_M`, `4.7 GB`, ID `845dbda0ea48`) |
| **3B Model Tag & Quantization** | `qwen2.5:3b-instruct` (`3.1B`, `Q4_K_M`, `1.9 GB`, `32768` ctx, ID `357c53fb659c`) |
| **Dense Embedding Model** | `BAAI/bge-m3` (`BGEEmbedder(..., device="cpu")`, load time `12.367s`) |
| **Model Storage** | `OLLAMA_MODELS=D:\ollama_models` (`16` files, `6.16 GB` total) |
| **Inference Settings** | `temperature=0.0`, `num_ctx=2048`, `num_predict=512`, `timeout_seconds=180.0`, `use_structured_output=True` |
| **Pipeline Settings** | `confidence_threshold=0.6`, `top_k=1` default (`top_k=2` for conflict & targeted retrieval) |
| **Prompt Versions Preserved** | `DECOMPOSITION_PROMPTS`: `"v1"`, `"v2"`, `"v3"`; `VERIFICATION_PROMPTS`: `"v1"`; `REFORMULATION_PROMPTS`: `"v1"` |

---

## 3. Prompt Evolution (`v1` → `v2` → `v3`) & Pipeline Wiring

### 3.1 `v1` vs. `v2` Decomposition Improvements
- Under **`v1`**, live `qwen2.5:7b-instruct` achieved `100%` JSON syntax compliance across `15` calls but failed `0/4` `ClaimDecomposer` cases because `search_query` and verbatim `source_phrase` were repeatedly omitted.
- **`v2`** introduced concise rules, structured JSON schema enforcement (`use_structured_output=True` in `ClaimDecomposer` + `OllamaClient`), and three multilingual few-shot examples (`en`, `hi`, `hinglish`) explicitly demonstrating `search_query` and verbatim `source_phrase`. On `qwen2.5:7b-instruct`, `v2` improved decomposition schema compliance from **`0/4` to `7/7`** (`retry_count=0`).

### 3.2 `v3` Semantic Refinements & Per-Component Prompt Routing
- **`v3`** preserves `"v1"` and `"v2"` in `backend/app/reasoning/prompts.py` while adding explicit rules for:
  1. **Incomplete eligibility queries:** Emit a `missing_info` claim whenever personal eligibility is asked without required applicant attributes, without inventing scheme rules or applicant attributes.
  2. **Period neutrality:** Never insert `"monthly"`, `"annual"`, or `"per year"` onto user-stated income when no time period is specified.
- **`ReasoningPipeline.__init__`** in `backend/app/reasoning/pipeline.py` now supports `decomposition_prompt_version`, `verification_prompt_version`, and `reformulation_prompt_version`, routing `prompt_version="v3"` to `ClaimDecomposer` while falling back `ClaimVerifier` and `TargetedRetriever` cleanly to `DEFAULT_PROMPT_VERSION` (`"v1"`).

---

## 4. Standalone Benchmark Results: Qwen2.5-3B (`v3`) vs. Qwen2.5-7B (`v2`)

> [!IMPORTANT]
> **Methodological Caveat:** The 3B and 7B standalone benchmarks used **different decomposition prompt versions** (`v3` on `qwen2.5:3b-instruct` vs. `v2` on `qwen2.5:7b-instruct`). Differences reflect both model capacity and prompt changes rather than a controlled single-variable comparison.

| Benchmark Metric | Qwen2.5-7B (`v2`) | Qwen2.5-3B (`v3`) | Observed Behavior |
| :--- | :--- | :--- | :--- |
| **Decomposition Valid Cases** | `7 / 7` (`retry=0`) | `6 / 7` (`retry=0` on 6, `1` failed) | 3B failed `hinglish_eligibility` on `source_phrase` traceability |
| **Verification Accuracy (`5` cases)** | `5 / 5` (`100%`) | `5 / 5` (`100%`) | Both passed `supports`, `contradicts`, `neutral`, `fabricated_citation_trap`, and `prompt_injection` (`is_valid=true`) |
| **Generation Speed (`eval_tps`)** | `~7.2–8.5 tok/s` | `15.02–16.34 tok/s` | ~2x faster token generation on 3B (`2.065s` cold load) |
| **Peak Ollama RSS** | `4844.7 MB` | `2177.5 MB` | 3B uses less than half the RAM of 7B |
| **Peak Physical RAM Used** | `11.982 GB` | `9.219 GB` (`4.639 GB` min free) | Comfortable RAM margin for 3B |
| **Peak Commit / Min Headroom** | `17.018 GB` / `0.802 GB` | `14.368 GB` / `2.115 GB` | 3B avoids commit exhaustion; swap flat (`0.111 GB`) |
| **Incomplete Eligibility (`en_ambig_eligibility`)** | Omitted `missing_info` | Emitted `verification` + `missing_info` | Fixed under `v3` without inventing applicant rules |
| **Ambiguous Income Period (`hi_ambig_income_period`)** | Inserted `"monthly"` | Preserved period neutrality | Did not fabricate `"monthly"`/`"annual"`; Hindi `missing_info` flagged ambiguity |

---

## 5. End-to-End Local Pipeline Results (`BGE-M3` + `Qwen2.5-3B`, Prompt `v3`)

### 5.1 Initial Run Discovery — Exact Scheme Filter Mismatch
In the first live E2E run, synthetic corpus chunks were tagged `scheme_name="Synthetic-Krishi"`, `"Synthetic-Housing"`, and `"Synthetic-Vidya"`, while user questions named `"Synthetic Krishi Sahayata"`, `"Synthetic Housing Circular"`, and `"Synthetic Vidya Scholarship"`. Because `Qwen2.5-3B` extracted the surface scheme names from the questions and `ChromaDB` / `BM25` filter by exact `scheme_name` equality (`retrieval_scheme_filter`), **`5/6` cases retrieved `0` chunks**. Only `5_ambiguous_pmay_reference` retrieved chunks (`3`) because `"प्रधानमंत्री आवास योजना"` mapped to `PMAY-AMBIGUOUS` (`filter=None`).

### 5.2 Aligned-Corpus End-to-End Run (`6` Synthetic Cases)
After aligning corpus `scheme_name` metadata to match the question surface names, all `6` cases completed with `validation_passed=true` and **`0` false `COVERED` decisions**:

| Case | Expected Outcome | Observed Gate | Retrieval / Verification Details | Latency / LLM Calls |
| :--- | :--- | :--- | :--- | :--- |
| `1_covered_shared_claims` | `sufficient` (shared chunk across 2 claims) | `insufficient` (1 `covered`, 1 `missing`) | Deduped `krishi::chunk::0000` (`unique_chunks=1`, `verified_pairs=2`). Payout `COVERED` (`0.95`); land limit `NEUTRAL` (`MISSING`). | `74.67s` / `4` calls |
| `2_conflict_official_circulars` | `conflict` (`₹1,20,000` vs `₹1,50,000`) | **`conflict`** | Retrieved `housing_c1` & `housing_c2`, both `SUPPORTS` (`1.0`), detected `value_disagreement` (`resolved=false`), preserved both citations. | `29.23s` / `3` calls |
| `3_missing_unrecoverable` | `insufficient` (no false `COVERED`) | **`insufficient`** | Retrieved `krishi::chunk::0000` across `2` rounds; rejected free bicycle claim (`NEUTRAL`), `all_citations=[]`. | `23.93s` / `3` calls |
| `4_missing_info_separation` | Rule `covered` + `missing_info` separated | `insufficient` (`missing` rule + `missing_info`) | Separated `missing_info`, but `ClaimVerifier` returned `NEUTRAL` against `krishi::chunk::0000` (`"up to 2 hectares"`). | `59.53s` / `4` calls |
| `5_ambiguous_pmay_reference` | Generic PMAY unfiltered (`PMAY-AMBIGUOUS`) | **`insufficient`** | Mapped `"प्रधानमंत्री आवास योजना"` -> `PMAY-AMBIGUOUS` (`filter=null`), retrieved `3` chunks without guessing rural/urban, `all_citations=[]`. | `49.16s` / `5` calls |
| `6_targeted_recovery` | Round-1 recovery of `₹12,000` tuition grant | **`sufficient`** (`round 0`) | `BGE-M3` ranked `vidya_grant::chunk::0000` #1 in round 0 (`retrieval_rounds=1`), `COVERED` (`1.0`). | `30.88s` / `2` calls |

### 5.3 Concurrent Hardware & Memory Telemetry
- **Baseline (pre-run):** `6.872 GB` free RAM, `4.315 GB` free commit, `0.114 GB` swap.
- **After `BGE-M3` load (`12.367s`):** `python_rss_mb: 1958.4 MB`, `5.003 GB` free RAM, `1.007 GB` free commit.
- **Peak Concurrent (`BGE-M3` + `qwen2.5:3b-instruct`):**
  - Peak physical RAM used: **`11.092 GB`** (`min_ram_avail_gb: 2.765 GB`)
  - Peak Windows commit used: **`18.050 GB`** (`min_commit_avail_gb: 1.007 GB`; Windows dynamically expanded commit limit without thrashing)
  - Swap used: **`0.115 GB`** (`+0.001 GB` delta over baseline)
  - Peak Ollama RSS: **`2217.3 MB`** | Peak Python RSS: **`1960.2 MB`**
  - Total LLM calls: **`21`** | Mean E2E latency: **`44.57s`** (`23.93s–74.67s`)
- **Post-Unload (`keep_alive=0`):** `/api/ps` returned `{"models":[]}`; `ollama_rss_mb` dropped to `65.6 MB`; free RAM returned to `6.506 GB`.

---

## 6. Automated Verification Results (Offline)

- **Ruff Lint (`ruff check`):** `All checks passed!` across `backend` and `scripts/benchmark_reasoning_live.py`.
- **Ruff Format (`ruff format --check`):** `51 files already formatted`.
- **Pytest + Coverage (`pytest --cov=app --cov-report=term-missing backend/tests -q`):**
  - **`243 passed in 17.23s`** (all tests remain 100% offline with zero live Ollama dependencies).
  - **`96%` overall backend coverage** (`2028` statements, `89` missed; `prompts.py` `100%`, `ollama_client.py` `100%`, `validator.py` `98%`, `gate.py` `97%`, `models.py` `97%`, `verifier.py` `96%`, `pipeline.py` `93%`, `decomposer.py` `92%`).

---

## 7. Observed Semantic Failures & Explicit Limitations

### 7.1 Observed Semantic Failures
1. **Hinglish Verbatim Traceability Regression (`3B`):** In standalone `hinglish_eligibility`, `qwen2.5:3b-instruct` converted Romanized Hinglish into Devanagari and hallucinated `'परिवार की 5 लाख का जैविक शिकारी लाभ मिलेगा?'`, failing `_validate_claims` on both attempts (`retry_count=1`, `status="failed"`).
2. **Spurious `missing_info` on Factual Queries (`3B` + `v3`):** In E2E Cases `1`, `2`, `3`, `5`, and `6`, `3B` generated `missing_info` items on general factual questions (e.g., `"The specific rupee amount for tuition fee reimbursement is not stated in the question."` in Case `6`). `SufficiencyGate` isolated them from `missing_core_claims`, but downstream dialogue would ask unnecessary clarification questions if unguarded.
3. **Verification Paraphrase False Negatives (`3B`):** In E2E Cases `1` (`claim::01`) and `4` (`claim::00`), `3B` marked `krishi::chunk::0000` (`"cultivating up to 2 hectares of land"`) as `NEUTRAL` against `"sets a limit on the cultivable land area"` and `"landholding eligibility criterion"`.
4. **Incorrect `missing_info` Inference on Stated User Facts:** In E2E Case `4` (`"I own 1 hectare of land. Am I eligible..."`), `3B` emitted `"Applicant landholding details are not stated in the question."` despite landholding already being stated.
5. **Language Misclassification & Minor Phrasing Errors:** Transliterated Hindi scheme names (`"Krishi Sahayata"`, `"Vidya"`) inside English questions triggered `"language": "hi"` in E2E Cases `1`, `4`, and `6`; standalone `hi_ambig_income_period` misspelled `"Sinthetic Scheme"` and omitted `"₹1,00,000"` in English `text`; bare `"help"` produced an overly specific eligibility-templated `missing_info` string.

### 7.2 Dataset & Methodology Disclosures
1. **Prompt Version Asymmetry:** The `3B` and `7B` comparisons used different decomposition prompt versions (`v3` vs. `v2`).
2. **Small Synthetic Dataset Limits:** Zero false `COVERED` decisions across `6` synthetic cases does **not** establish general accuracy; real government circulars are multi-page, denser, and contain complex exceptions and tables.
3. **Live Targeted Recovery Gap:** Live targeted retrieval recovery from `MISSING` to `COVERED` has **not** yet been demonstrated end-to-end (`BGE-M3` ranked the target chunk #1 in round 0 of Case `6`, and `3B` returned `NEUTRAL` in Cases `1`/`3`/`4`/`5`).
4. **Metadata Filter Fragility:** Exact scheme metadata filtering remains fragile when scheme names vary outside the canonical alias table.
5. **Unreliable `missing_info` Inference:** Missing applicant information can be incorrectly inferred—both omitted or fabricated on factual questions and wrongly flagged when already provided.
6. **Development-Only Local `3B` Scope:** Local `qwen2.5:3b-instruct` inference is suitable for local development and integration sanity checks, **not** yet validated for reliable eligibility advice.
7. **Next Evaluation Environment:** Final research evaluation will use controlled experiments on **Kaggle GPU** with larger models (`Qwen2.5-7B-Instruct` or higher) and real scheme corpora.

---

## 8. Technical Debt Backlog (Post-Milestone 4E)

| Area | Recorded Issue |
| :--- | :--- |
| **Hinglish Traceability** | `qwen2.5:3b-instruct` converts Romanized Hinglish to Devanagari and hallucinates `source_phrase` strings; requires stronger model capacity or script-preserving constrained decoding. |
| **False-Negative Verification** | `3B` `ClaimVerifier` misses clear paraphrase entailments (e.g., `"up to 2 hectares"` vs. `"landholding criterion"`), depressing recall on valid evidence. |
| **Spurious `missing_info` Claims** | `v3` over-triggers `missing_info` on factual queries and occasionally flags user-supplied attributes as missing; needs tighter conditional gating in prompt/post-processing. |
| **Canonical Scheme Identifiers** | Unaliased scheme names and minor suffixes (`"Synthetic-Krishi"` vs. `"Synthetic Krishi Sahayata Scheme"`) cause exact-match filter misses (`0` chunks); consider fallback to `scheme_hint` or unfiltered retry when filtered retrieval returns empty. |
| **CPU Latency & Batching** | Mean `44.57s` CPU latency (`2–5` sequential LLM calls/query); GPU inference and batched/async verification will be needed for interactive latency. |
| **Live Targeted Retrieval Recovery** | Needs a dedicated live test/corpus where round-0 retrieval genuinely returns an incomplete passage and round-1 targeted reformulation flips `MISSING` -> `COVERED`. |
| **Dev-Set Threshold Calibration** | `confidence_threshold=0.6` and `top_k` values are currently uncalibrated; calibrate on a labeled multi-scheme dev set on Kaggle GPU before final evaluation. |
