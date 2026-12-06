# Milestone 5 Validation & Knowledge Base Report
**Adapted Reasoning RAG — Official Government Corpus, Canonical Registry & Persistent Hybrid Indexes**

---

## 1. Executive Summary

Milestone **5** constructs the official, provenance-tracked Government of India welfare scheme knowledge base across the five supported domains (**PM-Kisan**, **Ayushman Bharat PM-JAY**, **PM Mudra Yojana**, **PMAY-G**, and **Sukanya Samriddhi Yojana**), unifies canonical scheme identifiers between PDF ingestion and hybrid retrieval, preserves PMAY rural/urban disambiguation, and builds persistent **BGE-M3 + ChromaDB** and **BM25** indexes on local CPU hardware.

- **Official Documents Indexed:** `11` verified official government PDFs (`217` total pages) across `5` schemes; `5` problematic candidate files inspected and explicitly excluded (scanned PDFs, legacy Chanakya/KrutiDev font corruption, Canon scan OCR noise, superseded 2019 SSY rate).
- **Persistent Index Size & Parity:** `752` chunks indexed across both `ChromaDenseRetriever` (`data/processed/chroma_db`, collection `official_schemes`) and `BM25Retriever` (`data/processed/bm25_index.json`), with exact chunk-ID parity (`consistent: true`, `dense_count=752`, `sparse_count=752`, `missing_in_dense=0`, `missing_in_sparse=0`).
- **Build Performance (CPU, Ryzen 7 7730U):** `0.447s` PDF ingestion, `12.258s` `BAAI/bge-m3` load, `240.913s` dense embedding/upsert, `0.083s` BM25 build/save (`253.826s` total build, peak RSS `2169.9 MB`).
- **Multilingual Smoke Verification (`16` queries):** `16/16` verified exact source PDF page provenance (`clean_page_text` check), `15/16` expected top-3 keyword matches across English, Hindi, Hinglish, and ambiguous generic PMAY.

---

## 2. Centralized Canonical Scheme Registry

Canonical identifiers, Hindi/English/Hinglish aliases, and PMAY disambiguation rules are centralized in [scheme_registry.json](file:///D:/Major_Project/configs/scheme_registry.json) and loaded via [schemes.py](file:///D:/Major_Project/backend/app/core/schemes.py):

- **Shared Across Ingestion & Reasoning:**
  - `extract_pdf` / `ingest_pdf` ([extractor.py](file:///D:/Major_Project/backend/app/ingestion/extractor.py)) resolves `scheme_name` via `resolve_ingestion_scheme_name()` so ingested `ChunkMetadata.scheme_name` matches `retrieval_scheme_filter()` identically.
  - `backend/app/reasoning/extractor.py` now re-exports `CANONICAL_SCHEME_ALIASES`, `UNRESOLVED_PMAY_SCHEME`, `canonicalize_scheme_name`, and `retrieval_scheme_filter` directly from `app.core.schemes`.
- **Supported Corpus Canonical Tags:** `"PM-Kisan"`, `"Ayushman Bharat"`, `"PM Mudra Yojana"`, `"PMAY-G"`, `"Sukanya Samriddhi Yojana"`.
- **PMAY Ambiguity Preservation:**
  - Explicit rural aliases (`"PMAY-G"`, `"PMAY-Gramin"`, `"प्रधानमंत्री आवास योजना ग्रामीण"`) map to `"PMAY-G"`.
  - Explicit urban aliases (`"PMAY-U"`, `"PMAY-Urban"`, `"प्रधानमंत्री आवास योजना शहरी"`) map to `"PMAY-U"`.
  - Generic PMAY strings (`"PMAY"`, `"PM Awas Yojana"`, `"प्रधानमंत्री आवास योजना"`) map to `"PMAY-AMBIGUOUS"`, translate to `None` (unfiltered) in `retrieval_scheme_filter()`, and raise `ValueError` in `resolve_ingestion_scheme_name()` so ambiguous documents cannot be silently tagged as `PMAY-G`.

---

## 3. Official Corpus Inventory & Provenance

All PDFs were downloaded strictly over TLS from verified Indian government portals, inspected with PyMuPDF for extractable text and dates, and cataloged with SHA-256 digests in [corpus_manifest.json](file:///D:/Major_Project/data/corpus_manifest.json). Missing cover dates are explicitly recorded as `"unknown"`. Because source portals do not grant explicit blanket Git redistribution rights (`redistribution_permitted: false`), raw PDFs remain under `data/raw/` (excluded by `.gitignore`) and are reproducibly fetched via `scripts/build_knowledge_base.py --stage download`.

| Scheme | Doc Filename (`data/raw/...`) | Pages | Chunks | Pub. Date | Applicability Status | Official Source URL |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `PM-Kisan` | `pm_kisan/pmkisan_operational_guidelines_2020.pdf` | 12 | 67 | `2020-03-29` | `foundational_with_updates` | https://pmkisan.gov.in/Documents/RevisedPM-KISANOperationalGuidelines(English).pdf |
| `PM-Kisan` | `pm_kisan/pmkisan_ls_q2589_2025.pdf` | 3 | 11 | `2025-12-16` | `current` | https://sansad.in/getFile/lsapps/loksabhaquestions/annex/186/AU2589_MhReTY.pdf?source=lsapps |
| `Ayushman Bharat` | `ayushman_bharat/pmjay_bis_guidelines_2019.pdf` | 16 | 69 | `unknown` | `foundational_with_updates` | https://hem.nha.gov.in/BeneficiaryIdentification.pdf |
| `Ayushman Bharat` | `ayushman_bharat/pmjay_rs_q1711_2024.pdf` | 3 | 7 | `2024-12-10` | `current` | https://sansad.in/getFile/annex/266/AU1711_f9FJiL.pdf?source=pqars |
| `PM Mudra Yojana` | `pm_mudra_yojana/pmmy_rs_q3604_2026.pdf` | 2 | 9 | `2026-03-24` | `current` | https://sansad.in/getFile/annex/270/AU3604_i5AzAV.pdf?source=pqars |
| `PM Mudra Yojana` | `pm_mudra_yojana/pmmy_ls_q2415_2026.pdf` | 3 | 15 | `2026-08-03` | `current` | https://sansad.in/getFile/lsapps/loksabhaquestions/annex/188/AU2415_6LDSf5.pdf?source=lsapps |
| `PM Mudra Yojana` | `pm_mudra_yojana/mudra_eligibility_criteria_2025.pdf` | 9 | 34 | `unknown` | `institutional_eligibility` | https://www.mudra.org.in/Default/DownloadFile/Eligibility%20Criteria.pdf |
| `PMAY-G` | `pmay_g/pmayg_framework_2022.pdf` | 158 | 484 | `unknown` | `foundational_with_updates` | https://pmayg.dord.gov.in/netiayHome/Uploaded/Guidelines-English_Book_Final.pdf |
| `PMAY-G` | `pmay_g/pmayg_ls_q5003_2025.pdf` | 3 | 13 | `2025-04-01` | `current` | https://sansad.in/getFile/lsapps/loksabhaquestions/annex/184/AU5003_GxgpN7.pdf?source=pqals |
| `Sukanya Samriddhi Yojana` | `sukanya_samriddhi_yojana/ssy_rules_2019_consolidated.pdf` | 4 | 24 | `2020-05-05` | `partially_superseded_interest_rate` | https://www.nsiindia.gov.in/writereaddata/SchemeRules/SukanyaSamriddhiAccountSchemeRule.pdf |
| `Sukanya Samriddhi Yojana` | `sukanya_samriddhi_yojana/ssy_interest_rate_amendment_2024.pdf` | 4 | 19 | `2024-02-12` | `current` | https://www.nsiindia.gov.in/writereaddata/FileUploads/Intrest%20Rate%2001.01.2024.pdf |
| **Total** | **`11` Official PDFs** | **217** | **752** | — | — | — |

### Excluded Official Candidates (Inspected & Documented)
- `pmkisan_hindi.pdf` (`pmkisan.gov.in`): Legacy non-Unicode Hindi font encoding (`ऩात्र ऱघु सीमांि` glyphs upon extraction).
- `RevisedFAQ.pdf` (`pmkisan.gov.in`): Noisy 2019 Canon scan OCR (`"Frequentl v"`, `"PIV-KISAN"`).
- `TarunPlusScheme.zip` (`mudra.org.in`): Enclosures 1–2 are image-only scanned PDFs (`0` extractable pages); `Tarun Plus` category (`<= ₹20 lakh`) is cleanly documented in `pmmy_rs_q3604_2026.pdf`.
- `AU2015_ZGW1aP.pdf` (Hindi PMAY-G `sansad.in`): Legacy Chanakya Hindi encoding.
- `SukanyaSamriddhiAccountScheme2019English.pdf` (`indiapost.gov.in`): Unamended 2019 text showing outdated `8.4%` rate and garbled Hindi form header; superseded by NSI consolidated 2019/2020 rules + `G.S.R. 109(E)` (`8.2%`).

---

## 4. Index Build, Parity & Multilingual Retrieval Verification

### 4.1 Index Distribution & Parity (`scripts/build_knowledge_base.py --stage index`)
- **Chunk Configuration:** `ChunkConfig(chunk_size=512, chunk_overlap=64)`, `use_content_hash=True`.
- **Per-Scheme Chunks:** `PM-Kisan`: `78`, `Ayushman Bharat`: `76`, `PM Mudra Yojana`: `58`, `PMAY-G`: `497`, `Sukanya Samriddhi Yojana`: `43` (`752` total).
- **Index Consistency Check (`HybridRetriever.verify_index_consistency`):** `consistent=true`, `dense_count=752`, `sparse_count=752`, `missing_in_dense_count=0`, `missing_in_sparse_count=0`.
- **Reload Verification (`--stage smoke`):** Freshly instantiated `ChromaDenseRetriever` + `BM25Retriever.from_json` preserved identical `752` / `752` parity.

### 4.2 Real Retrieval Examples (`EN`, `HI`, `Hinglish` & Generic `PMAY`)

| Query ID | Lang | Input Alias → Filter | Rank-1 Retrieved Citation & Score | Latency | Provenance Verified |
| :--- | :---: | :--- | :--- | :---: | :---: |
| `en_pm_kisan` | `en` | `PM-Kisan` → `PM-Kisan` | `[PM-Kisan] pmkisan_operational_guidelines_2020.pdf (Page 3)` (`0.032787`) | `5349.9 ms` *(cold)* | Yes |
| `hi_pm_kisan` | `hi` | `पीएम किसान` → `PM-Kisan` | `[PM-Kisan] pmkisan_ls_q2589_2025.pdf (Page 1)` (`0.016393`); exclusions p.2–3 at Ranks 2–3 | `189.1 ms` | Yes |
| `hg_pm_kisan` | `hinglish` | `PM Kisan` → `PM-Kisan` | `[PM-Kisan] pmkisan_operational_guidelines_2020.pdf (Page 2)` (`0.031319`) | `170.0 ms` | Yes |
| `en_pmjay_70` | `en` | `PM-JAY` → `Ayushman Bharat` | `[Ayushman Bharat] pmjay_rs_q1711_2024.pdf (Page 1)` (`0.032522`, ₹5L / 70+ Vay Vandana) | `177.0 ms` | Yes |
| `hi_pmjay` | `hi` | `आयुष्मान भारत` → `Ayushman Bharat` | `[Ayushman Bharat] pmjay_rs_q1711_2024.pdf (Page 1)` (`0.032787`) | `183.3 ms` | Yes |
| `hg_pmjay_secc` | `hinglish` | `Ayushman Bharat PMJAY` → `Ayushman Bharat` | `[Ayushman Bharat] pmjay_bis_guidelines_2019.pdf (Page 6)` (`0.032266`, SECC criteria) | `165.2 ms` | Yes |
| `en_mudra_tiers` | `en` | `PMMY` → `PM Mudra Yojana` | `[PM Mudra Yojana] pmmy_rs_q3604_2026.pdf (Page 1)` (`0.032787`, Shishu/Kishor/Tarun/Tarun Plus) | `171.2 ms` | Yes |
| `hi_mudra` | `hi` | `मुद्रा योजना` → `PM Mudra Yojana` | `[PM Mudra Yojana] pmmy_rs_q3604_2026.pdf (Page 1)` (`0.016393`) | `200.1 ms` | Yes |
| `hg_mudra` | `hinglish` | `Mudra Loan` → `PM Mudra Yojana` | `[PM Mudra Yojana] pmmy_rs_q3604_2026.pdf (Page 1)` (`0.032787`) | `225.2 ms` | Yes |
| `en_pmayg_aid` | `en` | `PMAY-Gramin` → `PMAY-G` | `[PMAY-G] pmayg_ls_q5003_2025.pdf (Page 2)` (`0.032266`); Rank 2 `pmayg_framework_2022.pdf (Page 31)` (`₹1.20L/1.30L`) | `272.7 ms` | Yes |
| `hi_pmayg` | `hi` | `प्रधानमंत्री आवास योजना ग्रामीण` → `PMAY-G` | `[PMAY-G] pmayg_framework_2022.pdf (Page 16)` (`0.016393`); Rank 2 Page 31 | `305.6 ms` | Yes |
| `hg_pmayg` | `hinglish` | `PMAY-G` → `PMAY-G` | `[PMAY-G] pmayg_framework_2022.pdf (Page 19)` (`0.032522`, ₹1.20 lakh unit cost) | `231.6 ms` | Yes |
| `en_ssy_rules` | `en` | `Sukanya Samriddhi Yojana` → `Sukanya Samriddhi Yojana` | `[Sukanya Samriddhi Yojana] ssy_interest_rate_amendment_2024.pdf (Page 4)` (`0.032522`, 8.2%); Ranks 2–3 NSI rules pp.1–2 | `199.9 ms` | Yes |
| `hi_ssy_rate` | `hi` | `सुकन्या समृद्धि योजना` → `Sukanya Samriddhi Yojana` | `[Sukanya Samriddhi Yojana] ssy_interest_rate_amendment_2024.pdf (Page 3)` (`0.031498`, Hindi Gazette `8.2%`) | `181.5 ms` | Yes |
| `hg_ssy` | `hinglish` | `SSY` → `Sukanya Samriddhi Yojana` | `[Sukanya Samriddhi Yojana] ssy_interest_rate_amendment_2024.pdf (Page 4)` (`0.032787`); note `ssy_rules` education withdrawal p.3 missed top-3 in raw Hinglish | `230.9 ms` | Yes |
| `ambig_pmay_hi` | `hi` | `प्रधानमंत्री आवास योजना` → `PMAY-AMBIGUOUS` (`filter=null`) | `[PMAY-G] pmayg_framework_2022.pdf (Page 31)` (`0.016393`); Rank 2 unfiltered Hindi `ssy_interest_rate_amendment_2024.pdf (Page 1)` | `255.7 ms` | Yes |

---

## 5. Corpus Coverage Gaps & Remaining Limitations

1. **Predominantly English Official PDFs vs. Native Hindi Documents:** Most clean downloadable gov.in scheme guidelines (`PM-Kisan`, `PM-JAY`, `PMAY-G`, `MUDRA`) are in English; several Hindi PDFs (`pmkisan_hindi.pdf`, `AU2015_ZGW1aP.pdf`) use legacy Chanakya/KrutiDev non-Unicode font encodings that extract as garbled glyphs. Currently only `ssy_interest_rate_amendment_2024.pdf` provides clean bilingual Devanagari Gazette text, relying on `BGE-M3` cross-lingual embeddings for Hindi queries against English chunks.
2. **Untranslated Hinglish Lexical Dilution:** As seen in `hg_pm_kisan` (`"har saal kitni kist"`) and `hg_ssy` (`"padhai ke liye kitna paisa"`), raw Hinglish queries without English query translation miss exact financial amounts or sub-clauses inside top-3 RRF results—confirming why `ClaimDecomposer` must translate Hinglish claims into English `search_query` values.
3. **Outdated-Rule Overlays Require Downstream Conflict/Temporal Care:** `pmayg_framework_2022.pdf` (`484` chunks) contains pre-2024 SECC exclusion language and pre-extension 2024 targets alongside `pmayg_ls_q5003_2025.pdf` (`13` chunks covering the 2024–29 extension), while `ssy_rules_2019_consolidated.pdf` still prints superseded `7.6%`/`8.4%` rates alongside `8.2%` in `ssy_interest_rate_amendment_2024.pdf`. Additionally, quarterly Small Savings interest rate revisions after `2024-02-12` are not automatically polled, and `ssy_interest_rate_amendment_2024.pdf` pages 1–3 carry a companion National Savings Time Deposit notification (`G.S.R. 108(E)`) that competed in unfiltered Devanagari retrieval (`ambig_pmay_hi` Rank 2).
4. **PMAY-U & State-Specific Variants Out of Corpus Scope:** While `"PMAY-U"` is preserved as a disambiguation target in `scheme_registry.json`, only rural `PMAY-G` documents are indexed in Milestone 5, and State-specific scheme top-ups (e.g., State PMAY-G enhancements or PM-Kisan state add-ons) are outside this central corpus.
5. **Corporate/PLI vs. End-Borrower Text in MUDRA:** `mudra_eligibility_criteria_2025.pdf` (`34` of `58` PMMY chunks) specifies refinance criteria for Member Lending Institutions rather than end-borrower eligibility, so borrower queries rely mainly on `pmmy_rs_q3604_2026.pdf` and `pmmy_ls_q2415_2026.pdf`.
6. **Corpus Skew & Missing Dates:** `PMAY-G` comprises `497 / 752` chunks (`66.1%`) due to the 158-page framework manual, and three foundational documents omit explicit day-level printed publication dates (`publication_date: "unknown"`).

---

## 6. Automated Verification

- **Ruff Lint (`ruff check`) & Format (`ruff format --check`):** Clean across `backend/` and `scripts/`.
- **Offline Pytest Suite (`pytest --cov=app --cov-report=term-missing backend/tests -q`):** Preserves all `243` prior tests plus `7` new Milestone 5 unit tests (`test_scheme_registry_and_manifest.py`) — all `100%` offline with no network, Ollama, or BGE-M3 downloads.
