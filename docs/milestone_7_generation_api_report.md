# Milestone 7 Report: Grounded Answer Generation and Complete Backend API

## 1. Executive Summary

Milestone 7 completes the end-to-end backend system for **Adapted Reasoning RAG** by adding evidence-grounded multilingual answer synthesis (`backend/app/generation/`), strict post-generation citation/assertion/outcome validation, extended configuration (`.env.example`, `backend/app/core/config.py`), and a versioned FastAPI REST backend (`backend/app/api/`, `backend/app/main.py`).

Every user-facing `ChatResponse` strictly preserves deterministic eligibility verdicts, official PDF citations, document titles, official URLs, page numbers, informational disclaimers, and unresolved knowledge/evidence boundaries. Frontend UI and voice I/O remain intentionally excluded for upcoming milestones.

---

## 2. Implemented Architecture & Modules

### 2.1 Grounded Answer Generation (`backend/app/generation/`)

| Module | Responsibility |
|---|---|
| `models.py` | Typed public contracts: `ResponseStatus`, `EvidenceSufficiencyStatus`, `SourceCitation`, `VerifiedFact`, `GeneratedAssertion`, `GeneratedAnswer`, and frontend-ready `ChatResponse`. |
| `prompts.py` | Delimited versioned prompt templates (`GENERATION_PROMPTS["v1"]`) enforcing language fidelity (`en`, `hi`, `hinglish`), verbatim preservation of numbers/dates, strict `[CIT-k]` referencing, and multi-delimiter injection sanitization (`_sanitize_all`). |
| `validator.py` | `ResponseGroundingValidator` rejecting malformed JSON, missing `[CIT-k]` inline tags, fabricated bracketed IDs / URLs / `.pdf` names, assertions without citation IDs, invented numbers (across ASCII and Devanagari digits), unaligned English lexical assertions, script drift (`hi` vs. Romanized `hinglish`), outcome contradictions (`ELIGIBLE` / `NOT_ELIGIBLE` / `INSUFFICIENT_EVIDENCE` / `NEED_MORE_INFORMATION`), and unacknowledged conflicts. |
| `generator.py` | `GroundedAnswerGenerator` + `build_chat_response` consuming `AssistantTurnResult` and `ReasoningResult`, enriching `[CIT-k]` references from `data/corpus_manifest.json` (`document_title`, `source_url`, `page_number`), short-circuiting clarification / ambiguous-PMAY / unsupported turns without wasted LLM calls, and providing conservative deterministic fallbacks when evidence is missing or LLM calls fail/fail validation. |

### 2.2 Deterministic Response Paths & Fallbacks

- **`AMBIGUOUS_SCHEME`:** Generic `"PM Awas Yojana"` / `"PMAY"` prompts rural (`PMAY-G`) vs. urban (`PMAY-Urban`) clarification directly without LLM synthesis.
- **`UNSUPPORTED_SCHEME`:** External schemes (`Laadli Behna Yojana`) and out-of-corpus `PMAY-U` return supported-scheme guidance directly.
- **`NEED_MORE_INFORMATION`:** Deterministic rules missing mandatory fields skip both `ReasoningPipeline` (via `ConversationOrchestrator` pre-evaluation) and LLM generation, responding in milliseconds with focused clarification questions and any already-verified rules/citations.
- **`ELIGIBLE` / `NOT_ELIGIBLE`:** Deterministic rule headers and informational disclaimers are injected/enforced independently of LLM prose; LLM outputs attempting to flip `NOT_ELIGIBLE` or claim official government approval are rejected by `ResponseGroundingValidator` and replaced with verified rule traces.
- **`PARTIAL_ANSWER` / `INSUFFICIENT_EVIDENCE` / `CONFLICTING_EVIDENCE`:** Clearly separates verified facts `[CIT-k]` from unresolved core claims, modified 2024 PMAY-G exclusions, and unresolved conflicts (never auto-resolved based solely on document dates).
- **`TECHNICAL_FALLBACK`:** On Ollama timeouts or connection failures (`OllamaClientError`), factual queries return deterministic verified evidence extracts (when available) with a non-sensitive fallback notice instead of HTTP 500 stack traces; eligibility queries retain deterministic rule verdicts.

---

## 3. Versioned FastAPI Backend (`/api/v1`) & Configuration

| Endpoint | Method | Behavior & HTTP Status Codes |
|---|---|---|
| `/api/v1/chat` | `POST` | Validates `question` (non-blank, `<= max_question_length=1000`) & `session_id` (`^[A-Za-z0-9_-]{1,128}$`), offloads inference via `asyncio.to_thread` behind `asyncio.Semaphore(MAX_CONCURRENT_INFERENCES=1)` -> `200 OK` `ChatResponse`, `422` validation error, `429` overload timeout (`Retry-After: 5`), `503` missing KB indexes. |
| `/api/v1/sessions` | `POST` | Creates isolated session in `SessionStore` -> `201 Created` (`ttl_seconds=1800`). |
| `/api/v1/sessions/{session_id}` | `GET` | Returns redacted diagnostic snapshot (`to_safe_log_summary()`, zero Aadhaar/bank numbers) -> `200 OK` / `404 Not Found`. |
| `/api/v1/sessions/{session_id}/reset` | `POST` | Clears active scheme, clarification queue, and applicant profile -> `200 OK`. |
| `/api/v1/sessions/{session_id}` | `DELETE` | Deletes session -> `200 OK` / `404 Not Found`. |
| `/api/v1/schemes` | `GET` | Lists canonical scheme registry metadata, corpus support, manifest document counts, and ruleset completeness -> `200 OK`. |
| `/api/v1/health` | `GET` | Versioned liveness probe -> `200 OK` (root `/health` preserved cleanly). |
| `/api/v1/ready` | `GET` | Inspects persistent ChromaDB/BM25 paths and non-blocking Ollama `/api/tags` reachability -> `200 OK` or `503 Service Unavailable`. |

### Lifecycle, Security & Hardware Configuration
- **Centralized Settings (`backend/app/core/config.py`, `.env.example`):** Configures `OLLAMA_BASE_URL`, `REASONING_MODEL=qwen2.5:3b-instruct`, `GENERATION_MODEL=qwen2.5:3b-instruct`, prompt versions (`v3` decomposition, `v1` verification, `v1` generation), `OLLAMA_NUM_CTX=2048`, `OLLAMA_NUM_PREDICT=512`, `OLLAMA_TIMEOUT_SECONDS=120.0`, `RETRIEVAL_TOP_K=2`, `EVIDENCE_CONFIDENCE_THRESHOLD=0.6`, persistent KB paths (`CHROMA_PERSIST_DIR`, `CHROMA_COLLECTION_NAME`, `BM25_INDEX_PATH`, `CORPUS_MANIFEST_PATH`), `SESSION_TTL_SECONDS=1800`, `MAX_QUESTION_LENGTH=1000`, `MAX_CONCURRENT_INFERENCES=1`, and restricted local frontend `CORS_ALLOWED_ORIGINS`.
- **Single-Load Index Reuse & Lifecycle:** `BackendRuntime` lazy-loads (or eager-loads when `EAGER_LOAD_KB=true`) persisted `ChromaDenseRetriever`, `BM25Retriever`, `BGEEmbedder` (CPU), and `HybridRetriever` once under a lock and reuses them across requests, closing HTTP clients in ASGI `lifespan` shutdown. Local CLI development execution (`python -m app.main`) binds cleanly to `127.0.0.1` by default when `APP_ENV=development` (while keeping `.env.example` `BACKEND_HOST=127.0.0.1` and preserving existing `Settings().backend_host` test contracts).
- **Hardware Guardrail:** `qwen2.5:3b-instruct` + `MAX_CONCURRENT_INFERENCES=1` keeps peak RAM safe (~11 GB on 16 GB Windows hardware alongside CPU `BAAI/bge-m3`); `qwen2.5:7b-instruct` remains supported for separate higher-memory research environments via `.env` overrides.

---

## 4. Automated Offline Test Suite & Quality Metrics

All offline tests and static checks passed after the final code edit (`RUFF_CHECK=0`, `RUFF_FMT=0`, `PYTEST=0`, requiring no running Ollama daemon or network access):
- **Ruff Lint & Format:** `All checks passed!`, `79 files already formatted`.
- **Full Pytest Suite:** **`277 passed in 19.97s`** (`267` prior Milestone 1–6 tests preserved + `10` new test functions across `backend/tests/unit/test_generation.py` and `backend/tests/integration/test_backend_api.py`).
- **Statement Coverage:** **`92%` overall** (`4167` statements, `318` missed):
  - `app/api/routes.py`: `100%` | `app/generation/models.py`: `100%` | `app/dialogue/orchestrator.py`: `100%`
  - `app/api/schemas.py`: `95%` | `app/generation/prompts.py`: `95%` | `app/core/config.py`: `96%`
  - `app/generation/validator.py`: `88%` | `app/generation/generator.py`: `87%` | `app/main.py`: `88%` | `app/api/service.py`: `82%`

---

## 5. Live FastAPI Smoke Test (`uvicorn` + Persistent KB + `qwen2.5:3b-instruct`)

Executed against a real Uvicorn server (`127.0.0.1:8017`, `EAGER_LOAD_KB=false`) backed by the persisted `752`-chunk ChromaDB/BM25 `BAAI/bge-m3` index and local Ollama `qwen2.5:3b-instruct`:
- **Readiness & Resource Telemetry:**
  - `/api/v1/ready` verified `knowledge_base_ready=true`, `ollama_reachable=true`, transitioning `knowledge_base_loaded` from `false` -> `true` cleanly after first KB query (persistent index reused across subsequent requests).
  - Baseline RAM: `7.011 GB` available (`6.846 GB` used, `4.621 GB` commit headroom) -> peak RAM used **`10.929 GB`**, minimum commit headroom `0.604 GB`, total duration `277.731s` across 7 HTTP requests. Model unloaded cleanly via `keep_alive=0` afterwards (`/api/ps == {"models": []}`).

| Request | HTTP / Wall Time | `response_status` / Language | Observed Behavior & Citations |
|---|---|---|---|
| `1_en_mudra_factual` (`What is the loan limit under Tarun Plus...`) | `200` / `74.75s` | `insufficient_evidence` / `en` | First query loaded persistent KB + model; 3B quote paraphrase failed Milestone 4 strict substring check, safely emitting insufficient refusal without fabricating numbers. |
| `2_hi_pmkisan` (`पीएम किसान योजना में कितना पैसा मिलता है?`) | `200` / `43.02s` | `insufficient_evidence` / `hi` | Devanagari refusal + exact disclaimer preserved; zero unverified figures emitted. |
| `3_hg_ssy_eligibility` (`Meri 7 saal ki beti... 0 Sukanya...`) | `200` / `73.58s` | `insufficient_evidence` / `hinglish` | Returned `[CIT-1]` (`ssy_rules_2019_consolidated.pdf`, p. 1, official `nsiindia.gov.in` URL), `eligibility_outcome=INSUFFICIENT_EVIDENCE` (conservative gating), and revealed 3B Devanagari drift + omitted inline `[CIT-1]`, prompting immediate validator hardening afterwards. |
| `4a_pmkisan_clarif_turn1` (`I own 1.5 hectares...`) | `200` / `0.004s` | `need_more_information` / `en` | Pre-evaluation clarification short-circuit avoided LLM calls (`2.05 ms` internal latency), emitting `[CIT-1]` & `[CIT-2]` (`pmkisan_operational_guidelines_2020.pdf` pp. 2–3, `pmkisan.gov.in` URL) + focused tax/exclusion questions. |
| `4b_pmkisan_clarif_turn2_tax` (`Actually I paid income tax...`) | `200` / `44.09s` | `not_eligible` / `en` | Updated session profile -> preserved deterministic **`NOT_ELIGIBLE`** (`pmk_exc_income_tax`), citing `pmkisan_operational_guidelines_2020.pdf` (Page 3, `pmkisan.gov.in` URL). |
| `5_unsupported_scheme` (`Laadli Behna Yojana`) | `200` / `0.004s` | `unsupported_scheme` / `en` | Instant refusal naming the 5 supported schemes (`1.73 ms` internal latency). |
| `6_insufficient_evidence` (`...free solar tractor subsidy?`) | `200` / `28.87s` | `insufficient_evidence` / `en` | Refused unsupported agricultural tractor claim (`0` citations, zero hallucinations). |

*(Post-smoke hardening: After inspecting `3_hg_ssy_eligibility` output, `ResponseGroundingValidator` was strengthened with explicit Devanagari vs. Romanized Hinglish script enforcement and mandatory inline `[CIT-k]` presence in `answer_text`, verified across `test_generation.py` and the full `277`-test run.)*

---

## 6. Remaining Limitations

1. **Strict Substring Quote Validation with Qwen2.5-3B:** As observed in live factual runs (`1`, `2`), `qwen2.5:3b-instruct` frequently paraphrases punctuation (`Rs.6000/-` vs. `Rs. 6,000`), causing Milestone 4's deterministic `EvidenceValidator` to reject the candidate quote and trigger conservative `insufficient_evidence` abstention rather than risking hallucination. Evaluating larger `qwen2.5:7b-instruct` on dedicated hardware or tolerant span normalization (preserving numeric equivalence) is planned for Milestone 8/9 evaluation.
2. **CPU Latency (`28–75s` for Full Reasoning + Generation):** Sequential CPU reasoning verification + generation calls take ~30–75s when retrieval triggers. Deterministic clarification, ambiguous PMAY, and unsupported scheme paths bypass LLM calls cleanly (`< 5 ms`).
3. **Frontend & Voice Scope:** React/Next.js UI components and Whisper ASR / TTS audio pipelines remain to be implemented in subsequent milestones.
