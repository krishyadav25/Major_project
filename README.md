# Adapted Reasoning RAG

A bilingual (Hindi, English, Hinglish), voice-enabled Retrieval-Augmented Generation assistant that provides source-cited eligibility verdicts for Indian government welfare schemes.

## Covered Schemes

| # | Scheme |
|---|--------|
| 1 | PM-Kisan |
| 2 | Ayushman Bharat (PM-JAY) |
| 3 | PM Mudra Yojana |
| 4 | PM Awas Yojana (PMAY) |
| 5 | Sukanya Samriddhi Yojana |

## Key Features

- **Claim-Level Evidence Sufficiency** — decomposes questions into verifiable claims, checks each against official documents, and abstains when evidence is missing.
- **Hybrid Retrieval** — BGE-M3 dense embeddings + BM25 keyword search, fused with Reciprocal Rank Fusion.
- **Deterministic Eligibility Engine** — rule-based verdicts: Eligible, Not Eligible, or Need More Information.
- **Multi-turn Dialogue** — collects user profile details (age, income, occupation, landholding) across conversation turns.
- **Voice I/O** — Whisper ASR and AI4Bharat / Coqui TTS for Hindi, English, and Hinglish.

## Project Structure

```text
Major_Project/
├── backend/
│   ├── app/
│   │   ├── core/            # FastAPI app, router, settings, logging, schemas
│   │   ├── ingestion/       # PDF extraction, cleaning, chunking
│   │   ├── retrieval/       # Hybrid search (BGE-M3 + BM25), targeted retrieval
│   │   ├── understanding/   # Language detection, intent, query rewriting
│   │   ├── reasoning/       # Claim decomposition, verification, per-claim gate
│   │   ├── eligibility/     # Deterministic rule engine for 5 schemes
│   │   ├── dialogue/        # Multi-turn dialogue manager, profile extraction
│   │   ├── generation/      # Cited answer generator with abstention
│   │   ├── voice/           # ASR (Whisper) and TTS
│   │   └── evaluation/      # RAGAS, gold set scoring, comparison systems
│   └── tests/
│       ├── unit/            # Per-module isolated tests (e.g. test_health.py)
│       └── integration/     # Cross-module pipeline tests (e.g. test_app_startup.py)
├── frontend/                # React.js / Next.js + TailwindCSS
├── data/
│   ├── raw/                 # Original scheme PDFs
│   ├── processed/           # Chunks, embeddings, indices
│   └── evaluation/          # Gold set, labelled claim–passage pairs
├── configs/                 # YAML/JSON configs, scheme metadata
├── prompts/                 # Versioned LLM prompt templates
├── notebooks/               # Jupyter experiments and EDA
├── scripts/                 # Utility and deployment scripts
├── docs/                    # SRS, architecture docs, user guide
├── .gitignore
├── .env.example             # Environment variable template
├── pyproject.toml           # Python project config
└── README.md
```

## Getting Started (Windows)

### Prerequisites
- Windows 10/11
- Python 3.10+ (Recommended: **Python 3.12.10**)
- Git

### 1. Clone the Repository
```powershell
git clone https://github.com/krishyadav25/Major_project.git
cd Major_project
```

### 2. Set Up Virtual Environment
```powershell
# Create virtual environment
python -m venv .venv

# Activate on Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Or activate on Windows (Command Prompt)
.venv\Scripts\activate.bat
```

### 3. Install Dependencies
```powershell
# Upgrade pip
python -m pip install --upgrade pip

# Install project dependencies and development tools
pip install -e ".[dev]"
```

### 4. Configure Environment Variables
```powershell
# Copy the example environment template
Copy-Item .env.example .env

# Edit .env with your local settings (e.g., host, port, Ollama URL)
```

### 5. Build Knowledge Base Prerequisites & Run Ollama
Ensure local Ollama has `qwen2.5:3b-instruct` pulled and the official knowledge base indexes exist under `data/processed/`:
```powershell
ollama pull qwen2.5:3b-instruct
python scripts/build_knowledge_base.py --stage all
```

### 6. Run the FastAPI Backend Server (Localhost Default)
```powershell
# Run bound cleanly to localhost for local development
$env:PYTHONPATH = "backend"
uvicorn app.main:app --host 127.0.0.1 --port 8000

# Or run directly via Python module (binds 127.0.0.1 in development mode)
python -m app.main
```

The API will be available at:
- **Base URL:** http://127.0.0.1:8000
- **Root Liveness Check:** http://127.0.0.1:8000/health
- **Versioned API Prefix:** http://127.0.0.1:8000/api/v1

### 7. Install & Run the Frontend (React + Vite + TypeScript)
```powershell
# Require Node.js v18+ (verified on v22.15.0 / npm 10.9.2)
cd frontend
npm install

# Optional: configure backend URL & request timeout
Copy-Item .env.example .env.local

# Start development server (http://127.0.0.1:5173)
npm run dev
```

Or build and preview the lightweight production bundle:
```powershell
cd frontend
npm run build
.\node_modules\.bin\vite.cmd preview --host 127.0.0.1 --port 5173
```

### 8. Interactive API Documentation (Swagger / OpenAPI)
Once the server is running, open your browser:
- **Frontend Web App:** http://127.0.0.1:5173
- **Swagger UI:** http://127.0.0.1:8000/docs
- **ReDoc UI:** http://127.0.0.1:8000/redoc
- **OpenAPI JSON:** http://127.0.0.1:8000/openapi.json

### 9. Run Automated Tests & Quality Checks
```powershell
# Backend offline tests + coverage (requires no running Ollama)
pytest --cov=app --cov-report=term-missing backend/tests -q

# Backend Ruff checks
ruff check backend scripts
ruff format --check backend scripts

# Frontend typecheck, ESLint, Vitest unit tests, and build
cd frontend
npm run typecheck
npm run lint
npm test
npm run build
```

### 10. Research Evaluation Suite & Kaggle GPU Benchmark (Milestone 9A)

The evaluation dataset (`150` trilingual questions across `50` concept families, split leakage-free into `45` DEV / `105` TEST) lives under `data/evaluation/`.

```powershell
# Verify dataset splits & gold spans against data/corpus_manifest.json (and local data/raw PDFs)
python scripts/build_evaluation_dataset.py

# Run 100% offline mocked pipeline validation & generate SVG/CSV dry-run artifacts
python scripts/run_evaluation_experiment.py --stage dry_run --backend mock --output-dir data/processed/eval_dry_run
python scripts/generate_evaluation_charts.py --input-dir data/processed/eval_dry_run --output-dir data/processed/eval_dry_run/charts

# Kaggle GPU evaluation (T4 4-bit NF4 auto-selected; L4/A100 BF16/FP16)
# Open notebooks/kaggle_gpu_evaluation.ipynb on Kaggle GPU accelerator, OR run staged CLI:
python scripts/run_evaluation_experiment.py --stage calibrate_dev --backend hf --quantization auto --embedding-device cuda --output-dir /kaggle/working/eval_results
python scripts/run_evaluation_experiment.py --stage run_ablations --split dev --backend hf --quantization auto --embedding-device cuda --output-dir /kaggle/working/eval_results
python scripts/run_evaluation_experiment.py --stage run_test --backend hf --quantization auto --embedding-device cuda --output-dir /kaggle/working/eval_results
python scripts/generate_evaluation_charts.py --input-dir /kaggle/working/eval_results --output-dir /kaggle/working/eval_results/charts
```

> **Note:** All `150` gold dataset annotations currently hold `"pending_human_review"` status, and offline dry-run artifacts are labeled explicitly as `SYNTHETIC ENGINEERING VALIDATION`. See [docs/milestone_9_evaluation_protocol.md](docs/milestone_9_evaluation_protocol.md) for hypotheses, formal metric specs, Kaggle reproducibility steps, and known limitations.

## PDF Ingestion Pipeline

The ingestion pipeline converts government scheme PDFs into indexed, searchable text chunks. It runs in three stages:

```
PDF file  →  [Extractor]  →  [Cleaner]  →  [Chunker]  →  List[TextChunk]
```

| Stage | Module | Responsibility |
|---|---|---|
| **Extract** | `app/ingestion/extractor.py` | Opens PDF with PyMuPDF, reads page text (1-based numbering), detects scanned PDFs |
| **Clean** | `app/ingestion/cleaner.py` | NFC Unicode normalization, line ending unification, collapse extra whitespace/blank lines |
| **Chunk** | `app/ingestion/chunker.py` | Word-boundary splitting with configurable size + overlap; deterministic chunk IDs |

### Supported Input
- Text-based PDFs in Hindi (Devanagari), English, and Hinglish
- Multi-page documents (page number preserved per chunk for source citation)

### Current Limitations
- **Scanned / image-only PDFs are not supported.** If all pages contain no extractable text, `ingest_pdf()` raises a `RuntimeError` and reports the file as requiring OCR. OCR support is planned for a later milestone.
- Devanagari in programmatically created test PDFs uses PyMuPDF's built-in font (Helvetica), which cannot render Devanagari glyphs. Real government PDFs with embedded Devanagari fonts extract correctly.

### Example Usage

```python
from pathlib import Path
from app.ingestion.pipeline import ingest_pdf
from app.ingestion.chunker import ChunkConfig

# Ingest a PDF with default chunk settings (512 chars, 64 overlap)
chunks = ingest_pdf(Path("data/raw/pm_kisan.pdf"), scheme_name="PM-Kisan")

# Access individual chunks
for chunk in chunks:
    print(f"[Page {chunk.metadata.page_number}] {chunk.text[:120]}…")
    print(f"  chunk_id : {chunk.metadata.chunk_id}")
    print(f"  scheme   : {chunk.metadata.scheme_name}")

# Custom chunk size for dense retrieval
chunks = ingest_pdf(
    Path("data/raw/pm_kisan.pdf"),
    scheme_name="PM-Kisan",
    config=ChunkConfig(chunk_size=256, chunk_overlap=32),
)
```

## Official Government Knowledge Base (Reproducible Setup)

Official Indian government scheme PDFs are **excluded from Git tracking** (`data/raw/*`, `data/processed/*`) because source portals do not grant explicit blanket redistribution permission. Instead, verified source URLs, publication/amendment metadata, and SHA-256 checksums are versioned in `data/corpus_manifest.json` alongside canonical scheme identifiers in `configs/scheme_registry.json`.

### Covered Schemes
- `PM-Kisan` — Operational Guidelines (2020) & Lok Sabha Q.2589 (2025)
- `Ayushman Bharat` (PM-JAY) — Beneficiary Identification Guidelines & Rajya Sabha Q.1711 Vay Vandana 70+ expansion (2024)
- `PM Mudra Yojana` (PMMY) — RS Q.3604 / LS Q.2415 (Shishu, Kishor, Tarun, Tarun Plus) & MUDRA PLI Eligibility Criteria
- `PMAY-G` — Framework for Implementation & LS Q.5003 Phase-II (2024–29) *(kept strictly distinct from PMAY-U)*
- `Sukanya Samriddhi Yojana` (SSY) — Consolidated Scheme Rules (2019/2020) & 2024 G.S.R. 109(E) 8.2% Gazette Notification

### Build Local Corpus & Persistent Indexes

```powershell
# 1. Verify already-downloaded local PDFs against SHA-256 checksums
python scripts/build_knowledge_base.py --stage verify

# 2. Download missing official PDFs (from verified URLs), ingest, build ChromaDB + BM25, and run smoke checks
python scripts/build_knowledge_base.py --stage all

# Or run indexing + smoke tests separately once data/raw/ is populated:
python scripts/build_knowledge_base.py --stage index
python scripts/build_knowledge_base.py --stage smoke
```

Generated persistent indexes (`data/processed/chroma_db/`, `data/processed/bm25_index.json`) and local PDFs remain untracked outside Git.

## Query Understanding, Eligibility Engine & Dialogue Management

Milestone 6 adds multilingual query understanding, verified deterministic eligibility evaluation, and stateful multi-turn orchestration (stopping cleanly at structured `AssistantTurnResult` prior to answer generation):

| Layer | Module / Config | Responsibility |
|---|---|---|
| **Query Understanding** | `app/understanding/` | `en`/`hi`/`hinglish` detection, 8-category intent classification, canonical/ambiguous-PMAY/unsupported scheme resolution, query rewriting, and explicit-only `ApplicantProfile` extraction (never infers unstated income cadence or region-dependent land units like `bigha`, ignores/warns on Aadhaar & bank numbers) |
| **Verified Rule Catalog** | `configs/eligibility_rules.json` + `app/eligibility/rules.py` | Machine-readable rulesets linked by `source_doc_id` and page number to `data/corpus_manifest.json` (separating borrower vs. PLI rules and distinguishing unmodified vs. 2024-modified PMAY-G exclusions) |
| **Eligibility Engine** | `app/eligibility/engine.py` | Deterministic `PASS`/`FAIL`/`UNKNOWN`/`UNVERIFIED` rule evaluation emitting `ELIGIBLE`, `NOT_ELIGIBLE`, `NEED_MORE_INFORMATION`, or `INSUFFICIENT_EVIDENCE`, gated against `ReasoningResult` sufficiency and conflicts |
| **Dialogue & Orchestration** | `app/dialogue/manager.py` & `app/dialogue/orchestrator.py` | TTL-bounded in-memory `SessionStore`, multi-turn clarification without re-asking supplied attributes, scheme switching, explicit field corrections, rural vs. urban PMAY disambiguation, and `ConversationOrchestrator` handoff |
| **Grounded Generation** | `app/generation/` | Strictly evidence- and rule-backed multilingual (`en`/`hi`/`hinglish`) synthesis via versioned prompts (`v1`), deterministic citation/assertion/outcome validation, official `source_url` & page-number enrichment from `CorpusManifest`, and conservative deterministic fallbacks |
| **Backend API Runtime** | `app/api/` & `app/main.py` | Versioned `/api/v1` endpoints, lazy single-load persistent ChromaDB/BM25/BGE-M3 reuse, off-event-loop `asyncio.to_thread` execution, configurable concurrency cap (`MAX_CONCURRENT_INFERENCES=1`), localhost binding & restricted CORS |

## Backend API Reference (`/api/v1`)

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/v1/chat` | `POST` | Process conversational turn with understanding, reasoning, eligibility evaluation, and grounded answer generation |
| `/api/v1/sessions` | `POST` | Allocate an isolated conversation session (`201 Created`) |
| `/api/v1/sessions/{session_id}` | `GET` | Return privacy-safe diagnostic summary (zero Aadhaar/bank details) |
| `/api/v1/sessions/{session_id}/reset` | `POST` | Clear active scheme, clarifications, and profile state for a session |
| `/api/v1/sessions/{session_id}` | `DELETE` | Delete a session (`404` if missing) |
| `/api/v1/schemes` | `GET` | List canonical scheme metadata, corpus coverage, and ruleset completeness |
| `/api/v1/health` | `GET` | Service liveness check (root `/health` also preserved) |
| `/api/v1/ready` | `GET` | Readiness diagnostics checking persistent ChromaDB/BM25 indexes and Ollama availability |

### Example Request (`POST /api/v1/chat`)
```json
{
  "question": "What is the annual benefit under PM-Kisan?",
  "session_id": "demo_session_01"
}
```

### Example Response (`200 OK`)
```json
{
  "answer_text": "Under PM-Kisan, eligible landholder farmers receive Rs. 6000 per year directly via Direct Benefit Transfer [CIT-1].\n\nThis assessment is an informational summary derived from verified official government documents in the system knowledge base and is not an official government eligibility determination.",
  "language": "en",
  "response_status": "answered",
  "session_id": "demo_session_01",
  "turn_number": 1,
  "detected_intent": "benefits",
  "scheme_ids": ["PM-Kisan"],
  "primary_scheme": "PM-Kisan",
  "eligibility_assessment": null,
  "clarification_questions": [],
  "source_citations": [
    {
      "citation_id": "CIT-1",
      "citation_label": "[PM-Kisan] pmkisan_operational_guidelines_2020.pdf (Page 2)",
      "scheme_id": "PM-Kisan",
      "doc_id": "pm_kisan_pmkisan_operational_guidelines_2020_ae82cac8",
      "document_title": "Pradhan Mantri Kisan Samman Nidhi Scheme (PM-KISAN) Operational Guidelines (Revised as on 29.03.2020)",
      "source_url": "https://pmkisan.gov.in/Documents/RevisedPM-KISANOperationalGuidelines(English).pdf",
      "filename": "pmkisan_operational_guidelines_2020.pdf",
      "page_number": 2
    }
  ],
  "document_titles": [
    "Pradhan Mantri Kisan Samman Nidhi Scheme (PM-KISAN) Operational Guidelines (Revised as on 29.03.2020)"
  ],
  "official_source_urls": [
    "https://pmkisan.gov.in/Documents/RevisedPM-KISANOperationalGuidelines(English).pdf"
  ],
  "page_numbers": [2],
  "evidence_sufficiency": "sufficient",
  "warnings": [],
  "limitations": [],
  "unresolved_items": [],
  "processing_latency_ms": 420.5,
  "disclaimer": "This assessment is an informational summary derived from verified official government documents in the system knowledge base and is not an official government eligibility determination."
}
```

## Frontend, Multilingual UX & Voice Integration

Milestone 8 implements the modular React + TypeScript + Tailwind CSS citizen interface (`frontend/src/`), pure in-memory session isolation (never storing applicant inputs in `localStorage`/`sessionStorage`), XSS-safe Markdown & external URL sanitization (`utils/sanitize.ts`), and browser Web Speech controls (`hooks/useSpeechVoice.ts`) alongside lightweight backend local ASR/TTS interfaces (`backend/app/voice/`).

### Usage Highlights
- **UI Languages (`EN` / `हिन्दी` / `Hinglish`) & Theme Toggle:** Switches interface labels cleanly without translating official document titles or citations.
- **Grounded Evidence & Eligibility Cards:** Separates verified facts (`[CIT-k]` buttons scrolling to clickable official URL citation cards), eligibility badges (`ELIGIBLE`, `NOT_ELIGIBLE`, `NEED_MORE_INFORMATION`, `INSUFFICIENT_EVIDENCE`), clarification questions, unresolved/conflicting points, and disclaimers.
- **Voice Support & Limitations:** Uses browser `SpeechRecognition` (`en-IN` / `hi-IN`) and `speechSynthesis` for read-aloud. **Privacy note:** browser speech recognition may transmit audio to external vendor speech services (not strictly offline); therefore, all recognized speech fills an **editable composer input** rather than auto-submitting. Dedicated local Whisper/AI4Bharat weights (`app/voice/adapters.py`) are left optional/uninstalled to protect laptop RAM.

### Troubleshooting
- **Backend shows `Degraded Mode` or returns HTTP `503`:** Ensure official PDFs and indexes exist (`python scripts/build_knowledge_base.py --stage index`) and `ollama serve` is running with `qwen2.5:3b-instruct`.
- **Chat request times out on slow CPU turns:** Increase `VITE_CHAT_TIMEOUT_MS` (default `180000` ms) in `frontend/.env.local`.
- **Voice button says unavailable:** Browser speech recognition requires Chromium/Edge/Safari Web Speech APIs and microphone permissions; typing works cleanly in all browsers.
- **PowerShell `npm run preview -- --port 5173` path error:** PowerShell 5.1 swallows `--`; run `.\node_modules\.bin\vite.cmd preview --host 127.0.0.1 --port 5173` directly inside `frontend/`.

### Known Limitations
- **Local Hardware Concurrency:** Default configuration uses `qwen2.5:3b-instruct` with `MAX_CONCURRENT_INFERENCES=1` (~11.6 GB peak RAM alongside CPU `BAAI/bge-m3`). Do not run `qwen2.5:7b-instruct` concurrently with `BAAI/bge-m3` on 16 GB laptops; use 7B in a separate higher-RAM evaluation environment.
- **Browser vs. Offline Dedicated Speech Models:** Current browser Web Speech integration depends on browser/cloud speech APIs; dedicated offline Whisper/AI4Bharat weights require server-side installation behind `WhisperLocalAdapter` / `IndicTTSAdapter`.
- **PMAY-G Modified 2024–29 Exclusions & Single-Process Sessions:** PMAY-G returns conservative `INSUFFICIENT_EVIDENCE` until updated Awaas+ exclusion parameters are published/ingested, and `SessionStore` uses TTL-bounded in-memory storage.

## Team

- **Krish Yadav** (500121939)
- **Pranjal Seluriyal** (500122853)
- **Isha** (500119683)

**Mentor:** Dr. Mansi Gupta  
**Institution:** University of Petroleum & Energy Studies, Dehradun

## License

MIT
