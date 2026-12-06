# Milestone 8 Report: Frontend, Multilingual User Experience, and Voice Integration

## 1. Executive Summary

Milestone 8 completes the lightweight citizen-facing web application (`frontend/`) backed by the Milestone 7 FastAPI service (`/api/v1`) plus lightweight local speech adapter contracts (`backend/app/voice/`). Built with **React 18, Vite 6, TypeScript, Tailwind CSS 3, and Lucide Icons**, the UI provides English, Hindi (Devanagari), and Romanized Hinglish interaction while faithfully rendering grounded citations, official PDF URLs, eligibility statuses, missing-information clarifications, unresolved evidence boundaries, and browser speech controls without persisting applicant details in browser storage.

---

## 2. Frontend Architecture & Key Modules

```text
frontend/src/
├── types/api.ts                      # Exact 1:1 TypeScript mirrors of backend Pydantic schemas
├── services/apiClient.ts             # Typed REST client (8 endpoints, 180s CPU timeout, 429/503/network/timeout errors)
├── utils/sanitize.ts                 # Strict http/https URL guard + HTML-free inline/block Markdown parser
├── i18n/translations.ts              # Complete EN / हिन्दी / Hinglish UI translations & sample questions
├── hooks/useSpeechVoice.ts           # Web Speech API recognition (en-IN / hi-IN) + speechSynthesis playback
├── components/
│   ├── HeaderBar.tsx                 # Readiness badge, KB/LLM state, EN/HI/Hinglish switcher, Dark mode, New Chat/Reset
│   ├── WelcomeView.tsx               # Non-official research notice, 5 verified scheme cards, suggested questions
│   ├── ChatComposer.tsx              # Multiline input, 1000-char limit, duplicate lock, editable mic transcript & privacy note
│   ├── MessageBubble.tsx             # Status badges, sufficiency tags, clarification callout, unresolved warnings, Read Aloud
│   ├── SafeMarkdown.tsx              # Renders bold/code/lists safely with clickable [CIT-k] jump-to-source pills
│   ├── EligibilityBadgeCard.tsx      # ELIGIBLE / NOT_ELIGIBLE / NEED_MORE_INFORMATION / INSUFFICIENT_EVIDENCE + rule trace
│   └── CitationList.tsx              # Verifiable source cards preserving untranslated document titles, page numbers, & URLs
└── App.tsx                           # Pure in-memory session state & concurrency-safe submission controller
```

### Key Safeguards & UX Guarantees
- **Zero Persistent Client Applicant Storage:** Conversation transcripts, applicant inputs, and `session_id` stay strictly in React memory (`useState`), never written to `localStorage`, `sessionStorage`, or cookies.
- **No Unchecked HTML Injection (`XSS`):** `SafeMarkdown.tsx` & `utils/sanitize.ts` tokenize paragraphs/lists without `dangerouslySetInnerHTML`, strip raw HTML tags, and allow ONLY `http:`/`https:` protocols for external citation and portal links.
- **Duplicate Submission Lock & Honest CPU Timing:** `App.tsx` tracks `inFlightRef` alongside `isLoading` + an elapsed-seconds timer (without fabricated progress percentages) so double-clicking Send never dispatches duplicate backend inference requests.
- **Uncertainty Preservation:** `INSUFFICIENT_EVIDENCE` renders a slate/amber *"INSUFFICIENT EVIDENCE (Unverified Verdict Blocked)"* card and never shows a misleading affirmative Eligible badge.

---

## 3. Multilingual & Voice Integration (Aligned with SRS)

- **English, Hindi (Devanagari), and Hinglish:**
  - `UI_COPY` switches interface headings, buttons, placeholders, and voice notices cleanly across `en`, `hi`, and `hinglish`.
  - Official citation labels (`[Scheme] file.pdf (Page N)`) and `document_title` values remain in their canonical official language without machine translation.
- **Browser Voice Input / Output (`hooks/useSpeechVoice.ts`):**
  - Supports `SpeechRecognition` / `webkitSpeechRecognition` (`en-IN` and `hi-IN`) with explicit Start/Stop controls, pulsing listening indicator, microphone permission & error alerts, and unsupported-browser fallback messaging.
  - Recognized transcripts populate the **editable `<textarea>` composer** rather than auto-submitting, allowing users to correct ASR errors on names, amounts, or units (explicitly mitigating SRS risk *"Speech recognition may mishear names, amounts or conditions"*).
  - Assistant responses expose accessible Read-Aloud / Stop Speech controls via `window.speechSynthesis`.
  - Explicitly discloses in the composer UI that browser speech recognition may use external/vendor speech services and is **not strictly offline**.
- **Backend Voice Adapter Interfaces (`backend/app/voice/`):**
  - Implemented `BaseASRAdapter` (`WhisperLocalAdapter`), `BaseTTSAdapter` (`IndicTTSAdapter`), and `get_voice_capability_status()` cleanly without downloading large local Whisper / AI4Bharat weights onto the 16 GB laptop; invoking unconfigured adapters raises `VoiceBackendNotConfiguredError`.

---

## 4. Automated Offline Verification Results

### 4.1 Frontend Checks (`cd frontend`)
- **TypeScript (`tsc -b --noEmit`):** Exit `0` (zero errors).
- **ESLint (`npm run lint`):** Exit `0` (zero errors/warnings).
- **Vitest + React Testing Library (`npm test`):** **`8 passed` across 2 test files (`5.04s`)**:
  - `src/__tests__/sanitizeAndVoice.test.ts` (5 tests): `http`/`https` allowlisting vs. `javascript:`/`data:` rejection, HTML stripping with Devanagari & `[CIT-1]` preservation, browser speech feature detection, and `429`/`503`/network API error mapping.
  - `src/__tests__/App.test.tsx` (3 tests): session creation + chat submission + citation links + reset (verifying `localStorage.setItem` never called), loading banner + duplicate submission block, clarification flow + Hindi Devanagari rendering + `INSUFFICIENT_EVIDENCE` preservation + `503` alert rendering.
- **Production Bundle (`npm run build`):** Built cleanly in `3.16s` (`dist/index.html` `0.53 kB`, CSS `25.43 kB`, JS `202.03 kB` / `61.79 kB` gzipped).

### 4.2 Backend Checks
- **Ruff Lint & Format (`ruff check`, `ruff format --check`):** All `82` Python files clean (`0` errors).
- **Full Pytest Suite:** **`278 passed in 22.41s`** (`277` prior tests + new `test_voice_adapters.py`), **`92%` total coverage** (`4234` statements, `320` missed; `app/voice/` at `95–100%`).

---

## 5. Live Application Smoke Verification (`http://127.0.0.1:5173` + `http://127.0.0.1:8000`)

Executed against live Vite preview (`5173`, serving built JS `202031` B + CSS `25434` B with `200 OK`) paired with live FastAPI Uvicorn (`8000`) using persistent `BAAI/bge-m3` (`752`-chunk KB) and `qwen2.5:3b-instruct` with browser CORS origin headers (`Origin: http://127.0.0.1:5173`):

- **Note on Screenshots:** Automated Chrome DevTools connection was unavailable (`DevToolsActivePort` not active because remote debugging was off in Chrome), so live browser screenshots could not be captured; responsive layout and voice feature detection were validated via Tailwind CSS build + JSDOM unit tests, and full live HTTP/CORS end-to-end flows were verified directly against the running servers.
- **Resource Telemetry:** Peak RAM used `11.562 GB`, min Windows commit headroom `0.672 GB`, `total_elapsed_s=247.719s`. Both server processes were cleanly shut down afterwards and `qwen2.5:3b-instruct` unloaded (`keep_alive=0`, `/api/ps == []`, `6.41 GB` physical RAM free).

| Check | HTTP / CORS Result | Wall Time | Verified Live Outcome & Citations |
|---|---|---|---|
| Frontend Bundle & Readiness | `200` / `http://127.0.0.1:5173` | `<0.1s` | `/api/v1/ready` `ready=true`, `/api/v1/schemes` `supported_count=5`, loaded KB reused lazily (`knowledge_base_loaded`: `false` -> `true`) |
| `1_en_factual_pmkisan` | `200` / CORS OK | `63.33s` | `insufficient_evidence` (3B quote mismatch blocked deterministically vs. guessing) |
| `2_hi_pmkisan` (Devanagari) | `200` / CORS OK | `31.99s` | `insufficient_evidence` in Devanagari + Hindi disclaimer |
| `3_hg_ssy_eligibility` (Hinglish) | `200` / CORS OK | `74.05s` | `insufficient_evidence`, **preserved Romanized output cleanly** (post-M7 validator caught 3B Devanagari drift!), `[CIT-1]` `ssy_rules_2019_consolidated.pdf` p. 1 + `nsiindia.gov.in` URL |
| `4a_pmkisan_clarif_t1` | `200` / CORS OK | `0.004s` | `need_more_information`, 2 focused questions, `[CIT-1]` & `[CIT-2]` (`pmkisan_operational_guidelines_2020.pdf` pp. 2–3, `pmkisan.gov.in`) |
| `4b_pmkisan_clarif_t2_tax` | `200` / CORS OK | `45.13s` | Multi-turn profile merge -> **`not_eligible`** (`pmk_exc_income_tax`), `[CIT-1]` & `[CIT-2]` |
| `5_unsupported_scheme` | `200` / CORS OK | `0.004s` | `unsupported_scheme` cleanly listing the 5 supported schemes |
| `6_insufficient_evidence` | `200` / CORS OK | `29.30s` | Refused `"free solar tractor subsidy"` query (`0` citations, zero fabrication) |
| Session Reset & Delete | `200` / CORS OK | `<0.1s` | `POST /reset` cleared `turn_count` to `0`; `DELETE` removed session cleanly |

---

## 6. Remaining Limitations

1. **Browser Speech vs. Offline SRS Whisper/AI4Bharat:** Browser `SpeechRecognition` relies on browser vendor speech services rather than fully offline audio inference; enabling offline local ASR/TTS requires installing heavy speech models behind `app/voice/adapters.py`.
2. **Screenshots Deferred:** Live visual Chrome DevTools screenshots require starting Chrome with remote debugging enabled (`chrome://inspect/#remote-debugging`).
3. **3B Local Quote Strictness & Single-Process State:** As noted in Milestone 7, `qwen2.5:3b-instruct` conservative quote filtering keeps factual recall strict until `qwen2.5:7b-instruct` or tolerance-normalized validation is evaluated in Milestone 9.
