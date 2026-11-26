# Milestone 4 — Claim-Level Evidence Sufficiency: Revised Architecture Proposal

> **Status:** Revised design — awaiting final approval before implementation.
> **Revision:** v2 (2026-11-26) — incorporates 8 research-critical corrections.
> **Project:** Adapted Reasoning RAG (`D:\Major_Project`)
> **Baseline commit:** `fd1733a` (90 tests, 97% coverage)

---

## Change Log from v1

| # | Correction | Section(s) affected |
|---|-----------|---------------------|
| 1 | Claim semantics: factual / verification / missing-info taxonomy; 1–6 items; no invented attributes | §3.1, §5.1 |
| 2 | Evidence validation: deterministic integrity checks before gate | §5.3, §5.4 (new) |
| 3 | Contradiction handling: context-aware conflict detection, not raw numerical diff | §3.6, §4, §5.5 (new) |
| 4 | Deduplication: (claim_id, chunk_id) key; global chunk store; shared passages | §3.3, §5.6, §5.7 |
| 5 | Confidence: uncalibrated LLM score; validation before acceptance; NEUTRAL ≠ error | §3.4, §4, §5.4 |
| 6 | Eligibility boundary: Milestone 4 stops at `ReasoningResult`; no eligibility/generation | §3.8, §7 |
| 7 | Evaluation: false COVERED, verifier errors, citation validity, contradiction detection | §6 |
| 8 | Architecture: revised models, gate table, retrieval algorithm, signatures, tests | §3–§9 |

---

## 1. Processing Flow

```mermaid
flowchart TD
    A["User Question\n(Hindi / English / Hinglish)"] --> B["Claim Decomposer"]
    B --> C["1–6 Atomic Items\n(factual / verification / missing-info)"]
    C --> D["Evidence Extractor\n(calls HybridRetriever)"]
    D --> E["Global Chunk Store\n(deduplicated passages)"]
    E --> F["Claim Verifier\n(per claim–passage pair)"]
    F --> G["Evidence Validator\n(deterministic integrity checks)"]
    G --> H["Per-Claim Sufficiency Gate"]
    H -->|All core covered| I["ReasoningResult"]
    H -->|Any core missing,\nround = 0| J["Targeted Re-Retrieval\n(missing core only)"]
    J --> E
    J --> K["Verify + Validate + Re-gate"]
    K --> I
```

### Scope Boundary

```
                    ┌─────────────────────────────┐
  User question ──▶ │  MILESTONE 4 (this design)  │ ──▶ ReasoningResult
                    │                             │
                    │  Claim decomposition        │
                    │  Evidence retrieval          │     Milestone 4 does NOT:
                    │  Evidence verification       │     • Decide eligibility
                    │  Evidence validation         │     • Generate answers
                    │  Sufficiency gate            │     • Apply scheme rules
                    │  Targeted re-retrieval       │     • Produce user-facing text
                    └─────────────────────────────┘
                                │
                                ▼
                    ┌─────────────────────────────┐
                    │  MILESTONE 5+ (future)      │
                    │  Eligibility engine          │
                    │  Answer generation           │
                    │  Dialogue manager            │
                    └─────────────────────────────┘
```

---

## 2. Module Responsibilities

All new modules live under `backend/app/reasoning/`.

| Module | File | Responsibility |
|--------|------|---------------|
| **Data models** | `models.py` | Pydantic contracts for claims, evidence, verification, gate decisions |
| **Claim decomposer** | `decomposer.py` | LLM-based question → atomic items via structured prompt |
| **Evidence extractor** | `extractor.py` | Retrieves passages for claims, populates global chunk store |
| **Evidence validator** | `validator.py` | Deterministic integrity checks on citations and evidence |
| **Claim verifier** | `verifier.py` | LLM-based NLI: SUPPORTS / CONTRADICTS / NEUTRAL per pair |
| **Conflict detector** | `conflicts.py` | Context-aware contradiction analysis |
| **Sufficiency gate** | `gate.py` | Deterministic per-claim gate: COVERED / CONFLICT / MISSING |
| **Targeted retrieval** | `targeted.py` | Follow-up queries for missing core items, deduplication |
| **Pipeline orchestrator** | `pipeline.py` | Orchestrates the full reasoning flow |
| **Prompt templates** | `prompts.py` | Versioned prompt strings for decomposition and verification |
| **Package init** | `__init__.py` | Public API exports |

### No Changes to Existing Modules

The existing `ingestion/` and `retrieval/` modules remain unchanged. Milestone 4 consumes `HybridRetriever` and `SearchResult` as read-only interfaces.

---

## 3. Data Models

### 3.1 Claim Taxonomy

The decomposer produces three kinds of atomic items. This prevents the system from inventing applicant attributes or assuming eligibility.

```python
class ClaimType(str, Enum):
    """What kind of atomic item this is."""
    FACTUAL = "factual"
    # A verifiable fact about the scheme that can be checked against documents.
    # Example: "PM-Kisan provides ₹6,000 per year in three instalments."

    VERIFICATION = "verification"
    # A scheme condition that must hold for eligibility, expressed as a rule
    # from the official document — NOT as an assertion about the applicant.
    # Example: "The applicant must own less than 2 hectares of cultivable land."
    # NOT: "The applicant owns less than 2 hectares." (that would invent info)

    MISSING_INFO = "missing_info"
    # Information the system would need from the applicant to verify a condition,
    # but which the question does not provide.
    # Example: "The applicant's landholding is not stated in the question."


class ClaimImportance(str, Enum):
    CORE = "core"
    # Must be verified for the system to proceed. If MISSING after re-retrieval,
    # the system abstains on this claim.
    PERIPHERAL = "peripheral"
    # Useful but not required. The system can proceed without it.
```

> [!IMPORTANT]
> **What the decomposer must NOT do:**
> - Invent applicant attributes (age, income, landholding) not stated in the question.
> - Assert that the applicant meets or fails any condition.
> - Generate claims merely to reach a minimum count.
> - Translate the question before decomposition — the LLM receives the original language.

### 3.2 Claim

```python
class Claim(BaseModel):
    claim_id: str
    # Deterministic: f"{question_id}::claim::{index:02d}"

    claim_type: ClaimType
    # FACTUAL, VERIFICATION, or MISSING_INFO

    importance: ClaimImportance
    # CORE or PERIPHERAL

    text: str
    # Atomic item in English (internal representation for verification).

    original_text: str
    # Same item in the user's original language (for display/traceability).

    original_language: str
    # "en" | "hi" | "hinglish"

    search_query: str | None
    # Retrieval query for FACTUAL and VERIFICATION items.
    # None for MISSING_INFO items (nothing to retrieve).

    scheme_name: str | None
    # If the item is about a specific scheme.

    source_phrase: str | None
    # The phrase(s) from the original question that this claim is derived from.
    # Establishes traceability: every claim maps back to words in the question.
```

**Count rule:** The decomposer produces **1–6** items. It may produce only 1 if the question is simple ("What is PM-Kisan?") or 6 if the question is complex. It never pads to reach a minimum.

### 3.3 Global Chunk Store and Evidence Unit

A single retrieved passage may be relevant to multiple claims. To avoid duplicating text and to allow correct deduplication, we maintain a global chunk store.

```python
class RetrievedChunk(BaseModel):
    """A unique retrieved passage, stored once in the global chunk store."""
    chunk_id: str           # From SearchResult.chunk_id (unique key)
    doc_id: str             # From SearchResult.doc_id
    filename: str           # Source filename
    page_number: int        # 1-based
    scheme_name: str | None
    passage_text: str       # Full chunk text
    source_citation: str    # Human-readable citation
    retrieval_score: float  # Best RRF score from any retrieval call
    retrieval_round: int    # 0 = initial, 1 = targeted; earliest round seen


class EvidenceUnit(BaseModel):
    """A link between a claim and a retrieved chunk."""
    evidence_id: str
    # Deterministic: f"{claim_id}::ev::{chunk_id_hash[:6]}"

    claim_id: str           # Links to Claim.claim_id
    chunk_id: str           # Links to RetrievedChunk.chunk_id (foreign key)

    relevant_span: str
    # The specific sentence(s) from the passage relevant to this claim.
    # Initially the full passage text; the verifier may narrow it.

    retrieval_round: int    # 0 = initial, 1 = targeted
```

**Deduplication key:** `(claim_id, chunk_id)`. The same chunk can appear as evidence for multiple claims (different `claim_id`), but the same chunk is never verified twice for the same claim.

**Global chunk store:** `dict[str, RetrievedChunk]` keyed by `chunk_id`. When targeted retrieval returns a chunk already in the store, the existing entry is kept (no text duplication). When a chunk appears with a higher retrieval score, the score is updated.

### 3.4 Verification Result

```python
class VerificationLabel(str, Enum):
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    NEUTRAL = "neutral"
    ERROR = "error"
    # Verifier could not produce a valid result. Distinct from NEUTRAL.
    # NEUTRAL = passage is relevant but doesn't confirm or deny.
    # ERROR = verifier failed (timeout, invalid JSON, missing fields).


class VerificationResult(BaseModel):
    claim_id: str
    evidence_id: str
    chunk_id: str               # For cross-referencing with global chunk store
    label: VerificationLabel
    confidence: float           # 0.0–1.0, uncalibrated LLM score
    cited_span: str             # Exact text from the passage justifying the label
    reasoning: str              # Brief LLM explanation (for audit trail)
    verification_model: str     # e.g. "qwen2.5:7b-instruct"
    verification_latency_ms: float
    is_valid: bool              # Set by EvidenceValidator, not by the verifier
    validation_errors: list[str]  # Populated by EvidenceValidator if is_valid=False
```

> [!IMPORTANT]
> **`confidence` is an uncalibrated LLM score.** It is NOT a calibrated probability. The gate uses it as a ranking/threshold signal only, after the evidence validator has confirmed structural integrity.

### 3.5 DecompositionResult

```python
class DecompositionResult(BaseModel):
    question_id: str            # Deterministic: sha256(original_question)[:12]
    original_question: str
    language: str               # Detected: "en" | "hi" | "hinglish"
    claims: list[Claim]         # 1–6 items
    factual_count: int          # Number of FACTUAL claims
    verification_count: int     # Number of VERIFICATION claims
    missing_info_count: int     # Number of MISSING_INFO claims
    decomposition_model: str    # e.g. "qwen2.5:7b-instruct"
    decomposition_latency_ms: float
    prompt_version: str         # Versioned prompt identifier for reproducibility
```

### 3.6 Conflict Context

Not every numerical difference is a contradiction. The conflict detector needs context.

```python
class ConflictType(str, Enum):
    DIRECT_CONTRADICTION = "direct_contradiction"
    # Passage A says X is true, passage B says X is false.
    # E.g. "Income tax payers are excluded" vs. "All farmers are eligible."

    VALUE_DISAGREEMENT = "value_disagreement"
    # Same attribute, different values, potentially explained by context.
    # E.g. ₹1.20 lakh (rural) vs. ₹1.30 lakh (urban) — not a contradiction
    # if the values apply to different categories.

    SUPERSEDED_DOCUMENT = "superseded_document"
    # One document is newer and overrides the older one.
    # Detected via effective_date or document version metadata.

    CATEGORY_SPECIFIC = "category_specific"
    # Different values apply to different applicant categories.
    # E.g. ₹1.20 lakh for rural, ₹1.30 lakh for urban.

    UNRESOLVED = "unresolved"
    # The system cannot determine which value is authoritative.


class ConflictRecord(BaseModel):
    """Record of a detected conflict between two pieces of evidence."""
    conflict_id: str
    claim_id: str
    evidence_a_id: str
    evidence_b_id: str
    conflict_type: ConflictType
    description: str            # Human-readable description
    value_a: str | None         # Extracted value from evidence A
    value_b: str | None         # Extracted value from evidence B
    source_a_citation: str
    source_b_citation: str
    resolved: bool              # True if conflict_type explains the difference
    resolution: str | None      # Explanation if resolved (e.g. "different categories")
```

### 3.7 Gate Decision

```python
class ClaimStatus(str, Enum):
    COVERED = "covered"       # Supported by validated evidence, no unresolved conflict
    CONFLICT = "conflict"     # Unresolved contradictory evidence
    MISSING = "missing"       # No validated supporting evidence above threshold

class ClaimGateResult(BaseModel):
    claim_id: str
    claim_type: ClaimType
    importance: ClaimImportance
    status: ClaimStatus
    supporting_evidence: list[str]      # evidence_ids where label=SUPPORTS, valid, conf ≥ τ
    contradicting_evidence: list[str]   # evidence_ids where label=CONTRADICTS, valid, conf ≥ τ
    best_confidence: float              # Highest valid support confidence
    best_citation: str | None           # Citation from best supporting evidence
    conflicts: list[ConflictRecord]     # Detected conflicts for this claim
    invalid_evidence_count: int         # Evidence that failed validation

class OverallSufficiency(str, Enum):
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    CONFLICT = "conflict"

class GateDecision(BaseModel):
    per_claim: list[ClaimGateResult]
    overall: OverallSufficiency
    missing_core_claims: list[str]      # claim_ids
    conflicting_core_claims: list[str]  # claim_ids
    missing_info_claims: list[str]      # claim_ids of MISSING_INFO type items
    covered_count: int
    total_core: int
    total_peripheral: int
    retrieval_round: int                # 0 or 1
    validation_summary: str             # Human-readable summary of validation results
```

### 3.8 ReasoningResult (Milestone 4 Output)

```python
class ReasoningResult(BaseModel):
    """
    Complete output of the reasoning pipeline.

    This is the BOUNDARY of Milestone 4. Downstream milestones (eligibility
    engine, answer generation, dialogue manager) consume this as input.

    This model does NOT contain:
    - Eligibility verdicts (Eligible / Not Eligible / Need More Information)
    - Generated answer text
    - User profile data or applicant attributes
    - Scheme rule evaluations
    """
    question_id: str
    original_question: str
    language: str

    decomposition: DecompositionResult
    chunk_store: dict[str, RetrievedChunk]  # Global deduplicated chunk store
    evidence_units: list[EvidenceUnit]
    verifications: list[VerificationResult]
    conflicts: list[ConflictRecord]
    gate_decision: GateDecision

    total_retrieval_rounds: int     # 1 or 2
    total_retrieval_calls: int      # Number of HybridRetriever.retrieve() calls
    total_chunks_retrieved: int     # Unique chunks in the store
    total_verified_pairs: int       # Number of (claim, chunk) pairs verified
    reasoning_latency_ms: float     # Total end-to-end reasoning time

    unverified_claims: list[Claim]  # Core claims still MISSING or CONFLICT after all rounds
    missing_info_claims: list[Claim]  # Items the system needs from the applicant
    all_citations: list[str]        # Deduplicated source citations used
    validation_passed: bool         # True if all evidence passed validation
```

---

## 4. Sufficiency Gate Decision Table

> [!IMPORTANT]
> The gate is a **deterministic function** — no LLM call. It operates only on **validated** verification results.

### 4.1 Evidence Validation (Pre-Gate)

Before any verification result enters the gate, the evidence validator runs these deterministic checks:

| Check | Rule | On Failure |
|-------|------|-----------|
| **Span existence** | `cited_span` must be a non-empty substring of the source passage in `chunk_store[chunk_id].passage_text` | `is_valid = False`, error: "cited span not found in passage" |
| **Evidence ID integrity** | `evidence_id` must map to an existing `EvidenceUnit` | `is_valid = False`, error: "evidence ID not found" |
| **Chunk ID integrity** | `chunk_id` must exist in the global chunk store | `is_valid = False`, error: "chunk ID not found in store" |
| **Claim ownership** | `claim_id` on the verification must match `claim_id` on the evidence unit | `is_valid = False`, error: "claim–evidence mismatch" |
| **Label validity** | `label` must be one of SUPPORTS, CONTRADICTS, NEUTRAL, ERROR | `is_valid = False`, error: "invalid label" |
| **Confidence bounds** | `0.0 ≤ confidence ≤ 1.0` | Clamp to [0.0, 1.0], log warning |
| **Non-empty reasoning** | `reasoning` must be non-empty when label is SUPPORTS or CONTRADICTS | `is_valid = False`, error: "missing reasoning for assertive label" |

**Only verification results with `is_valid = True` are considered by the gate.** Invalid results are logged and counted but cannot produce COVERED status.

### 4.2 Per-Claim Decision Rules

Let τ = 0.6 (initial default, calibrated on dev set only).

For a given claim `c`, let:
- **S(c)** = { v ∈ verifications | v.claim_id == c.claim_id AND v.label == SUPPORTS AND v.confidence ≥ τ AND v.is_valid == True }
- **C(c)** = { v ∈ verifications | v.claim_id == c.claim_id AND v.label == CONTRADICTS AND v.confidence ≥ τ AND v.is_valid == True }
- **Conflicts(c)** = unresolved conflicts from the conflict detector for this claim

| # | Condition | Status | Rationale |
|---|-----------|--------|-----------|
| R1 | `c.claim_type == MISSING_INFO` | **MISSING** | Cannot verify — applicant info needed |
| R2 | `\|S(c)\| ≥ 1` AND `\|C(c)\| == 0` AND `\|Conflicts(c)\| == 0` | **COVERED** | Validated support, no contradiction |
| R3 | `\|S(c)\| ≥ 1` AND `\|C(c)\| ≥ 1` | **CONFLICT** | Both support and contradiction present |
| R4 | `\|S(c)\| == 0` AND `\|C(c)\| ≥ 1` | **CONFLICT** | Only contradiction, no support |
| R5 | `\|S(c)\| ≥ 1` AND `\|Conflicts(c)\| > 0` (unresolved) | **CONFLICT** | Support exists but conflicting values detected |
| R6 | `\|S(c)\| == 0` AND `\|C(c)\| == 0` | **MISSING** | No validated evidence at or above threshold |
| R7 | All verifications for `c` have `is_valid == False` | **MISSING** | Evidence exists but all failed validation |
| R8 | All verifications for `c` have `label == ERROR` | **MISSING** | Verifier failed entirely for this claim |

**Rule priority:** R1 > R7 > R8 > R3 > R4 > R5 > R2 > R6

### 4.3 Overall Sufficiency

| Condition | Overall | Action |
|-----------|---------|--------|
| All core FACTUAL and VERIFICATION claims are COVERED | **SUFFICIENT** | Output `ReasoningResult` |
| Any core claim is MISSING, round = 0 | **INSUFFICIENT** | Trigger targeted re-retrieval |
| Any core claim is MISSING, round = 1 | **INSUFFICIENT** | List unverified claims; abstain on those |
| Any core claim is CONFLICT | **CONFLICT** | Report conflict with both citations; abstain on those |
| Only peripheral claims MISSING | **SUFFICIENT** | Proceed; note missing peripheral claims |
| MISSING_INFO claims present | **SUFFICIENT** (for evidence) | Pass to downstream for user clarification |

### 4.4 Abstention Conditions

The system **must abstain** (report as unverifiable) when:

1. Any **core** claim remains MISSING after the targeted retrieval round.
2. Any **core** claim is CONFLICT with no resolved explanation.
3. The decomposer fails to produce valid claims (parsing error or zero items).
4. All evidence for a core claim fails validation (rule R7).
5. The verifier returns ERROR for all evidence of a core claim (rule R8).

Abstention produces a structured output listing which core claims could not be verified and the specific reason (missing evidence, contradiction, validation failure, or verifier error).

### 4.5 Evidence Absence vs. Evidence Contradiction vs. Verifier Error

| Situation | Gate Status | Category | User-facing explanation |
|-----------|-------------|----------|----------------------|
| No passage retrieved for the claim | MISSING | Evidence absence | "No official information found about [claim]." |
| Passages retrieved, all labelled NEUTRAL, all valid | MISSING | Evidence absence (weak) | "Related text found but it does not confirm or deny [claim]." |
| Passages retrieved, all verifications invalid | MISSING | Validation failure | "Evidence found but could not be validated." |
| Verifier returned ERROR for all passages | MISSING | Verifier error | "Verification system could not process this claim." |
| One passage supports, another contradicts (same context) | CONFLICT | Direct contradiction | "Conflicting information: [citation A] vs. [citation B]." |
| Two passages give different values for different categories | COVERED (if resolved) | Category-specific | "Value varies by category: [citation A] for rural, [citation B] for urban." |
| Two passages give different values, different dates | COVERED (if resolved) | Superseded | "Using latest document: [citation B] (supersedes [citation A])." |
| Two passages give different values, unresolvable | CONFLICT | Unresolved | "Documents contain different values: [citation A] vs. [citation B]." |

---

## 5. Component Designs

### 5.1 Claim Decomposition

**Approach:** Structured LLM prompting via Ollama (Qwen2.5-7B-Instruct).

**Three-way taxonomy:**

The decomposer classifies each atomic item into one of:

| Type | Description | Example (question: "Kya meri maa PM-Kisan ke liye eligible hai? Uske paas 1 hectare zameen hai.") |
|------|-------------|---------|
| **FACTUAL** | A verifiable fact about the scheme | "PM-Kisan provides financial support to small and marginal farmers." |
| **VERIFICATION** | A scheme condition that must hold, expressed as the official rule | "The beneficiary must hold cultivable land of less than 2 hectares." |
| **MISSING_INFO** | Information needed from the applicant but not present in the question | "The applicant's income tax status is not stated in the question." |

**What the decomposer NEVER does:**
- Asserts "The applicant owns 1 hectare" as a FACTUAL claim — that is user-stated information, not a scheme fact.
- Asserts "The applicant is eligible" — that is an eligibility decision.
- Pads to reach a minimum count. If a question needs only 1 factual claim, it produces 1.
- Invents conditions not implied by the question (e.g., adding age requirements when the question only mentions land).

**Multilingual handling:**
- The LLM receives the original question in its original language.
- Items are produced in English (`text`) with the original language preserved (`original_text`).
- `source_phrase` traces each item back to words in the original question.
- `search_query` for FACTUAL and VERIFICATION items is in English (optimised for retrieval).
- MISSING_INFO items have `search_query = None` — there is nothing to retrieve.

**Output format:** JSON parsed from LLM response with Pydantic validation.

**Failure handling:**
- If the LLM returns invalid JSON: retry once with a stricter prompt.
- If still invalid: return an empty decomposition and the pipeline abstains.
- If the LLM returns zero items: pipeline abstains and reports that the question could not be decomposed.

**Deterministic IDs:**
```
question_id = sha256(original_question.strip())[:12]
claim_id = f"{question_id}::claim::{index:02d}"
```

### 5.2 Evidence Extraction

**Approach:** Deterministic retrieval via existing `HybridRetriever`, plus a global chunk store.

For each claim with `search_query is not None`:

```python
results: list[SearchResult] = hybrid_retriever.retrieve(
    query=claim.search_query,
    top_k=5,
    scheme_name=claim.scheme_name,
)
```

**Global chunk store population:**
```
for result in results:
    if result.chunk_id not in chunk_store:
        chunk_store[result.chunk_id] = RetrievedChunk(
            chunk_id=result.chunk_id,
            doc_id=result.doc_id,
            filename=result.filename,
            page_number=result.page_number,
            scheme_name=result.scheme_name,
            passage_text=result.text,
            source_citation=result.source_citation,
            retrieval_score=result.score,
            retrieval_round=current_round,
        )
    else:
        # Update score if better
        existing = chunk_store[result.chunk_id]
        if result.score > existing.retrieval_score:
            existing.retrieval_score = result.score
```

**Evidence unit creation:**
```
dedup_key = (claim.claim_id, result.chunk_id)
if dedup_key not in seen_pairs:
    evidence_units.append(EvidenceUnit(
        evidence_id=f"{claim.claim_id}::ev::{sha256(result.chunk_id)[:6]}",
        claim_id=claim.claim_id,
        chunk_id=result.chunk_id,
        relevant_span=result.text,  # Full text initially; verifier narrows
        retrieval_round=current_round,
    ))
    seen_pairs.add(dedup_key)
```

**Key property:** The same chunk can serve as evidence for multiple claims — each creates its own `EvidenceUnit` with a different `claim_id` but the same `chunk_id` pointing to the shared `RetrievedChunk` in the global store.

### 5.3 Evidence Verification (Claim Verifier)

**Approach:** LLM-based NLI-style classification via Ollama (Qwen2.5-7B-Instruct).

**Verification prompt (versioned):**
```
You are an evidence verifier for Indian government scheme documents.

Claim: "{claim.text}"
Passage (from {source_citation}):
"{passage_text}"

Task:
1. Does this passage SUPPORT, CONTRADICT, or provide no clear evidence (NEUTRAL)
   for the claim?
2. If SUPPORTS or CONTRADICTS, quote the EXACT text span from the passage.
3. Rate your confidence from 0.0 to 1.0.

Rules:
- Only label SUPPORTS if the passage directly confirms the claim.
- Only label CONTRADICTS if the passage directly denies the claim.
- Label NEUTRAL if the passage is about a related topic but does not
  directly confirm or deny this specific claim.
- The cited_span MUST be copied exactly from the passage.
  Do not paraphrase or add words.

Respond ONLY with this JSON:
{
  "label": "supports" | "contradicts" | "neutral",
  "confidence": <float 0.0 to 1.0>,
  "cited_span": "<exact text from passage>",
  "reasoning": "<one sentence>"
}
```

**NEUTRAL vs. ERROR distinction:**
- **NEUTRAL:** The verifier successfully processed the pair and determined the passage does not confirm or deny the claim. This is a legitimate outcome.
- **ERROR:** The verifier failed — timeout, invalid JSON, missing required fields, or any technical failure. The pipeline treats ERROR differently from NEUTRAL (see gate rules R6 vs. R8).

**Confidence semantics:**
- The confidence value is an **uncalibrated LLM score**. It reflects the LLM's self-assessed certainty, not a calibrated probability.
- The gate uses it as a threshold signal (≥ τ) after validation confirms structural integrity.
- Future work may calibrate it using the gold verifier set, but Milestone 4 treats it as uncalibrated.

### 5.4 Evidence Validator

**Approach:** Fully deterministic — no LLM call. Runs after the verifier and before the gate.

```python
class EvidenceValidator:
    def __init__(self, chunk_store: dict[str, RetrievedChunk]) -> None: ...

    def validate(
        self,
        verification: VerificationResult,
        evidence_units: dict[str, EvidenceUnit],
    ) -> VerificationResult:
        """
        Mutates verification.is_valid and verification.validation_errors.
        Returns the same object with validation fields populated.
        """
```

**Checks performed (see §4.1 for the full table):**

1. **Span existence check:**
   ```python
   chunk = chunk_store.get(verification.chunk_id)
   if chunk is None:
       errors.append("chunk ID not found in store")
   elif verification.cited_span not in chunk.passage_text:
       errors.append("cited span not found in passage")
   ```

2. **Evidence ID integrity:**
   ```python
   if verification.evidence_id not in evidence_units:
       errors.append("evidence ID not found")
   ```

3. **Claim ownership:**
   ```python
   eu = evidence_units.get(verification.evidence_id)
   if eu and eu.claim_id != verification.claim_id:
       errors.append("claim–evidence mismatch")
   ```

4. **Label validity, confidence bounds, non-empty reasoning** (as in §4.1 table).

**A verification result that fails any check has `is_valid = False` and cannot satisfy the gate.** This deterministically prevents:
- Hallucinated citations (span not in passage).
- Cross-linked evidence (wrong claim).
- Orphaned references (evidence/chunk ID missing).

### 5.5 Conflict Detector

**Approach:** Rule-based, deterministic first version. Uses metadata from the global chunk store.

```python
class ConflictDetector:
    def detect(
        self,
        claim: Claim,
        supporting_verifications: list[VerificationResult],
        chunk_store: dict[str, RetrievedChunk],
    ) -> list[ConflictRecord]:
```

**Detection rules (v1 — testable, deterministic):**

| Rule | Input | Detection | Resolution |
|------|-------|-----------|-----------|
| **Same value** | Two SUPPORTS verifications for the same claim | Extract quoted spans; if spans contain the same numerical value → no conflict | N/A |
| **Different values, different documents** | Two SUPPORTS, different `doc_id`, different numerical values | Flag as `VALUE_DISAGREEMENT` | Check if `scheme_name` or category context differs |
| **Different values, same document** | Two SUPPORTS, same `doc_id`, different values | Flag as `VALUE_DISAGREEMENT` | Likely different categories or sections — mark `CATEGORY_SPECIFIC` if page context suggests it |
| **Direct opposition** | One SUPPORTS + one CONTRADICTS for the same claim | Flag as `DIRECT_CONTRADICTION` | Unresolved unless document dates differ |

**What v1 does NOT do:**
- Parse effective dates from document text (would require NER — future work).
- Resolve superseded documents automatically (would require a document version registry — future work).
- Use the LLM for conflict resolution (keeps the detector deterministic and testable).

**v1 pragmatics:** The detector flags potential conflicts and sets `resolved = False` for most cases. The gate treats unresolved conflicts as CONFLICT. This is conservative — it may over-report conflicts — but it is safe: no false COVERED.

### 5.6 Targeted Re-Retrieval

**Trigger:** Gate returns `overall == INSUFFICIENT` on round 0, with `missing_core_claims` non-empty.

**Algorithm (corrected from v1):**

```python
def retrieve_for_missing(
    self,
    missing_claims: list[Claim],
    chunk_store: dict[str, RetrievedChunk],
    existing_evidence: list[EvidenceUnit],
    seen_pairs: set[tuple[str, str]],  # (claim_id, chunk_id)
) -> tuple[list[EvidenceUnit], list[VerificationResult]]:

    new_evidence: list[EvidenceUnit] = []
    new_verifications: list[VerificationResult] = []

    for claim in missing_claims:
        # Only FACTUAL and VERIFICATION claims trigger re-retrieval
        if claim.claim_type == ClaimType.MISSING_INFO:
            continue
        if claim.search_query is None:
            continue

        # Generate a reformulated, more specific query
        follow_up_query = self._reformulate_query(claim)

        results = self.hybrid_retriever.retrieve(
            query=follow_up_query,
            top_k=5,
            scheme_name=claim.scheme_name,
        )

        for result in results:
            # Add to global chunk store (shared, not duplicated)
            if result.chunk_id not in chunk_store:
                chunk_store[result.chunk_id] = RetrievedChunk(
                    chunk_id=result.chunk_id,
                    # ... fields from SearchResult ...
                    retrieval_round=1,
                )

            # Deduplication: (claim_id, chunk_id) pair
            dedup_key = (claim.claim_id, result.chunk_id)
            if dedup_key not in seen_pairs:
                eu = EvidenceUnit(
                    evidence_id=f"{claim.claim_id}::ev::{sha256(result.chunk_id)[:6]}",
                    claim_id=claim.claim_id,
                    chunk_id=result.chunk_id,
                    relevant_span=result.text,
                    retrieval_round=1,
                )
                new_evidence.append(eu)
                seen_pairs.add(dedup_key)

                # Verify the new pair
                vr = self.verifier.verify(claim, eu)
                vr = self.validator.validate(vr, {eu.evidence_id: eu})
                new_verifications.append(vr)

    return new_evidence, new_verifications
```

**Key properties:**
- **Dedup key is `(claim_id, chunk_id)`**: a chunk already verified for a specific claim is not re-verified, but the same chunk CAN be verified for a different claim.
- **Global chunk store is shared**: targeted retrieval adds to the same store, not a separate one.
- **Hard limit: exactly one round** (`retrieval_round = 1`). No further rounds possible.
- **MISSING_INFO claims are skipped**: nothing to retrieve for them.

### 5.7 Pipeline Orchestrator

```python
class ReasoningPipeline:
    def reason(self, question: str, scheme_hint: str | None = None) -> ReasoningResult:
        # 1. Decompose
        decomposition = self.decomposer.decompose(question, scheme_hint)
        if not decomposition.claims:
            return self._abstain_result(question, decomposition, "No claims produced")

        # 2. Extract evidence (round 0)
        chunk_store: dict[str, RetrievedChunk] = {}
        seen_pairs: set[tuple[str, str]] = set()
        evidence_units = self.extractor.extract(
            decomposition.claims, chunk_store, seen_pairs, retrieval_round=0
        )

        # 3. Verify all (claim, evidence) pairs
        verifications = self.verifier.verify_batch(decomposition.claims, evidence_units, chunk_store)

        # 4. Validate all verifications
        verifications = self.validator.validate_batch(verifications, evidence_units)

        # 5. Detect conflicts
        conflicts = self.conflict_detector.detect_all(decomposition.claims, verifications, chunk_store)

        # 6. Gate (round 0)
        gate_decision = self.gate.evaluate(decomposition.claims, verifications, conflicts, round=0)

        # 7. Targeted re-retrieval if needed
        if gate_decision.overall == OverallSufficiency.INSUFFICIENT and gate_decision.retrieval_round == 0:
            missing_claims = [c for c in decomposition.claims if c.claim_id in gate_decision.missing_core_claims]
            new_ev, new_vr = self.targeted.retrieve_for_missing(
                missing_claims, chunk_store, evidence_units, seen_pairs
            )
            evidence_units.extend(new_ev)
            verifications.extend(new_vr)

            # Re-detect conflicts with all evidence
            conflicts = self.conflict_detector.detect_all(decomposition.claims, verifications, chunk_store)

            # Re-gate (round 1 — final)
            gate_decision = self.gate.evaluate(decomposition.claims, verifications, conflicts, round=1)

        # 8. Build result
        return ReasoningResult(
            question_id=decomposition.question_id,
            original_question=question,
            language=decomposition.language,
            decomposition=decomposition,
            chunk_store=chunk_store,
            evidence_units=evidence_units,
            verifications=verifications,
            conflicts=conflicts,
            gate_decision=gate_decision,
            # ... computed fields ...
            unverified_claims=[c for c in decomposition.claims
                               if c.claim_id in gate_decision.missing_core_claims
                               or c.claim_id in gate_decision.conflicting_core_claims],
            missing_info_claims=[c for c in decomposition.claims
                                 if c.claim_type == ClaimType.MISSING_INFO],
            validation_passed=all(v.is_valid for v in verifications if v.label != VerificationLabel.ERROR),
        )
```

---

## 6. Research Evaluation Plan

### 6.1 Comparison Systems

| System | Retrieval | Claim Checking | Generator |
|--------|-----------|---------------|-----------|
| **System 1: Vanilla RAG** | Dense only (BGE-M3), fixed top-5 | None | Same LLM, temp 0 |
| **System 2: Hybrid RAG** | Dense + BM25 + RRF, fixed top-5 | None | Same LLM, temp 0 |
| **System 3: Budget-Matched Hybrid** | Dense + BM25 + RRF, budget = avg context tokens of System 4 | None | Same LLM, temp 0 |
| **System 4: Adapted Reasoning RAG** | Dense + BM25 + RRF + targeted retrieval | Full claim-level gating | Same LLM, temp 0 |

**Fair comparison controls:** Same generator model (Qwen2.5-7B-Instruct via Ollama), temperature 0, same document collection, same evaluation split, threshold τ tuned on dev set only.

### 6.2 Metrics (Expanded)

| Category | Metric | Definition |
|----------|--------|-----------|
| **Retrieval** | Retrieval calls per question | Count of `HybridRetriever.retrieve()` calls |
| | Retrieved tokens per question | Approximate token count across all unique retrieved chunks |
| | Retrieval latency (ms) | Total time in retrieval (embedding + search + fusion) |
| | Recall@K | Fraction of gold evidence passages in top-K |
| **Claim Coverage** | Core-claim recall | Fraction of gold core claims correctly marked COVERED |
| | Peripheral-claim recall | Fraction of gold peripheral claims correctly marked COVERED |
| | **False COVERED rate** | Fraction of claims marked COVERED that should NOT be (no gold support) |
| **Verification** | Verifier precision (per label) | Precision of SUPPORTS / CONTRADICTS / NEUTRAL vs. gold verifier set |
| | Verifier recall (per label) | Recall of SUPPORTS / CONTRADICTS / NEUTRAL vs. gold verifier set |
| | **Verifier error rate** | Fraction of verification calls that return ERROR |
| | **Validation failure rate** | Fraction of verifications that fail evidence validation checks |
| **Contradiction** | **Conflict detection precision** | Fraction of flagged conflicts that are true conflicts |
| | **Conflict detection recall** | Fraction of true conflicts that are flagged |
| **Abstention** | Abstention precision | Fraction of abstentions that are correct (truly unverifiable) |
| | Abstention recall | Fraction of unverifiable questions where system abstains |
| | **Incorrect abstention rate** | Fraction of answerable questions where system incorrectly abstains |
| **Citation** | **Citation validity** | Fraction of `cited_span` values that exist in their source passage |
| | Citation accuracy | Fraction of cited sources in the gold evidence set |
| | Citation completeness | Fraction of gold evidence cited in the output |
| **Latency** | End-to-end response time (ms) | Question to `ReasoningResult` |
| | Decomposition latency (ms) | LLM call for claim decomposition |
| | Verification latency (ms) | Total LLM calls for all claim–evidence pairs |
| **Cost** | Total LLM calls per question | Decomposition + verification + (optional) reformulation |
| | Total LLM tokens per question | Input + output tokens across all LLM calls |

### 6.3 Evaluation Data

| Dataset | Size | Purpose | Split |
|---------|------|---------|-------|
| **Gold set** | ~100 questions (Hindi, English, Hinglish) | End-to-end evaluation | Dev / test (assigned at creation) |
| | ~15–20% unanswerable | Tests abstention | Frozen before tuning |
| **Verifier set** | ~200 claim–passage pairs | Verifier precision/recall | Separate from gold set |
| | Labels: supports / contradicts / neutral | Per-label evaluation | |

**Dev/test separation protocol:**
1. Split is assigned when a question is created.
2. Test split is frozen before any prompt, threshold, or design decision is tuned.
3. Threshold τ is calibrated on dev split only.
4. All prompt iterations use dev split only.
5. Test split is run once at the end for final reporting.
6. A second annotator verifies the test split.

### 6.4 Ablation Studies

| Ablation | What is Removed | Tests |
|----------|----------------|-------|
| No claim decomposition | Use full question as a single FACTUAL claim | Whether decomposition improves coverage |
| No targeted retrieval | Remove round 1; initial retrieval only | Whether re-retrieval fills gaps |
| No gate | Remove sufficiency gate; pass all evidence through | Whether gating reduces false COVERED |
| No evidence validation | Skip validator; all verifications accepted | Whether validation prevents bad citations |
| No conflict detection | Skip conflict detector | Whether conflict detection catches value disagreements |
| Dense only | Remove BM25 from hybrid retrieval | Whether BM25 adds value for Hindi/numbers |
| BM25 only | Remove dense from hybrid retrieval | Whether dense adds cross-lingual value |
| High threshold (τ = 0.8) | Raise confidence bar | Precision vs. coverage trade-off |
| Low threshold (τ = 0.4) | Lower confidence bar | Coverage vs. precision trade-off |

### 6.5 Threshold Calibration Protocol

1. Use the **dev split only** (never test).
2. Sweep τ ∈ {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}.
3. For each τ, compute: core-claim recall, false COVERED rate, abstention precision.
4. Select τ that maximises the harmonic mean of core-claim recall and abstention precision while keeping false COVERED rate below 10%.
5. Report the selected τ; freeze it before running on test.
6. Report the full τ sensitivity curve in the results.

---

## 7. Implementation Architecture

### 7.1 Module Structure

```
backend/app/reasoning/
├── __init__.py          # Public exports
├── models.py            # All Pydantic data models from §3
├── prompts.py           # Versioned prompt templates
├── decomposer.py        # ClaimDecomposer
├── extractor.py         # EvidenceExtractor
├── validator.py         # EvidenceValidator (deterministic)
├── verifier.py          # ClaimVerifier (LLM-based)
├── conflicts.py         # ConflictDetector (deterministic)
├── gate.py              # SufficiencyGate (deterministic)
├── targeted.py          # TargetedRetriever
└── pipeline.py          # ReasoningPipeline orchestrator
```

### 7.2 Function Signatures

```python
# decomposer.py
class ClaimDecomposer:
    def __init__(
        self,
        model_name: str = "qwen2.5:7b-instruct",
        ollama_base_url: str = "http://localhost:11434",
        timeout_seconds: float = 30.0,
        prompt_version: str = "v1",
    ) -> None: ...

    def decompose(
        self,
        question: str,
        scheme_hint: str | None = None,
    ) -> DecompositionResult: ...


# extractor.py
class EvidenceExtractor:
    def __init__(self, hybrid_retriever: HybridRetriever) -> None: ...

    def extract(
        self,
        claims: list[Claim],
        chunk_store: dict[str, RetrievedChunk],
        seen_pairs: set[tuple[str, str]],
        retrieval_round: int = 0,
        top_k: int = 5,
    ) -> list[EvidenceUnit]: ...


# validator.py
class EvidenceValidator:
    def __init__(self, chunk_store: dict[str, RetrievedChunk]) -> None: ...

    def validate(
        self,
        verification: VerificationResult,
        evidence_units: dict[str, EvidenceUnit],
    ) -> VerificationResult: ...

    def validate_batch(
        self,
        verifications: list[VerificationResult],
        evidence_units: list[EvidenceUnit],
    ) -> list[VerificationResult]: ...


# verifier.py
class ClaimVerifier:
    def __init__(
        self,
        model_name: str = "qwen2.5:7b-instruct",
        ollama_base_url: str = "http://localhost:11434",
        timeout_seconds: float = 30.0,
        prompt_version: str = "v1",
    ) -> None: ...

    def verify(
        self,
        claim: Claim,
        evidence: EvidenceUnit,
        chunk_store: dict[str, RetrievedChunk],
    ) -> VerificationResult: ...

    def verify_batch(
        self,
        claims: list[Claim],
        evidence_units: list[EvidenceUnit],
        chunk_store: dict[str, RetrievedChunk],
    ) -> list[VerificationResult]: ...


# conflicts.py
class ConflictDetector:
    def detect(
        self,
        claim: Claim,
        verifications: list[VerificationResult],
        chunk_store: dict[str, RetrievedChunk],
    ) -> list[ConflictRecord]: ...

    def detect_all(
        self,
        claims: list[Claim],
        verifications: list[VerificationResult],
        chunk_store: dict[str, RetrievedChunk],
    ) -> list[ConflictRecord]: ...


# gate.py
class SufficiencyGate:
    def __init__(self, threshold: float = 0.6) -> None: ...

    def evaluate(
        self,
        claims: list[Claim],
        verifications: list[VerificationResult],
        conflicts: list[ConflictRecord],
        round: int = 0,
    ) -> GateDecision: ...


# targeted.py
class TargetedRetriever:
    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        verifier: ClaimVerifier,
        validator: EvidenceValidator,
        model_name: str = "qwen2.5:7b-instruct",
        ollama_base_url: str = "http://localhost:11434",
    ) -> None: ...

    def retrieve_for_missing(
        self,
        missing_claims: list[Claim],
        chunk_store: dict[str, RetrievedChunk],
        existing_evidence: list[EvidenceUnit],
        seen_pairs: set[tuple[str, str]],
    ) -> tuple[list[EvidenceUnit], list[VerificationResult]]: ...


# pipeline.py
class ReasoningPipeline:
    def __init__(
        self,
        decomposer: ClaimDecomposer,
        extractor: EvidenceExtractor,
        verifier: ClaimVerifier,
        validator: EvidenceValidator,
        conflict_detector: ConflictDetector,
        gate: SufficiencyGate,
        targeted_retriever: TargetedRetriever,
    ) -> None: ...

    def reason(
        self,
        question: str,
        scheme_hint: str | None = None,
    ) -> ReasoningResult: ...
```

### 7.3 Interface with HybridRetriever

Consumed as read-only. No changes to `HybridRetriever`, `SearchResult`, or any retrieval module.

```python
# Used by EvidenceExtractor (round 0) and TargetedRetriever (round 1)
hybrid_retriever.retrieve(
    query: str | RetrievalQuery,
    top_k: int = 5,
    scheme_name: str | None = None,
    rrf_k: int = 60,
) -> list[SearchResult]
```

### 7.4 Error Handling

| Error | Handling | Gate Impact |
|-------|----------|-------------|
| Ollama not running | `ConnectionError` with message; pipeline returns error `ReasoningResult` | All claims MISSING |
| LLM returns invalid JSON (decomposer) | Retry once with stricter prompt; if still invalid, return empty decomposition | Pipeline abstains |
| LLM returns invalid JSON (verifier) | Mark as `label = ERROR`, `is_valid = False` | Treated as MISSING per rule R8 |
| LLM returns unexpected label | Demote to `label = ERROR`, log warning | Treated as MISSING per rule R8 |
| Cited span not in passage | `is_valid = False`, error logged | Cannot satisfy COVERED |
| Evidence ID not found | `is_valid = False`, error logged | Cannot satisfy COVERED |
| Claim–evidence mismatch | `is_valid = False`, error logged | Cannot satisfy COVERED |
| Zero claims produced | Pipeline abstains | No gate evaluation |
| All evidence NEUTRAL | Claim remains MISSING | Standard MISSING flow |
| All evidence invalid | Claim MISSING per rule R7 | Distinct from NEUTRAL — logged separately |
| All evidence ERROR | Claim MISSING per rule R8 | Distinct from NEUTRAL — logged separately |
| Retrieval returns empty | All claims MISSING | Targeted round attempted |
| LLM timeout | Treat as ERROR for affected pairs | MISSING per R8 |
| `confidence > 1.0` or `< 0.0` | Clamp to [0.0, 1.0], log warning | Validation passes, value clamped |

### 7.5 Hardware Considerations

**RAM budget (unchanged from v1):**

| Component | Usage |
|-----------|-------|
| OS + Python | ~2.0 GB |
| BGE-M3 (resident) | ~1.0 GB |
| Ollama Qwen2.5-7B-Instruct | ~5.5 GB |
| ChromaDB + BM25 index | ~0.3 GB |
| Application overhead | ~0.5 GB |
| **Total** | **~9.3 GB** |
| **Remaining headroom** | **~4.5 GB** |

**Fallback:** If RAM pressure is observed, switch to Qwen2.5-3B (~2 GB).

| Task | Where |
|------|-------|
| Development and unit testing | Local (mocked LLM) |
| Integration testing (Qwen2.5-7B) | Local (Ollama) |
| Batch embedding (5000+ chunks) | Kaggle GPU (optional) |
| Gold set evaluation (100 questions) | Local or Kaggle |
| Threshold calibration | Local |

---

## 8. Implementation Order

| Phase | Module | Depends On | Estimated Effort |
|-------|--------|-----------|-----------------|
| **P1** | `models.py` — all Pydantic contracts | Nothing | 1 day |
| **P2** | `prompts.py` — versioned templates | P1 | 0.5 day |
| **P3** | `validator.py` — deterministic evidence validation | P1 | 1 day |
| **P4** | `conflicts.py` — deterministic conflict detection | P1 | 1 day |
| **P5** | `gate.py` — deterministic sufficiency gate | P1, P3, P4 | 1 day |
| **P6** | `extractor.py` — evidence extraction + chunk store | P1 | 0.5 day |
| **P7** | `decomposer.py` — LLM claim decomposition | P1, P2 | 1.5 days |
| **P8** | `verifier.py` — LLM evidence verification | P1, P2 | 1.5 days |
| **P9** | `targeted.py` — targeted re-retrieval | P3, P6, P8 | 1 day |
| **P10** | `pipeline.py` — full orchestration | P3–P9 | 1 day |
| **P11** | Integration tests with real Ollama | P10 | 1 day |
| **P12** | Prompt iteration and threshold calibration | P11 | 2 days |

**Total: ~12 days**

P3, P4, P5 (all deterministic) can be implemented and exhaustively tested in parallel with P7, P8 (LLM-dependent).

---

## 9. Unit Test Scenarios

### 9.1 Gate Tests (Deterministic — exhaustive)

| # | Scenario | Claims | Verifications | Expected Gate |
|---|----------|--------|--------------|--------------|
| G1 | Single core claim, one SUPPORTS ≥ τ, valid | 1 core FACTUAL | 1 SUPPORTS conf=0.8, valid | COVERED, SUFFICIENT |
| G2 | Single core claim, one SUPPORTS < τ, valid | 1 core FACTUAL | 1 SUPPORTS conf=0.4, valid | MISSING, INSUFFICIENT |
| G3 | Single core claim, one CONTRADICTS ≥ τ, valid | 1 core VERIFICATION | 1 CONTRADICTS conf=0.9, valid | CONFLICT, CONFLICT |
| G4 | Core claim with SUPPORTS + CONTRADICTS both ≥ τ | 1 core | 1 SUPPORTS 0.8 + 1 CONTRADICTS 0.7, both valid | CONFLICT |
| G5 | Core claim, all verifications invalid | 1 core | 2 SUPPORTS but both is_valid=False | MISSING (rule R7) |
| G6 | Core claim, all verifications ERROR | 1 core | 2 ERROR | MISSING (rule R8) |
| G7 | MISSING_INFO claim (always MISSING regardless of evidence) | 1 MISSING_INFO | N/A | MISSING (rule R1) |
| G8 | Two core claims: one COVERED, one MISSING | 2 core | Mixed | INSUFFICIENT |
| G9 | One core COVERED, one peripheral MISSING | 1 core + 1 periph | Core supported, periph not | SUFFICIENT |
| G10 | Core claim with unresolved conflict | 1 core | 2 SUPPORTS (different values) + 1 unresolved ConflictRecord | CONFLICT (rule R5) |
| G11 | Core claim with resolved conflict (category-specific) | 1 core | 2 SUPPORTS (different values) + 1 resolved ConflictRecord | COVERED (rule R2, conflict resolved) |
| G12 | Zero claims (decomposer returned empty) | 0 | N/A | Pipeline abstains |

### 9.2 Validator Tests (Deterministic)

| # | Scenario | Input | Expected |
|---|----------|-------|----------|
| V1 | Cited span exists in passage | span "₹6,000" in passage "...provides ₹6,000 per year..." | is_valid = True |
| V2 | Cited span NOT in passage | span "₹8,000" not in passage | is_valid = False, error logged |
| V3 | Evidence ID missing from evidence map | evidence_id "x::ev::abc" not found | is_valid = False |
| V4 | Chunk ID missing from chunk store | chunk_id "pm_kisan::chunk::9999" not found | is_valid = False |
| V5 | Claim ID mismatch | verification.claim_id ≠ evidence.claim_id | is_valid = False |
| V6 | Confidence out of bounds (1.5) | confidence = 1.5 | Clamped to 1.0, is_valid = True, warning logged |
| V7 | SUPPORTS label with empty reasoning | reasoning = "" | is_valid = False |
| V8 | NEUTRAL label with empty reasoning | reasoning = "" | is_valid = True (reasoning not required for NEUTRAL) |

### 9.3 Conflict Detector Tests (Deterministic)

| # | Scenario | Input | Expected |
|---|----------|-------|----------|
| C1 | Two SUPPORTS, same value | "₹6,000" and "₹6,000" | No conflict |
| C2 | Two SUPPORTS, different values, different docs | "₹6,000" vs "₹8,000", different doc_id | VALUE_DISAGREEMENT, unresolved |
| C3 | One SUPPORTS + one CONTRADICTS | SUPPORTS + CONTRADICTS for same claim | DIRECT_CONTRADICTION |
| C4 | Different values, same doc, different pages | "₹1.20 lakh" (p.3) vs "₹1.30 lakh" (p.5), same doc_id | VALUE_DISAGREEMENT, unresolved (v1 — cannot resolve without NER) |

### 9.4 Deduplication Tests

| # | Scenario | Input | Expected |
|---|----------|-------|----------|
| D1 | Same chunk for two different claims | chunk_id "X" for claim_id "A" and claim_id "B" | Two EvidenceUnits (different claim_id), one RetrievedChunk in store |
| D2 | Same chunk for same claim, round 0 and round 1 | (claim_id "A", chunk_id "X") already seen | No new EvidenceUnit created in round 1 |
| D3 | Different chunks for same claim | chunk_id "X" and "Y" for claim_id "A" | Two EvidenceUnits, two RetrievedChunks |
| D4 | Chunk score update | chunk_id "X" retrieved with score 0.5 then 0.7 | Store shows score 0.7 |

### 9.5 Decomposer Tests (Mocked LLM)

| # | Scenario | Input | Expected |
|---|----------|-------|----------|
| DC1 | Simple factual question | "What is PM-Kisan?" | 1 FACTUAL claim, 0 VERIFICATION, 0 MISSING_INFO |
| DC2 | Eligibility question with stated info | "I have 1 hectare land, am I eligible for PM-Kisan?" | VERIFICATION claims about land limit; NO claim asserting "applicant owns 1 hectare" as a scheme fact |
| DC3 | Eligibility question with missing info | "Am I eligible for PM-Kisan?" | VERIFICATION claims + MISSING_INFO items for unstated attributes |
| DC4 | Hindi question | "पीएम किसान में कितना पैसा मिलता है?" | Claims in English, original_text in Hindi, language = "hi" |
| DC5 | Invalid LLM response | Garbage text | Empty decomposition, pipeline abstains |
| DC6 | Multi-scheme question | "PM-Kisan aur Ayushman Bharat me kya fark hai?" | Claims tagged with respective scheme_name |

---

## 10. Architectural Risks and Mitigations

| Risk | Severity | Mitigation |
|------|----------|-----------|
| Qwen2.5-7B produces inconsistent or unparseable JSON | High | Strict prompt engineering; JSON schema in prompt; retry once; Pydantic validation; ERROR fallback |
| LLM hallucinates claims not in the question | High | `source_phrase` traceability; post-decomposition validation; claims must map to question words |
| LLM fabricates cited_span not in passage | High | **Deterministic evidence validator** catches this — span must be a substring of passage text |
| RAM pressure when BGE-M3 + Ollama run simultaneously | Medium | Lazy loading; Ollama auto-unloads idle models; Qwen2.5-3B fallback |
| Verifier assigns high confidence to wrong labels | High | Gold verifier set (200 pairs); evidence validation as second check; threshold τ as safety margin |
| Conflict detector over-flags (false conflicts) | Medium | Conservative is safe — false CONFLICT → abstention, not false COVERED; refinable in future versions |
| Conflict detector under-flags | Medium | v1 is explicit about what it cannot detect; evaluation measures conflict detection recall |
| Targeted retrieval finds no new evidence | Low | Expected — pipeline reports unverified claims; not an error |
| Gate threshold τ too sensitive to dataset | Medium | Dev-only calibration; sensitivity curve reported; harmonic-mean selection criterion |
| LLM latency too slow for interactive use | Medium | Acceptable for research prototype; Qwen2.5-3B fallback; batch where possible |
| Ollama not available in CI/CD | Low | All unit tests use mocked LLM; integration tests marked `@pytest.mark.slow` |

---

## Appendix A: SRS Traceability

| SRS Requirement | Milestone 4 Component |
|----------------|----------------------|
| FR-4: Claim Decomposition (2–6 claims, core/peripheral) | `decomposer.py` (revised: 1–6 items, three-way taxonomy) |
| FR-6: Evidence Extraction (source, page, date) | `extractor.py` + global chunk store |
| FR-7: Evidence Verification (supports/contradicts/neutral) | `verifier.py` + `validator.py` |
| FR-8: Per-claim Gate (COVERED/CONFLICT/MISSING, threshold τ) | `gate.py` (revised: 8 decision rules, validation-aware) |
| FR-9: Targeted Retrieval (one round, missing core only) | `targeted.py` (revised: (claim_id, chunk_id) dedup) |
| FR-11: Abstention (list unverified claims) | `pipeline.py` → `ReasoningResult.unverified_claims` |
| FR-13: Comparison systems and metrics | Evaluation plan (§6, expanded metrics) |
| §2.8: Threshold τ on dev split only | Calibration protocol (§6.5) |
| §4.3: Traceability (every claim linked to evidence) | Full provenance chain + `source_phrase` |
| §4.3: Reproducibility (temp 0, versioned prompts) | `prompts.py` with `prompt_version` |

## Appendix B: Terminology

| Term | Definition |
|------|-----------|
| **Factual claim** | A verifiable fact about a scheme from official documents |
| **Verification requirement** | A scheme condition that must hold, expressed as the official rule |
| **Missing-info item** | Information needed from the applicant but not stated in the question |
| **Core** | Must be verified; unverified core claims → abstention |
| **Peripheral** | Useful but not required; system proceeds without |
| **Evidence unit** | A link between a claim and a retrieved chunk |
| **Retrieved chunk** | A unique passage in the global chunk store |
| **Verification result** | A label + confidence + cited span for a (claim, evidence) pair |
| **Evidence validation** | Deterministic integrity checks on citations and IDs |
| **Conflict record** | A flagged disagreement between two pieces of evidence |
| **Gate** | Deterministic function: COVERED / CONFLICT / MISSING per claim |
| **τ (tau)** | Uncalibrated confidence threshold for the gate (default 0.6) |
| **Targeted retrieval** | One additional retrieval round for missing core claims only |
| **Abstention** | The system explicitly states it cannot verify a claim |
| **ReasoningResult** | Complete Milestone 4 output — input to downstream milestones |

## Appendix C: Approved Technology Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Primary LLM | Qwen2.5-7B-Instruct via Ollama | Multilingual, fits in 16 GB with BGE-M3 |
| Fallback LLM | Qwen2.5-3B | Smaller RAM footprint |
| Ollama integration | Direct HTTP via `httpx` | No LangChain dependency; `httpx` already in dev deps |
| Verification method | LLM-based NLI | Domain-specific; reuses same LLM; saves RAM |
| Initial threshold | τ = 0.6 | Calibrated on dev set; conservative starting point |
| Model training | None | Pretrained models only |
| Existing modules | Unchanged | No modifications to ingestion or retrieval |
