export type QueryIntent =
  | "general_info"
  | "eligibility"
  | "benefits"
  | "application_procedure"
  | "required_documents"
  | "scheme_comparison"
  | "follow_up"
  | "unsupported_or_ambiguous";

export type ResponseStatus =
  | "answered"
  | "partial_answer"
  | "eligible"
  | "not_eligible"
  | "need_more_information"
  | "insufficient_evidence"
  | "conflicting_evidence"
  | "unsupported_scheme"
  | "ambiguous_scheme"
  | "technical_fallback";

export type EvidenceSufficiencyStatus =
  | "sufficient"
  | "partial"
  | "insufficient"
  | "conflict"
  | "not_applicable";

export type EligibilityOutcome =
  | "ELIGIBLE"
  | "NOT_ELIGIBLE"
  | "NEED_MORE_INFORMATION"
  | "INSUFFICIENT_EVIDENCE";

export type RuleEvaluationStatus = "pass" | "fail" | "unknown" | "unverified";
export type RulePolarity = "inclusion" | "exclusion";

export interface RuleEvaluationRecord {
  rule_id: string;
  scheme_id: string;
  category: string;
  description: string;
  polarity: RulePolarity;
  mandatory: boolean;
  status: RuleEvaluationStatus;
  observed_value: unknown;
  expected_value: unknown;
  unit: string | null;
  missing_fields: string[];
  source_doc_id: string;
  source_citation: string;
  page_number: number;
  exact_supporting_text: string;
  reason: string;
}

export interface EligibilityAssessment {
  scheme_id: string;
  outcome: EligibilityOutcome;
  rule_evaluations: RuleEvaluationRecord[];
  passed_rules: string[];
  failed_rules: string[];
  missing_applicant_fields: string[];
  unverified_rules: string[];
  document_conflicts: string[];
  missing_documentary_claims: string[];
  ruleset_completeness: string;
  coverage_gaps: string[];
  citations: string[];
  disclaimer: string;
  summary_reason: string;
}

export interface SourceCitation {
  citation_id: string;
  citation_label: string;
  scheme_id: string | null;
  doc_id: string | null;
  document_title: string | null;
  source_url: string | null;
  filename: string | null;
  page_number: number | null;
}

export interface ChatRequest {
  question: string;
  session_id?: string | null;
}

export interface ChatResponse {
  answer_text: string;
  language: string;
  response_status: ResponseStatus;
  session_id: string;
  turn_number: number;
  detected_intent: QueryIntent;
  scheme_ids: string[];
  primary_scheme: string | null;
  eligibility_assessment: EligibilityAssessment | null;
  clarification_questions: string[];
  source_citations: SourceCitation[];
  document_titles: string[];
  official_source_urls: string[];
  page_numbers: number[];
  evidence_sufficiency: EvidenceSufficiencyStatus;
  warnings: string[];
  limitations: string[];
  unresolved_items: string[];
  processing_latency_ms: number;
  disclaimer: string;
}

export interface SchemeSummary {
  scheme_id: string;
  display_name: string;
  hindi_name: string;
  ministry: string;
  official_portal: string;
  corpus_supported: boolean;
  document_count: number;
  ruleset_completeness: string | null;
}

export interface SchemeListResponse {
  supported_count: number;
  schemes: SchemeSummary[];
}

export interface HealthResponse {
  status: string;
  service: string;
}

export interface ReadinessResponse {
  status: string;
  ready: boolean;
  knowledge_base_ready: boolean;
  knowledge_base_loaded: boolean;
  ollama_reachable: boolean;
  reasoning_model: string;
  generation_model: string;
  embedding_model: string;
  max_concurrent_inferences: number;
  active_inferences: number;
  details: string[];
}

export interface SessionCreateResponse {
  session_id: string;
  created_at: string;
  expires_at: string;
  ttl_seconds: number;
}

export interface SessionStatusResponse {
  session_id: string;
  active_scheme: string | null;
  active_intent: string | null;
  preferred_language: string;
  pending_clarifications: string[];
  turn_count: number;
  profile_summary: Record<string, unknown>;
  created_at: string;
  updated_at: string;
  expires_at: string;
}

export interface SessionResetResponse {
  session_id: string;
  reset: boolean;
  existed_before: boolean;
  created_at: string;
  expires_at: string;
}

export interface SessionDeleteResponse {
  session_id: string;
  deleted: boolean;
}

export interface ChatTurnMessage {
  id: string;
  role: "user" | "assistant" | "system_error";
  content: string;
  timestampIso: string;
  response?: ChatResponse;
  errorCode?: string;
}
