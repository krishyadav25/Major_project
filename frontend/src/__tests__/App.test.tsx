import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import App from "../App";
import { ApiClientError, SchemeAssistantApiClient } from "../services/apiClient";
import type { ChatResponse, ReadinessResponse, SchemeListResponse } from "../types/api";

const MOCK_READY: ReadinessResponse = {
  status: "ready",
  ready: true,
  knowledge_base_ready: true,
  knowledge_base_loaded: true,
  ollama_reachable: true,
  reasoning_model: "qwen2.5:3b-instruct",
  generation_model: "qwen2.5:3b-instruct",
  embedding_model: "BAAI/bge-m3",
  max_concurrent_inferences: 1,
  active_inferences: 0,
  details: [],
};

const MOCK_SCHEMES: SchemeListResponse = {
  supported_count: 5,
  schemes: [
    {
      scheme_id: "PM-Kisan",
      display_name: "Pradhan Mantri Kisan Samman Nidhi (PM-KISAN)",
      hindi_name: "प्रधानमंत्री किसान सम्मान निधि योजना",
      ministry: "Ministry of Agriculture",
      official_portal: "https://pmkisan.gov.in/",
      corpus_supported: true,
      document_count: 2,
      ruleset_completeness: "conditional_verified",
    },
  ],
};

function makeChatResponse(overrides: Partial<ChatResponse> = {}): ChatResponse {
  return {
    answer_text: "Under PM-Kisan, eligible farmers receive Rs. 6000 per year [CIT-1].",
    language: "en",
    response_status: "answered",
    session_id: "sess-12345678",
    turn_number: 1,
    detected_intent: "benefits",
    scheme_ids: ["PM-Kisan"],
    primary_scheme: "PM-Kisan",
    eligibility_assessment: null,
    clarification_questions: [],
    source_citations: [
      {
        citation_id: "CIT-1",
        citation_label: "[PM-Kisan] pmkisan_operational_guidelines_2020.pdf (Page 2)",
        scheme_id: "PM-Kisan",
        doc_id: "pm_kisan_doc",
        document_title: "PM-KISAN Operational Guidelines",
        source_url: "https://pmkisan.gov.in/Documents/RevisedPM-KISANOperationalGuidelines(English).pdf",
        filename: "pmkisan_operational_guidelines_2020.pdf",
        page_number: 2,
      },
    ],
    document_titles: ["PM-KISAN Operational Guidelines"],
    official_source_urls: ["https://pmkisan.gov.in/Documents/RevisedPM-KISANOperationalGuidelines(English).pdf"],
    page_numbers: [2],
    evidence_sufficiency: "sufficient",
    warnings: [],
    limitations: [],
    unresolved_items: [],
    processing_latency_ms: 120.4,
    disclaimer: "This assessment is an informational summary and is not an official government eligibility determination.",
    ...overrides,
  };
}

function makeStubClient(overrides: Partial<SchemeAssistantApiClient> = {}): SchemeAssistantApiClient {
  const client = {
    getHealth: vi.fn().mockResolvedValue({ status: "healthy", service: "adapted-reasoning-rag" }),
    getReady: vi.fn().mockResolvedValue(MOCK_READY),
    getSchemes: vi.fn().mockResolvedValue(MOCK_SCHEMES),
    createSession: vi.fn().mockResolvedValue({
      session_id: "sess-12345678",
      created_at: "2026-12-06T12:00:00Z",
      expires_at: "2026-12-06T12:30:00Z",
      ttl_seconds: 1800,
    }),
    resetSession: vi.fn().mockResolvedValue({
      session_id: "sess-12345678",
      reset: true,
      existed_before: true,
      created_at: "2026-12-06T12:01:00Z",
      expires_at: "2026-12-06T12:31:00Z",
    }),
    deleteSession: vi.fn().mockResolvedValue({ session_id: "sess-12345678", deleted: true }),
    sendChat: vi.fn().mockResolvedValue(makeChatResponse()),
    ...overrides,
  };
  return client as unknown as SchemeAssistantApiClient;
}

describe("Scheme Assistant Frontend App", () => {
  it("submits question, creates session, renders grounded answer, citations, and resets session", async () => {
    const user = userEvent.setup();
    const client = makeStubClient();
    const lsSetSpy = vi.spyOn(Storage.prototype, "setItem");

    render(<App apiClient={client} />);
    await waitFor(() => expect(screen.getByText("Backend Ready")).toBeInTheDocument());

    const input = screen.getByRole("textbox");
    await user.type(input, "What is PM-Kisan benefit?");
    await user.click(screen.getByRole("button", { name: /send/i }));

    await waitFor(() => expect(screen.getByText(/PM-KISAN Operational Guidelines/i)).toBeInTheDocument());
    expect(client.createSession).toHaveBeenCalledTimes(1);
    expect(client.sendChat).toHaveBeenCalledWith({
      question: "What is PM-Kisan benefit?",
      session_id: "sess-12345678",
    });
    expect(screen.getByRole("link", { name: /official document/i })).toHaveAttribute(
      "href",
      "https://pmkisan.gov.in/Documents/RevisedPM-KISANOperationalGuidelines(English).pdf",
    );
    // Ensure zero applicant data persists to localStorage/sessionStorage
    expect(lsSetSpy).not.toHaveBeenCalled();

    // Reset clears messages via backend reset endpoint
    await user.click(screen.getByRole("button", { name: /reset session/i }));
    await waitFor(() => expect(client.resetSession).toHaveBeenCalledWith("sess-12345678"));
    expect(screen.queryByText(/PM-KISAN Operational Guidelines/i)).not.toBeInTheDocument();
  });

  it("shows loading state and prevents duplicate simultaneous submissions", async () => {
    const user = userEvent.setup();
    let resolveChat!: (v: ChatResponse) => void;
    const pendingPromise = new Promise<ChatResponse>((res) => {
      resolveChat = res;
    });
    const sendSpy = vi.fn().mockReturnValue(pendingPromise);
    const client = makeStubClient({ sendChat: sendSpy });

    render(<App apiClient={client} />);
    await waitFor(() => expect(screen.getByText("Backend Ready")).toBeInTheDocument());

    const input = screen.getByRole("textbox");
    await user.type(input, "Check SSY eligibility");
    const sendBtn = screen.getByRole("button", { name: /send/i });
    await user.click(sendBtn);
    await user.click(sendBtn);

    expect(await screen.findByText(/verifying claims against official documents/i)).toBeInTheDocument();
    expect(sendSpy).toHaveBeenCalledTimes(1);

    resolveChat(makeChatResponse());
    await waitFor(() => expect(screen.queryByText(/verifying claims/i)).not.toBeInTheDocument());
  });

  it("renders eligibility outcomes, insufficient evidence, clarification flow, Hindi Unicode, and errors cleanly", async () => {
    const user = userEvent.setup();
    const sendSpy = vi
      .fn()
      .mockResolvedValueOnce(
        makeChatResponse({
          response_status: "need_more_information",
          evidence_sufficiency: "partial",
          clarification_questions: ["Did you pay income tax last assessment year?"],
          eligibility_assessment: {
            scheme_id: "PM-Kisan",
            outcome: "NEED_MORE_INFORMATION",
            rule_evaluations: [],
            passed_rules: ["pmk_inc_cultivable_land"],
            failed_rules: [],
            missing_applicant_fields: ["pays_income_tax"],
            unverified_rules: [],
            document_conflicts: [],
            missing_documentary_claims: [],
            ruleset_completeness: "conditional_verified",
            coverage_gaps: [],
            citations: ["[PM-Kisan] pmkisan_operational_guidelines_2020.pdf (Page 2)"],
            disclaimer: "Informational only.",
            summary_reason: "Need additional details.",
          },
        }),
      )
      .mockResolvedValueOnce(
        makeChatResponse({
          language: "hi",
          answer_text: "पीएम-किसान योजना में ₹6000 प्रति वर्ष मिलते हैं [CIT-1]।",
          response_status: "insufficient_evidence",
          evidence_sufficiency: "insufficient",
          eligibility_assessment: {
            scheme_id: "PMAY-G",
            outcome: "INSUFFICIENT_EVIDENCE",
            rule_evaluations: [],
            passed_rules: [],
            failed_rules: [],
            missing_applicant_fields: [],
            unverified_rules: ["pmayg_exc_modified_2024_awaas_exclusions"],
            document_conflicts: [],
            missing_documentary_claims: [],
            ruleset_completeness: "incomplete_due_to_updates",
            coverage_gaps: ["Modified 2024 criteria unavailable."],
            citations: [],
            disclaimer: "Informational only.",
            summary_reason: "Modified rules block ELIGIBLE.",
          },
        }),
      )
      .mockRejectedValueOnce(
        new ApiClientError("Knowledge base indexes unavailable.", "service_unavailable", 503),
      );

    const client = makeStubClient({ sendChat: sendSpy });
    render(<App apiClient={client} />);
    await waitFor(() => expect(screen.getByText("Backend Ready")).toBeInTheDocument());

    // Turn 1: Clarification flow
    await user.type(screen.getByRole("textbox"), "Am I eligible for PM-Kisan?");
    await user.click(screen.getByRole("button", { name: /send/i }));
    expect(await screen.findByText(/did you pay income tax/i)).toBeInTheDocument();
    expect(screen.getByText("NEED MORE INFORMATION")).toBeInTheDocument();

    // Turn 2: Hindi Devanagari + Insufficient Evidence never upgraded to ELIGIBLE
    await user.click(screen.getByRole("button", { name: "हिन्दी" }));
    expect(screen.getByText("योजना साक्ष्य सहायक")).toBeInTheDocument();

    await user.type(screen.getByRole("textbox"), "पीएम किसान में कितना पैसा?");
    await user.click(screen.getByRole("button", { name: /भेजें/i }));
    expect(await screen.findByText(/पीएम-किसान योजना में ₹6000/)).toBeInTheDocument();
    expect(screen.getByText(/INSUFFICIENT EVIDENCE \(Unverified Verdict Blocked\)/i)).toBeInTheDocument();

    // Turn 3: 503 error state shown cleanly
    await user.type(screen.getByRole("textbox"), "Retry check");
    await user.click(screen.getByRole("button", { name: /भेजें/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/knowledge base indexes unavailable/i);
  });
});
