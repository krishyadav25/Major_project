import { describe, expect, it, vi } from "vitest";
import { detectBrowserSpeechSupport } from "../hooks/useSpeechVoice";
import { ApiClientError, SchemeAssistantApiClient } from "../services/apiClient";
import {
  parseSafeInlineSegments,
  parseSafeMarkdownBlocks,
  sanitizeExternalUrl,
} from "../utils/sanitize";

describe("URL & Markdown Sanitization", () => {
  it("accepts only http/https external URLs and rejects unsafe schemes", () => {
    expect(sanitizeExternalUrl("https://pmkisan.gov.in/doc.pdf")).toBe(
      "https://pmkisan.gov.in/doc.pdf",
    );
    expect(sanitizeExternalUrl("http://127.0.0.1:8000/health")).toBe(
      "http://127.0.0.1:8000/health",
    );
    expect(sanitizeExternalUrl("javascript:alert(1)")).toBeNull();
    expect(sanitizeExternalUrl("data:text/html,<script>alert(1)</script>")).toBeNull();
    expect(sanitizeExternalUrl("   ")).toBeNull();
  });

  it("strips raw HTML tags while preserving Devanagari Unicode and inline citations", () => {
    const blocks = parseSafeMarkdownBlocks(
      "<script>evil()</script>पीएम-किसान योजना के तहत ₹6000 मिलते हैं [CIT-1]।\n- बिंदु 1",
    );
    expect(blocks).toHaveLength(2);
    const segments = parseSafeInlineSegments(blocks[0].lines[0]);
    expect(segments.some((s) => s.type === "citation" && s.citationId === "CIT-1")).toBe(true);
    expect(segments.map((s) => s.value).join("")).not.toContain("<script>");
  });
});

describe("Voice Feature Detection & Privacy Controls", () => {
  it("reports unsupported cleanly when browser speech APIs are absent", () => {
    const support = detectBrowserSpeechSupport();
    expect(support.recognitionSupported).toBe(false);
    expect(support.synthesisSupported).toBe(false);
  });

  it("detects SpeechRecognition and speechSynthesis when exposed on window", () => {
    const fakeSpeechRec = vi.fn();
    (window as unknown as Record<string, unknown>).webkitSpeechRecognition = fakeSpeechRec;
    (window as unknown as Record<string, unknown>).speechSynthesis = { cancel: vi.fn() };
    globalThis.SpeechSynthesisUtterance = vi.fn() as unknown as typeof SpeechSynthesisUtterance;

    try {
      const support = detectBrowserSpeechSupport();
      expect(support.recognitionSupported).toBe(true);
      expect(support.synthesisSupported).toBe(true);
    } finally {
      delete (window as unknown as Record<string, unknown>).webkitSpeechRecognition;
      delete (window as unknown as Record<string, unknown>).speechSynthesis;
    }
  });
});

describe("SchemeAssistantApiClient Error Handling", () => {
  it("maps 429, 503, and network errors cleanly", async () => {
    const client429 = new SchemeAssistantApiClient({
      baseUrl: "http://127.0.0.1:8000",
      fetchImpl: vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: "Busy" }), {
          status: 429,
          headers: { "Retry-After": "5" },
        }),
      ),
    });
    await expect(client429.sendChat({ question: "test" })).rejects.toMatchObject({
      kind: "rate_limit",
      statusCode: 429,
      retryAfterSeconds: 5,
    } satisfies Partial<ApiClientError>);

    const client503 = new SchemeAssistantApiClient({
      baseUrl: "http://127.0.0.1:8000",
      fetchImpl: vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: "KB missing" }), { status: 503 }),
      ),
    });
    await expect(client503.sendChat({ question: "test" })).rejects.toMatchObject({
      kind: "service_unavailable",
      statusCode: 503,
    } satisfies Partial<ApiClientError>);

    const clientNet = new SchemeAssistantApiClient({
      baseUrl: "http://127.0.0.1:8000",
      fetchImpl: vi.fn().mockRejectedValue(new TypeError("Failed to fetch")),
    });
    await expect(clientNet.sendChat({ question: "test" })).rejects.toMatchObject({
      kind: "network",
    } satisfies Partial<ApiClientError>);
  });
});
