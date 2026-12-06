import type {
  ChatRequest,
  ChatResponse,
  HealthResponse,
  ReadinessResponse,
  SchemeListResponse,
  SessionCreateResponse,
  SessionDeleteResponse,
  SessionResetResponse,
  SessionStatusResponse,
} from "../types/api";

export type ApiErrorKind =
  | "validation"
  | "rate_limit"
  | "service_unavailable"
  | "not_found"
  | "timeout"
  | "network"
  | "server";

export class ApiClientError extends Error {
  public readonly kind: ApiErrorKind;
  public readonly statusCode: number | null;
  public readonly retryAfterSeconds: number | null;

  constructor(
    message: string,
    kind: ApiErrorKind,
    statusCode: number | null = null,
    retryAfterSeconds: number | null = null,
  ) {
    super(message);
    this.name = "ApiClientError";
    this.kind = kind;
    this.statusCode = statusCode;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

export interface ApiClientConfig {
  baseUrl?: string;
  defaultTimeoutMs?: number;
  chatTimeoutMs?: number;
  fetchImpl?: typeof fetch;
}

function resolveDefaultBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL;
  if (typeof configured === "string" && configured.trim()) {
    return configured.trim().replace(/\/+$/, "");
  }
  return "http://127.0.0.1:8000";
}

function resolveChatTimeoutMs(): number {
  const raw = Number(import.meta.env.VITE_CHAT_TIMEOUT_MS);
  return Number.isFinite(raw) && raw > 0 ? raw : 180_000;
}

export class SchemeAssistantApiClient {
  public readonly baseUrl: string;
  private readonly defaultTimeoutMs: number;
  private readonly chatTimeoutMs: number;
  private readonly fetchFn: typeof fetch;

  constructor(config: ApiClientConfig = {}) {
    this.baseUrl = (config.baseUrl ?? resolveDefaultBaseUrl()).replace(/\/+$/, "");
    this.defaultTimeoutMs = config.defaultTimeoutMs ?? 15_000;
    this.chatTimeoutMs = config.chatTimeoutMs ?? resolveChatTimeoutMs();
    this.fetchFn = config.fetchImpl ?? ((...args) => fetch(...args));
  }

  private async requestJson<T>(
    path: string,
    init: RequestInit = {},
    timeoutMs: number = this.defaultTimeoutMs,
    allow503Payload: boolean = false,
  ): Promise<T> {
    const controller = new AbortController();
    const timer = globalThis.setTimeout(() => controller.abort(), timeoutMs);

    try {
      const resp = await this.fetchFn(`${this.baseUrl}${path}`, {
        ...init,
        headers: {
          "Content-Type": "application/json",
          ...(init.headers ?? {}),
        },
        signal: controller.signal,
      });

      if (resp.ok || (allow503Payload && resp.status === 503)) {
        return (await resp.json()) as T;
      }

      let detail = `Backend returned HTTP ${resp.status}.`;
      try {
        const errBody = (await resp.json()) as { detail?: unknown };
        if (typeof errBody?.detail === "string" && errBody.detail.trim()) {
          detail = errBody.detail.trim();
        }
      } catch {
        // Ignore non-JSON error payloads safely
      }

      const retryRaw = resp.headers?.get?.("Retry-After");
      const retrySec = retryRaw ? Number(retryRaw) : null;

      if (resp.status === 429) {
        throw new ApiClientError(
          detail || "Backend inference capacity is busy; please retry shortly.",
          "rate_limit",
          429,
          Number.isFinite(retrySec) ? retrySec : 5,
        );
      }
      if (resp.status === 503) {
        throw new ApiClientError(detail, "service_unavailable", 503);
      }
      if (resp.status === 404) {
        throw new ApiClientError(detail, "not_found", 404);
      }
      if (resp.status === 400 || resp.status === 422) {
        throw new ApiClientError(detail, "validation", resp.status);
      }
      throw new ApiClientError(detail, "server", resp.status);
    } catch (err) {
      if (err instanceof ApiClientError) {
        throw err;
      }
      if (err instanceof DOMException && err.name === "AbortError") {
        throw new ApiClientError(
          `Request timed out after ${Math.round(timeoutMs / 1000)}s.`,
          "timeout",
        );
      }
      throw new ApiClientError(
        "Unable to connect to the backend service.",
        "network",
      );
    } finally {
      globalThis.clearTimeout(timer);
    }
  }

  public getHealth(): Promise<HealthResponse> {
    return this.requestJson<HealthResponse>("/health", { method: "GET" });
  }

  public getReady(): Promise<ReadinessResponse> {
    return this.requestJson<ReadinessResponse>(
      "/api/v1/ready",
      { method: "GET" },
      this.defaultTimeoutMs,
      true,
    );
  }

  public getSchemes(): Promise<SchemeListResponse> {
    return this.requestJson<SchemeListResponse>("/api/v1/schemes", { method: "GET" });
  }

  public createSession(sessionId?: string | null): Promise<SessionCreateResponse> {
    return this.requestJson<SessionCreateResponse>("/api/v1/sessions", {
      method: "POST",
      body: JSON.stringify(sessionId ? { session_id: sessionId } : {}),
    });
  }

  public getSession(sessionId: string): Promise<SessionStatusResponse> {
    return this.requestJson<SessionStatusResponse>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}`,
      { method: "GET" },
    );
  }

  public resetSession(sessionId: string): Promise<SessionResetResponse> {
    return this.requestJson<SessionResetResponse>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/reset`,
      { method: "POST" },
    );
  }

  public deleteSession(sessionId: string): Promise<SessionDeleteResponse> {
    return this.requestJson<SessionDeleteResponse>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}`,
      { method: "DELETE" },
    );
  }

  public sendChat(payload: ChatRequest): Promise<ChatResponse> {
    return this.requestJson<ChatResponse>(
      "/api/v1/chat",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      this.chatTimeoutMs,
    );
  }
}

export const defaultApiClient = new SchemeAssistantApiClient();
