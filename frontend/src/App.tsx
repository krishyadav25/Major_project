import React, { useCallback, useEffect, useRef, useState } from "react";
import { Loader2 } from "lucide-react";
import { ChatComposer } from "./components/ChatComposer";
import { type BackendConnectionState, HeaderBar } from "./components/HeaderBar";
import { MessageBubble } from "./components/MessageBubble";
import { WelcomeView } from "./components/WelcomeView";
import { useSpeechVoice } from "./hooks/useSpeechVoice";
import { UI_COPY, type UiLanguage } from "./i18n/translations";
import { ApiClientError, SchemeAssistantApiClient, defaultApiClient } from "./services/apiClient";
import type { ChatTurnMessage, ReadinessResponse, SchemeSummary } from "./types/api";

const MAX_QUESTION_LENGTH = 1000;

interface AppProps {
  apiClient?: SchemeAssistantApiClient;
}

export const App: React.FC<AppProps> = ({ apiClient = defaultApiClient }) => {
  const [uiLang, setUiLang] = useState<UiLanguage>("en");
  const [darkMode, setDarkMode] = useState(false);

  const [connState, setConnState] = useState<BackendConnectionState>("checking");
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [schemes, setSchemes] = useState<SchemeSummary[]>([]);

  // Pure in-memory conversation state (never written to localStorage/sessionStorage)
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatTurnMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  const inFlightRef = useRef(false);
  const endOfMessagesRef = useRef<HTMLDivElement | null>(null);

  const copy = UI_COPY[uiLang];

  const handleVoiceTranscript = useCallback((transcript: string) => {
    setDraft(transcript);
  }, []);

  const voice = useSpeechVoice(handleVoiceTranscript);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
  }, [darkMode]);

  const refreshDiagnostics = useCallback(async () => {
    setConnState("checking");
    try {
      const [readyData, schemesData] = await Promise.all([
        apiClient.getReady(),
        apiClient.getSchemes().catch(() => null),
      ]);
      setReadiness(readyData);
      if (schemesData) {
        setSchemes(schemesData.schemes);
      }
      setConnState(readyData.ready ? "ready" : "degraded");
    } catch {
      try {
        await apiClient.getHealth();
        setConnState("degraded");
      } catch {
        setReadiness(null);
        setConnState("offline");
      }
    }
  }, [apiClient]);

  useEffect(() => {
    void refreshDiagnostics();
  }, [refreshDiagnostics]);

  useEffect(() => {
    if (!isLoading) {
      setElapsedSeconds(0);
      return;
    }
    const timer = window.setInterval(() => {
      setElapsedSeconds((prev) => prev + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [isLoading]);

  useEffect(() => {
    endOfMessagesRef.current?.scrollIntoView?.({ behavior: "smooth" });
  }, [messages, isLoading]);

  const submitQuestion = useCallback(
    async (rawText?: string) => {
      if (inFlightRef.current) {
        return;
      }
      const text = (rawText ?? draft).trim();
      if (!text || text.length > MAX_QUESTION_LENGTH) {
        return;
      }

      inFlightRef.current = true;
      setIsLoading(true);
      voice.stopListening();
      voice.stopSpeaking();

      const userMsg: ChatTurnMessage = {
        id: `usr-${Date.now()}`,
        role: "user",
        content: text,
        timestampIso: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, userMsg]);
      if (rawText === undefined) {
        setDraft("");
      }

      try {
        let activeSessionId = sessionId;
        if (!activeSessionId) {
          const created = await apiClient.createSession();
          activeSessionId = created.session_id;
          setSessionId(activeSessionId);
        }

        const resp = await apiClient.sendChat({
          question: text,
          session_id: activeSessionId,
        });

        setSessionId(resp.session_id);
        setMessages((prev) => [
          ...prev,
          {
            id: `ast-${Date.now()}-${resp.turn_number}`,
            role: "assistant",
            content: resp.answer_text,
            timestampIso: new Date().toISOString(),
            response: resp,
          },
        ]);
      } catch (err) {
        let errText = "Unexpected backend error while processing your request.";
        let errCode = "error";
        if (err instanceof ApiClientError) {
          errText = err.message;
          errCode = err.kind;
          if (err.kind === "rate_limit" && err.retryAfterSeconds) {
            errText = `${err.message} (Suggested wait: ~${err.retryAfterSeconds}s)`;
          }
        }
        setMessages((prev) => [
          ...prev,
          {
            id: `err-${Date.now()}`,
            role: "system_error",
            content: errText,
            timestampIso: new Date().toISOString(),
            errorCode: errCode,
          },
        ]);
      } finally {
        inFlightRef.current = false;
        setIsLoading(false);
      }
    },
    [apiClient, draft, sessionId, voice],
  );

  const handleResetSession = useCallback(async () => {
    if (inFlightRef.current || !sessionId) {
      return;
    }
    voice.stopSpeaking();
    try {
      await apiClient.resetSession(sessionId);
    } catch {
      // Fall back to clearing UI state cleanly even if session expired on server
    }
    setMessages([]);
  }, [apiClient, sessionId, voice]);

  const handleNewChat = useCallback(async () => {
    if (inFlightRef.current) {
      return;
    }
    voice.stopSpeaking();
    if (sessionId) {
      try {
        await apiClient.deleteSession(sessionId);
      } catch {
        // Ignore already expired sessions cleanly
      }
    }
    setMessages([]);
    setDraft("");
    try {
      const fresh = await apiClient.createSession();
      setSessionId(fresh.session_id);
    } catch {
      setSessionId(null);
    }
  }, [apiClient, sessionId, voice]);

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <HeaderBar
        copy={copy}
        uiLang={uiLang}
        onChangeUiLang={setUiLang}
        darkMode={darkMode}
        onToggleDark={() => setDarkMode((d) => !d)}
        connState={connState}
        readiness={readiness}
        sessionId={sessionId}
        isLoading={isLoading}
        onRefreshStatus={() => void refreshDiagnostics()}
        onNewChat={() => void handleNewChat()}
        onResetSession={() => void handleResetSession()}
      />

      <main className="mx-auto flex w-full max-w-4xl flex-1 flex-col px-4 py-5">
        {messages.length === 0 ? (
          <WelcomeView
            copy={copy}
            schemes={schemes}
            isLoading={isLoading}
            onSelectQuestion={(q) => void submitQuestion(q)}
          />
        ) : (
          <div className="flex-1 space-y-4">
            {messages.map((msg) => (
              <MessageBubble
                key={msg.id}
                message={msg}
                copy={copy}
                speechSupported={voice.support.synthesisSupported}
                isSpeakingThis={voice.isSpeaking && voice.speakingMessageId === msg.id}
                onSpeak={voice.speakText}
                onStopSpeaking={voice.stopSpeaking}
              />
            ))}
          </div>
        )}

        {/* Honest Processing Feedback (no fake progress bar/percentage) */}
        {isLoading && (
          <div
            role="status"
            aria-live="polite"
            className="mt-4 flex items-start gap-3 rounded-xl border border-civic-100 bg-civic-50/70 p-3.5 text-xs text-civic-900 dark:border-civic-800 dark:bg-civic-950/40 dark:text-civic-100"
          >
            <Loader2 className="mt-0.5 h-4 w-4 shrink-0 animate-spin" aria-hidden="true" />
            <div>
              <p className="font-semibold">
                {copy.processingTitle} ({elapsedSeconds}s)
              </p>
              <p className="mt-0.5 text-[11px] opacity-90">{copy.processingNote}</p>
            </div>
          </div>
        )}

        <div ref={endOfMessagesRef} />
      </main>

      <ChatComposer
        value={draft}
        onChange={setDraft}
        onSubmit={() => void submitQuestion()}
        isLoading={isLoading}
        maxQuestionLength={MAX_QUESTION_LENGTH}
        copy={copy}
        voiceSupported={voice.support.recognitionSupported}
        isListening={voice.isListening}
        voiceLang={voice.voiceLang}
        voiceError={voice.voiceError}
        onVoiceLangChange={voice.setVoiceLang}
        onStartVoice={voice.startListening}
        onStopVoice={voice.stopListening}
      />
    </div>
  );
};

export default App;
