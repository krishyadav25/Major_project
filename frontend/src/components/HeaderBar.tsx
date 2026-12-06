import React from "react";
import { Moon, RefreshCw, RotateCcw, ShieldCheck, SquarePen, Sun } from "lucide-react";
import type { UiCopy, UiLanguage } from "../i18n/translations";
import type { ReadinessResponse } from "../types/api";

export type BackendConnectionState = "checking" | "ready" | "degraded" | "offline";

interface HeaderBarProps {
  copy: UiCopy;
  uiLang: UiLanguage;
  onChangeUiLang: (lang: UiLanguage) => void;
  darkMode: boolean;
  onToggleDark: () => void;
  connState: BackendConnectionState;
  readiness: ReadinessResponse | null;
  sessionId: string | null;
  isLoading: boolean;
  onRefreshStatus: () => void;
  onNewChat: () => void;
  onResetSession: () => void;
}

export const HeaderBar: React.FC<HeaderBarProps> = ({
  copy,
  uiLang,
  onChangeUiLang,
  darkMode,
  onToggleDark,
  connState,
  readiness,
  sessionId,
  isLoading,
  onRefreshStatus,
  onNewChat,
  onResetSession,
}) => {
  const statusPill = {
    checking: {
      label: copy.statusChecking,
      dot: "bg-slate-400 animate-pulse",
      cls: "bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300",
    },
    ready: {
      label: copy.statusReady,
      dot: "bg-emerald-500",
      cls: "bg-emerald-50 text-emerald-900 border-emerald-200 dark:bg-emerald-950/50 dark:text-emerald-200 dark:border-emerald-800",
    },
    degraded: {
      label: copy.statusDegraded,
      dot: "bg-amber-500",
      cls: "bg-amber-50 text-amber-900 border-amber-200 dark:bg-amber-950/50 dark:text-amber-200 dark:border-amber-800",
    },
    offline: {
      label: copy.statusOffline,
      dot: "bg-rose-500",
      cls: "bg-rose-50 text-rose-900 border-rose-200 dark:bg-rose-950/50 dark:text-rose-200 dark:border-rose-800",
    },
  }[connState];

  return (
    <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur dark:border-slate-800 dark:bg-slate-950/95">
      {/* Independent Academic Notice Ribbon (does not claim GoI portal status) */}
      <div className="bg-civic-900 px-4 py-1.5 text-center text-[11px] font-medium text-slate-100">
        <span>{copy.affiliationNotice}</span>
      </div>

      <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-3 px-4 py-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-civic-700 text-white shadow-sm">
            <ShieldCheck className="h-5 w-5" aria-hidden="true" />
          </div>
          <div>
            <h1 className="text-base font-bold tracking-tight text-slate-900 dark:text-white sm:text-lg">
              {copy.appTitle}
            </h1>
            <p className="text-[11px] text-slate-600 dark:text-slate-400">{copy.appSubtitle}</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Live Readiness Badge */}
          <div
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${statusPill.cls}`}
            title={readiness ? `KB: ${readiness.knowledge_base_ready} | Ollama: ${readiness.ollama_reachable}` : undefined}
          >
            <span className={`h-2 w-2 rounded-full ${statusPill.dot}`} aria-hidden="true" />
            <span>{statusPill.label}</span>
            {readiness && (
              <span className="hidden text-[11px] opacity-80 md:inline">
                ({copy.kbReadyLabel}: {readiness.knowledge_base_ready ? "OK" : "Missing"} •{" "}
                {copy.ollamaReadyLabel}: {readiness.ollama_reachable ? "OK" : "Offline"})
              </span>
            )}
          </div>

          <button
            type="button"
            onClick={onRefreshStatus}
            disabled={isLoading}
            title={copy.retryReadiness}
            aria-label={copy.retryReadiness}
            className="rounded-lg border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            <RefreshCw className="h-4 w-4" aria-hidden="true" />
          </button>

          {/* Language Selector */}
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs dark:border-slate-700 dark:bg-slate-900">
            {(
              [
                { code: "en", label: "EN" },
                { code: "hi", label: "हिन्दी" },
                { code: "hinglish", label: "Hinglish" },
              ] as const
            ).map((item) => (
              <button
                key={item.code}
                type="button"
                onClick={() => onChangeUiLang(item.code)}
                className={`rounded-md px-2 py-1 font-medium transition ${
                  uiLang === item.code
                    ? "bg-civic-700 text-white shadow-sm"
                    : "text-slate-700 hover:bg-slate-200/60 dark:text-slate-300 dark:hover:bg-slate-800"
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>

          {/* Theme Switcher */}
          <button
            type="button"
            onClick={onToggleDark}
            aria-label={darkMode ? copy.themeLight : copy.themeDark}
            title={darkMode ? copy.themeLight : copy.themeDark}
            className="rounded-lg border border-slate-200 p-1.5 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            {darkMode ? <Sun className="h-4 w-4" aria-hidden="true" /> : <Moon className="h-4 w-4" aria-hidden="true" />}
          </button>

          {/* Session Reset & New Chat */}
          {sessionId && (
            <button
              type="button"
              onClick={onResetSession}
              disabled={isLoading}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{copy.resetSession}</span>
            </button>
          )}

          <button
            type="button"
            onClick={onNewChat}
            disabled={isLoading}
            className="inline-flex items-center gap-1 rounded-lg bg-civic-700 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-civic-800 disabled:opacity-50"
          >
            <SquarePen className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{copy.newChat}</span>
          </button>
        </div>
      </div>

      {sessionId && (
        <div className="border-t border-slate-100 bg-slate-50/80 px-4 py-1 text-[11px] text-slate-500 dark:border-slate-800 dark:bg-slate-900/60 dark:text-slate-400">
          <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-2">
            <span>
              {copy.sessionActiveLabel}: <code className="font-mono">{sessionId.slice(0, 14)}</code>
            </span>
            <span>{copy.privacyNotice}</span>
          </div>
        </div>
      )}
    </header>
  );
};
