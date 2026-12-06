import React from "react";
import { Info, Mic, MicOff, SendHorizonal } from "lucide-react";
import type { VoiceRecognitionLang } from "../hooks/useSpeechVoice";
import type { UiCopy } from "../i18n/translations";

interface ChatComposerProps {
  value: string;
  onChange: (val: string) => void;
  onSubmit: () => void;
  isLoading: boolean;
  maxQuestionLength: number;
  copy: UiCopy;
  voiceSupported: boolean;
  isListening: boolean;
  voiceLang: VoiceRecognitionLang;
  voiceError: string | null;
  onVoiceLangChange: (lang: VoiceRecognitionLang) => void;
  onStartVoice: () => void;
  onStopVoice: () => void;
}

export const ChatComposer: React.FC<ChatComposerProps> = ({
  value,
  onChange,
  onSubmit,
  isLoading,
  maxQuestionLength,
  copy,
  voiceSupported,
  isListening,
  voiceLang,
  voiceError,
  onVoiceLangChange,
  onStartVoice,
  onStopVoice,
}) => {
  const trimmedLength = value.trim().length;
  const overLimit = value.length > maxQuestionLength;
  const canSend = !isLoading && trimmedLength > 0 && !overLimit;

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (canSend) {
        onSubmit();
      }
    }
  };

  return (
    <div className="border-t border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-950">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (canSend) {
            onSubmit();
          }
        }}
        className="mx-auto max-w-4xl"
      >
        {/* Voice & Speech Errors */}
        {voiceError && (
          <div
            role="status"
            className="mb-2 rounded-lg border border-amber-300 bg-amber-50 px-3 py-1.5 text-xs text-amber-950 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200"
          >
            {voiceError}
          </div>
        )}

        <div className="flex flex-col gap-2 rounded-2xl border border-slate-300 bg-slate-50/70 p-2.5 focus-within:border-civic-600 focus-within:ring-2 focus-within:ring-civic-600/20 dark:border-slate-700 dark:bg-slate-900">
          <label htmlFor="chat-question-input" className="sr-only">
            {copy.inputPlaceholder}
          </label>
          <textarea
            id="chat-question-input"
            rows={2}
            value={value}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isLoading}
            placeholder={copy.inputPlaceholder}
            aria-invalid={overLimit}
            className="w-full resize-none bg-transparent px-1.5 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none disabled:opacity-60 dark:text-slate-100 dark:placeholder:text-slate-500"
          />

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/80 pt-2 dark:border-slate-800">
            {/* Voice Controls */}
            <div className="flex flex-wrap items-center gap-2">
              <label htmlFor="voice-lang-select" className="sr-only">
                Speech recognition language
              </label>
              <select
                id="voice-lang-select"
                value={voiceLang}
                onChange={(e) => onVoiceLangChange(e.target.value as VoiceRecognitionLang)}
                disabled={!voiceSupported || isLoading || isListening}
                className="rounded-lg border border-slate-200 bg-white px-2 py-1 text-xs text-slate-700 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <option value="en-IN">Mic: EN (India)</option>
                <option value="hi-IN">Mic: हिन्दी</option>
              </select>

              {voiceSupported ? (
                <button
                  type="button"
                  onClick={isListening ? onStopVoice : onStartVoice}
                  disabled={isLoading}
                  aria-pressed={isListening}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                    isListening
                      ? "border-rose-500 bg-rose-50 text-rose-700 animate-pulse dark:bg-rose-950/60 dark:text-rose-200"
                      : "border-slate-200 bg-white text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
                  }`}
                >
                  {isListening ? (
                    <>
                      <MicOff className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>{copy.voiceStop}</span>
                    </>
                  ) : (
                    <>
                      <Mic className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>{copy.voiceStart}</span>
                    </>
                  )}
                </button>
              ) : (
                <span className="inline-flex items-center gap-1 text-[11px] text-slate-500 dark:text-slate-400">
                  <MicOff className="h-3.5 w-3.5" aria-hidden="true" />
                  {copy.voiceUnsupported}
                </span>
              )}

              {isListening && (
                <span className="text-xs font-medium text-rose-600 dark:text-rose-300">
                  {copy.voiceListening}
                </span>
              )}
            </div>

            {/* Length Counter + Send Button */}
            <div className="flex items-center gap-2.5">
              <span
                className={`font-mono text-[11px] ${
                  overLimit ? "font-bold text-rose-600" : "text-slate-500 dark:text-slate-400"
                }`}
              >
                {value.length}/{maxQuestionLength}
              </span>

              <button
                type="submit"
                disabled={!canSend}
                className="inline-flex items-center gap-1.5 rounded-xl bg-civic-700 px-4 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-civic-800 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <SendHorizonal className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{copy.sendButton}</span>
              </button>
            </div>
          </div>
        </div>

        {/* Honest Browser Voice Privacy Notice */}
        <p className="mt-1.5 flex items-center gap-1 text-[11px] text-slate-500 dark:text-slate-400">
          <Info className="h-3 w-3 shrink-0" aria-hidden="true" />
          <span>{copy.voicePrivacyNotice}</span>
        </p>
      </form>
    </div>
  );
};
